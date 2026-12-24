//! A tree of drafts verified in one pass. The drafter's block gives each of its rows (depths 1..) its best candidates
//! with their logits and the selector's gate; a candidate's score after a parent token is the selector's lattice
//! (`logit + successor[c] . (predecessor[parent] * gate)`), its draft probability the softmax of those scores over the
//! row's candidates. Beside them, the context's own continuations (`Echo`: where the last tokens appeared before, the
//! token that followed, longer matches weighing more) - an edit of a file the conversation holds is mostly the file
//! again. The tree grows best first by the path's estimated probability, up to a budget of nodes; the pass gives every
//! node its row (its position its depth, its keys seen by its descendants only).
//!
//! Acceptance is plain decoding walked down the tree: the root's row draws (or argmaxes) the next token as a plain
//! step would; when a child holds that token its row draws the next, and so on - one draw a committed token, from
//! logits the same bits as a one-row pass's, so the text is the plain text token for token (sampled ones too, from the
//! same random numbers). A deterministic tree can do no better: the chance a level is kept is the target's
//! probability of the children offered there.

//!
//! The echo index's voting, the planner's pricing of a node's children (`weigh`) and the row floors are adapted from
//! Sneo (https://github.com/oscarsantanaarias/Sneo, src/drafttree.h), under the MIT License:
//!
//! Copyright (c) 2026 Oscar Santana
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//! documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
//! rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//! permit persons to whom the Software is furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all copies or substantial portions of
//! the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//! THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//! TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.

use std::collections::HashMap;

/// The drafter's lattice for one block: `nd` rows of `k` candidates (token ids, -1 none), their logits, each row's gate
/// [rank]; the selector's codebooks bfloat16 [vocab][rank]
pub(crate) struct Lattice<'a> {
    pub nd: usize,
    pub k: usize,
    pub rank: usize,
    pub cands: Vec<i32>,
    pub unary: Vec<f32>,
    pub gate: Vec<f32>,
    pub prev: &'a [u16],
    pub next: &'a [u16],
}

fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

impl Lattice<'_> {
    /// row `d`'s candidates after `parent`: (token, score), in candidate order
    pub fn scores(&self, d: usize, parent: u32) -> Vec<(u32, f32)> {
        let vocab = self.prev.len() / self.rank;
        let g = &self.gate[d * self.rank..(d + 1) * self.rank];
        let p = parent as usize;
        let cond: Vec<f32> = if p < vocab { self.prev[p * self.rank..(p + 1) * self.rank].iter().zip(g).map(|(a, b)| bf(*a) * b).collect() } else { vec![0.0; self.rank] };
        let mut out = Vec::with_capacity(self.k);
        for c in 0..self.k {
            let t = self.cands[d * self.k + c];
            if t < 0 || t as usize >= vocab {
                continue;
            }
            let t = t as usize;
            let s = self.next[t * self.rank..(t + 1) * self.rank].iter().zip(&cond).map(|(a, b)| bf(*a) * b).sum::<f32>() + self.unary[d * self.k + c];
            out.push((t as u32, s));
        }
        out
    }

    /// DFlash2's greedy walk (the chain): row by row the best score after the pick before (the first of equals)
    pub fn walk(&self, anchor: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.nd);
        let mut p = anchor;
        for d in 0..self.nd {
            let s = self.scores(d, p);
            let Some(&(t, _)) = s.iter().fold(None::<&(u32, f32)>, |b, x| match b {
                Some(b) if b.1 >= x.1 => Some(b),
                _ => Some(x),
            }) else {
                break;
            };
            out.push(t);
            p = t;
        }
        out
    }
}

/// The context's tokens and where each pair of them appeared (the index grows as tokens come; a rollback trims it)
#[derive(Default)]
pub(crate) struct Echo {
    pub toks: Vec<u32>,
    places: HashMap<u64, Vec<u32>>,
}

/// Longest match counted (tokens; Sneo's 24, what its planner was fitted on)
const REACH: usize = 24;

fn pair(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

impl Echo {
    pub fn clear(&mut self) {
        self.toks.clear();
        self.places.clear();
    }
    pub fn push(&mut self, t: &[u32]) {
        for &x in t {
            if let Some(&p) = self.toks.last() {
                self.places.entry(pair(p, x)).or_default().push(self.toks.len() as u32);
            }
            self.toks.push(x);
        }
    }
    pub fn truncate(&mut self, n: usize) {
        while self.toks.len() > n {
            let x = self.toks.pop().unwrap();
            if let Some(&p) = self.toks.last() {
                let k = pair(p, x);
                if let Some(v) = self.places.get_mut(&k) {
                    v.pop();
                    if v.is_empty() {
                        self.places.remove(&k);
                    }
                }
            }
        }
    }

    /// After the context and then `tail` (the path past it): the token that followed the same last tokens before,
    /// voted by every earlier place of the last pair (a place weighs its match's length squared); (token, the
    /// winner's share of the votes, its longest match, the places counted)
    pub fn ask(&self, tail: &[u32]) -> Option<(u32, f32, usize, usize)> {
        let n = self.toks.len() + tail.len();
        if n < 2 {
            return None;
        }
        let at = |i: usize| if i < self.toks.len() { self.toks[i] } else { tail[i - self.toks.len()] };
        let places = self.places.get(&pair(at(n - 2), at(n - 1)))?;
        let mut votes: Vec<(u32, f32)> = Vec::new();
        let (mut all, mut longest, mut count) = (0f32, 0usize, 0usize);
        for &q in places.iter().rev().take(64) {
            let q = q as usize; // the pair's second token
            if q + 1 >= self.toks.len() || q + 1 >= n - 1 {
                continue;
            }
            let mut len = 2;
            while len < REACH && q >= len && at(q - len) == at(n - 1 - len) {
                len += 1;
            }
            let w = (len * len) as f32;
            let nx = self.toks[q + 1];
            match votes.iter_mut().find(|v| v.0 == nx) {
                Some(v) => v.1 += w,
                None => votes.push((nx, w)),
            }
            all += w;
            longest = longest.max(len);
            count += 1;
        }
        let best = votes.iter().fold(None::<(u32, f32)>, |b, &v| match b {
            Some(b) if b.1 >= v.1 => Some(b),
            _ => Some(v),
        })?;
        Some((best.0, best.1 / all, longest, count))
    }
}

/// An echo's probability estimate from its share and match length
fn echo_prob(share: f32, len: usize) -> f32 {
    let base = match len {
        0..=2 => 0.3,
        3 => 0.5,
        4..=5 => 0.65,
        6..=11 => 0.8,
        _ => 0.9,
    };
    base * share
}

/// The tree: node 0 the root (the committed token the step starts from), each other node a draft token under its
/// parent; parents come before children
pub(crate) struct Tree {
    pub tok: Vec<u32>,
    pub parent: Vec<usize>,
    pub depth: Vec<usize>,
}

impl Tree {
    /// the rows' positions (p0 + depth) and masks (bit j: node j is the row's ancestor or itself)
    pub fn rows(&self, p0: usize) -> (Vec<i32>, Vec<u32>) {
        let n = self.tok.len();
        let mut mask = vec![0u32; n];
        for i in 0..n {
            mask[i] = (1 << i) | if i > 0 { mask[self.parent[i]] } else { 0 };
        }
        (self.depth.iter().map(|&d| (p0 + d) as i32).collect(), mask)
    }
    /// the path of tokens from the root's child to node i
    fn path(&self, mut i: usize) -> Vec<u32> {
        let mut v = Vec::new();
        while i > 0 {
            v.push(self.tok[i]);
            i = self.parent[i];
        }
        v.reverse();
        v
    }
    pub fn child(&self, i: usize, tok: u32) -> Option<usize> {
        (i + 1..self.tok.len()).find(|&j| self.parent[j] == i && self.tok[j] == tok)
    }

    /// Plain decoding down the tree: `draw(node)` the next token from the node's row (as a plain step would);
    /// descend while a child holds it. (the kept nodes from the root, the committed tokens)
    pub fn accept(&self, draw: &mut dyn FnMut(usize) -> crate::Result<u32>) -> crate::Result<(Vec<usize>, Vec<u32>)> {
        let (mut node, mut keep, mut toks) = (0usize, vec![0usize], Vec::new());
        loop {
            let z = draw(node)?;
            toks.push(z);
            match self.child(node, z) {
                Some(c) => {
                    node = c;
                    keep.push(c);
                }
                None => return Ok((keep, toks)),
            }
        }
    }
}

/// How the tree grows: `net` Sneo's fitted planner prices a node's children (else the softmax of the lattice's
/// scores and an echo's estimate); `heat` the sampling temperature (1 for greedy); `doubt` the target's recent
/// entropy (nats, a running mean); `floors`: past 8, 16 and 24 rows (a pass's cost rises in steps of 8) only when the
/// next node's path probability is above these
pub(crate) struct Plan {
    pub net: bool,
    pub heat: f32,
    pub doubt: f32,
    pub floors: [f32; 3],
}

impl Plan {
    pub fn soft() -> Plan {
        Plan { net: false, heat: 1.0, doubt: 0.3, floors: [0.0; 3] }
    }
}

/// Sneo's DraftPlanner::weigh (adapted, MIT: see odds.rs): node at depth d (< the drafter's rows) after `parent`
/// (`before`: whether it was a candidate of the row before, or the root), `path` the tokens past the root to it;
/// its children's estimated target probabilities (hope), the echo's word among them
fn weigh(l: &Lattice, d: usize, parent: u32, before: bool, tail: &[u32], echo: Option<&Echo>, plan: &Plan) -> Option<Vec<(u32, f32)>> {
    use crate::odds::{judge, INPUTS};
    const WIDE: usize = 16;
    if l.k != WIDE {
        return None;
    }
    // the scores after the parent; one not a candidate before: the mean over the row before's candidates
    let logs0: Vec<f32> = if before || d == 0 {
        let s = l.scores(d, parent);
        if s.len() != WIDE {
            return None;
        }
        s.iter().map(|x| x.1).collect()
    } else {
        let mut acc = vec![0f32; WIDE];
        for j in 0..WIDE {
            let pj = l.cands[(d - 1) * l.k + j];
            let s = l.scores(d, pj.max(0) as u32);
            if s.len() != WIDE {
                return None;
            }
            for (a, x) in acc.iter_mut().zip(&s) {
                *a += x.1 / WIDE as f32;
            }
        }
        acc
    };
    let ids: Vec<u32> = l.cands[d * l.k..(d + 1) * l.k].iter().map(|&c| c.max(0) as u32).collect();
    let heat = plan.heat as f64;
    let top0 = logs0.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logs0.iter().map(|&x| ((x as f64 - top0) / heat).exp()).sum();
    let mut logs = [0f64; WIDE];
    let mut spread = 0f64;
    for k in 0..WIDE {
        logs[k] = (logs0[k] as f64 - top0) / heat - sum.ln();
        spread -= logs[k] * logs[k].exp();
    }
    let top = -sum.ln();
    let (vword, vshare, vlen, vcount) = echo.and_then(|e| e.ask(tail)).map_or((None, 0.0, 0.0, 0.0), |(w, s, l, c)| (Some(w), s, l as f32, c as f32));
    let said: i32 = match vword {
        None => -1,
        Some(w) => ids.iter().position(|&x| x == w).map_or(WIDE as i32, |k| k as i32),
    };
    let mut x = [0f32; INPUTS];
    x[0] = d as f32 / 15.0;
    x[1] = if d == 0 { 1.0 } else { 0.0 };
    x[2] = if before || d == 0 { 1.0 } else { 0.0 };
    x[3] = vlen / REACH as f32;
    x[4] = vshare;
    x[5] = vcount.ln_1p() / 4.0;
    x[6] = spread as f32 / 2.0;
    x[7] = plan.doubt / 2.0;
    let count = if said == WIDE as i32 { WIDE + 1 } else { WIDE };
    let mut out: Vec<(u32, f64)> = Vec::with_capacity(count + 1);
    let mut hopes = 0f64;
    for k in 0..=count {
        let rest = k == count;
        let extra = !rest && k == WIDE;
        let log = if rest { -2.0 } else if extra { -6.0 } else { logs[k].max(-12.0) };
        x[8] = if rest { 0.0 } else { (log / 4.0) as f32 };
        x[9] = if rest { 0.0 } else { ((log - top) / 4.0) as f32 };
        x[10] = if rest || extra { 0.0 } else { log.exp() as f32 };
        x[11] = if !rest && k as i32 == said { 1.0 } else { 0.0 };
        x[12] = if rest || extra { 0.0 } else { k as f32 / 16.0 };
        x[13] = if extra { 1.0 } else { 0.0 };
        x[14] = if rest { 1.0 } else { 0.0 };
        let y = judge(&x);
        let hope = (log + y[0] as f64).exp();
        hopes += hope;
        if !rest {
            out.push((if extra { vword.unwrap() } else { ids[k] }, hope));
        }
    }
    Some(out.into_iter().map(|(t, h)| (t, (h / hopes) as f32)).collect())
}

/// Grow the tree after `root` (committed; `ctx` the tokens before it) best first: a node's children are its lattice
/// row's candidates (softmax of their scores; none past the drafter's rows) and the context's echo (its estimate),
/// a token offered by both at the larger. `budget` nodes besides the root (<= 31). `echo_on`: offer echoes
pub(crate) fn build(root: u32, lat: Option<&Lattice>, echo: &Echo, budget: usize, echo_on: bool, max_depth: usize, plan: &Plan) -> Tree {
    let mut t = Tree { tok: vec![root], parent: vec![0], depth: vec![0] };
    // whether node i's token is a candidate of its own row (the planner's "before")
    let cand = |t: &Tree, i: usize| -> bool {
        let d = t.depth[i];
        d == 0 || lat.is_some_and(|l| d - 1 < l.nd && l.cands[(d - 1) * l.k..d * l.k].contains(&(t.tok[i] as i32)))
    };
    // a node's offers, best first: (token, conditional probability)
    let offers = |t: &Tree, i: usize| -> Vec<(u32, f32)> {
        let d = t.depth[i];
        if d >= max_depth {
            return Vec::new();
        }
        if let Some(l) = lat.filter(|l| plan.net && d < l.nd.min(15)) {
            let mut tail = vec![root];
            tail.extend(t.path(i));
            if let Some(mut v) = weigh(l, d, t.tok[i], cand(t, i), &tail, echo_on.then_some(echo), plan) {
                v.sort_by(|a, b| b.1.total_cmp(&a.1));
                return v;
            }
        }
        let mut v: Vec<(u32, f32)> = Vec::new();
        if let Some(l) = lat.filter(|l| d < l.nd) {
            let s = l.scores(d, t.tok[i]);
            let top = s.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = s.iter().map(|x| (x.1 - top).exp()).sum();
            v.extend(s.iter().map(|&(tok, sc)| (tok, (sc - top).exp() / z)));
        }
        if echo_on {
            let mut tail = vec![root];
            tail.extend(t.path(i));
            if let Some((tok, share, len, _)) = echo.ask(&tail) {
                let p = echo_prob(share, len);
                match v.iter_mut().find(|x| x.0 == tok) {
                    Some(x) => x.1 = x.1.max(p),
                    None => v.push((tok, p)),
                }
            }
        }
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    };
    // the frontier: (path probability, parent, offer rank); a node's offers computed once
    let mut cache: Vec<Vec<(u32, f32)>> = vec![offers(&t, 0)];
    let mut cum: Vec<f32> = vec![1.0];
    let mut front: Vec<(f32, usize, usize)> = Vec::new();
    if let Some(&(_, p)) = cache[0].first() {
        front.push((p, 0, 0));
    }
    while t.tok.len() <= budget && !front.is_empty() {
        let bi = (0..front.len()).max_by(|&a, &b| front[a].0.total_cmp(&front[b].0).then(b.cmp(&a))).unwrap();
        let rows = t.tok.len();
        if rows % 8 == 0 && rows / 8 <= 3 && front[bi].0 <= plan.floors[rows / 8 - 1] {
            break;
        }
        let (p, par, r) = front.swap_remove(bi);
        let (tok, _) = cache[par][r];
        let i = t.tok.len();
        t.tok.push(tok);
        t.parent.push(par);
        t.depth.push(t.depth[par] + 1);
        cum.push(p);
        if let Some(&(_, q)) = cache[par].get(r + 1) {
            front.push((cum[par] * q, par, r + 1));
        }
        let o = offers(&t, i);
        if let Some(&(_, q)) = o.first() {
            front.push((p * q, i, 0));
        }
        cache.push(o);
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echo_finds_the_longest_repeat() {
        let mut e = Echo::default();
        e.push(&[1, 2, 3, 4, 9, 2, 3, 5, 1, 2]);
        // "... 1 2" matched at the start (length 2 + "1" before? 3 then 9: longer), then 3 follows
        assert_eq!(e.ask(&[3]).map(|x| x.0), Some(4));
        e.truncate(4);
        assert_eq!(e.toks, vec![1, 2, 3, 4]);
        assert!(e.ask(&[9]).is_none());
    }

    #[test]
    fn tree_masks_cover_ancestors() {
        let t = Tree { tok: vec![5, 6, 7, 8], parent: vec![0, 0, 1, 0], depth: vec![0, 1, 2, 1] };
        let (pos, mask) = t.rows(10);
        assert_eq!(pos, vec![10, 11, 12, 11]);
        assert_eq!(mask, vec![1, 3, 7, 9]);
        assert_eq!(t.child(1, 7), Some(2));
        assert_eq!(t.child(0, 7), None);
    }

    /// The text through a tree has the target's distribution: a synthetic target (each context's next-token
    /// distribution fixed by a hash), trees of several shapes, the first three tokens' joint counts against the
    /// target's probabilities by chi-square
    #[test]
    fn tree_acceptance_keeps_the_target_distribution() {
        const V: u32 = 4;
        fn target(ctx: &[u32]) -> [f64; V as usize] {
            let mut h = 1469598103934665603u64;
            for &c in ctx {
                h = (h ^ c as u64).wrapping_mul(1099511628211);
            }
            let mut w = [0f64; V as usize];
            for (i, x) in w.iter_mut().enumerate() {
                *x = 0.2 + ((h >> (8 * i)) & 0xff) as f64 / 64.0;
            }
            let z: f64 = w.iter().sum();
            w.map(|x| x / z)
        }
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut uni = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut counts = vec![0u64; (V * V * V) as usize];
        let runs = 200_000;
        for run in 0..runs {
            // a tree that changes from run to run: root's children 0..k, the first child's children, a chain
            let k = 1 + run % 3;
            let mut t = Tree { tok: vec![9], parent: vec![0], depth: vec![0] };
            for c in 0..k {
                t.tok.push(c as u32);
                t.parent.push(0);
                t.depth.push(1);
            }
            for c in 0..(run % 4) as u32 {
                t.tok.push((c + 1) % V);
                t.parent.push(1);
                t.depth.push(2);
            }
            let mut toks = Vec::new();
            while toks.len() < 3 {
                let base = toks.clone();
                let (_, got) = t
                    .accept(&mut |node| {
                        let mut ctx = base.clone();
                        ctx.extend(t.path(node));
                        let p = target(&ctx);
                        let u = uni();
                        let mut acc = 0.0;
                        Ok((0..V).find(|&i| {
                            acc += p[i as usize];
                            u < acc
                        })
                        .unwrap_or(V - 1))
                    })
                    .unwrap();
                toks.extend(got);
            }
            counts[((toks[0] * V + toks[1]) * V + toks[2]) as usize] += 1;
        }
        let mut chi = 0.0;
        for a in 0..V {
            for b in 0..V {
                for c in 0..V {
                    let p = target(&[])[a as usize] * target(&[a])[b as usize] * target(&[a, b])[c as usize];
                    let e = p * runs as f64;
                    let o = counts[((a * V + b) * V + c) as usize] as f64;
                    chi += (o - e) * (o - e) / e;
                }
            }
        }
        // 63 degrees of freedom: the 0.999 quantile is ~103
        eprintln!("chi-square {chi:.1} (63 degrees of freedom)");
        assert!(chi < 103.0, "chi-square {chi}");
    }

    #[test]
    fn build_follows_an_echo_without_a_drafter() {
        let mut e = Echo::default();
        e.push(&[10, 11, 12, 13, 14, 15, 16, 10, 11, 12]);
        // root 13 after "... 10 11 12": the earlier run continues 14 15 16
        let t = build(13, None, &e, 5, true, 16, &Plan::soft());
        assert_eq!(&t.tok[..4], &[13, 14, 15, 16]);
        assert_eq!(&t.parent[..4], &[0, 0, 1, 2]);
    }
}
