//! The routed half of a layer: the router and the shared expert on the card, the routed experts where they are (`store`). The card's
//! products are the host's int8 ones bit for bit (cpu, kernels/llm/ling3/ling_q8.cu), and a pass sums them in an order (a decode step) or an
//! arithmetic (a prompt's fixed point) that does not depend on where each was: placement never changes the answer.

use std::collections::HashMap;
use std::time::Instant;

use nextcuda_core::{DevBuf, Result};

use crate::card::run;
use crate::forward::{Model, Tap, CHUNK};
use crate::store::{Place, Where};
use crate::{cpu, e, ffi};

/// Uses of experts the card multiplies in one go of a prompt's
pub const BATCH: usize = 2048;
/// Experts a prompt brings to the card at a time: each such group's products start once its own copies have landed
const GROUP: usize = 24;
/// A prompt pass of so many rows takes most of every layer's experts: the next layer's uncached ones are read ahead
pub(crate) const AHEAD_ROWS: usize = 1536;
/// No expert: a use left out (`Options::skip`)
const NONE: usize = usize::MAX;

/// The time an expert takes over PCIe, and on the host with `rows` rows (measured shapes of glm5next's on this class of machine, scaled to Ling's
/// smaller experts): only their ratio counts, `Options::cpu_share` scales it
const CROSS_MS: f32 = 0.36;
fn cpu_ms(rows: usize) -> f32 {
    let one = |n: usize| (0.04 + 0.025 * n as f32).max(0.13);
    (rows / cpu::MAX_ROWS) as f32 * one(cpu::MAX_ROWS) + if rows.is_multiple_of(cpu::MAX_ROWS) { 0.0 } else { one(rows % cpu::MAX_ROWS) }
}

/// A router's shape: its groups, how many of them count, the experts a row takes, the scale of their weights
#[derive(Clone, Copy, Debug)]
pub struct Router {
    pub groups: usize,
    pub groups_used: usize,
    pub used: usize,
    pub scale: f32,
}

/// Each row's experts and their weights, as llama.cpp picks them: p = sigmoid(score); by p + bias the best `groups_used` groups (a group's score
/// the sum of its best two) and in them the `used` best (the lower index on a tie), best first; the weights p over their sum, times `scale`
pub fn route(scores: &[f32], bias: &[f32], r: &Router, ids: &mut Vec<usize>, wts: &mut Vec<f32>) {
    let n = bias.len();
    let per = n / r.groups;
    let (mut p, mut key, mut cand) = (vec![0f32; n], vec![0f32; n], Vec::with_capacity(n));
    for s in scores.chunks_exact(n) {
        for i in 0..n {
            p[i] = 1.0 / (1.0 + (-s[i]).exp());
            key[i] = p[i] + bias[i];
        }
        cand.clear();
        if r.groups_used < r.groups {
            let mut g: Vec<(f32, usize)> = key.chunks_exact(per).enumerate().map(|(g, k)| {
                let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for &v in k {
                    if v > a {
                        (a, b) = (v, a);
                    } else if v > b {
                        b = v;
                    }
                }
                (a + b, g)
            }).collect();
            g.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            g[..r.groups_used].iter().for_each(|g| cand.extend(g.1 * per..(g.1 + 1) * per));
        } else {
            cand.extend(0..n);
        }
        let by = |a: &usize, b: &usize| key[*b].total_cmp(&key[*a]).then(a.cmp(b));
        cand.select_nth_unstable_by(r.used - 1, by);
        let top = &mut cand[..r.used];
        top.sort_unstable_by(by);
        let sum = top.iter().fold(0f32, |s, &i| s + p[i]) + 1e-20;
        for &i in top.iter() {
            ids.push(i);
            wts.push(p[i] / sum * r.scale);
        }
    }
}

/// As `route`, many rows on `threads` threads
fn route_many(scores: &[f32], bias: &[f32], r: &Router, threads: usize) -> (Vec<usize>, Vec<f32>) {
    let n = bias.len();
    let rows = (scores.len() / n).div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        let parts: Vec<_> = scores.chunks(rows * n).map(|p| s.spawn(move || {
            let (mut ids, mut w) = (Vec::new(), Vec::new());
            route(p, bias, r, &mut ids, &mut w);
            (ids, w)
        })).collect();
        let (mut ids, mut w) = (Vec::new(), Vec::new());
        for p in parts {
            match p.join() {
                Ok((i, x)) => {
                    ids.extend(i);
                    w.extend(x);
                }
                Err(x) => std::panic::resume_unwind(x),
            }
        }
        (ids, w)
    })
}

/// Rows of a small pass that go through a layer together, and what they need until they leave it: the streams x [t][C], fx [t][C + 2 experts], the routed
/// half's sum y [t][C] and single outputs out [t][used][C]; `first`: the first one's row in the pass
pub(crate) struct Unit {
    pub first: usize,
    pub t: usize,
    pub x: DevBuf,
    pub fx: DevBuf,
    /// the pass has another unit: what waits for a copy is left for the end, so that the card can go on with that one
    pub beside: bool,
    pub y: DevBuf,
    pub out: DevBuf,
}

/// A unit's routed half under way
pub(crate) struct Opened {
    /// uses on the card, the host's rows of the outputs behind theirs; the last of them (experts, uses) wait for their copies
    nc: usize,
    l: usize,
    fresh: (Vec<Place>, Vec<(usize, usize)>),
    row_of: Vec<i32>,
    wts: Vec<f32>,
    pub host: Option<HostWork>,
    /// the next layer's experts as guessed, the heaviest first (`Options::push`)
    next: Vec<usize>,
}

/// What the host multiplies of it: `jobs`, from `late` on after `reads`; the rows x [n]
pub(crate) struct HostWork {
    l: usize,
    jobs: Vec<cpu::Job>,
    late: usize,
    reads: Vec<crate::store::Landing>,
    x: *const f32,
    n: usize,
}
// SAFETY: the pointers are read only, and what they point to stays until the work is done (`moe_host`).
unsafe impl Send for HostWork {}

/// Uses on the card, those of an expert together: the matrices' addresses, each use's activation row
struct Uses<'a> {
    at: &'a [Place],
    /// (which of `at`, activation row) a use
    of: &'a [(usize, usize)],
}

impl Model<'_> {
    pub fn router(&self) -> Router {
        Router { groups: self.hp.groups, groups_used: self.hp.groups_used, used: self.hp.n_used, scale: self.hp.expert_scale }
    }

    /// The choice, for who listens (ids as floats: a tap's one type)
    fn tell(&self, l: usize, ids: &[usize], tap: Tap) -> Result<()> {
        if !self.listen.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        tap(&format!("ffn_moe_topk-{l}"), &self.card.up(&ids.iter().map(|&x| x as f32).collect::<Vec<_>>())?)
    }

    fn shared(&self, l: usize, x: &DevBuf, y: &DevBuf, t: usize) -> Result<()> {
        self.gated(&self.layers[l], ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"], self.hp.clamp_shared[l], x, y, t)
    }

    /// The experts' products on the card for the uses `u` of layer `l`'s: out [uses][C], from the activations q, d of `t` rows
    #[allow(clippy::too_many_arguments)]
    fn products(&self, l: usize, q: &DevBuf, d: &DevBuf, t: usize, u: &Uses, out: &DevBuf) -> Result<()> {
        let (hp, c) = (&self.hp, &self.card);
        let (cc, ff, n) = (hp.n_embd, hp.ffn_expert, u.of.len());
        let nf = ff.next_multiple_of(512);
        let (gu, dn) = self.types[l];
        // the uses of an expert in tiles that read its weights once: of up to 8, or 32 on the silo's tensor-core product (the same bits), which takes
        // passes whose experts have three uses or more each
        let experts = u.of.iter().zip(u.of.iter().skip(1)).filter(|(a, b)| a.0 != b.0).count() + 1;
        // SAFETY: arithmetic only.
        let silo = self.silo.filter(|s| n >= 3 * experts && unsafe { (s.q8_mm_supported)(gu, ff as i64, cc as i64) != 0 && (s.q8_mm_supported)(dn, cc as i64, ff as i64) != 0 });
        let wide = if silo.is_some() { ffi::Q8_TILE } else { 8 };
        let mut tiles: Vec<[i32; 2]> = Vec::new();
        for (j, &(a, _)) in u.of.iter().enumerate() {
            match tiles.last_mut() {
                Some(tl) if u.of[tl[0] as usize].0 == a && tl[1] < wide => tl[1] += 1,
                _ => tiles.push([j as i32, 1]),
            }
        }
        let most = i64::from(tiles.iter().map(|t| t[1]).max().unwrap_or(1));
        let mut ptrs: Vec<u64> = Vec::with_capacity(3 * n);
        for k in 0..3 {
            ptrs.extend(u.of.iter().map(|&(a, _)| [u.at[a].gate, u.at[a].up, u.at[a].down][k]));
        }
        let rows: Vec<i32> = u.of.iter().map(|&(_, r)| r as i32).collect();
        let (pb, rb, tb) = (c.pull(&ptrs)?, c.pull(&rows)?, c.pull(&tiles.concat())?);
        let p = |k: usize| pb.ptr().cast::<u64>().wrapping_add(k * n).cast_const().cast();
        let (g, up) = (c.arena.f32(n * ff)?, c.arena.f32(n * ff)?);
        let (qh, dh) = (c.arena.bytes(2 * n * nf)?, c.arena.f32(2 * n * nf / 256)?);
        let nt = tiles.len() as i64;
        let (tp, rp) = (tb.ptr().cast_const().cast(), rb.ptr().cast_const().cast());
        #[allow(clippy::type_complexity)]
        let mul = |ty: i32, k: usize, row: *const i32, q: &DevBuf, d: &DevBuf, t: usize, y: &DevBuf, rows: usize, cols: usize| match silo {
            // SAFETY: as the engine's own product below: n entries in the tiles, y [n][rows].
            Some(s) => ffi::check(unsafe { (s.q8_mm)(c.gpu.raw(), ty, p(k), tp, nt, row, q.ptr().cast_const(), d.fp(), t as i64, y.fp(), rows as i64, cols as i64) }, "silo q8_mm"),
            None => run!(c, q8_mv(ty, p(k), tp, nt, most, row, q.ptr(), d.fp(), t as i64, y.fp(), rows as i64, cols as i64)),
        };
        mul(gu, 0, rp, q, d, t, &g, ff, cc)?;
        mul(gu, 1, rp, q, d, t, &up, ff, cc)?;
        run!(c, q8_middle(g.fp(), up.fp(), g.fp(), (n * ff) as i64, hp.clamp[l]))?;
        run!(c, q8_act(g.fp(), ff as i64, n as i64, ff as i64, cpu::LOSS_MIDDLE, qh.ptr(), dh.fp()))?;
        mul(dn, 2, std::ptr::null(), &qh, &dh, n, out, cc, ff)
    }

    /// The rows x [t][C] as the experts' products take them
    fn int8(&self, x: &DevBuf, t: usize) -> Result<(DevBuf, DevBuf)> {
        let (c, cc) = (&self.card, self.hp.n_embd);
        let nq = cc.next_multiple_of(512);
        let (q, d) = (c.arena.bytes(2 * t * nq)?, c.arena.f32(2 * t * nq / 256)?);
        run!(c, q8_act(x.fp(), cc as i64, t as i64, cc as i64, cpu::LOSS, q.ptr(), d.fp()))?;
        Ok((q, d))
    }

    fn layout(&self, l: usize) -> cpu::Layout {
        cpu::Layout { d: self.hp.n_embd, n_ff: self.hp.ffn_expert, gu: self.types[l].0, down: self.types[l].1, clamp: self.hp.clamp[l] }
    }

    /// A pass of up to SMALL rows: u.y [t][C] = the shared expert + the routed ones of u.fx's rows [t][C], behind which there is room for the scores
    /// and for those that the next layer's router gives the streams u.x (its guess of that layer's experts, read while this one computes)
    pub(crate) fn moe_few(&self, l: usize, u: &Unit, tap: Tap) -> Result<()> {
        let w = self.moe_open(l, u, tap)?;
        let t = Instant::now();
        let h = w.host.as_ref().map(|h| self.moe_host(h)).transpose()?;
        self.times.lock().unwrap_or_else(|x| x.into_inner()).host_s += t.elapsed().as_secs_f64();
        self.moe_close(u, &w, h.as_deref())?;
        // now, not with the guesses' reads: RAM is the host's while it multiplies, and its outputs would queue behind whole experts on the link
        if !w.next.is_empty() {
            self.store.lock().unwrap_or_else(|x| x.into_inner()).push(l + 1, &w.next, self.opt.push)?;
        }
        Ok(())
    }

    /// Its first part: the routing, the card's products launched, the host's work laid out
    pub(crate) fn moe_open(&self, l: usize, u: &Unit, tap: Tap) -> Result<Opened> {
        let (hp, c, w) = (&self.hp, &self.card, &self.layers[l]);
        let (d, ne, kx, t) = (hp.n_embd, hp.n_expert, hp.n_used, u.t);
        let t0 = Instant::now();
        let fx = &u.fx;
        let rows = fx.view(0, t * d * 4)?;
        c.mul(w.mat("ffn_gate_inp.weight")?, &rows, None, &fx.view(t * d * 4, t * ne * 4)?, t)?;
        let ahead = self.opt.prefetch && l + 1 < hp.n_layer && self.layers[l + 1].host.is_none();
        if ahead {
            let nw = &self.layers[l + 1];
            let gx = c.rms(&u.x, nw.vec("ffn_norm.weight")?, t, d, hp.eps)?;
            c.mul(nw.mat("ffn_gate_inp.weight")?, &gx, None, &fx.view(t * (d + ne) * 4, t * ne * 4)?, t)?;
        }
        let n = t * (d + ne * (1 + usize::from(ahead)));
        // (each unit of a pass has its own part of the page-locked memory: the host reads the rows there while the other unit's come)
        let at = u.first * (d + 2 * ne) * 4;
        let back: *const f32 = {
            let mut back = self.back.lock().unwrap_or_else(|x| x.into_inner());
            let to = &mut back.as_mut_slice()[at..at + n * 4];
            c.fetch(&fx.view(0, n * 4)?, to)?;
            to.as_ptr().cast()
        };
        let ready = c.gpu.ticket()?;
        // the card goes on with the shared expert while the host routes
        self.shared(l, &rows, &u.y, t)?;
        if let Some(k) = ready {
            c.gpu.wait_ticket(k)?;
        }
        let t1 = Instant::now();
        // SAFETY: page-locked memory of the model's, aligned to a page and to whole rows; the copy into it has ended, the next is this unit's next layer.
        let all: &[f32] = unsafe { std::slice::from_raw_parts(back, n) };
        let rest = &all[t * d..];
        let (mut ids, mut wts) = (Vec::with_capacity(t * kx), Vec::with_capacity(t * kx));
        let r = self.router();
        route(&rest[..t * ne], &self.bias[l], &r, &mut ids, &mut wts);
        let mut next = Vec::new();
        let guess = ahead.then(|| {
            let (mut g, mut gw) = (Vec::new(), Vec::new());
            route(&rest[t * ne..], &self.bias[l + 1], &r, &mut g, &mut gw);
            if self.opt.push > 0 {
                let mut by: HashMap<usize, f32> = HashMap::new();
                g.iter().zip(&gw).for_each(|(&x, w)| *by.entry(x).or_default() += w);
                let mut by: Vec<(usize, f32)> = by.into_iter().collect();
                by.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                next = by.into_iter().map(|x| x.0).collect();
            }
            g.sort_unstable();
            g.dedup();
            g
        });
        self.tell(l, &ids, tap)?;
        // (off unless asked for: it changes answers) uses of little weight whose expert is far away are left out: NONE takes their place
        if self.opt.skip != [0.0; 2] {
            let st = self.store.lock().unwrap_or_else(|x| x.into_inner());
            let mut n = [0u64; 2];
            for (x, w) in ids.iter_mut().zip(&wts) {
                let far = st.tier(l, *x) as usize;
                if far > 0 && *w < self.opt.skip[far - 1] * r.scale {
                    *x = NONE;
                    n[far - 1] += 1;
                }
            }
            drop(st);
            let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
            (tm.skipped[0], tm.skipped[1]) = (tm.skipped[0] + n[0], tm.skipped[1] + n[1]);
        }
        let mut uniq: Vec<usize> = ids.iter().copied().filter(|&x| x != NONE).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let at: HashMap<usize, usize> = uniq.iter().enumerate().map(|(i, &x)| (x, i)).collect();
        let t2 = Instant::now();
        // the card's uses first, those of an expert together, then the host's (those still coming from the file last): use i's row of the outputs
        let n = t * kx;
        let is_fresh = |p: &[Where], i: usize| u.beside && matches!(p[at[&ids[i]]], Where::Card(Place { fresh: true, .. }));
        let is_late = |p: &[Where], i: usize| matches!(p[at[&ids[i]]], Where::Late(..));
        let (places, on_card, on_host, reads) = {
            let mut st = self.store.lock().unwrap_or_else(|x| x.into_inner());
            let p = st.place(l, &uniq, self.opt.follow, if u.beside { self.opt.link } else { 0.0 })?;
            let (mut on_card, mut on_host): (Vec<usize>, Vec<usize>) = (0..n).filter(|&i| ids[i] != NONE).partition(|&i| matches!(p[at[&ids[i]]], Where::Card(_)));
            on_card.sort_by_key(|&i| (is_fresh(&p, i), ids[i], i));
            on_host.sort_by_key(|&i| (is_late(&p, i), ids[i], i));
            let late: Vec<u32> = p.iter().filter_map(|w| if let Where::Late(_, k) = w { Some(*k) } else { None }).collect();
            let reads = st.landings(&late);
            if let Some(g) = guess {
                st.prefetch(l + 1, &g)?;
            }
            (p, on_card, on_host, reads)
        };
        let t3 = Instant::now();
        let nc = on_card.len();
        let mut row_of = vec![-1i32; n];
        on_card.iter().chain(&on_host).enumerate().for_each(|(r, &i)| row_of[i] = r as i32);
        let ready = on_card.iter().position(|&i| is_fresh(&places, i)).unwrap_or(nc);
        // some uses' experts, and which of them each use takes
        let group = |part: &[usize]| -> (Vec<Place>, Vec<(usize, usize)>) {
            let (mut pl, mut of, mut last) = (Vec::new(), Vec::with_capacity(part.len()), usize::MAX);
            for &i in part {
                if let Where::Card(p) = places[at[&ids[i]]] {
                    if ids[i] != last {
                        last = ids[i];
                        pl.push(p);
                    }
                    of.push((pl.len() - 1, i / kx));
                }
            }
            (pl, of)
        };
        self.landed(l, u, &group(&on_card[..ready]), 0)?;
        let fresh = group(&on_card[ready..]);
        let jobs: Vec<cpu::Job> = on_host.iter().map(|&i| {
            let (Where::Host([gate, up, down]) | Where::Late([gate, up, down], _)) = places[at[&ids[i]]] else { unreachable!() };
            cpu::Job { gate, up, down, weight: 1.0, row: i / kx }
        }).collect();
        let late = on_host.iter().position(|&i| is_late(&places, i)).unwrap_or(jobs.len());
        let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
        tm.wait_s += (t1 - t0).as_secs_f64();
        tm.route_s += (t2 - t1).as_secs_f64();
        tm.place_s += (t3 - t2).as_secs_f64();
        tm.launch_s += t3.elapsed().as_secs_f64();
        Ok(Opened { next, nc, l, fresh, row_of, wts, host: (!jobs.is_empty()).then_some(HostWork { l, jobs, late, reads, x: back, n: t * d }) })
    }

    /// Its host's part: first the experts that lie in RAM, then those still coming from the file
    pub(crate) fn moe_host(&self, w: &HostWork) -> Result<Vec<f32>> {
        let (t0, d, lay) = (Instant::now(), self.hp.n_embd, self.layout(w.l));
        // SAFETY: the unit's rows in page-locked memory (`moe_open`), left alone until its `moe_close`.
        let x = unsafe { std::slice::from_raw_parts(w.x, w.n) };
        let mut h = vec![0f32; w.jobs.len() * d];
        let (a, b) = h.split_at_mut(w.late * d);
        // SAFETY: whole experts of this layer's layout in page-locked RAM slots, which the store keeps through its next call.
        unsafe { cpu::expert_rows(&self.pool, &w.jobs[..w.late], &lay, x, a) };
        if w.late < w.jobs.len() {
            let t = Instant::now();
            w.reads.iter().try_for_each(|r| r.wait())?;
            self.times.lock().unwrap_or_else(|x| x.into_inner()).late_s += t.elapsed().as_secs_f64();
            // SAFETY: as above, their reads done.
            unsafe { cpu::expert_rows(&self.pool, &w.jobs[w.late..], &lay, x, b) };
        }
        self.times.lock().unwrap_or_else(|x| x.into_inner()).busy_s += t0.elapsed().as_secs_f64();
        Ok(h)
    }

    /// The products of a unit's uses `of` with the experts `pl` on the card, once their copies are there, into its outputs from `at` on
    fn landed(&self, l: usize, u: &Unit, (pl, of): &(Vec<Place>, Vec<(usize, usize)>), at: usize) -> Result<()> {
        if of.is_empty() {
            return Ok(());
        }
        let d = self.hp.n_embd;
        if let Some(k) = pl.iter().filter_map(|p| p.ticket).max() {
            self.card.gpu.await_ticket(k)?;
        }
        let (q, dq) = self.int8(&u.fx.view(0, u.t * d * 4)?, u.t)?;
        self.products(l, &q, &dq, u.t, &Uses { at: pl, of }, &u.out.view(at * d * 4, of.len() * d * 4)?)
    }

    /// Its last part: the host's outputs to the card, all of them summed into u.y
    pub(crate) fn moe_close(&self, u: &Unit, w: &Opened, h: Option<&[f32]>) -> Result<()> {
        let (c, d, kx) = (&self.card, self.hp.n_embd, self.hp.n_used);
        self.landed(w.l, u, &w.fresh, w.nc - w.fresh.1.len())?;
        if let Some(h) = h {
            c.send(&u.out.view(w.nc * d * 4, h.len() * 4)?, crate::card::bytes(h))?;
        }
        run!(c, combine(u.out.fp(), c.up(&w.row_of)?.ptr().cast_const().cast(), c.up(&w.wts)?.fp(), u.y.fp(), u.t as i64, kx as i64, d as i64, 1))
    }

    /// A prompt's rows: y [t][C] = the shared expert + the routed ones of fx's rows (their scores behind them). Each expert comes to the card
    /// once for all its rows; those few rows want the host multiplies meanwhile
    pub(crate) fn moe_many(&self, l: usize, fx: &DevBuf, t: usize, y: &DevBuf, tap: Tap) -> Result<()> {
        let (hp, c, w) = (&self.hp, &self.card, &self.layers[l]);
        let (d, ne, kx) = (hp.n_embd, hp.n_expert, hp.n_used);
        let t0 = Instant::now();
        let rows = fx.view(0, t * d * 4)?;
        let scores = fx.view(t * d * 4, t * ne * 4)?;
        c.mul(w.mat("ffn_gate_inp.weight")?, &rows, None, &scores, t)?;
        for r in (0..t).step_by(CHUNK) {
            let n = CHUNK.min(t - r);
            let mark = c.arena.mark();
            self.shared(l, &rows.view(r * d * 4, n * d * 4)?, &y.view(r * d * 4, n * d * 4)?, n)?;
            // (the queue is in order: what takes these places next runs after the products)
            c.arena.rewind(mark);
        }
        let logits = scores.to_f32()?;
        let t1 = Instant::now();
        let (ids, wts) = route_many(&logits, &self.bias[l], &self.router(), self.pool.threads());
        self.tell(l, &ids, tap)?;
        let mut by: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        ids.iter().zip(&wts).enumerate().for_each(|(i, (&x, &w))| by[x].push((i / kx, w)));
        let used: Vec<usize> = (0..ne).filter(|&x| !by[x].is_empty()).collect();
        let mut st = self.store.lock().unwrap_or_else(|x| x.into_inner());
        st.scan(l, &used, t >= self.opt.ahead_rows)?;
        let t2 = Instant::now();
        // of those not in VRAM the ones few rows want go to the host while the others cross: as many as it does in that time
        let mut miss: Vec<usize> = used.iter().copied().filter(|&x| !st.in_vram(l, x)).collect();
        miss.sort_by_key(|&x| (by[x].len(), x));
        let (mut nh, mut busy) = (0, 0.0);
        while nh < miss.len() && by[miss[nh]].len() <= 4 * cpu::MAX_ROWS {
            busy += cpu_ms(by[miss[nh]].len());
            if busy > (miss.len() - nh - 1) as f32 * CROSS_MS * self.opt.cpu_share {
                break;
            }
            nh += 1;
        }
        let cross = miss.split_off(nh);
        let hosts = st.hosts(l, &miss)?;
        // the host's rows: the ones its experts take, packed
        let mut place = vec![usize::MAX; t];
        let mut hrows: Vec<i32> = Vec::new();
        let mut jobs = Vec::new();
        for (x, p) in miss.iter().zip(&hosts) {
            for &(r, w) in &by[*x] {
                if place[r] == usize::MAX {
                    place[r] = hrows.len();
                    hrows.push(r as i32);
                }
                jobs.push(cpu::Job { gate: p[0], up: p[1], down: p[2], weight: w, row: r });
            }
        }
        let acc = c.arena.bytes(t * d * 8)?;
        acc.fill(0)?;
        let (q, dq) = self.int8(&rows, t)?;
        let hx = if jobs.is_empty() { Vec::new() } else { rows.to_f32()? };
        let lay = self.layout(l);
        let m0 = c.arena.mark();
        let t3 = Instant::now();
        let (hsum, host_s) = std::thread::scope(|s| -> Result<(Vec<i64>, f64)> {
            let host = (!jobs.is_empty()).then(|| {
                let (place, jobs, hx, nr) = (&place, &jobs, &hx, hrows.len());
                s.spawn(move || {
                    let t = Instant::now();
                    let mut o = vec![0i64; nr * d];
                    // SAFETY: whole experts of this layer's layout in RAM slots the store neither reads into nor evicts before its next `scan` or `place`.
                    unsafe { cpu::experts(&self.pool, jobs, &lay, hx, place, &mut o) };
                    (o, t.elapsed().as_secs_f64())
                })
            });
            // the card's: those it has first, then the others in the order of their copies
            let have: Vec<usize> = used.iter().copied().filter(|&x| st.in_vram(l, x)).collect();
            let round = st.round_max();
            for ids in have.chunks(round).chain(cross.chunks(GROUP.min(round))) {
                let pl = st.round(l, ids)?;
                if let Some(k) = pl.iter().filter_map(|p| p.ticket).max() {
                    c.gpu.await_ticket(k)?;
                }
                let of: Vec<(usize, usize, f32)> = ids.iter().enumerate().flat_map(|(i, &x)| by[x].iter().map(move |&(r, w)| (i, r, w))).collect();
                for part in of.chunks(BATCH) {
                    c.arena.rewind(m0);
                    self.batch(l, (&q, &dq, t), &pl, part, &acc)?;
                }
                st.queued()?;
            }
            match host.map(|h| h.join()) {
                Some(Ok(v)) => Ok(v),
                Some(Err(_)) => Err(e("the host's experts panicked")),
                None => Ok((Vec::new(), 0.0)),
            }
        })?;
        drop(st);
        for (i, r) in hrows.chunks(CHUNK).enumerate() {
            c.arena.rewind(m0);
            let h = c.arena.bytes(r.len() * d * 8)?;
            h.write(0, crate::card::bytes(&hsum[i * CHUNK * d..][..r.len() * d]))?;
            run!(c, acc_rows(h.ptr().cast_const().cast(), c.up(r)?.ptr().cast_const().cast(), acc.ptr().cast(), r.len() as i64, d as i64))?;
        }
        run!(c, acc_out(acc.ptr().cast_const().cast(), y.fp(), (t * d) as i64))?;
        let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
        tm.p_wait_s += (t1 - t0).as_secs_f64();
        tm.p_scan_s += (t2 - t1).as_secs_f64();
        tm.p_experts_s += t3.elapsed().as_secs_f64();
        tm.p_host_s += host_s;
        Ok(())
    }

    /// acc += the uses `of` (which of `pl`, activation row, weight), up to BATCH of them
    fn batch(&self, l: usize, act: (&DevBuf, &DevBuf, usize), pl: &[Place], of: &[(usize, usize, f32)], acc: &DevBuf) -> Result<()> {
        let (c, d) = (&self.card, self.hp.n_embd);
        let out = c.arena.f32(of.len() * d)?;
        let u: Vec<(usize, usize)> = of.iter().map(|u| (u.0, u.1)).collect();
        self.products(l, act.0, act.1, act.2, &Uses { at: pl, of: &u }, &out)?;
        // by row: which uses are its
        let mut order: Vec<usize> = (0..of.len()).collect();
        order.sort_by_key(|&i| (of[i].1, i));
        let (mut rows, mut tp): (Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new());
        for (j, &i) in order.iter().enumerate() {
            if rows.last() != Some(&(of[i].1 as i32)) {
                rows.push(of[i].1 as i32);
                tp.push(j as i32);
            }
        }
        tp.push(of.len() as i32);
        let ent: Vec<i32> = order.iter().map(|&i| i as i32).collect();
        let w: Vec<f32> = order.iter().map(|&i| of[i].2).collect();
        let (rb, tb, eb, wb) = (c.pull(&rows)?, c.pull(&tp)?, c.pull(&ent)?, c.pull(&w)?);
        let p = |b: &DevBuf| b.ptr().cast_const().cast::<i32>();
        run!(c, acc(out.fp(), p(&rb), p(&tb), p(&eb), wb.fp(), acc.ptr().cast(), rows.len() as i64, d as i64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the definition, sorted whole
    fn plain(s: &[f32], b: &[f32], r: &Router) -> (Vec<usize>, Vec<f32>) {
        let n = b.len();
        let per = n / r.groups;
        let p: Vec<f32> = s.iter().map(|s| 1.0 / (1.0 + (-s).exp())).collect();
        let k: Vec<f32> = p.iter().zip(b).map(|(p, b)| p + b).collect();
        let mut g: Vec<(f32, usize)> = (0..r.groups).map(|g| {
            let mut v = k[g * per..(g + 1) * per].to_vec();
            v.sort_by(|a, b| b.total_cmp(a));
            (v[0] + v[1], g)
        }).collect();
        g.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let ok: Vec<usize> = g[..r.groups_used].iter().map(|g| g.1).collect();
        let mut i: Vec<usize> = (0..n).filter(|i| ok.contains(&(i / per))).collect();
        i.sort_by(|a, b| k[*b].total_cmp(&k[*a]).then(a.cmp(b)));
        i.truncate(r.used);
        let sum: f32 = i.iter().map(|i| p[*i]).sum::<f32>() + 1e-20;
        let w = i.iter().map(|i| p[*i] / sum * r.scale).collect();
        (i, w)
    }

    #[test]
    fn the_best_of_the_best_groups() {
        let r = Router { groups: 8, groups_used: 4, used: 8, scale: 2.5 };
        let n = 512;
        let mut x = 12345u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32
        };
        let bias: Vec<f32> = (0..n).map(|_| next() * 0.02 - 0.01).collect();
        let s: Vec<f32> = (0..n * 37).map(|i| if i % 7 == 0 { -2.0 } else { next() * 8.0 - 6.0 }).collect();
        let (ids, w) = route_many(&s, &bias, &r, 5);
        assert_eq!(ids.len(), 37 * 8);
        for (i, row) in s.chunks(n).enumerate() {
            let (a, b) = plain(row, &bias, &r);
            assert_eq!(ids[i * 8..][..8], a[..], "row {i}");
            assert_eq!(w[i * 8..][..8], b[..], "row {i}");
        }
    }

    #[test]
    fn a_strong_expert_in_a_weak_group_is_passed_over() {
        // group 1 has one expert far above all others; the sum of two decides
        let r = Router { groups: 2, groups_used: 1, used: 2, scale: 1.0 };
        let (mut ids, mut w) = (Vec::new(), Vec::new());
        route(&[1.0, 1.0, 3.0, -9.0], &[0.0; 4], &r, &mut ids, &mut w);
        assert_eq!(ids, [0, 1]);
        assert_eq!(w, [0.5, 0.5]);
    }
}
