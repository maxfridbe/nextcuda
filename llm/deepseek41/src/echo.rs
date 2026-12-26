//! The context's own continuations as drafts (glm5next's echo.rs, the same index; DeepSeek has no MTP block, so here they are
//! the only drafts unless the DSpark drafter is loaded): where the last tokens appeared before in the conversation and what followed
//! them there. An edit of a file the conversation holds is mostly the file again; such a draft costs no pass of the draft
//! block. A verify pass checks them like the drafter's, so the text is the same either way: they only change how many
//! tokens a pass keeps.
//!
//! The index (every pair of neighbouring tokens and where it stood) and its voting (each earlier place of the last pair
//! votes for the token after it, by the length of its match squared) are those of museglimmer's `tree::Echo`, adapted from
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

/// The conversation's tokens and where each pair of them appeared (the index grows as tokens come; a rollback trims it);
/// and how its echoes have fared lately in this conversation
#[derive(Default, Clone)]
pub struct Echo {
    pub toks: Vec<u32>,
    places: HashMap<u64, Vec<u32>>,
    /// echoes kept and verified, each weighing less by `FADE` with every token that comes after it
    kept: f32,
    tried: f32,
}

/// A record's weight after a token more: halved in about 140 tokens
const FADE: f32 = 0.995;
/// The record starts as this many echoes verified and kept
const PRIOR: f32 = 2.0;

/// Longest match counted, tokens (Sneo's)
pub const REACH: usize = 24;
/// Earlier places of a pair that vote, the latest first
const VOTERS: usize = 64;

fn pair(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

/// What the context says comes next
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Said {
    pub tok: u32,
    /// the token's share of the votes
    pub share: f32,
    /// the longest match among the places that voted for it (at most `REACH`)
    pub len: usize,
}

impl Echo {
    pub fn clear(&mut self) {
        self.toks.clear();
        self.places.clear();
        (self.kept, self.tried) = (0.0, 0.0);
    }

    pub fn push(&mut self, t: &[u32]) {
        let f = FADE.powi(t.len() as i32);
        (self.kept, self.tried) = (self.kept * f, self.tried * f);
        for &x in t {
            if let Some(&p) = self.toks.last() {
                self.places.entry(pair(p, x)).or_default().push(self.toks.len() as u32);
            }
            self.toks.push(x);
        }
    }

    /// The index made that of `toks` (a session's tokens): trimmed after a rollback, extended by what came since, made
    /// again when the session holds another conversation
    pub fn sync(&mut self, toks: &[u32]) {
        if self.toks.len() > toks.len() {
            self.truncate(toks.len());
        }
        if self.toks[..] != toks[..self.toks.len()] {
            self.clear();
        }
        let n = self.toks.len();
        self.push(&toks[n..]);
    }

    /// Keeps the first `n` tokens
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

    /// After the context and then `tail`: the token that followed the same last tokens before, voted by the earlier places
    /// of the last pair (each by its match's length squared)
    pub fn ask(&self, tail: &[u32]) -> Option<Said> {
        let n = self.toks.len() + tail.len();
        if n < 2 {
            return None;
        }
        let at = |i: usize| if i < self.toks.len() { self.toks[i] } else { tail[i - self.toks.len()] };
        let places = self.places.get(&pair(at(n - 2), at(n - 1)))?;
        // (token, votes, its longest match)
        let mut votes: Vec<(u32, f32, usize)> = Vec::new();
        let mut all = 0f32;
        for &q in places.iter().rev().take(VOTERS) {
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
                Some(v) => (v.1, v.2) = (v.1 + w, v.2.max(len)),
                None => votes.push((nx, w, len)),
            }
            all += w;
        }
        let best = votes.iter().fold(None::<(u32, f32, usize)>, |b, &v| match b {
            Some(b) if b.1 >= v.1 => Some(b),
            _ => Some(v),
        })?;
        Some(Said { tok: best.0, share: best.1 / all, len: best.2 })
    }

    /// Of the echoes verified lately, the share kept (as if `PRIOR` more had been, all kept)
    pub fn record(&self) -> f32 {
        (self.kept + PRIOR) / (self.tried + PRIOR)
    }

    /// A step's echoes verified, and how many of them were kept
    pub fn tell(&mut self, tried: usize, kept: usize) {
        (self.kept, self.tried) = (self.kept + kept as f32, self.tried + tried as f32);
    }

    /// Up to `max` drafts after the context and `x`: while each one's match is at least `min` tokens and it holds at least
    /// `share` of the votes
    pub fn chain(&self, x: u32, min: usize, max: usize, share: f32) -> Vec<u32> {
        let mut tail = Vec::with_capacity(max + 1);
        tail.push(x);
        while tail.len() <= max {
            match self.ask(&tail) {
                Some(s) if s.len >= min && s.share >= share => tail.push(s.tok),
                _ => break,
            }
        }
        tail.split_off(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echo_finds_the_longest_repeat() {
        let mut e = Echo::default();
        e.push(&[1, 2, 3, 4, 9, 2, 3, 5, 1, 2]);
        // "1 2 3" matched at the start (3 long) outvotes "2 3" before 5 (2 long): 9 against 4
        let s = e.ask(&[3]).unwrap();
        assert_eq!((s.tok, s.len), (4, 3));
        assert!((s.share - 9.0 / 13.0).abs() < 1e-6);
        e.truncate(4);
        assert_eq!(e.toks, vec![1, 2, 3, 4]);
        assert!(e.ask(&[9]).is_none());
    }

    #[test]
    fn a_trimmed_index_is_the_index_of_the_shorter_text() {
        let text: Vec<u32> = (0..300).map(|i| (i * 7 % 13) as u32).collect();
        let mut a = Echo::default();
        a.push(&text);
        a.truncate(170);
        let mut b = Echo::default();
        b.push(&text[..170]);
        assert_eq!(a.toks, b.toks);
        for x in 0..13 {
            assert_eq!(a.ask(&[x]), b.ask(&[x]));
        }
    }

    #[test]
    fn a_chain_copies_a_long_repeat_and_stops_where_it_parts() {
        // a "file" of distinct tokens, then the same file again up to its 20th token
        let file: Vec<u32> = (100..140).collect();
        let mut e = Echo::default();
        e.push(&file);
        e.push(&[7, 8]);
        e.push(&file[..19]);
        // after the 20th: the next five of the file
        assert_eq!(e.chain(file[19], 8, 5, 0.5), file[20..25].to_vec());
        // a repeat shorter than the gate gives nothing
        let mut g = Echo::default();
        g.push(&[1, 2, 3, 4, 5, 6, 50, 60, 3, 4, 5]);
        assert_eq!(g.chain(6, 8, 5, 0.5), Vec::<u32>::new());
        assert_eq!(g.chain(6, 4, 5, 0.5), vec![50, 60, 3, 4, 5]);
    }

    #[test]
    fn the_record_falls_with_wrong_echoes_and_recovers_as_tokens_come() {
        let mut e = Echo::default();
        assert_eq!(e.record(), 1.0);
        e.tell(5, 5);
        assert_eq!(e.record(), 1.0);
        e.tell(5, 1);
        assert!(e.record() < 0.75);
        // a few hundred tokens later the wrong ones weigh little
        for _ in 0..300 {
            e.push(&[1]);
        }
        assert!(e.record() > 0.75);
        e.clear();
        assert_eq!(e.record(), 1.0);
    }

    #[test]
    fn sync_follows_a_session_through_rollbacks_and_new_conversations() {
        let text: Vec<u32> = (0..200).map(|i| (i * 5 % 17) as u32).collect();
        let mut e = Echo::default();
        e.sync(&text[..120]);
        e.sync(&text[..90]);
        e.sync(&text[..150]);
        let mut b = Echo::default();
        b.push(&text[..150]);
        assert_eq!(e.toks, b.toks);
        for x in 0..17 {
            assert_eq!(e.ask(&[x]), b.ask(&[x]));
        }
        let other: Vec<u32> = (0..60).map(|i| (i * 3 % 11) as u32 + 100).collect();
        e.sync(&other);
        assert_eq!(e.toks, other);
    }

    #[test]
    fn a_chain_waits_for_most_of_the_votes() {
        // "1 2 3 4 5 6 7 8" twice, followed once by 10 and once by 11: no winner by half
        let mut e = Echo::default();
        let run: Vec<u32> = (1..=8).collect();
        for nx in [10, 11] {
            e.push(&run);
            e.push(&[nx]);
        }
        e.push(&run[..7]);
        assert_eq!(e.chain(8, 8, 5, 0.6), Vec::<u32>::new());
        // a tie goes to the latest place
        assert_eq!(e.chain(8, 8, 5, 0.5).first(), Some(&11));
    }
}
