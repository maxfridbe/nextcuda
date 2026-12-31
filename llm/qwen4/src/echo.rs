//! Prompt-lookup decoding (echoes) for Qwen4 via an O(1) bigram-hash index.
//!
//! Tracks where every neighboring token pair appeared earlier in the conversation and scores candidate continuations
//! by match length squared. Drafted echoes are always verified by the target model in a single pass, so outputs remain
//! identical while repetitive spans, quotes, and code edits take fewer passes.
//!
//! Adapted from `llm/ling3/src/echo.rs` and `llm/museglimmer`'s `tree::Echo`, originally adapted from Sneo
//! (https://github.com/oscarsantanaarias/Sneo, src/drafttree.h), under the MIT License:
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

/// Maximum backward match window scored for an echo voter.
pub const REACH: usize = 24;
/// Maximum number of recent bigram occurrences consulted per query.
const VOTERS: usize = 64;

/// A voted prompt-lookup candidate token and its match strength.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Said {
    pub tok: u32,
    pub share: f32,
    pub len: usize,
}

/// Conversation bigram index for O(1) prompt-lookup drafting.
#[derive(Default, Clone, Debug)]
pub struct Echo {
    pub toks: Vec<u32>,
    places: HashMap<u64, Vec<u32>>,
}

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

    /// Synchronizes the index with `toks`, incrementally trimming rollbacks or appending new tokens.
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

    /// Trims the index back to its first `n` tokens.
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

    /// Proposes the next token following the conversation plus `tail` using length-squared voting.
    pub fn ask(&self, tail: &[u32]) -> Option<Said> {
        let n = self.toks.len() + tail.len();
        if n < 2 {
            return None;
        }
        let at = |i: usize| if i < self.toks.len() { self.toks[i] } else { tail[i - self.toks.len()] };
        let places = self.places.get(&pair(at(n - 2), at(n - 1)))?;
        let mut votes: Vec<(u32, f32, usize)> = Vec::new();
        let mut all = 0f32;
        for &q in places.iter().rev().take(VOTERS) {
            let q = q as usize;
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

    /// Proposes up to `max` continuation tokens after `x` while each match reaches `min` tokens and `share` of votes.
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
    fn echo_chains_long_repeats_and_syncs_rollbacks() {
        let file: Vec<u32> = (100..140).collect();
        let mut e = Echo::default();
        e.sync(&file);
        let mut ctx = file.clone();
        ctx.extend([7, 8]);
        ctx.extend_from_slice(&file[..19]);
        e.sync(&ctx);
        assert_eq!(e.chain(file[19], 8, 4, 0.5), file[20..24].to_vec());
        ctx.truncate(20);
        e.sync(&ctx);
        assert_eq!(e.toks, file[..20]);
    }
}
