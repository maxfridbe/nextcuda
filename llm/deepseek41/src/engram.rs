//! The Engram: a hashed n-gram table read before layers 1 and 14 (docs/ports/deepseek41.md 1.1). A token's ids go through
//! `engram.token_map`, its last 3 predecessors' too; the hash of each n-gram (2, 3, 4 tokens) picks 8 rows of 256 in the
//! shared table (`per_layer_token_embd`, 768M rows, in the file), 24 a token and module. llama.cpp's
//! `llama_model_deepseek41::engram_hash` (src/models/deepseek41.cpp:241-279), the same integer arithmetic.

use nextcuda_gguf::{Gguf, Tensor};

use crate::model::Engram;
use crate::{e, ModelResult as Result};

/// A token the hash cannot take (outside the map, or a picture's row)
pub const DEAD: i64 = -1;

/// The table rows token `tok` at position `pos` reads in module `m`: `prev` the tokens before it, oldest first (at least
/// ngram - 1 of them when pos allows; fewer: the missing ones as before the sequence's start). out: `cols()` rows
pub fn hash(g: &Engram, m: usize, tok: Option<u32>, pos: usize, prev: &[u32], out: &mut [i32]) {
    let n_gram = g.ngram;
    let n_cols = g.cols();
    let mult = &g.mult[m * n_gram..(m + 1) * n_gram];
    let primes = &g.vocab[m * n_cols..(m + 1) * n_cols];
    let offs = &g.offsets[m * n_cols..(m + 1) * n_cols];
    let cid = |t: u32| g.token_map.get(t as usize).copied().unwrap_or(DEAD);
    let pad = g.token_map.get(g.pad_id as usize).copied().unwrap_or(0);
    let mut toks = vec![0u64; n_gram];
    // shift 0 is the token itself; once a shift is blocked (the sequence's start, a dead token) every longer one is too
    let mut c = tok.map_or(DEAD, cid);
    let mut blocked = c == DEAD;
    toks[0] = if blocked { pad as u64 } else { c as u64 };
    for (s, slot) in toks.iter_mut().enumerate().skip(1) {
        c = if pos < s || prev.len() < s { DEAD } else { cid(prev[prev.len() - s]) };
        blocked = blocked || c == DEAD;
        *slot = if blocked { pad as u64 } else { c as u64 };
    }
    let mut rolling = toks[0].wrapping_mul(mult[0]);
    for o in 1..n_gram {
        rolling ^= toks[o].wrapping_mul(mult[o]);
        for h in 0..g.heads_per_ngram {
            let col = (o - 1) * g.heads_per_ngram + h;
            out[col] = (rolling % primes[col] as u64 + offs[col] as u64) as i32;
        }
    }
}

/// The table in the file: rows of `dim` values in its block type, read a row at a time
pub struct Table<'g> {
    f: &'g Gguf,
    t: &'g Tensor,
    pub row_bytes: usize,
    pub ty: u32,
}

impl<'g> Table<'g> {
    pub fn open(f: &'g Gguf, g: &Engram) -> Result<Table<'g>> {
        let t = f.tensor("per_layer_token_embd.weight").ok_or_else(|| e("the Engram table (per_layer_token_embd.weight) is missing"))?;
        let row_bytes = t.ty.bytes(g.dim as u64).ok_or_else(|| e("the Engram table's rows are not whole blocks"))? as usize;
        Ok(Table { f, t, row_bytes, ty: t.ty.code() })
    }
    /// rows `ids` one after the other into `dst`
    pub fn read(&self, ids: &[i32], dst: &mut [u8]) -> Result<()> {
        for (i, &r) in ids.iter().enumerate() {
            let at = r as u64 * self.row_bytes as u64;
            self.f.read_into(self.t, at, &mut dst[i * self.row_bytes..(i + 1) * self.row_bytes]).map_err(|x| e(x.0))?;
        }
        Ok(())
    }
    /// `read`, each row timed: the rows that took longer than `slow` (not in the page cache, by their wait), and their
    /// seconds
    pub fn read_timed(&self, ids: &[i32], dst: &mut [u8], slow: std::time::Duration) -> Result<(usize, f64)> {
        let (mut n, mut secs) = (0, 0.0);
        for (i, &r) in ids.iter().enumerate() {
            let at = r as u64 * self.row_bytes as u64;
            let t0 = std::time::Instant::now();
            self.f.read_into(self.t, at, &mut dst[i * self.row_bytes..(i + 1) * self.row_bytes]).map_err(|x| e(x.0))?;
            let dt = t0.elapsed();
            if dt > slow {
                n += 1;
                secs += dt.as_secs_f64();
            }
        }
        Ok((n, secs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Engram {
        // the 1214 file's first module's constants (work/hdr-00001.txt), a made-up map
        Engram {
            layers: vec![1, 14],
            ngram: 4,
            heads_per_ngram: 8,
            dim: 256,
            mult: vec![76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261, 51510806800915, 30921347202721, 82619226485591],
            offsets: (0..48).map(|i| i * 16000057).collect(),
            vocab: (0..48).map(|i| 16000057 + 2 * i).collect(),
            pad_id: 2,
            token_map: (0..1000).map(|t| if t == 7 { DEAD } else { (t as i64) * 3 + 1 }).collect(),
        }
    }

    /// The hash written out by hand from llama.cpp's loop for one case: all three shifts present
    #[test]
    fn hash_follows_llama_cpp() {
        let g = table();
        let mut out = vec![0i32; 24];
        hash(&g, 1, Some(10), 5, &[3, 4, 5], &mut out);
        let cid = |t: u64| t * 3 + 1;
        let toks = [cid(10), cid(5), cid(4), cid(3)];
        let m = &g.mult[4..8];
        let mut r = toks[0].wrapping_mul(m[0]);
        for o in 1..4 {
            r ^= toks[o].wrapping_mul(m[o]);
            for h in 0..8 {
                let col = (o - 1) * 8 + h;
                assert_eq!(out[col] as u64, r % g.vocab[24 + col] as u64 + g.offsets[24 + col] as u64);
            }
        }
    }

    /// At the sequence's start, and after a dead token, every longer shift takes the pad
    #[test]
    fn blocked_shifts_cascade() {
        let g = table();
        let pad = g.token_map[2] as u64;
        let (mut a, mut b) = (vec![0i32; 24], vec![0i32; 24]);
        // position 1: shift 1 present, 2 and 3 before the start
        hash(&g, 0, Some(10), 1, &[9], &mut a);
        // the same as a dead token two back (7 maps to DEAD), whatever is before it
        hash(&g, 0, Some(10), 9, &[500, 7, 9], &mut b);
        assert_eq!(a, b);
        let cid = |t: u64| t * 3 + 1;
        let toks = [cid(10), cid(9), pad, pad];
        let mut r = toks[0].wrapping_mul(g.mult[0]);
        r ^= toks[1].wrapping_mul(g.mult[1]);
        assert_eq!(a[0] as u64, r % g.vocab[0] as u64 + g.offsets[0] as u64);
        // a dead token itself: everything the pad
        hash(&g, 0, Some(7), 9, &[1, 2, 3], &mut a);
        hash(&g, 0, Some(5000), 0, &[], &mut b);
        assert_eq!(a, b);
    }
}
