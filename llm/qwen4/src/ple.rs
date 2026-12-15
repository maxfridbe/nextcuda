//! The per-layer n-gram embedding's rows (transformers' Qwen4MoeTextNGramEmbedding): for each token, the bigram and
//! trigram ending at it are hashed into 8 heads each, every head its own prime-sized vocabulary in one shared table, and
//! the 16 rows of 128 values are the token's 2,048-wide embedding. The table (160M rows, 21.8 GB as Q8_0) stays in the
//! file: the rows a pass needs are read from it (the page cache keeps the frequent ones), dequantized here and
//! uploaded.

use nextcuda_gguf::{GType, Gguf, Tensor};

/// A silo variant's reader of table rows (silo.h, `ns_qw4s_rows_read`): (path, the table's offset in the file, a row's
/// bytes, ids [n], n, dst [n][row bytes]) -> 0 when read
pub type RowsRead = unsafe extern "C" fn(*const std::ffi::c_char, u64, u64, *const u64, i64, *mut u8) -> std::ffi::c_int;

/// The hashing constants of one table (the pack's `qwen4exp.ple.*`)
#[derive(Clone, Debug)]
pub struct Hash {
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub multipliers: Vec<u64>,
    pub vocab: Vec<u64>,
    pub offsets: Vec<u64>,
    pub eos: u32,
}

impl Hash {
    /// heads in all: heads_per_ngram for each order above the unigram
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// The table rows of the tokens `new` read after `prev` (the conversation so far, at least its last ngram - 1
    /// tokens; fewer at its start): [new.len()][heads]. `_shift_right_ignore_eos`: a token `s` back is taken when no
    /// end-of-text lies between it and the row (itself included), else the end-of-text id stands in for it, as it does
    /// before the start
    pub fn rows(&self, prev: &[u32], new: &[u32]) -> Vec<u64> {
        let ctx = self.ngram - 1;
        let mut hist: Vec<u32> = vec![self.eos; ctx.saturating_sub(prev.len())];
        hist.extend_from_slice(&prev[prev.len().saturating_sub(ctx)..]);
        let base = hist.len();
        hist.extend_from_slice(new);
        let mut out = Vec::with_capacity(new.len() * self.heads());
        for i in base..hist.len() {
            // shifted[s]: the token s back, or eos
            let mut shifted = vec![self.eos as u64; self.ngram];
            shifted[0] = hist[i] as u64;
            let mut blocked = false;
            for s in 1..self.ngram {
                blocked |= hist[i - s] == self.eos;
                shifted[s] = if blocked { self.eos as u64 } else { hist[i - s] as u64 };
            }
            for n in 2..=self.ngram {
                let mut mixed = shifted[0].wrapping_mul(self.multipliers[0]);
                for (p, sh) in shifted.iter().enumerate().take(n).skip(1) {
                    mixed ^= sh.wrapping_mul(self.multipliers[p]);
                }
                for j in 0..self.heads_per_ngram {
                    let h = (n - 2) * self.heads_per_ngram + j;
                    out.push(mixed % self.vocab[h] + self.offsets[h]);
                }
            }
        }
        out
    }
}

/// An IEEE half's value (by its bits: the CPU's expert products take one a block of every row)
#[inline]
pub fn f16(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    match e {
        0 => {
            let v = m as f32 * (1.0 / 16_777_216.0);
            if sign != 0 { -v } else { v }
        }
        31 => f32::from_bits(sign | 0x7F80_0000 | (m << 13)),
        _ => f32::from_bits(sign | ((e + 112) << 23) | (m << 13)),
    }
}

#[cfg(test)]
#[test]
fn halves_by_their_bits() {
    for (h, v) in [(0x3C00u16, 1.0f32), (0xC000, -2.0), (0x3555, 0.333_251_95), (0x0001, 5.960_464_5e-8), (0x7BFF, 65504.0), (0x0000, 0.0)] {
        assert_eq!(f16(h), v, "{h:#x}");
    }
}

/// The rows `ids` of the table `t` (Q8_0, Q5_0, IQ4_NL, F16 or F32 rows of `dim`) as float32, read from the file on as many threads as
/// help: [ids.len()][dim]
///
/// `reader`: a silo variant's way to read the rows (`ns_qw4s_rows_read`, silo.h: threads and file handles of its own),
/// taken when the variant on this GPU has one; None, or a read it gives up on: this engine's reads, as ever.
/// The n-gram table's rows read lately, raw (Basalt's --ple-row-cache: a decode token's rows read from the file each
/// pass held its second layer ~1 ms; a prompt's rows and the text's repeats are read again often): NS_QW4_PLE_CACHE
/// rows at most (default 1,048,576, ~90 MB of IQ4_NL rows; 0: none), in shards by key, a shard emptied when full
pub struct RowCache {
    shards: Vec<std::sync::Mutex<std::collections::HashMap<u64, (u64, Box<[u8]>)>>>,
    per: usize,
}

impl RowCache {
    fn get(&self, key: u64, id: u64) -> Option<Vec<u8>> {
        if self.per == 0 {
            return None;
        }
        let m = self.shards[(key % self.shards.len() as u64) as usize].lock().unwrap();
        m.get(&key).filter(|(i, _)| *i == id).map(|(_, r)| r.to_vec())
    }
    fn put(&self, key: u64, id: u64, row: &[u8]) {
        if self.per == 0 {
            return;
        }
        let mut m = self.shards[(key % self.shards.len() as u64) as usize].lock().unwrap();
        if m.len() >= self.per {
            m.clear();
        }
        m.insert(key, (id, row.into()));
    }
}

fn row_cache() -> &'static RowCache {
    static C: std::sync::OnceLock<RowCache> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let rows = std::env::var("NS_QW4_PLE_CACHE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1 << 20);
        let n = 64;
        RowCache { shards: (0..n).map(|_| std::sync::Mutex::new(std::collections::HashMap::new())).collect(), per: rows / n }
    })
}

/// gather_in, timed when NS_QW4_PLE_DEBUG is set (stderr: rows, ms)
pub fn gather(f: &Gguf, t: &Tensor, ids: &[u64], dim: usize, io: Option<&crate::cpu::Pool>, reader: Option<RowsRead>) -> Result<Vec<f32>, String> {
    let t0 = std::time::Instant::now();
    let r = gather_in(f, t, ids, dim, io, reader);
    if std::env::var_os("NS_QW4_PLE_DEBUG").is_some() && ids.len() > 64 {
        eprintln!("[ple] {} rows in {:.1} ms", ids.len(), t0.elapsed().as_secs_f64() * 1e3);
    }
    r
}

fn gather_in(f: &Gguf, t: &Tensor, ids: &[u64], dim: usize, io: Option<&crate::cpu::Pool>, reader: Option<RowsRead>) -> Result<Vec<f32>, String> {
    let row_bytes = t.ty.bytes(dim as u64).ok_or("the n-gram table's row size")? as usize;
    let rows = t.shape[0];
    if let Some(bad) = ids.iter().find(|r| **r >= rows) {
        return Err(format!("n-gram row {bad} past the table's {rows}"));
    }
    if !matches!(t.ty, GType::Q8_0 | GType::Q5_0 | GType::IQ4NL | GType::F32 | GType::F16) {
        return Err(format!("the n-gram table is {} (Q8_0, Q5_0, IQ4_NL, F16 or F32 here)", t.ty.name()));
    }
    let mut out = vec![0f32; ids.len() * dim];
    // the rows' bytes read ahead by the variant's reader, when there is one and it reads them
    let ahead: Option<Vec<u8>> = reader.and_then(|rd| {
        let path = std::ffi::CString::new(f.paths.get(t.shard)?.to_str()?).ok()?;
        let mut raw = vec![0u8; ids.len() * row_bytes];
        // SAFETY: the path NUL-terminated, ids [n], raw [n][row_bytes]; the rows are inside the tensor (checked above).
        let rc = unsafe { rd(path.as_ptr(), t.offset, row_bytes as u64, ids.as_ptr(), ids.len() as i64, raw.as_mut_ptr()) };
        (rc == 0).then_some(raw)
    });
    let one = |i: usize, id: u64, dst: &mut [f32]| -> Result<(), String> {
        let mut own = Vec::new();
        let raw: &[u8] = match &ahead {
            Some(a) => &a[i * row_bytes..(i + 1) * row_bytes],
            None => {
                let key = t.offset ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                if let Some(r) = row_cache().get(key, id) {
                    own = r;
                } else {
                    own.resize(row_bytes, 0u8);
                    f.read_into(t, id * row_bytes as u64, &mut own).map_err(|e| e.0)?;
                    row_cache().put(key, id, &own);
                }
                &own
            }
        };
        match t.ty {
            GType::Q8_0 => {
                for (b, chunk) in raw.chunks(34).enumerate() {
                    let d = f16(u16::from_le_bytes([chunk[0], chunk[1]]));
                    for i in 0..32 {
                        dst[b * 32 + i] = d * chunk[2 + i] as i8 as f32;
                    }
                }
            }
            GType::Q5_0 => {
                // a half d, 32 high bits, then 16 bytes: value j's low four bits in the low nibble of byte j, j + 16's
                // in its high one; the fifth bit j of the high bits; the value (q - 16) d (the Cyber GGUFs' Q5_K_M / Q6_K)
                for (b, chunk) in raw.chunks(22).enumerate() {
                    let d = f16(u16::from_le_bytes([chunk[0], chunk[1]]));
                    let qh = u32::from_le_bytes([chunk[2], chunk[3], chunk[4], chunk[5]]);
                    for j in 0..16 {
                        let lo = (chunk[6 + j] & 15) as i32 | (((qh >> j) & 1) << 4) as i32;
                        let hi = (chunk[6 + j] >> 4) as i32 | (((qh >> (j + 16)) & 1) << 4) as i32;
                        dst[b * 32 + j] = d * (lo - 16) as f32;
                        dst[b * 32 + j + 16] = d * (hi - 16) as f32;
                    }
                }
            }
            GType::IQ4NL => {
                // a half d, then 16 bytes: value j in the low nibble of byte j, j + 16 in its high one
                const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
                for (b, chunk) in raw.chunks(18).enumerate() {
                    let d = f16(u16::from_le_bytes([chunk[0], chunk[1]]));
                    for j in 0..16 {
                        dst[b * 32 + j] = d * KV[(chunk[2 + j] & 15) as usize] as f32;
                        dst[b * 32 + j + 16] = d * KV[(chunk[2 + j] >> 4) as usize] as f32;
                    }
                }
            }
            GType::F16 => {
                for (i, c) in raw.chunks(2).enumerate() {
                    dst[i] = f16(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            _ => {
                for (i, c) in raw.chunks(4).enumerate() {
                    dst[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
        }
        Ok(())
    };
    // a pool of reader threads (decode: a token's 16 rows mostly miss the page cache, ~0.2 ms a read: all at once, not
    // one after another)
    if let Some(io) = io.filter(|_| ids.len() > 1) {
        let parts: Vec<std::sync::Mutex<&mut [f32]>> = out.chunks_mut(dim).map(std::sync::Mutex::new).collect();
        let fail: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        io.run(ids.len(), &|i| {
            let mut dst = parts[i].lock().unwrap();
            if let Err(x) = one(i, ids[i], &mut dst) {
                *fail.lock().unwrap() = Some(x);
            }
        });
        drop(parts);
        return match fail.into_inner().unwrap() {
            Some(x) => Err(x),
            None => Ok(out),
        };
    }
    // a few rows: here; more (a prompt's): spread over threads, the reads are the time when they miss the page cache
    let threads = if ids.len() < 64 { 1 } else { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16) };
    if threads == 1 {
        for (i, id) in ids.iter().enumerate() {
            one(i, *id, &mut out[i * dim..(i + 1) * dim])?;
        }
        return Ok(out);
    }
    let per = ids.len().div_ceil(threads);
    std::thread::scope(|s| -> Result<(), String> {
        let mut hs = Vec::new();
        let one = &one;
        for (c, (ids_c, out_c)) in ids.chunks(per).zip(out.chunks_mut(per * dim)).enumerate() {
            hs.push(s.spawn(move || -> Result<(), String> {
                for (i, id) in ids_c.iter().enumerate() {
                    one(c * per + i, *id, &mut out_c[i * dim..(i + 1) * dim])?;
                }
                Ok(())
            }));
        }
        for h in hs {
            h.join().map_err(|_| "an n-gram reader panicked".to_string())??;
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> Hash {
        Hash { ngram: 3, heads_per_ngram: 2, multipliers: vec![3, 5, 7], vocab: vec![11, 13, 17, 19], offsets: vec![0, 11, 24, 41], eos: 9 }
    }

    /// transformers' formula written out for one row: bigram (a, b) and trigram (a, b, c) ids
    fn expect(h: &Hash, t0: u64, t1: u64, t2: u64) -> Vec<u64> {
        let bi = (t0 * 3) ^ (t1 * 5);
        let tri = bi ^ (t2 * 7);
        let _ = h;
        vec![bi % 11, bi % 13 + 11, tri % 17 + 24, tri % 19 + 41]
    }

    #[test]
    fn rows_at_the_start_and_after_end_of_text() {
        let h = small();
        // the start: the two tokens before are end-of-text
        assert_eq!(h.rows(&[], &[4]), expect(&h, 4, 9, 9));
        assert_eq!(h.rows(&[], &[4, 6])[4..], expect(&h, 6, 4, 9)[..]);
        // a conversation continued: the same rows as read at once
        let whole = h.rows(&[], &[4, 6, 2, 8]);
        let split = [h.rows(&[], &[4, 6]), h.rows(&[4, 6], &[2, 8])].concat();
        assert_eq!(whole, split);
        assert_eq!(whole[12..], expect(&h, 8, 2, 6)[..]);
        // an end-of-text blocks what is before it: after (5, eos), the row of 1 sees eos twice
        let r = h.rows(&[5, 9], &[1]);
        assert_eq!(r, expect(&h, 1, 9, 9));
        // ... and the end-of-text row itself still sees the token before it
        assert_eq!(h.rows(&[7, 5], &[9]), expect(&h, 9, 5, 7));
    }
}
