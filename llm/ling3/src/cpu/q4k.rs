//! The drafter's experts on the host: products of Q4_K and Q6_K rows with an int8 activation (a block of 256 by its largest value over 127, summed in
//! integers a block). Drafts only decide how much a pass brings, never which tokens come out, so nothing else has to match these bits.
//! (The Q4_K product and the scales' unpacking: nemochonk's cpu.rs; engines do not link each other.)

use super::blocks::half;
use super::{Out, Pool};

pub const Q4_K: i32 = 12;
pub const Q6_K: i32 = 14;

pub fn block(ty: i32) -> Option<usize> {
    match ty {
        Q4_K => Some(144),
        Q6_K => Some(210),
        _ => None,
    }
}

/// An activation row: int8 blocks, their scales, the sums of each 16
struct Row {
    q: Vec<i8>,
    d: Vec<f32>,
    s: Vec<i32>,
}

impl Row {
    fn new(x: &[f32]) -> Row {
        let mut q = Vec::with_capacity(x.len());
        let mut d = Vec::with_capacity(x.len() / 256);
        for b in x.chunks_exact(256) {
            let m = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let inv = if m > 0.0 { 127.0 / m } else { 0.0 };
            q.extend(b.iter().map(|v| (v * inv).round_ties_even() as i8));
            d.push(m / 127.0);
        }
        let s = q.chunks_exact(16).map(|g| g.iter().map(|&v| v as i32).sum()).collect();
        Row { q, d, s }
    }
}

fn scale_min(q: &[u8], j: usize) -> (i32, i32) {
    if j < 4 {
        ((q[j] & 63) as i32, (q[j + 4] & 63) as i32)
    } else {
        (((q[j + 4] & 15) | ((q[j - 4] >> 6) << 4)) as i32, ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i32)
    }
}

fn dot_scalar(ty: i32, w: &[u8], a: &Row) -> f32 {
    let mut acc = 0f32;
    for (n, b) in w.chunks_exact(block(ty).expect("a drafter's type")).enumerate() {
        let (q, s) = (&a.q[n * 256..][..256], &a.s[n * 16..][..16]);
        let h = |i: usize| half(u16::from_le_bytes([b[i], b[i + 1]]));
        if ty == Q4_K {
            let (mut sum, mut mins) = (0i32, 0i32);
            for g in 0..8 {
                let (sc, m) = scale_min(&b[4..16], g);
                sum += sc * (0..32).map(|l| ((b[16 + 32 * (g / 2) + l] >> (4 * (g & 1))) & 15) as i32 * q[32 * g + l] as i32).sum::<i32>();
                mins += m * (s[2 * g] + s[2 * g + 1]);
            }
            acc += a.d[n] * (h(0) * sum as f32 - h(2) * mins as f32);
        } else {
            let mut sum = 0i32;
            for (i, &x) in q.iter().enumerate() {
                let (half, i64_, i32_) = (i / 128, i % 128 / 64, i % 64);
                let lo = (b[64 * half + i32_] >> (4 * i64_)) & 15;
                let hi = (b[128 + 32 * half + i32_ % 32] >> (2 * (i % 128 / 32))) & 3;
                sum += ((lo | hi << 4) as i32 - 32) * b[192 + i / 16] as i8 as i32 * x as i32;
            }
            acc += a.d[n] * h(208) * sum as f32;
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{half, scale_min, Row};
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *A.get_or_init(|| is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512vnni"))
    }

    /// # Safety
    /// The CPU has the features; `w` is whole blocks, `a` as many blocks' row
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn q4k(w: &[u8], a: &Row) -> f32 {
        let mut acc = 0f32;
        let m4 = _mm256_set1_epi8(15);
        for (n, b) in w.chunks_exact(144).enumerate() {
            let (mut sc, mut mins) = ([0i32; 8], 0i32);
            for (g, v) in sc.iter_mut().enumerate() {
                let (k, m) = scale_min(&b[4..16], g);
                *v = k;
                mins += m * (a.s[16 * n + 2 * g] + a.s[16 * n + 2 * g + 1]);
            }
            let x = a.q.as_ptr().add(n * 256);
            let mut tot = _mm512_setzero_si512();
            for p in 0..4 {
                let v = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * p).cast());
                let v = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(v, m4)), _mm256_and_si256(_mm256_srli_epi16(v, 4), m4), 1);
                let dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v, _mm512_loadu_si512(x.add(64 * p).cast()));
                let k = _mm512_inserti64x4(_mm512_set1_epi32(sc[2 * p]), _mm256_set1_epi32(sc[2 * p + 1]), 1);
                tot = _mm512_add_epi32(tot, _mm512_mullo_epi32(dp, k));
            }
            let h = |i: usize| half(u16::from_le_bytes([b[i], b[i + 1]]));
            acc += a.d[n] * (h(0) * _mm512_reduce_add_epi32(tot) as f32 - h(2) * mins as f32);
        }
        acc
    }

    /// # Safety
    /// As `q4k`
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn q6k(w: &[u8], a: &Row) -> f32 {
        let mut acc = 0f32;
        let (m4, m2) = (_mm512_set1_epi8(15), _mm256_set1_epi8(3));
        let quads = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
        for (n, b) in w.chunks_exact(210).enumerate() {
            let x = a.q.as_ptr().add(n * 256);
            let sc = _mm512_cvtepi8_epi32(_mm_loadu_si128(b.as_ptr().add(192).cast()));
            let mut tot = _mm512_setzero_si512();
            for p in 0..2 {
                let lo = _mm512_loadu_si512(b.as_ptr().add(64 * p).cast());
                let hi = _mm256_loadu_si256(b.as_ptr().add(128 + 32 * p).cast());
                let two = |a: __m256i, b: __m256i| _mm512_slli_epi16(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(a, m2)), _mm256_and_si256(b, m2), 1), 4);
                let v = [_mm512_or_si512(_mm512_and_si512(lo, m4), two(hi, _mm256_srli_epi16(hi, 2))),
                         _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lo, 4), m4), two(_mm256_srli_epi16(hi, 4), _mm256_srli_epi16(hi, 6)))];
                for (j, v) in v.into_iter().enumerate() {
                    let c = 2 * p + j;
                    let dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v, _mm512_loadu_si512(x.add(64 * c).cast()));
                    let k = _mm512_permutexvar_epi32(_mm512_add_epi32(quads, _mm512_set1_epi32(4 * c as i32)), sc);
                    tot = _mm512_add_epi32(tot, _mm512_mullo_epi32(dp, k));
                }
            }
            // (the values are 32 less than their six bits)
            let off = _mm512_reduce_add_epi32(_mm512_mullo_epi32(sc, _mm512_loadu_si512(a.s.as_ptr().add(16 * n).cast())));
            acc += a.d[n] * half(u16::from_le_bytes([b[208], b[209]])) * (_mm512_reduce_add_epi32(tot) - 32 * off) as f32;
        }
        acc
    }
}

fn dot(ty: i32, w: &[u8], a: &Row) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: the CPU has the features; the callers' rows are whole blocks and as long as the activation.
        return unsafe { if ty == Q4_K { x86::q4k(w, a) } else { x86::q6k(w, a) } };
    }
    dot_scalar(ty, w, a)
}

/// A matrix of every expert: its type, all bytes, rows and columns of one
pub struct Stack {
    pub ty: i32,
    pub w: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
}

impl Stack {
    fn row(&self, x: usize, r: usize) -> &[u8] {
        let n = self.cols / 256 * block(self.ty).expect("a drafter's type");
        &self.w[(x * self.rows + r) * n..][..n]
    }
}

/// y [rows of x][d] = for each use (row, expert, weight) in turn y[row] += weight down . (silu(gate x) * (up x))
pub fn experts(pool: &Pool, m: &[Stack; 3], uses: &[(usize, usize, f32)], x: &[f32], y: &mut [f32]) {
    const PART: usize = 64;
    let (d, ff) = (m[0].cols, m[0].rows);
    let mut by: Vec<usize> = (0..uses.len()).collect();
    by.sort_by_key(|&i| (uses[i].1, i));
    // uses that share an expert go over its rows together
    let groups: Vec<&[usize]> = by.chunk_by(|&a, &b| uses[a].1 == uses[b].1).collect();
    let acts: Vec<Row> = x.chunks_exact(d).map(Row::new).collect();
    let mut mid = vec![[0f32; 2]; uses.len() * ff];
    let (mo, parts) = (Out(mid.as_mut_ptr()), ff.div_ceil(PART));
    pool.run(groups.len() * parts, &|i| {
        let (g, p) = (groups[i / parts], i % parts);
        for r in p * PART..((p + 1) * PART).min(ff) {
            let (gw, uw) = (m[0].row(uses[g[0]].1, r), m[1].row(uses[g[0]].1, r));
            for &u in g {
                let a = &acts[uses[u].0];
                // SAFETY: use u's row r is this part's alone.
                unsafe { *mo.at(u * ff + r) = [dot(m[0].ty, gw, a), dot(m[1].ty, uw, a)] };
            }
        }
    });
    let mids: Vec<std::sync::OnceLock<Row>> = uses.iter().map(|_| Default::default()).collect();
    pool.run(uses.len(), &|u| {
        let h: Vec<f32> = mid[u * ff..][..ff].iter().map(|&[g, v]| g / (1.0 + (-g).exp()) * v).collect();
        let _ = mids[u].set(Row::new(&h));
    });
    let mut out = vec![0f32; uses.len() * d];
    let (oo, parts) = (Out(out.as_mut_ptr()), d.div_ceil(PART));
    pool.run(groups.len() * parts, &|i| {
        let (g, p) = (groups[i / parts], i % parts);
        for r in p * PART..((p + 1) * PART).min(d) {
            let w = m[2].row(uses[g[0]].1, r);
            for &u in g {
                // SAFETY: as above
                unsafe { *oo.at(u * d + r) = dot(m[2].ty, w, mids[u].get().expect("made above")) };
            }
        }
    });
    y.fill(0.0);
    for (u, o) in uses.iter().zip(out.chunks_exact(d)) {
        y[u.0 * d..][..d].iter_mut().zip(o).for_each(|(y, o)| *y += u.2 * o);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_products_are_the_scalar_ones() {
        let mut s = 7u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for ty in [Q4_K, Q6_K] {
            let b = block(ty).unwrap();
            for _ in 0..50 {
                let mut w: Vec<u8> = (0..5 * b).map(|_| (next() >> 24) as u8).collect();
                for c in w.chunks_exact_mut(b) {
                    // (finite scales)
                    for at in if ty == Q4_K { vec![0, 2] } else { vec![208] } {
                        c[at..at + 2].copy_from_slice(&0x2e66u16.to_le_bytes());
                    }
                }
                let x: Vec<f32> = (0..1280).map(|_| (next() >> 40) as f32 / 1e6 - 8.0).collect();
                let a = Row::new(&x);
                assert_eq!(dot(ty, &w, &a).to_bits(), dot_scalar(ty, &w, &a).to_bits(), "type {ty}");
            }
        }
    }
}
