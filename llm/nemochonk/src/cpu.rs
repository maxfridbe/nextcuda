//! The routed experts' arithmetic on the host, the GPU's (`nc.cu`: q8k, act, xmv) bit for bit: an activation row as int8
//! a block of 256 (d = amax / 127, q = rint(x 127 / amax)), a block's products summed in integers, the block's float
//! (Q3_K: (d_w d_a) isum; Q4_K: d_a (d_w isc - dmin_w imin)), the blocks added in order; the middle activation
//! relu(16 tanh(u / 16))^2 through the same polynomial. Where an expert is multiplied then does not change the answer.

pub const Q3_K: i32 = 11;
pub const Q4_K: i32 = 12;

/// A block's bytes (256 values)
pub fn block_bytes(ty: i32) -> usize {
    match ty {
        Q3_K => 110,
        Q4_K => 144,
        _ => panic!("type {ty}: not an expert type here"),
    }
}

pub fn half(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // a subnormal half: m 2^-24
            let v = m as f32 * (1.0 / 16_777_216.0);
            return if s == 1 { -v } else { v };
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// A row of n values (a multiple of 256) as int8 blocks and their scales
pub fn q8k(x: &[f32], q: &mut [i8], d: &mut [f32]) {
    for (b, xs) in x.chunks_exact(256).enumerate() {
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax > 0.0 {
            let inv = 127.0f32 / amax;
            for (i, v) in xs.iter().enumerate() {
                q[b * 256 + i] = ((v * inv).round_ties_even() as i32).clamp(-127, 127) as i8;
            }
            d[b] = amax / 127.0;
        } else {
            q[b * 256..b * 256 + 256].fill(0);
            d[b] = 0.0;
        }
    }
}

fn exp_neg(x: f32) -> f32 {
    if x < -80.0 {
        return 0.0;
    }
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let mut r = n.mul_add(-0.693359375, x);
    r = n.mul_add(2.12194440e-4, r);
    let mut p = 1.9875691500e-4f32;
    p = p.mul_add(r, 1.3981999507e-3);
    p = p.mul_add(r, 8.3334519073e-3);
    p = p.mul_add(r, 4.1665795894e-2);
    p = p.mul_add(r, 1.6666665459e-1);
    p = p.mul_add(r, 5.0000001201e-1);
    p = (p * r).mul_add(r, r);
    p += 1.0;
    p * f32::from_bits((((n as i32) + 127) as u32) << 23)
}

fn tanh_pos(z: f32) -> f32 {
    if z < 0.25 {
        let z2 = z * z;
        let mut p = -0.053968254f32;
        p = p.mul_add(z2, 0.13333334);
        p = p.mul_add(z2, -0.33333334);
        p = p.mul_add(z2, 1.0);
        return z * p;
    }
    let e = exp_neg(-2.0 * z);
    (1.0 - e) / (1.0 + e)
}

/// relu(16 tanh(u / 16))^2
pub fn act(u: f32) -> f32 {
    if u.is_nan() || u <= 0.0 {
        return 0.0;
    }
    let r = 16.0 * tanh_pos(u * 0.0625);
    r * r
}

pub(crate) fn q3_scale(sc: &[u8], k: usize) -> i32 {
    let lo = if k < 8 { sc[k] & 15 } else { sc[k - 8] >> 4 } as i32;
    let hi = ((sc[8 + (k & 3)] >> (2 * (k >> 2))) & 3) as i32;
    (lo | (hi << 4)) - 32
}

pub(crate) fn scale_min_k4(q: &[u8], j: usize) -> (i32, i32) {
    if j < 4 {
        ((q[j] & 63) as i32, (q[j + 4] & 63) as i32)
    } else {
        (((q[j + 4] & 15) | ((q[j - 4] >> 6) << 4)) as i32, ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i32)
    }
}

/// One row (its blocks `w`) . the int8 activation row (q, d)
pub fn dot(ty: i32, w: &[u8], q: &[i8], d: &[f32]) -> f32 {
    let bb = block_bytes(ty);
    let mut acc = 0f32;
    for (blk, b) in w.chunks_exact(bb).enumerate() {
        let a = &q[blk * 256..blk * 256 + 256];
        let da = d[blk];
        let v = if ty == Q3_K {
            let dw = half(u16::from_le_bytes([b[108], b[109]]));
            let mut isc = 0i32;
            for s in 0..8 {
                let (n, j) = (s / 4, s % 4);
                for hl in 0..2 {
                    let sc = q3_scale(&b[96..108], 8 * n + 2 * j + hl);
                    let mut dot = 0i32;
                    for l in 16 * hl..16 * hl + 16 {
                        let q2 = ((b[32 + 32 * n + l] >> (2 * j)) & 3) as i32;
                        let h = ((b[l] >> (4 * n + j)) & 1) as i32;
                        dot += (q2 + 4 * h - 4) * a[32 * s + l] as i32;
                    }
                    isc += sc * dot;
                }
            }
            (dw * da) * isc as f32
        } else {
            let dw = half(u16::from_le_bytes([b[0], b[1]]));
            let dmw = half(u16::from_le_bytes([b[2], b[3]]));
            let (mut isc, mut imn) = (0i32, 0i32);
            for s in 0..8 {
                let (sc, m) = scale_min_k4(&b[4..16], s);
                let (mut dot, mut sum) = (0i32, 0i32);
                for l in 0..32 {
                    let v = ((b[16 + 32 * (s / 2) + l] >> (4 * (s & 1))) & 15) as i32;
                    let x = a[32 * s + l] as i32;
                    dot += v * x;
                    sum += x;
                }
                isc += sc * dot;
                imn += m * sum;
            }
            da * (dw * isc as f32 - dmw * imn as f32)
        };
        acc += v;
    }
    acc
}

/// y [rows] = W [rows][cols] . the activation row
pub fn rows(ty: i32, w: &[u8], cols: usize, q: &[i8], d: &[f32], y: &mut [f32]) {
    let rb = cols / 256 * block_bytes(ty);
    for (i, o) in y.iter_mut().enumerate() {
        *o = dot(ty, &w[i * rb..(i + 1) * rb], q, d);
    }
}

/// The sums of an int8 activation row's groups of 16 (the AVX-512 products' corrections)
pub fn sums16(q: &[i8], out: &mut [i32]) {
    for (g, o) in q.chunks_exact(16).zip(out.iter_mut()) {
        *o = g.iter().map(|&v| v as i32).sum();
    }
}

/// `rows` with AVX-512 VNNI where the CPU has it (the same bits: the blocks' integer sums, then the same float steps in
/// the same order); rows r0..r1 of W into y[0..r1-r0]. `s16`: the activation row's sums16.
pub fn rows_fast(ty: i32, w: &[u8], cols: usize, q: &[i8], d: &[f32], s16: &[i32], r0: usize, r1: usize, y: &mut [f32]) {
    let rb = cols / 256 * block_bytes(ty);
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        for (i, o) in (r0..r1).zip(y.iter_mut()) {
            let row = &w[i * rb..(i + 1) * rb];
            // SAFETY: the CPU has the features (checked); the row has cols / 256 blocks, q cols values, d and s16 theirs.
            *o = unsafe {
                if ty == Q3_K {
                    x86::dot_q3k(row, q, d, s16)
                } else {
                    x86::dot_q4k(row, q, d, s16)
                }
            };
        }
        return;
    }
    for (i, o) in (r0..r1).zip(y.iter_mut()) {
        *o = dot(ty, &w[i * rb..(i + 1) * rb], q, d);
    }
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::{half, q3_scale, scale_min_k4};
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *A.get_or_init(|| {
            is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
        })
    }

    /// A Q3_K row . an int8 row: per block, the unsigned values u = q2 + 4 h (0..7) against the int8 values by VNNI, each
    /// group of 16 times its scale, less 4 x (the group's sum x its scale): the scalar `dot`'s integer sum exactly
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn dot_q3k(w: &[u8], q: &[i8], d: &[f32], s16: &[i32]) -> f32 {
        let mut acc = 0f32;
        let three = _mm256_set1_epi8(3);
        let one = _mm256_set1_epi8(1);
        for (blk, b) in w.chunks_exact(110).enumerate() {
            let mut sc = [0i32; 16];
            for (g, v) in sc.iter_mut().enumerate() {
                *v = q3_scale(&b[96..108], g);
            }
            let scv = _mm512_loadu_si512(sc.as_ptr().cast());
            let hm = _mm256_loadu_si256(b.as_ptr().cast());
            let a0 = q.as_ptr().add(blk * 256);
            let mut tot = _mm512_setzero_si512();
            for n in 0..2 {
                let qs = _mm256_loadu_si256(b.as_ptr().add(32 + 32 * n).cast());
                for jp in 0..2 {
                    let mut half_u = [_mm256_setzero_si256(); 2];
                    for (e, hu) in half_u.iter_mut().enumerate() {
                        let j = 2 * jp + e;
                        let q2 = _mm256_and_si256(_mm256_srlv_epi16_const(qs, 2 * j as i32), three);
                        let h = _mm256_and_si256(_mm256_srlv_epi16_const(hm, (4 * n + j) as i32), one);
                        *hu = _mm256_or_si256(q2, _mm256_slli_epi16(h, 2));
                    }
                    let u = _mm512_inserti64x4(_mm512_castsi256_si512(half_u[0]), half_u[1], 1);
                    let c = 2 * n + jp;
                    let a = _mm512_loadu_si512(a0.add(64 * c).cast());
                    let dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, a);
                    // lane k: group 4 c + k / 4
                    let idx = _mm512_set_epi32(
                        4 * c as i32 + 3, 4 * c as i32 + 3, 4 * c as i32 + 3, 4 * c as i32 + 3, 4 * c as i32 + 2, 4 * c as i32 + 2, 4 * c as i32 + 2,
                        4 * c as i32 + 2, 4 * c as i32 + 1, 4 * c as i32 + 1, 4 * c as i32 + 1, 4 * c as i32 + 1, 4 * c as i32, 4 * c as i32, 4 * c as i32,
                        4 * c as i32,
                    );
                    tot = _mm512_add_epi32(tot, _mm512_mullo_epi32(dp, _mm512_permutexvar_epi32(idx, scv)));
                }
            }
            let bs = _mm512_loadu_si512(s16.as_ptr().add(16 * blk).cast());
            let corr = _mm512_reduce_add_epi32(_mm512_mullo_epi32(scv, bs));
            let isc = _mm512_reduce_add_epi32(tot) - 4 * corr;
            let dw = half(u16::from_le_bytes([b[108], b[109]]));
            acc += (dw * d[blk]) * isc as f32;
        }
        acc
    }

    /// A Q4_K row . an int8 row: the nibbles against the int8 values by VNNI, each group of 32 times its scale; the mins
    /// against the groups' sums
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn dot_q4k(w: &[u8], q: &[i8], d: &[f32], s16: &[i32]) -> f32 {
        let mut acc = 0f32;
        let m4 = _mm256_set1_epi8(15);
        for (blk, b) in w.chunks_exact(144).enumerate() {
            let mut sc = [0i32; 16];
            let mut imn = 0i32;
            for s in 0..8 {
                let (k, m) = scale_min_k4(&b[4..16], s);
                sc[s] = k;
                imn += m * (s16[16 * blk + 2 * s] + s16[16 * blk + 2 * s + 1]);
            }
            let scv = _mm512_loadu_si512(sc.as_ptr().cast());
            let a0 = q.as_ptr().add(blk * 256);
            let mut tot = _mm512_setzero_si512();
            for p in 0..4 {
                let qs = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * p).cast());
                let lo = _mm256_and_si256(qs, m4);
                let hi = _mm256_and_si256(_mm256_srli_epi16(qs, 4), m4);
                let v = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                let a = _mm512_loadu_si512(a0.add(64 * p).cast());
                let dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v, a);
                // lanes 0-7: group 2 p, 8-15: 2 p + 1
                let g0 = 2 * p as i32;
                let idx = _mm512_set_epi32(g0 + 1, g0 + 1, g0 + 1, g0 + 1, g0 + 1, g0 + 1, g0 + 1, g0 + 1, g0, g0, g0, g0, g0, g0, g0, g0);
                tot = _mm512_add_epi32(tot, _mm512_mullo_epi32(dp, _mm512_permutexvar_epi32(idx, scv)));
            }
            let isc = _mm512_reduce_add_epi32(tot);
            let dw = half(u16::from_le_bytes([b[0], b[1]]));
            let dmw = half(u16::from_le_bytes([b[2], b[3]]));
            acc += d[blk] * (dw * isc as f32 - dmw * imn as f32);
        }
        acc
    }

    /// x >> n for each 16-bit lane, n not a constant (the byte masks after it drop what crossed from the next byte)
    #[inline(always)]
    unsafe fn _mm256_srlv_epi16_const(x: __m256i, n: i32) -> __m256i {
        _mm256_srl_epi16(x, _mm_cvtsi32_si128(n))
    }
}
