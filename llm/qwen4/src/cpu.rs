//! Experts on the CPU: for a card whose link to host memory is slow (the 3060 on a PCIe x1 slot reads mapped host memory at
//! ~1 GB/s, 5 tok/s), the experts not in a VRAM slot are computed here from their host copy and only each token's weighted
//! sum (8 KB) crosses the link. The products are int8 dots: the input quantized once per 32 values (a scale and the
//! block's sum, which Q4_K's minima need), the weights' nibbles widened in registers - AVX2 where the CPU has it, the
//! same arithmetic in scalar code otherwise. Formats: ggml's IQ4_XS and Q4_K (unsloth's UD-IQ4_XS experts), Q4_0's
//! sibling layouts are not needed. A persistent pool of threads takes an expert's rows in slices.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use nextcuda_gguf::GType;

const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn f16(h: u16) -> f32 {
    crate::ple::f16(h)
}

/// A row of values quantized for the dots: int8 in blocks of 32, each block's scale and its values' sum
pub struct Q8 {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub sum: Vec<i32>,
}

impl Q8 {
    pub fn new(x: &[f32]) -> Q8 {
        let nb = x.len() / 32;
        let (mut q, mut d, mut sum) = (vec![0i8; x.len()], vec![0f32; nb], vec![0i32; nb]);
        for b in 0..nb {
            let s = &x[b * 32..b * 32 + 32];
            let amax = s.iter().fold(0f32, |m, v| m.max(v.abs()));
            let sc = amax / 127.0;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            let mut tot = 0i32;
            for (i, v) in s.iter().enumerate() {
                let r = (v * inv).round().clamp(-127.0, 127.0) as i8;
                q[b * 32 + i] = r;
                tot += r as i32;
            }
            d[b] = sc;
            sum[b] = tot;
        }
        Q8 { q, d, sum }
    }
}

/// NVFP4's codes doubled (the E2M1 values 0, 0.5, 1, 1.5, 2, 3, 4, 6 times two, bit 3 the sign): int8 for the dots
const FP4X2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// ue4m3_half of every byte (the CPU's NVFP4 rows read their block scales here)
static SCALES: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| std::array::from_fn(|i| ue4m3_half((i & 0x7F) as u8)));

/// A UE4M3 sub-block scale as this engine reads it ((8 + m) 2^(e - 10), m 2^-9 for e 0; 0 and 0x7F as 0), halved for
/// the doubled codes
#[inline]
fn ue4m3_half(x: u8) -> f32 {
    let x = x as u32;
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let (e, m) = ((x >> 3) & 15, x & 7);
    if e == 0 { m as f32 / 1024.0 } else { f32::from_bits(((e + 119) << 23) | (m << 20)) }
}

/// An NVFP4 row (blocks of 64 values: four UE4M3 scales, then 32 bytes of codes - a 16-value sub-block's byte j holds
/// value j in its low nibble and j + 8 in its high one) . x, without the matrix's FP32 scale
pub fn dot_nvfp4_scalar(row: &[u8], x: &Q8) -> f32 {
    let mut acc = 0f32;
    for (bi, b) in row.as_chunks::<36>().0.iter().enumerate() {
        for k in 0..4 {
            let d = ue4m3_half(b[k]);
            let xb = bi * 2 + k / 2;
            let base = bi * 64 + 16 * k;
            let mut s = 0i32;
            for j in 0..8 {
                let c = b[4 + 8 * k + j];
                s += FP4X2[(c & 15) as usize] as i32 * x.q[base + j] as i32;
                s += FP4X2[(c >> 4) as usize] as i32 * x.q[base + j + 8] as i32;
            }
            acc += d * x.d[xb] * s as f32;
        }
    }
    acc
}

/// row . x for an NVFP4 row, with the fastest code the CPU has
pub fn dot_nvfp4(row: &[u8], x: &Q8) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the features are there; row holds whole 36-byte blocks over x's values.
            return unsafe { avx2::dot_nvfp4(row, x) };
        }
    }
    dot_nvfp4_scalar(row, x)
}

/// Whether this module computes a type's rows
pub fn supported(t: GType) -> bool {
    matches!(t, GType::IQ4XS | GType::Q4K)
}

/// Q4_K's six-bit scale and minimum of sub-block j (ggml's get_scale_min_k4)
#[inline]
fn scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// row . x (the row's n values in `t`'s blocks), scalar
pub fn dot_scalar(t: GType, row: &[u8], x: &Q8) -> f32 {
    let mut acc = 0f32;
    match t {
        GType::IQ4XS => {
            for (bi, b) in row.as_chunks::<136>().0.iter().enumerate() {
                let d = f16(u16::from_le_bytes([b[0], b[1]]));
                let sh = u16::from_le_bytes([b[2], b[3]]);
                for ib in 0..8 {
                    let ls = (((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
                    let xb = bi * 8 + ib;
                    let xq = &x.q[xb * 32..xb * 32 + 32];
                    let mut s = 0i32;
                    for j in 0..16 {
                        s += KV[(qs[j] & 15) as usize] as i32 * xq[j] as i32 + KV[(qs[j] >> 4) as usize] as i32 * xq[j + 16] as i32;
                    }
                    acc += d * (ls - 32) as f32 * x.d[xb] * s as f32;
                }
            }
        }
        GType::Q4K => {
            for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
                let d = f16(u16::from_le_bytes([b[0], b[1]]));
                let dmin = f16(u16::from_le_bytes([b[2], b[3]]));
                let sc = &b[4..16];
                let qs = &b[16..144];
                for j in 0..4 {
                    for half in 0..2 {
                        let sub = 2 * j + half;
                        let (s6, m6) = scale_min(sub, sc);
                        let xb = bi * 8 + sub;
                        let xq = &x.q[xb * 32..xb * 32 + 32];
                        let mut s = 0i32;
                        for l in 0..32 {
                            let q = if half == 0 { qs[32 * j + l] & 15 } else { qs[32 * j + l] >> 4 };
                            s += q as i32 * xq[l] as i32;
                        }
                        acc += x.d[xb] * (d * s6 as f32 * s as f32 - dmin * m6 as f32 * x.sum[xb] as f32);
                    }
                }
            }
        }
        _ => {}
    }
    acc
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        let c = _mm_add_ss(b, _mm_shuffle_ps(b, b, 1));
        _mm_cvtss_f32(c)
    }

    /// int8 w (signed) . int8 x as 8 int32 lanes: maddubs(|w|, x with w's sign)
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_ss(w: __m256i, x: __m256i) -> __m256i {
        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
        _mm256_madd_epi16(p, _mm256_set1_epi16(1))
    }

    /// SAFETY: the CPU has AVX2 and FMA; row holds whole 36-byte NVFP4 blocks over x's values.
    /// A block's 32 code bytes: the low nibbles (pshufb through the doubled codes) are each sub-block's values 0-7, the
    /// high ones 8-15; unpacked by 64 bits they line up with the activations in their order (sub-blocks 0 and 2 against
    /// values 0-15 and 32-47, 1 and 3 against 16-31 and 48-63), four int32 lanes a sub-block for its scale
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_nvfp4(row: &[u8], x: &Q8) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(FP4X2.as_ptr() as *const __m128i));
        let m4 = _mm256_set1_epi8(15);
        for (bi, b) in row.as_chunks::<36>().0.iter().enumerate() {
            let c = _mm256_loadu_si256(b.as_ptr().add(4) as *const __m256i);
            let lo = _mm256_shuffle_epi8(tbl, _mm256_and_si256(c, m4));
            let hi = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
            let w02 = _mm256_unpacklo_epi64(lo, hi);
            let w13 = _mm256_unpackhi_epi64(lo, hi);
            let x0 = _mm256_loadu_si256(x.q.as_ptr().add(bi * 64) as *const __m256i);
            let x1 = _mm256_loadu_si256(x.q.as_ptr().add(bi * 64 + 32) as *const __m256i);
            let x02 = _mm256_permute2x128_si256(x0, x1, 0x20);
            let x13 = _mm256_permute2x128_si256(x0, x1, 0x31);
            let (d0, d1) = (x.d[bi * 2], x.d[bi * 2 + 1]);
            let (k0, k1, k2, k3) = (ue4m3_half(b[0]) * d0, ue4m3_half(b[1]) * d0, ue4m3_half(b[2]) * d1, ue4m3_half(b[3]) * d1);
            let sc02 = _mm256_setr_ps(k0, k0, k0, k0, k2, k2, k2, k2);
            let sc13 = _mm256_setr_ps(k1, k1, k1, k1, k3, k3, k3, k3);
            acc = _mm256_fmadd_ps(sc02, _mm256_cvtepi32_ps(dot_ss(w02, x02)), acc);
            acc = _mm256_fmadd_ps(sc13, _mm256_cvtepi32_ps(dot_ss(w13, x13)), acc);
        }
        hsum(acc)
    }

    /// An NVFP4 row against several tokens' rows: each block's codes and scales decoded once for all of them (Basalt's
    /// rows_dot: the single-token dot decoded them again per token). out[i] = row . xs[i], without the matrix's scale.
    /// SAFETY: the CPU has AVX2 and FMA; row holds whole 36-byte blocks over each x's values; out as long as xs.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_nvfp4_multi(row: &[u8], xs: &[&Q8], out: &mut [f32]) {
        const NT: usize = 8;
        let tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(FP4X2.as_ptr() as *const __m128i));
        let m4 = _mm256_set1_epi8(15);
        for (c0, oc) in xs.chunks(NT).zip(out.chunks_mut(NT)) {
            let n = c0.len();
            let mut acc = [_mm256_setzero_ps(); NT];
            for (bi, b) in row.as_chunks::<36>().0.iter().enumerate() {
                let c = _mm256_loadu_si256(b.as_ptr().add(4) as *const __m256i);
                let lo = _mm256_shuffle_epi8(tbl, _mm256_and_si256(c, m4));
                let hi = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
                let w02 = _mm256_unpacklo_epi64(lo, hi);
                let w13 = _mm256_unpackhi_epi64(lo, hi);
                let (a02, a13) = (_mm256_sign_epi8(w02, w02), _mm256_sign_epi8(w13, w13));
                let (s0, s1, s2, s3) = (ue4m3_half(b[0]), ue4m3_half(b[1]), ue4m3_half(b[2]), ue4m3_half(b[3]));
                let one = _mm256_set1_epi16(1);
                for (i, x) in c0.iter().enumerate() {
                    let x0 = _mm256_loadu_si256(x.q.as_ptr().add(bi * 64) as *const __m256i);
                    let x1 = _mm256_loadu_si256(x.q.as_ptr().add(bi * 64 + 32) as *const __m256i);
                    let x02 = _mm256_permute2x128_si256(x0, x1, 0x20);
                    let x13 = _mm256_permute2x128_si256(x0, x1, 0x31);
                    let p02 = _mm256_madd_epi16(_mm256_maddubs_epi16(a02, _mm256_sign_epi8(x02, w02)), one);
                    let p13 = _mm256_madd_epi16(_mm256_maddubs_epi16(a13, _mm256_sign_epi8(x13, w13)), one);
                    let (d0, d1) = (*x.d.get_unchecked(bi * 2), *x.d.get_unchecked(bi * 2 + 1));
                    let sc02 = _mm256_setr_ps(s0 * d0, s0 * d0, s0 * d0, s0 * d0, s2 * d1, s2 * d1, s2 * d1, s2 * d1);
                    let sc13 = _mm256_setr_ps(s1 * d0, s1 * d0, s1 * d0, s1 * d0, s3 * d1, s3 * d1, s3 * d1, s3 * d1);
                    acc[i] = _mm256_fmadd_ps(sc02, _mm256_cvtepi32_ps(p02), acc[i]);
                    acc[i] = _mm256_fmadd_ps(sc13, _mm256_cvtepi32_ps(p13), acc[i]);
                }
            }
            for i in 0..n {
                oc[i] = hsum(acc[i]);
            }
        }
    }

    /// A token's activations laid out for dot_prep: per 64-value block its values in the codes' order (sub-blocks 0 and 2,
    /// then 1 and 3) and its two Q8 scales spread over the lanes (d0 on 0-3, d1 on 4-7) - made once a call, not per row
    pub struct Prep {
        pub xa: Vec<__m256i>,
        pub xb: Vec<__m256i>,
        pub dv: Vec<__m256>,
    }

    /// SAFETY: the CPU has AVX2; x's values a multiple of 64.
    #[target_feature(enable = "avx2")]
    pub unsafe fn prep(x: &Q8) -> Prep {
        let nb = x.q.len() / 64;
        let (mut xa, mut xb, mut dv) = (Vec::with_capacity(nb), Vec::with_capacity(nb), Vec::with_capacity(nb));
        for bi in 0..nb {
            let x0 = _mm256_loadu_si256(x.q.as_ptr().add(bi * 64) as *const __m256i);
            let x1 = _mm256_loadu_si256(x.q.as_ptr().add(bi * 64 + 32) as *const __m256i);
            xa.push(_mm256_permute2x128_si256(x0, x1, 0x20));
            xb.push(_mm256_permute2x128_si256(x0, x1, 0x31));
            let (d0, d1) = (x.d[bi * 2], x.d[bi * 2 + 1]);
            dv.push(_mm256_setr_ps(d0, d0, d0, d0, d1, d1, d1, d1));
        }
        Prep { xa, xb, dv }
    }

    /// dot_nvfp4_multi on prepared tokens, the block scales from a table (ue4m3_half of each code), VNNI's dpbusd where
    /// the CPU has it. SAFETY: AVX2 and FMA (and AVX512-VNNI / VL when vnni); row whole blocks over the tokens' values.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_prep(row: &[u8], xs: &[&Prep], out: &mut [f32]) {
        const NT: usize = 8;
        let tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(FP4X2.as_ptr() as *const __m128i));
        let m4 = _mm256_set1_epi8(15);
        let one = _mm256_set1_epi16(1);
        let lut = &*SCALES;
        let (i02, i13) = (_mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2), _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3));
        for (c0, oc) in xs.chunks(NT).zip(out.chunks_mut(NT)) {
            let n = c0.len();
            let mut acc = [_mm256_setzero_ps(); NT];
            for (bi, b) in row.as_chunks::<36>().0.iter().enumerate() {
                let c = _mm256_loadu_si256(b.as_ptr().add(4) as *const __m256i);
                let lo = _mm256_shuffle_epi8(tbl, _mm256_and_si256(c, m4));
                let hi = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
                let w02 = _mm256_unpacklo_epi64(lo, hi);
                let w13 = _mm256_unpackhi_epi64(lo, hi);
                let (a02, a13) = (_mm256_sign_epi8(w02, w02), _mm256_sign_epi8(w13, w13));
                let s4 = _mm256_castps128_ps256(_mm_setr_ps(lut[b[0] as usize], lut[b[1] as usize], lut[b[2] as usize], lut[b[3] as usize]));
                let (s02, s13) = (_mm256_permutevar8x32_ps(s4, i02), _mm256_permutevar8x32_ps(s4, i13));
                for (i, x) in c0.iter().enumerate() {
                    let (xa, xb, dv) = (*x.xa.get_unchecked(bi), *x.xb.get_unchecked(bi), *x.dv.get_unchecked(bi));
                    let p02 = _mm256_madd_epi16(_mm256_maddubs_epi16(a02, _mm256_sign_epi8(xa, w02)), one);
                    let p13 = _mm256_madd_epi16(_mm256_maddubs_epi16(a13, _mm256_sign_epi8(xb, w13)), one);
                    acc[i] = _mm256_fmadd_ps(_mm256_mul_ps(s02, dv), _mm256_cvtepi32_ps(p02), acc[i]);
                    acc[i] = _mm256_fmadd_ps(_mm256_mul_ps(s13, dv), _mm256_cvtepi32_ps(p13), acc[i]);
                }
            }
            for i in 0..n {
                oc[i] = hsum(acc[i]);
            }
        }
    }

    /// dot_prep with AVX512-VNNI's dpbusd for the products and their four-wise sums (|w| <= 12, |x| <= 127: the int16
    /// pair sums of maddubs never saturate, so the same results)
    /// dot_nvfp4_multi on prepared tokens, the block scales from a table (ue4m3_half of each code), VNNI's dpbusd where
    /// the CPU has it. SAFETY: AVX2 and FMA (and AVX512-VNNI / VL when vnni); row whole blocks over the tokens' values.
    #[target_feature(enable = "avx2,fma,avx512f,avx512vl,avx512vnni")]
    pub unsafe fn dot_prep_vnni(row: &[u8], xs: &[&Prep], out: &mut [f32]) {
        const NT: usize = 8;
        let tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(FP4X2.as_ptr() as *const __m128i));
        let m4 = _mm256_set1_epi8(15);
        let lut = &*SCALES;
        let (i02, i13) = (_mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2), _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3));
        for (c0, oc) in xs.chunks(NT).zip(out.chunks_mut(NT)) {
            let n = c0.len();
            let mut acc = [_mm256_setzero_ps(); NT];
            for (bi, b) in row.as_chunks::<36>().0.iter().enumerate() {
                let c = _mm256_loadu_si256(b.as_ptr().add(4) as *const __m256i);
                let lo = _mm256_shuffle_epi8(tbl, _mm256_and_si256(c, m4));
                let hi = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
                let w02 = _mm256_unpacklo_epi64(lo, hi);
                let w13 = _mm256_unpackhi_epi64(lo, hi);
                let (a02, a13) = (_mm256_sign_epi8(w02, w02), _mm256_sign_epi8(w13, w13));
                let s4 = _mm256_castps128_ps256(_mm_setr_ps(lut[b[0] as usize], lut[b[1] as usize], lut[b[2] as usize], lut[b[3] as usize]));
                let (s02, s13) = (_mm256_permutevar8x32_ps(s4, i02), _mm256_permutevar8x32_ps(s4, i13));
                for (i, x) in c0.iter().enumerate() {
                    let (xa, xb, dv) = (*x.xa.get_unchecked(bi), *x.xb.get_unchecked(bi), *x.dv.get_unchecked(bi));
                    let p02 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), a02, _mm256_sign_epi8(xa, w02));
                    let p13 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), a13, _mm256_sign_epi8(xb, w13));
                    acc[i] = _mm256_fmadd_ps(_mm256_mul_ps(s02, dv), _mm256_cvtepi32_ps(p02), acc[i]);
                    acc[i] = _mm256_fmadd_ps(_mm256_mul_ps(s13, dv), _mm256_cvtepi32_ps(p13), acc[i]);
                }
            }
            for i in 0..n {
                oc[i] = hsum(acc[i]);
            }
        }
    }

    /// dot_prep, VNNI's where the CPU has it (NS_QW4_CPU_VNNI=0: not). SAFETY: as dot_prep.
    #[inline]
    pub unsafe fn dot_best(row: &[u8], xs: &[&Prep], out: &mut [f32]) {
        static VNNI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let v = *VNNI.get_or_init(|| {
            std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx512vl") && std::is_x86_feature_detected!("avx512f")
                && !std::env::var("NS_QW4_CPU_VNNI").is_ok_and(|v| v == "0")
        });
        if v { dot_prep_vnni(row, xs, out) } else { dot_prep(row, xs, out) }
    }

    /// SAFETY: the CPU has AVX2 and FMA; row and x hold whole blocks of the same values.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(t: GType, row: &[u8], x: &Q8) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let m4 = _mm256_set1_epi8(15);
        match t {
            GType::IQ4XS => {
                let tbl = _mm_loadu_si128(KV.as_ptr() as *const __m128i);
                let m4x = _mm_set1_epi8(15);
                for (bi, b) in row.as_chunks::<136>().0.iter().enumerate() {
                    let d = f16(u16::from_le_bytes([b[0], b[1]]));
                    let sh = u16::from_le_bytes([b[2], b[3]]);
                    for ib in 0..8 {
                        let ls = (((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                        let q = _mm_loadu_si128(b.as_ptr().add(8 + 16 * ib) as *const __m128i);
                        let lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4x));
                        let hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4x));
                        let w = _mm256_set_m128i(hi, lo);
                        let xb = bi * 8 + ib;
                        let xv = _mm256_loadu_si256(x.q.as_ptr().add(xb * 32) as *const __m256i);
                        let s = _mm256_cvtepi32_ps(dot_ss(w, xv));
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (ls - 32) as f32 * x.d[xb]), s, acc);
                    }
                }
                hsum(acc)
            }
            GType::Q4K => {
                let mut mins = 0f32;
                for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
                    let d = f16(u16::from_le_bytes([b[0], b[1]]));
                    let dmin = f16(u16::from_le_bytes([b[2], b[3]]));
                    let sc = &b[4..16];
                    for j in 0..4 {
                        let q = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * j) as *const __m256i);
                        for half in 0..2 {
                            let sub = 2 * j + half;
                            let w = if half == 0 { _mm256_and_si256(q, m4) } else { _mm256_and_si256(_mm256_srli_epi16(q, 4), m4) };
                            let xb = bi * 8 + sub;
                            let xv = _mm256_loadu_si256(x.q.as_ptr().add(xb * 32) as *const __m256i);
                            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), _mm256_set1_epi16(1));
                            let (s6, m6) = scale_min(sub, sc);
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * s6 as f32 * x.d[xb]), _mm256_cvtepi32_ps(p), acc);
                            mins += dmin * m6 as f32 * x.d[xb] * x.sum[xb] as f32;
                        }
                    }
                }
                hsum(acc) - mins
            }
            _ => 0.0,
        }
    }
}

/// row . x with the fastest code the CPU has
pub fn dot(t: GType, row: &[u8], x: &Q8) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the features are there; the slices are whole blocks.
            return unsafe { avx2::dot(t, row, x) };
        }
    }
    dot_scalar(t, row, x)
}

/// A pool of threads that run a function over task indices 0..n, the caller among them. Asleep between jobs, except while
/// armed (`arm`, a decode layer that may have CPU work: woken while the host still waits for the GPU's routing, so a job
/// starts without the wake-up, which costs tens of microseconds in a VM): then they spin for the next job, at most
/// SPIN_LIMIT after the arming
pub struct Pool {
    shared: Arc<Shared>,
    threads: usize,
}

const SPIN_LIMIT: std::time::Duration = std::time::Duration::from_millis(20);

/// NS_QW4_CPU_PIN=1: the calling thread on CPU `cpu` alone (Linux; the pool's workers from the last CPU down, the ring's
/// thread below them, the GPU's driving thread on the rest)
pub fn pin_to(cpu: usize) {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
        }
        if !std::env::var("NS_QW4_CPU_PIN").is_ok_and(|v| v == "1") || cpu >= 64 {
            return;
        }
        let mask = 1u64 << cpu;
        // SAFETY: a mask of 8 bytes for the calling thread (pid 0).
        unsafe { sched_setaffinity(0, 8, &mask) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cpu;
}

/// nanoseconds since the first call (the pool's clock)
fn now_ns() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

struct Job {
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
}
// SAFETY: the function is only called while `run` waits for every worker to finish with it.
unsafe impl Send for Job {}

struct Shared {
    state: Mutex<Option<Job>>,
    /// the job's number (bumped under the lock, read without it by spinning workers)
    epoch: AtomicU64,
    go: Condvar,
    /// workers done with the current job
    done: AtomicUsize,
    next: AtomicUsize,
    armed: AtomicBool,
    /// when the arming ends: nanoseconds since START (an atomic - a lock here, read on every turn of every spinning
    /// worker, had them all contend for one cache line)
    armed_until: AtomicU64,
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared { state: Mutex::new(None), epoch: AtomicU64::new(0), go: Condvar::new(), done: AtomicUsize::new(0),
                                       next: AtomicUsize::new(0), armed: AtomicBool::new(false), armed_until: AtomicU64::new(0) });
        let ncpu = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        for wi in 1..threads {
            let sh = shared.clone();
            std::thread::spawn(move || {
                pin_to(ncpu.saturating_sub(wi));
                let mut seen = 0u64;
                loop {
                    // spin while armed (bounded), else sleep until the next job or an arming
                    let (f, n) = loop {
                        if sh.epoch.load(Ordering::Acquire) == seen && sh.armed.load(Ordering::Relaxed) && now_ns() < sh.armed_until.load(Ordering::Relaxed) {
                            for _ in 0..256 {
                                if sh.epoch.load(Ordering::Acquire) != seen || !sh.armed.load(Ordering::Relaxed) {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                            continue;
                        }
                        let mut st = sh.state.lock().unwrap();
                        while sh.epoch.load(Ordering::Acquire) == seen {
                            if sh.armed.load(Ordering::Relaxed) && now_ns() < sh.armed_until.load(Ordering::Relaxed) {
                                break;
                            }
                            st = sh.go.wait(st).unwrap();
                        }
                        let e = sh.epoch.load(Ordering::Acquire);
                        if e != seen {
                            seen = e;
                            let j = st.as_ref().unwrap();
                            break (j.f, j.n);
                        }
                    };
                    loop {
                        let i = sh.next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        // SAFETY: `run` keeps the function alive until every worker has counted itself done.
                        unsafe { (*f)(i) };
                    }
                    sh.done.fetch_add(1, Ordering::Release);
                }
            });
        }
        Pool { shared, threads }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// The workers awake and spinning for the jobs to come (until `disarm`, or SPIN_LIMIT)
    pub fn arm(&self) {
        if self.threads <= 1 {
            return;
        }
        self.shared.armed_until.store(now_ns() + SPIN_LIMIT.as_nanos() as u64, Ordering::Relaxed);
        self.shared.armed.store(true, Ordering::Relaxed);
        let _st = self.shared.state.lock().unwrap();
        self.shared.go.notify_all();
    }

    /// Back to sleeping between jobs
    pub fn disarm(&self) {
        self.shared.armed.store(false, Ordering::Relaxed);
    }

    /// f(0) .. f(n - 1), spread over the threads; returns when all are done
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if self.threads <= 1 || n == 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let sh = &self.shared;
        sh.next.store(0, Ordering::Relaxed);
        sh.done.store(0, Ordering::Relaxed);
        {
            let mut st = sh.state.lock().unwrap();
            // SAFETY (lifetime): the pointer is used only until the wait below sees every worker done.
            let fp: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) };
            *st = Some(Job { f: fp, n });
            sh.epoch.fetch_add(1, Ordering::Release);
            sh.go.notify_all();
        }
        loop {
            let i = sh.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
        // every worker counts itself in (a sleeping one wakes first): spin, then yield
        let mut spins = 0u32;
        while sh.done.load(Ordering::Acquire) < self.threads - 1 {
            spins += 1;
            if spins < 1 << 14 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        *sh.state.lock().unwrap() = None;
    }
}

/// How an expert's blob holds its matrices: a GGUF's three types, or NVFP4 (its FP32 scales at scale_off)
#[derive(Clone, Copy, Debug)]
pub enum Fmt {
    Gguf(GType, GType, GType),
    Nvfp4 { scale_off: usize },
}

/// One expert's work on the CPU: its blob and its (token, weight) pairs
pub struct Work<'a> {
    pub blob: &'a [u8],
    pub pairs: Vec<(usize, f32)>,
}

/// The experts' weighted outputs added into out [tokens][h]: per expert, gate and up rows (`ff` of them, types gt / ut)
/// against each pair's token row of x [tokens][h], SwiGLU, then the down rows (dt, `h` of them over `ff`). Offsets of the
/// three matrices in a blob: 0, up_off, down_off
#[allow(clippy::too_many_arguments)]
pub fn experts(pool: &Pool, work: &[Work], x: &[f32], out: &mut [f32], h: usize, ff: usize, fmt: Fmt, up_off: usize, down_off: usize) {
    #[cfg(target_arch = "x86_64")]
    if let Fmt::Nvfp4 { scale_off } = fmt {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::env::var("NS_QW4_CPU_OLD").is_err() {
            return experts_nvfp4(pool, work, x, out, h, ff, scale_off, up_off, down_off);
        }
    }
    let (rb_g, rb_u, rb_d) = match fmt {
        Fmt::Gguf(gt, ut, dt) => (gt.bytes(h as u64).unwrap() as usize, ut.bytes(h as u64).unwrap() as usize, dt.bytes(ff as u64).unwrap() as usize),
        Fmt::Nvfp4 { .. } => (h / 64 * 36, h / 64 * 36, ff / 64 * 36),
    };
    // a matrix's row . x (m: 0 gate, 1 up, 2 down), the NVFP4 matrix's FP32 scale (the blob's tail) on it
    let rdot = |blob: &[u8], m: usize, row: &[u8], x: &Q8| -> f32 {
        match fmt {
            Fmt::Gguf(gt, ut, dt) => dot([gt, ut, dt][m], row, x),
            Fmt::Nvfp4 { scale_off } => {
                let s = f32::from_le_bytes(blob[scale_off + 4 * m..scale_off + 4 * m + 4].try_into().unwrap());
                dot_nvfp4(row, x) * s
            }
        }
    };
    // the distinct token rows quantized once
    let mut tokens: Vec<usize> = work.iter().flat_map(|w| w.pairs.iter().map(|p| p.0)).collect();
    tokens.sort_unstable();
    tokens.dedup();
    let xq: Vec<Q8> = tokens.iter().map(|t| Q8::new(&x[t * h..(t + 1) * h])).collect();
    let tix = |t: usize| tokens.binary_search(&t).unwrap();
    // (expert, pair) rows of the activation, filled by slices of the gate / up rows
    let mut offs = Vec::with_capacity(work.len());
    let mut n_rows = 0;
    for w in work {
        offs.push(n_rows);
        n_rows += w.pairs.len();
    }
    let act: Vec<Mutex<Vec<f32>>> = (0..n_rows).map(|_| Mutex::new(vec![0f32; ff])).collect();
    const SLICE: usize = 64;
    let gu_tasks: Vec<(usize, usize)> = (0..work.len()).flat_map(|e| (0..ff.div_ceil(SLICE)).map(move |s| (e, s))).collect();
    pool.run(gu_tasks.len(), &|i| {
        let (e, s) = gu_tasks[i];
        let w = &work[e];
        let r1 = ((s + 1) * SLICE).min(ff);
        let mut local = vec![vec![0f32; r1 - s * SLICE]; w.pairs.len()];
        for r in s * SLICE..r1 {
            let gr = &w.blob[r * rb_g..(r + 1) * rb_g];
            let ur = &w.blob[up_off + r * rb_u..up_off + (r + 1) * rb_u];
            for (p, (t, _)) in w.pairs.iter().enumerate() {
                let xq = &xq[tix(*t)];
                let (g, u) = (rdot(w.blob, 0, gr, xq), rdot(w.blob, 1, ur, xq));
                local[p][r - s * SLICE] = g / (1.0 + (-g).exp()) * u;
            }
        }
        for (p, l) in local.into_iter().enumerate() {
            act[offs[e] + p].lock().unwrap()[s * SLICE..r1].copy_from_slice(&l);
        }
    });
    let aq: Vec<Q8> = act.iter().map(|a| Q8::new(&a.lock().unwrap())).collect();
    // the down rows: slices of h, each writing its rows of every pair's token (weighted), summed per slice
    let n_slices = h.div_ceil(SLICE);
    let outs: Vec<Mutex<Vec<f32>>> = (0..n_slices).map(|_| Mutex::new(Vec::new())).collect();
    pool.run(n_slices, &|s| {
        let r1 = ((s + 1) * SLICE).min(h);
        let mut part = vec![0f32; tokens.len() * (r1 - s * SLICE)];
        let width = r1 - s * SLICE;
        for (e, w) in work.iter().enumerate() {
            for r in s * SLICE..r1 {
                let dr = &w.blob[down_off + r * rb_d..down_off + (r + 1) * rb_d];
                for (p, (t, wt)) in w.pairs.iter().enumerate() {
                    part[tix(*t) * width + r - s * SLICE] += wt * rdot(w.blob, 2, dr, &aq[offs[e] + p]);
                }
            }
        }
        *outs[s].lock().unwrap() = part;
    });
    for (s, o) in outs.iter().enumerate() {
        let part = o.lock().unwrap();
        let r0 = s * SLICE;
        let width = (r0 + SLICE).min(h) - r0;
        for (ti, t) in tokens.iter().enumerate() {
            for c in 0..width {
                out[t * h + r0 + c] += part[ti * width + c];
            }
        }
    }
}

/// A raw pointer the pool's tasks write disjoint parts through
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: each task writes its own rows / columns only; the pool's run returns after every task.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

/// experts() for NVFP4 blobs on AVX2: an expert's rows decoded once for all its tokens (dot_nvfp4_multi), the outputs
/// written in place (gate/up: a task an expert's slice of rows into act [pair][ff]; down: a task a slice of the h
/// columns of every token's output, so no two tasks touch a value) - no locks, no per-task allocations of the outputs
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn experts_nvfp4(pool: &Pool, work: &[Work], x: &[f32], out: &mut [f32], h: usize, ff: usize, scale_off: usize, up_off: usize, down_off: usize) {
    let (rb_g, rb_d) = (h / 64 * 36, ff / 64 * 36);
    let scale = |blob: &[u8], m: usize| f32::from_le_bytes(blob[scale_off + 4 * m..scale_off + 4 * m + 4].try_into().unwrap());
    let mut tokens: Vec<usize> = work.iter().flat_map(|w| w.pairs.iter().map(|p| p.0)).collect();
    tokens.sort_unstable();
    tokens.dedup();
    // SAFETY: AVX2 checked by the caller.
    let xq: Vec<avx2::Prep> = tokens.iter().map(|t| unsafe { avx2::prep(&Q8::new(&x[t * h..(t + 1) * h])) }).collect();
    let mut offs = Vec::with_capacity(work.len());
    let mut n_rows = 0;
    // each pair's token row (index into tokens)
    let mut pix: Vec<Vec<usize>> = Vec::with_capacity(work.len());
    for w in work {
        offs.push(n_rows);
        n_rows += w.pairs.len();
        pix.push(w.pairs.iter().map(|(t, _)| tokens.binary_search(t).unwrap()).collect());
    }
    let mut act = vec![0f32; n_rows * ff];
    let ap = OutPtr(act.as_mut_ptr());
    const SLICE: usize = 64;
    let per = ff.div_ceil(SLICE);
    pool.run(work.len() * per, &|i| {
        let ap = ap;
        let (e, sl) = (i / per, i % per);
        let w = &work[e];
        let xs: Vec<&avx2::Prep> = pix[e].iter().map(|&k| &xq[k]).collect();
        let (sg, su) = (scale(w.blob, 0), scale(w.blob, 1));
        let (mut g, mut u) = (vec![0f32; xs.len()], vec![0f32; xs.len()]);
        for r in sl * SLICE..((sl + 1) * SLICE).min(ff) {
            // SAFETY: AVX2 and FMA checked; whole blocks; g / u as long as xs.
            unsafe {
                avx2::dot_best(&w.blob[r * rb_g..(r + 1) * rb_g], &xs, &mut g);
                avx2::dot_best(&w.blob[up_off + r * rb_g..up_off + (r + 1) * rb_g], &xs, &mut u);
            }
            for p in 0..xs.len() {
                let (gv, uv) = (g[p] * sg, u[p] * su);
                // SAFETY: row offs[e] + p, column r: this task's alone.
                unsafe { *ap.0.add((offs[e] + p) * ff + r) = gv / (1.0 + (-gv).exp()) * uv };
            }
        }
    });
    // SAFETY: AVX2 checked by the caller.
    let aq: Vec<avx2::Prep> = act.chunks(ff).map(|a| unsafe { avx2::prep(&Q8::new(a)) }).collect();
    let op = OutPtr(out.as_mut_ptr());
    let n_slices = h.div_ceil(SLICE);
    pool.run(n_slices, &|sl| {
        let op = op;
        let r1 = ((sl + 1) * SLICE).min(h);
        let mut v = Vec::new();
        for (e, w) in work.iter().enumerate() {
            let xs: Vec<&avx2::Prep> = (0..w.pairs.len()).map(|p| &aq[offs[e] + p]).collect();
            let sd = scale(w.blob, 2);
            v.resize(xs.len(), 0f32);
            for r in sl * SLICE..r1 {
                // SAFETY: as above.
                unsafe { avx2::dot_best(&w.blob[down_off + r * rb_d..down_off + (r + 1) * rb_d], &xs, &mut v) };
                for (p, (t, wt)) in w.pairs.iter().enumerate() {
                    // SAFETY: column r of token t's row: this slice's alone.
                    unsafe { *op.0.add(t * h + r) += wt * sd * v[p] };
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 16) as u32
    }

    /// random blocks (scales kept small and finite) against the values written out and summed in float64
    #[test]
    fn nvfp4_dot_matches_the_values() {
        let mut s = 0x0bad_cafe_1234_5678u64;
        let n = 2048;
        let x: Vec<f32> = (0..n).map(|_| (rng(&mut s) % 2000) as f32 / 1000.0 - 1.0).collect();
        let xq = Q8::new(&x);
        let mut row = vec![0u8; n / 64 * 36];
        for (i, b) in row.iter_mut().enumerate() {
            // scale bytes: normal UE4M3 values (exponent 4-11), codes anything
            *b = if i % 36 < 4 { (((rng(&mut s) % 8 + 4) << 3) | (rng(&mut s) % 8)) as u8 } else { rng(&mut s) as u8 };
        }
        // the values by the format's own rules, against the quantized x
        let e2m1 = |c: u8| -> f64 {
            let m = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize];
            if c & 8 != 0 { -m } else { m }
        };
        let ue4m3 = |v: u8| -> f64 {
            let (e, m) = (((v >> 3) & 15) as i32, (v & 7) as f64);
            if e == 0 { m * 2f64.powi(-9) } else { (8.0 + m) * 2f64.powi(e - 10) }
        };
        let mut want = 0f64;
        for (bi, b) in row.chunks(36).enumerate() {
            for k in 0..4 {
                for j in 0..8 {
                    let c = b[4 + 8 * k + j];
                    for (half, code) in [(0, c & 15), (8, c >> 4)] {
                        let i = bi * 64 + 16 * k + j + half;
                        want += ue4m3(b[k]) * e2m1(code) * xq.q[i] as f64 * xq.d[i / 32] as f64;
                    }
                }
            }
        }
        let (got_s, got) = (dot_nvfp4_scalar(&row, &xq) as f64, dot_nvfp4(&row, &xq) as f64);
        assert!((got_s - want).abs() <= 1e-4 * want.abs().max(1.0), "scalar {got_s} vs {want}");
        assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "fast {got} vs {want}");
        // several tokens at once: each as the single-token dot
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let others: Vec<Q8> = (0..10).map(|k| Q8::new(&x.iter().map(|v| v * (k as f32 - 4.5)).collect::<Vec<f32>>())).collect();
            let xs: Vec<&Q8> = others.iter().collect();
            let mut out = vec![0f32; xs.len()];
            // SAFETY: the features checked; whole blocks.
            unsafe { avx2::dot_nvfp4_multi(&row, &xs, &mut out) };
            // SAFETY: as above.
            let preps: Vec<avx2::Prep> = xs.iter().map(|x| unsafe { avx2::prep(x) }).collect();
            let pr: Vec<&avx2::Prep> = preps.iter().collect();
            let mut out2 = vec![0f32; xs.len()];
            // SAFETY: as above.
            unsafe { avx2::dot_best(&row, &pr, &mut out2) };
            for (i, xk) in xs.iter().enumerate() {
                let one = dot_nvfp4(&row, xk);
                assert!((out[i] - one).abs() <= 1e-5 * one.abs().max(1.0), "token {i}: {} vs {one}", out[i]);
                assert!((out2[i] - one).abs() <= 1e-5 * one.abs().max(1.0), "prepared token {i}: {} vs {one}", out2[i]);
            }
        }
    }

    /// A decode layer's CPU experts as the ring runs them (2 experts x 2 tokens, NVFP4 at Qwen4's widths): time a call.
    /// cargo test --release -p nextcuda-llm-qwen4 --lib bench_ring_experts -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_ring_experts() {
        let (h, ff) = (2048usize, 512usize);
        let blob_len = 2 * ff * (h / 64 * 36) + h * (ff / 64 * 36) + 16;
        let mut s = 7u64;
        let mut blobs: Vec<Vec<u8>> = (0..64).map(|_| (0..blob_len).map(|i| if i % 36 < 4 { 0x40 } else { (rng(&mut s) & 0xff) as u8 }).collect()).collect();
        for b in blobs.iter_mut() {
            let n = b.len();
            b[n - 16..n - 4].copy_from_slice(&[0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63]);
        }
        let x: Vec<f32> = (0..2 * h).map(|_| (rng(&mut s) % 2000) as f32 / 1000.0 - 1.0).collect();
        let threads: usize = std::env::var("NS_QW4_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let pool = Pool::new(threads);
        let (up_off, down_off, scale_off) = (ff * (h / 64 * 36), 2 * ff * (h / 64 * 36), blob_len - 16);
        let mut out = vec![0f32; 2 * h];
        let n = 2000;
        pool.arm();
        let t0 = std::time::Instant::now();
        for i in 0..n {
            // two experts a layer, a different pair each call (out of 64: not in the CPU's caches)
            let work = vec![Work { blob: &blobs[(2 * i) % 64], pairs: vec![(0, 0.5), (1, 0.5)] }, Work { blob: &blobs[(2 * i + 1) % 64], pairs: vec![(0, 0.5)] }];
            experts(&pool, &work, &x, &mut out, h, ff, Fmt::Nvfp4 { scale_off }, up_off, down_off);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        let mb = 2.0 * blob_len as f64 / 1e6;
        eprintln!("{threads} threads: {us:.1} us a call, {mb:.2} MB of weights: {:.1} GB/s", mb * 1e3 / us);
        pool.disarm();
    }

    #[test]
    fn dots_match_the_values() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let n = 512;
        let x: Vec<f32> = (0..n).map(|_| (rng(&mut s) % 2000) as f32 / 1000.0 - 1.0).collect();
        let xq = Q8::new(&x);
        let xd: Vec<f64> = (0..n).map(|i| xq.q[i] as f64 * xq.d[i / 32] as f64).collect();
        let half = |v: f32| -> [u8; 2] {
            // a positive half near v: exponent 15 - k
            let bits: u16 = 0x3000 | ((v * 64.0) as u16 & 0x3FF);
            bits.to_le_bytes()
        };
        // IQ4_XS
        let mut row = vec![0u8; n / 256 * 136];
        for b in row.as_chunks_mut::<136>().0.iter_mut() {
            b[0..2].copy_from_slice(&half(0.3));
            for v in b[2..].iter_mut() {
                *v = rng(&mut s) as u8;
            }
        }
        let mut want = 0f64;
        for (bi, b) in row.as_chunks::<136>().0.iter().enumerate() {
            let d = f16(u16::from_le_bytes([b[0], b[1]])) as f64;
            let sh = u16::from_le_bytes([b[2], b[3]]);
            for ib in 0..8 {
                let ls = (((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                for j in 0..16 {
                    let q = b[8 + 16 * ib + j];
                    let base = bi * 256 + ib * 32;
                    want += d * (ls - 32) as f64 * (KV[(q & 15) as usize] as f64 * xd[base + j] + KV[(q >> 4) as usize] as f64 * xd[base + 16 + j]);
                }
            }
        }
        for got in [dot_scalar(GType::IQ4XS, &row, &xq), dot(GType::IQ4XS, &row, &xq)] {
            assert!((got as f64 - want).abs() < 1e-3 * want.abs().max(1.0), "IQ4_XS {got} vs {want}");
        }
        // Q4_K
        let mut row = vec![0u8; n / 256 * 144];
        for b in row.as_chunks_mut::<144>().0.iter_mut() {
            b[0..2].copy_from_slice(&half(0.2));
            b[2..4].copy_from_slice(&half(0.1));
            for v in b[4..].iter_mut() {
                *v = rng(&mut s) as u8;
            }
        }
        let mut want = 0f64;
        for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
            let d = f16(u16::from_le_bytes([b[0], b[1]])) as f64;
            let dmin = f16(u16::from_le_bytes([b[2], b[3]])) as f64;
            for j in 0..4 {
                for half in 0..2 {
                    let sub = 2 * j + half;
                    let (s6, m6) = scale_min(sub, &b[4..16]);
                    for l in 0..32 {
                        let q = if half == 0 { b[16 + 32 * j + l] & 15 } else { b[16 + 32 * j + l] >> 4 };
                        want += (d * s6 as f64 * q as f64 - dmin * m6 as f64) * xd[bi * 256 + sub * 32 + l];
                    }
                }
            }
        }
        for got in [dot_scalar(GType::Q4K, &row, &xq), dot(GType::Q4K, &row, &xq)] {
            assert!((got as f64 - want).abs() < 1e-3 * want.abs().max(1.0), "Q4_K {got} vs {want}");
        }
    }

    /// A clock, not a check (`cargo test --release -p nextcuda-llm-qwen4 cpu_experts_clock -- --ignored --nocapture`):
    /// one decode row through 1..4 of Qwen4's experts (IQ4_XS gate / up, Q4_K down, 2,048 x 512), per call
    #[test]
    #[ignore]
    fn cpu_experts_clock() {
        let (h, ff) = (2048usize, 512usize);
        let types = (GType::IQ4XS, GType::IQ4XS, GType::Q4K);
        let (rb_g, rb_d) = (types.0.bytes(h as u64).unwrap() as usize, types.2.bytes(ff as u64).unwrap() as usize);
        let (up_off, down_off) = (ff * rb_g, 2 * ff * rb_g);
        let blob_len = down_off + h * rb_d;
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        // many experts so the clock reads memory, not cache; every block's scales small and finite
        let n_exp = 64;
        let mut blobs = vec![0u8; n_exp * blob_len];
        for v in blobs.iter_mut() {
            *v = rng(&mut s) as u8;
        }
        for e in 0..n_exp {
            let b = &mut blobs[e * blob_len..(e + 1) * blob_len];
            for r in b[..down_off].as_chunks_mut::<136>().0.iter_mut() {
                r[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
            }
            for r in b[down_off..].as_chunks_mut::<144>().0.iter_mut() {
                r[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
                r[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..h).map(|_| (rng(&mut s) % 2000) as f32 / 1000.0 - 1.0).collect();
        let threads: usize = std::env::var("CLOCK_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let pool = Pool::new(threads);
        let arm = std::env::var("CLOCK_ARM").is_ok_and(|v| v == "1");
        if arm {
            println!("armed before each call");
        }
        for k in 1..=4usize {
            let iters = 400;
            let mut out = vec![0f32; h];
            let mut busy = 0f64;
            for it in 0..iters {
                let work: Vec<Work> = (0..k).map(|j| {
                    let e = (it * 7 + j * 13) % n_exp;
                    Work { blob: &blobs[e * blob_len..(e + 1) * blob_len], pairs: vec![(0, 0.5)] }
                }).collect();
                if arm {
                    pool.arm();
                    // the GPU's part of a layer before its routing reaches the host
                    let t = std::time::Instant::now();
                    while t.elapsed() < std::time::Duration::from_micros(150) {
                        std::hint::spin_loop();
                    }
                }
                let t1 = std::time::Instant::now();
                experts(&pool, &work, &x, &mut out, h, ff, Fmt::Gguf(types.0, types.1, types.2), up_off, down_off);
                busy += t1.elapsed().as_secs_f64();
                if arm {
                    pool.disarm();
                }
            }
            let us = busy * 1e6 / iters as f64;
            println!("{threads} threads, {k} expert(s): {us:.1} us a call, {:.1} GB/s", (k * blob_len) as f64 / us / 1e3);
        }
    }

    #[test]
    fn the_pool_runs_every_task_once() {
        let p = Pool::new(4);
        for n in [0usize, 1, 3, 100] {
            let c: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.run(n, &|i| {
                c[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(c.iter().all(|v| v.load(Ordering::Relaxed) == 1));
        }
    }
}
