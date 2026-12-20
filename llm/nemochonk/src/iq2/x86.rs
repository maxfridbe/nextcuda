//! The expert products on AVX-512 (F, BW, VL, VNNI, VBMI, and GFNI): IQ2_XXS, IQ2_XS and Q2_K matrices in the GGUF's own layout
//! against 1 to 8 activation rows at once. The weights are decoded to unsigned bytes once and multiplied with every row
//! (`vpdpbusd`, the activation the signed side), so the rows share the read from memory and the decoding. Integer sums a
//! block are exact; blocks are added in float32 lanes, a row's bits the same whatever its neighbours.
//!
//! The IQ2_XXS codebook is read from in-register tables, after the Ergo engine (llm/ergo/src/cpu/x86.rs), as gathers are
//! slow on this CPU family; the order of the work is glm5next's (llm/glm5next/src/cpu/x86.rs), IQ2_XS's product this
//! engine's on the same plan. IQ1_M's decoding is the Ergo engine's (its ternary codebook from plain loads), against an
//! activation in order.

use super::blocks::{e8m0_half, FP4, IQ1_M, IQ2_XS, IQ2_XXS, MXFP4, Q2_K};
use super::grids::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID};
use super::{Act, UP, UP1, UP4};
use std::arch::x86_64::*;

pub fn available() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("gfni")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("bmi2")
}

#[repr(align(64))]
pub(super) struct A64<T>(pub(super) T);

/// IQ2_XXS's codebook as codes of the magnitudes 8 / 25 / 43 (0 / 1 / 2), a nibble a value: table k has values 2 k (bits 0
/// and 1) and 2 k + 1 (bits 4 and 5) of every entry. Bits 2 and 6 are left for the signs; 3 and 7 stay 0
static CODES: A64<[[u8; 256]; 4]> = {
    let mut t = [[0u8; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let mut j = 0;
        while j < 8 {
            let c = match (IQ2XXS_GRID[i] >> (8 * j)) & 0xff {
                8 => 0,
                25 => 1,
                43 => 2,
                _ => panic!("a magnitude the codebook does not have"),
            };
            t[j / 2][i] |= c << (4 * (j % 2));
            j += 1;
        }
        i += 1;
    }
    A64(t)
};

/// The same for IQ2_XS's 512 entries
static CODES2: A64<[[u8; 512]; 4]> = {
    let mut t = [[0u8; 512]; 4];
    let mut i = 0;
    while i < 512 {
        let mut j = 0;
        while j < 8 {
            let c = match (IQ2XS_GRID[i] >> (8 * j)) & 0xff {
                8 => 0,
                25 => 1,
                43 => 2,
                _ => panic!("a magnitude the codebook does not have"),
            };
            t[j / 2][i] |= c << (4 * (j % 2));
            j += 1;
        }
        i += 1;
    }
    A64(t)
};

/// a pair's 64 words' low bytes (EVEN) and high bytes (ODD), from two vectors of 32 words
static EVEN: A64<[u8; 64]> = A64({
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = 2 * i as u8;
        i += 1;
    }
    t
});
static ODD: A64<[u8; 64]> = A64({
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = 2 * i as u8 + 1;
        i += 1;
    }
    t
});

/// UP + or - the magnitude of a nibble: two bits of code, one of sign
static VALUES: A64<[u8; 64]> = A64({
    let m = [8i32, 25, 43, 0];
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (UP + if i & 4 == 0 { m[i & 3] } else { -m[i & 3] }) as u8;
        i += 1;
    }
    t
});

/// bit offsets of the four 7-bit sign codes in each word of 32
static SIGN7: A64<[u8; 64]> = A64({
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = 7 * (i as u8 & 3) + 32 * ((i as u8 >> 2) & 1);
        i += 1;
    }
    t
});

/// Maps over GF(2) of a byte with a 7-bit sign code in bits 0-6 (bit 7 another code's): the signs of values 2 k and 2 k + 1
/// to bits 2 and 6. The eighth value's sign is the parity of the seven. (The matrix's byte 7 - i gives output bit i.)
static SIGNS: [i64; 4] = {
    let mut t = [0i64; 4];
    let mut k = 0;
    while k < 4 {
        let odd = if k == 3 { 0x7f } else { 2 << (2 * k) };
        t[k] = (1 << (2 * k)) << (8 * 5) | odd << 8;
        k += 1;
    }
    t
};

/// 1/8 of a piece's small scale, 2 s + 1
static SMALL: A64<[f32; 16]> = A64({
    let mut t = [0f32; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (2 * i + 1) as f32 * 0.125;
        i += 1;
    }
    t
});

// (The helpers below carry no target features of their own: they are always inlined into `rows`, which has them.)
//
// The prefetches' addresses are made with wrapping_add: they run past the matrix (its last rows) or past a row's 112-byte
// stack copy of its tail, where `add` would leave the allocation; a prefetch of any address is harmless, the pointer
// arithmetic is not

#[inline(always)]
pub(super) unsafe fn half(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[inline(always)]
pub(super) unsafe fn z(p: *const u8) -> __m512i {
    _mm512_loadu_si512(p.cast())
}

/// The sum of the 16 lanes in a fixed order, one a card's kernel can follow: lanes i and i + 8, then those i and i + 4, i and
/// i + 2, 0 and 1
#[inline(always)]
pub(super) unsafe fn hsum(v: __m512) -> f32 {
    let a = _mm512_add_ps(v, _mm512_shuffle_f32x4::<0b1110_1110>(v, v));
    let a = _mm512_castps512_ps256(a);
    let b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    _mm_cvtss_f32(_mm_add_ss(c, _mm_movehdup_ps(c)))
}

/// out[r][i] = row i of the IQ2_XXS matrix at w . activation row r, for R rows of x and n rows of the matrix.
///
/// Two blocks at a time: 16 pieces of 32 weights, each 4 indices of 8 weights, their signs and a small scale. A look-up
/// answers for all 64 indices at once, so a vector holds value j of every index, the 4 of a piece next to each other: the 8
/// vectors add up in one sum a piece, and only that meets the scale. `Act` has the activation in the same order.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn iq2xxs_rows<const R: usize>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    // (an odd number of blocks: the last pair from a copy whose second block is 0)
    let (np, full) = (cols.div_ceil(512), cols / 512);
    let mut tail = [0u8; 132];
    let qs: [[*const u8; 2]; R] = std::array::from_fn(|r| [x[r].q[0].as_ptr().cast(), x[r].q[1].as_ptr().cast()]);
    let ss: [[*const i32; 2]; R] = std::array::from_fn(|r| [x[r].s[0].as_ptr().cast(), x[r].s[1].as_ptr().cast()]);
    let ds: [[*const f32; 2]; R] = std::array::from_fn(|r| [x[r].d[0].as_ptr(), x[r].d[1].as_ptr()]);
    let t = CODES.0.as_ptr().cast::<u8>();
    let code: [[__m512i; 4]; 4] = std::array::from_fn(|k| std::array::from_fn(|q| z(t.add(256 * k + 64 * q))));
    let sign: [__m512i; 4] = std::array::from_fn(|k| _mm512_set1_epi64(SIGNS[k]));
    let (values, sign7, small) = (z(VALUES.0.as_ptr()), z(SIGN7.0.as_ptr()), _mm512_load_ps(SMALL.0.as_ptr()));
    let ev = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    let od = _mm512_or_si512(ev, _mm512_set1_epi32(1));
    let two = |a: f32, b: f32| _mm512_mask_broadcastss_ps(_mm512_set1_ps(a), 0xff00, _mm_set_ss(b));
    for i in 0..n {
        let row = w.add(i * rb);
        if np > full {
            std::ptr::copy_nonoverlapping(row.add(full * 132), tail.as_mut_ptr(), 66);
        }
        let mut acc = [_mm512_setzero_ps(); R];
        for p in 0..np {
            let b = if p < full { row.add(p * 132) } else { tail.as_ptr() };
            // the lines ahead: the matrix is read straight through
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1088).cast());
            let (lo, hi) = (z(b.add(2)), z(b.add(68)));
            let idx = _mm512_permutex2var_epi32(lo, ev, hi);
            let aux = _mm512_permutex2var_epi32(lo, od, hi);
            let top = _mm512_movepi8_mask(idx);
            let sg = _mm512_multishift_epi64_epi8(sign7, aux);
            let v: [__m512i; 4] = [
                nibbles::<0>(&code, &sign, idx, top, sg),
                nibbles::<1>(&code, &sign, idx, top, sg),
                nibbles::<2>(&code, &sign, idx, top, sg),
                nibbles::<3>(&code, &sign, idx, top, sg),
            ];
            // (a byte's bits 3 and 7 are 0, so what the shift brings from the next one does not reach bit 7; bits 4 to 6 are
            // not read)
            let u: [__m512i; 8] = std::array::from_fn(|j| _mm512_shuffle_epi8(values, if j % 2 == 0 { v[j / 2] } else { _mm512_srli_epi16::<4>(v[j / 2]) }));
            let d = two(half(b.cast::<u16>().read_unaligned()), half(b.add(66).cast::<u16>().read_unaligned()));
            let scale = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<28>(aux), small), d);
            for r in 0..R {
                for k in 0..2 {
                    let (d0, d1) = (*ds[r][k].add(2 * p), *ds[r][k].add(2 * p + 1));
                    // (the second part only where a block has one: the same for every row of the matrix, a branch the CPU
                    // learns)
                    if k == 0 || d0 != 0.0 || d1 != 0.0 {
                        // what the weights have too much is taken back by the activation's sums
                        let mut s = _mm512_load_si512(ss[r][k].add(128 * p).cast());
                        for (j, u) in u.iter().enumerate() {
                            s = _mm512_dpbusd_epi32(s, *u, _mm512_load_si512(qs[r][k].add(512 * p + 64 * j).cast()));
                        }
                        acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_mul_ps(scale, two(d0, d1)), acc[r]);
                    }
                }
            }
        }
        for r in 0..R {
            *out[r].add(i) = hsum(acc[r]);
        }
    }
}

/// Values 2 K and 2 K + 1 of the 64 indices as nibbles of code and sign
#[inline(always)]
unsafe fn nibbles<const K: usize>(code: &[[__m512i; 4]; 4], sign: &[__m512i; 4], idx: __m512i, top: u64, sg: __m512i) -> __m512i {
    let c = &code[K];
    let l = _mm512_permutex2var_epi8(c[0], idx, c[1]);
    let h = _mm512_permutex2var_epi8(c[2], idx, c[3]);
    _mm512_or_si512(_mm512_mask_mov_epi8(l, top, h), _mm512_gf2p8affine_epi64_epi8::<0>(sg, sign[K]))
}

/// The same for IQ2_XS: 64 words a pair of blocks (9 bits of codebook entry, 7 of signs) and a 4-bit scale a 16 values.
/// The 512 entries in eight in-register tables; a piece's two halves have scales of their own, so the weights go into two
/// sums a piece, each with the other half's bytes 0 (and the activation's sums, `lay`, a 16)
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn iq2xs_rows<const R: usize>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    // (an odd number of blocks: the last pair from a copy whose second block is 0)
    let (np, full) = (cols.div_ceil(512), cols / 512);
    let mut tail = [0u8; 148];
    let qs: [[*const u8; 2]; R] = std::array::from_fn(|r| [x[r].q[0].as_ptr().cast(), x[r].q[1].as_ptr().cast()]);
    let ss: [[*const i32; 2]; R] = std::array::from_fn(|r| [x[r].s[0].as_ptr().cast(), x[r].s[1].as_ptr().cast()]);
    let ds: [[*const f32; 2]; R] = std::array::from_fn(|r| [x[r].d[0].as_ptr(), x[r].d[1].as_ptr()]);
    let t = CODES2.0.as_ptr().cast::<u8>();
    let code: [[__m512i; 8]; 4] = std::array::from_fn(|k| std::array::from_fn(|q| z(t.add(512 * k + 64 * q))));
    let sign: [__m512i; 4] = std::array::from_fn(|k| _mm512_set1_epi64(SIGNS[k]));
    let (values, small) = (z(VALUES.0.as_ptr()), _mm512_load_ps(SMALL.0.as_ptr()));
    let (even, odd) = (z(EVEN.0.as_ptr()), z(ODD.0.as_ptr()));
    let two = |a: f32, b: f32| _mm512_mask_broadcastss_ps(_mm512_set1_ps(a), 0xff00, _mm_set_ss(b));
    // bytes 0 and 1 of every 4 (a piece's first 16 values), and 2 and 3
    let (first, second) = (0x3333_3333_3333_3333u64, 0xcccc_cccc_cccc_cccc_u64);
    for i in 0..n {
        let row = w.add(i * rb);
        if np > full {
            std::ptr::copy_nonoverlapping(row.add(full * 148), tail.as_mut_ptr(), 74);
        }
        let mut acc = [_mm512_setzero_ps(); R];
        for p in 0..np {
            let b = if p < full { row.add(p * 148) } else { tail.as_ptr() };
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1088).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1152).cast());
            let (lo, hi) = (z(b.add(2)), z(b.add(76)));
            let idx = _mm512_permutex2var_epi8(lo, even, hi);
            let hb = _mm512_permutex2var_epi8(lo, odd, hi);
            // entry bit 7 picks the table pair, bit 8 the half of the eight
            let (b7, b8) = (_mm512_movepi8_mask(idx), _mm512_test_epi8_mask(hb, _mm512_set1_epi8(1)));
            let sg = _mm512_and_si512(_mm512_srli_epi16::<1>(hb), _mm512_set1_epi8(0x7f));
            let v: [__m512i; 4] = [
                nibbles2::<0>(&code, &sign, idx, b7, b8, sg),
                nibbles2::<1>(&code, &sign, idx, b7, b8, sg),
                nibbles2::<2>(&code, &sign, idx, b7, b8, sg),
                nibbles2::<3>(&code, &sign, idx, b7, b8, sg),
            ];
            let u: [__m512i; 8] = std::array::from_fn(|j| _mm512_shuffle_epi8(values, if j % 2 == 0 { v[j / 2] } else { _mm512_srli_epi16::<4>(v[j / 2]) }));
            let d = two(half(b.cast::<u16>().read_unaligned()), half(b.add(74).cast::<u16>().read_unaligned()));
            // the 16 scale bytes (8 a block), a piece's in lane piece: its low nibble for the first half, its high for the second
            let sc = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(_mm_loadl_epi64(b.add(66).cast()), _mm_loadl_epi64(b.add(140).cast())));
            let s1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(sc, _mm512_set1_epi32(15)), small), d);
            let s2 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(sc), small), d);
            for r in 0..R {
                for k in 0..2 {
                    let (d0, d1) = (*ds[r][k].add(2 * p), *ds[r][k].add(2 * p + 1));
                    if k == 0 || d0 != 0.0 || d1 != 0.0 {
                        let mut a = _mm512_load_si512(ss[r][k].add(128 * p).cast());
                        let mut c = _mm512_load_si512(ss[r][k].add(128 * p + 16).cast());
                        for (j, u) in u.iter().enumerate() {
                            let q = _mm512_load_si512(qs[r][k].add(512 * p + 64 * j).cast());
                            a = _mm512_dpbusd_epi32(a, _mm512_maskz_mov_epi8(first, *u), q);
                            c = _mm512_dpbusd_epi32(c, _mm512_maskz_mov_epi8(second, *u), q);
                        }
                        let dd = two(d0, d1);
                        acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a), _mm512_mul_ps(s1, dd), acc[r]);
                        acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c), _mm512_mul_ps(s2, dd), acc[r]);
                    }
                }
            }
        }
        for r in 0..R {
            *out[r].add(i) = hsum(acc[r]);
        }
    }
}

/// Values 2 K and 2 K + 1 of the 64 entries as nibbles of code and sign, from the eight tables of 64
#[inline(always)]
unsafe fn nibbles2<const K: usize>(code: &[[__m512i; 8]; 4], sign: &[__m512i; 4], idx: __m512i, b7: u64, b8: u64, sg: __m512i) -> __m512i {
    let c = &code[K];
    let t0 = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(c[0], idx, c[1]), b7, _mm512_permutex2var_epi8(c[2], idx, c[3]));
    let t1 = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(c[4], idx, c[5]), b7, _mm512_permutex2var_epi8(c[6], idx, c[7]));
    _mm512_or_si512(_mm512_mask_mov_epi8(t0, b8, t1), _mm512_gf2p8affine_epi64_epi8::<0>(sg, sign[K]))
}

/// The same for MXFP4: a pair is 16 blocks of 32, each a lane: an E8M0 scale and 16 bytes of nibbles, value j the low
/// nibble of byte j and j + 16 the high one. Vector j takes value j of the 4 groups of 8 of every block: bytes j and 8 + j,
/// low nibbles for the first two groups, high for the last two
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn mxfp4_rows<const R: usize>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    let (np, full) = (cols.div_ceil(512), cols / 512);
    let mut tail = [0u8; 272];
    let qs: [[*const u8; 2]; R] = std::array::from_fn(|r| [x[r].q[0].as_ptr().cast(), x[r].q[1].as_ptr().cast()]);
    let ss: [[*const i32; 2]; R] = std::array::from_fn(|r| [x[r].s[0].as_ptr().cast(), x[r].s[1].as_ptr().cast()]);
    let ds: [[*const f32; 2]; R] = std::array::from_fn(|r| [x[r].d[0].as_ptr(), x[r].d[1].as_ptr()]);
    // byte o = 4 b + g of vector j: byte 8 (g % 2) + j of block b (mod 8: blocks 0-7 from the first two vectors, 8-15 the
    // last two)
    let at: [__m512i; 8] = std::array::from_fn(|j| {
        let mut t = A64([0u8; 64]);
        for (o, v) in t.0.iter_mut().enumerate() {
            *v = (16 * (o / 4 % 8) + 8 * (o % 2) + j) as u8;
        }
        z(t.0.as_ptr())
    });
    let values = {
        let mut t = A64([0u8; 64]);
        for (i, v) in t.0.iter_mut().enumerate() {
            *v = (FP4[i % 16] as i32 + UP4) as u8;
        }
        z(t.0.as_ptr())
    };
    let (lo4, hi_groups) = (_mm512_set1_epi8(15), 0xcccc_cccc_cccc_cccc_u64);
    let two = |a: f32, b: f32| _mm512_mask_broadcastss_ps(_mm512_set1_ps(a), 0xff00, _mm_set_ss(b));
    let mut scale = A64([0f32; 16]);
    for i in 0..n {
        let row = w.add(i * rb);
        if np > full {
            std::ptr::copy_nonoverlapping(row.add(full * 272), tail.as_mut_ptr(), 136);
        }
        let mut acc = [_mm512_setzero_ps(); R];
        for p in 0..np {
            let b = if p < full { row.add(p * 272) } else { tail.as_ptr() };
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1088).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1152).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1216).cast());
            let q: [__m512i; 4] = std::array::from_fn(|m| {
                let l = |k: usize| _mm_loadu_si128(b.add(17 * (4 * m + k) + 1).cast());
                let v = _mm512_castsi128_si512(l(0));
                let v = _mm512_inserti32x4::<1>(v, l(1));
                let v = _mm512_inserti32x4::<2>(v, l(2));
                _mm512_inserti32x4::<3>(v, l(3))
            });
            for (k, s) in scale.0.iter_mut().enumerate() {
                *s = e8m0_half(*b.add(17 * k));
            }
            let sc = _mm512_load_ps(scale.0.as_ptr());
            let u: [__m512i; 8] = std::array::from_fn(|j| {
                let v = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(q[0], at[j], q[1]), 0xffff_ffff_0000_0000, _mm512_permutex2var_epi8(q[2], at[j], q[3]));
                let v = _mm512_mask_mov_epi8(_mm512_and_si512(v, lo4), hi_groups, _mm512_and_si512(_mm512_srli_epi16::<4>(v), lo4));
                _mm512_shuffle_epi8(values, v)
            });
            for r in 0..R {
                for k in 0..2 {
                    let (d0, d1) = (*ds[r][k].add(2 * p), *ds[r][k].add(2 * p + 1));
                    if k == 0 || d0 != 0.0 || d1 != 0.0 {
                        let mut s = _mm512_load_si512(ss[r][k].add(128 * p).cast());
                        for (j, u) in u.iter().enumerate() {
                            s = _mm512_dpbusd_epi32(s, *u, _mm512_load_si512(qs[r][k].add(512 * p + 64 * j).cast()));
                        }
                        acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_mul_ps(sc, two(d0, d1)), acc[r]);
                    }
                }
            }
        }
        for r in 0..R {
            *out[r].add(i) = hsum(acc[r]);
        }
    }
}

/// The same for Q2_K: values of 0 to 3 with a 4-bit scale and a 4-bit min a 16. `Act` has the bytes a plane's 64 weights
/// meet next to each other, and the sums of 16 for the mins
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn q2k_rows<const R: usize>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    let nb = cols / 256;
    let qs: [[*const u8; 2]; R] = std::array::from_fn(|r| [x[r].q[0].as_ptr().cast(), x[r].q[1].as_ptr().cast()]);
    let ss: [[*const i32; 2]; R] = std::array::from_fn(|r| [x[r].s[0].as_ptr().cast(), x[r].s[1].as_ptr().cast()]);
    let ds: [[*const f32; 2]; R] = std::array::from_fn(|r| [x[r].d[0].as_ptr(), x[r].d[1].as_ptr()]);
    let (zero, three) = (_mm512_setzero_si512(), _mm512_set1_epi8(3));
    // plane k's 16 lanes of 4: values 32 k .. of the first half, 128 + 32 k .. of the second; a scale 16 values
    let at = _mm512_set_epi32(9, 9, 9, 9, 8, 8, 8, 8, 1, 1, 1, 1, 0, 0, 0, 0);
    let at: [__m512i; 4] = std::array::from_fn(|k| _mm512_add_epi32(at, _mm512_set1_epi32(2 * k as i32)));
    for i in 0..n {
        let row = w.add(i * rb);
        let mut acc = [_mm512_setzero_ps(); R];
        for b in 0..nb {
            let p = row.add(84 * b);
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(1088).cast());
            let s = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.cast()));
            let (sc, mins) = (_mm512_and_si512(s, _mm512_set1_epi32(15)), _mm512_srli_epi32::<4>(s));
            let q = z(p.add(16));
            let w = [
                _mm512_and_si512(q, three),
                _mm512_and_si512(_mm512_srli_epi16::<2>(q), three),
                _mm512_and_si512(_mm512_srli_epi16::<4>(q), three),
                _mm512_and_si512(_mm512_srli_epi16::<6>(q), three),
            ];
            let ls: [__m512i; 4] = std::array::from_fn(|k| _mm512_permutexvar_epi32(at[k], sc));
            let (d, m) = (half(p.add(80).cast::<u16>().read_unaligned()), half(p.add(82).cast::<u16>().read_unaligned()));
            for r in 0..R {
                for k in 0..2 {
                    let dx = *ds[r][k].add(b);
                    if k == 0 || dx != 0.0 {
                        let mut v = zero;
                        for c in 0..4 {
                            let t = _mm512_dpbusd_epi32(zero, w[c], _mm512_load_si512(qs[r][k].add(64 * (4 * b + c)).cast()));
                            v = _mm512_dpwssd_epi32(v, t, ls[c]);
                        }
                        acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), _mm512_set1_ps(d * dx), acc[r]);
                        // (a sum of 16 bytes fits 16 bits)
                        let v = _mm512_madd_epi16(_mm512_load_si512(ss[r][k].add(64 * b).cast()), mins);
                        acc[r] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(v), _mm512_set1_ps(m * dx), acc[r]);
                    }
                }
            }
        }
        for r in 0..R {
            *out[r].add(i) = hsum(acc[r]);
        }
    }
}

/// IQ1_M's ternary codebook times 8, plus UP1: with the block's delta (+-1/8) as +-1 a weight is an unsigned byte
pub(super) static GRID8: A64<[u64; 2048]> = {
    let mut t = [0u64; 2048];
    let mut i = 0;
    while i < 2048 {
        let mut j = 0;
        while j < 8 {
            let v = ((IQ1S_GRID[i] >> (8 * j)) & 0xff) as u8 as i8;
            t[i] |= ((v as i32 * 8 + UP1) as u8 as u64) << (8 * j);
            j += 1;
        }
        i += 1;
    }
    A64(t)
};

/// bit offsets of the 16 3-bit scales in IQ1_M's 4 words of 4 (moved up by one: a scale n stands for 2n + 1)
pub(super) static SCALE3: A64<[u8; 64]> = A64({
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = 16 * (i as u8 >> 2 & 3) + 3 * (i as u8 & 3);
        i += 1;
    }
    t
});

/// a vector's bytes taken from entry c * (64 / of) + (its place / of) of `step`-byte entries, their byte `at`
const fn spread(of: usize, step: usize, at: usize) -> A64<[[u8; 64]; 4]> {
    let mut t = [[0u8; 64]; 4];
    let mut c = 0;
    while c < 4 {
        let mut i = 0;
        while i < 64 {
            t[c][i] = (((c * 64 + i) / of * step + at) & 63) as u8;
            i += 1;
        }
        c += 1;
    }
    A64(t)
}
/// each group of 8: the high byte of its 16-bit entry
static GROUP: A64<[[u8; 64]; 4]> = spread(8, 2, 1);
/// each 4 (a lane): the byte of its 16
pub(super) static FIRST16: A64<[[u8; 64]; 4]> = spread(16, 1, 0);

/// An IQ1_M block's 32 nibbles (3 high index bits, the delta's sign), each in bits 8-11 of 16
#[inline(always)]
pub(super) unsafe fn iq1m_nibbles(p: *const u8) -> __m512i {
    let h = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(32).cast()));
    _mm512_or_si512(_mm512_slli_epi32::<8>(h), _mm512_slli_epi32::<20>(h))
}

/// out[r][i] = row i of the IQ1_M matrix at w . activation row r. A block: 32 low bytes of codebook indices, 16 bytes of a
/// nibble a group of 8 (3 high bits, the delta's sign), 4 words of 4 x 3-bit scales a 16 whose top nibbles are the half
/// scale. A row's codebook entries are looked up first, all of them (a vector put together from 8 entries just stored would
/// wait for the stores); then a vector of 64 weights in order meets 64 activation bytes, a lane's 4 sharing a scale, which
/// multiplies the lane's exact sum (it fits 16 bits: 4 x 18 x 127)
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn iq1m_rows<const R: usize>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    let (np, full) = (cols.div_ceil(512), cols / 512);
    assert!(np <= 16, "rows of up to 8192 values");
    let mut tail = [0u8; 112];
    let qs: [[*const u8; 2]; R] = std::array::from_fn(|r| [x[r].q[0].as_ptr().cast(), x[r].q[1].as_ptr().cast()]);
    let ss: [[*const i32; 2]; R] = std::array::from_fn(|r| [x[r].s[0].as_ptr().cast(), x[r].s[1].as_ptr().cast()]);
    let ds: [[*const f32; 2]; R] = std::array::from_fn(|r| [x[r].d[0].as_ptr(), x[r].d[1].as_ptr()]);
    let (one, low) = (_mm512_set1_epi8(1), _mm512_set1_epi32(0xff));
    let (scale3, group, first16) = (z(SCALE3.0.as_ptr()), GROUP.0.map(|v| z(v.as_ptr())), FIRST16.0.map(|v| z(v.as_ptr())));
    let mut grid = A64([[0u64; 64]; 16]);
    for i in 0..n {
        let row = w.add(i * rb);
        if np > full {
            std::ptr::copy_nonoverlapping(row.add(full * 112), tail.as_mut_ptr(), 56);
        }
        let at = |p: usize| if p < full { row.add(p * 112) } else { tail.as_ptr() };
        for p in 0..np {
            let b = at(p);
            let mut t = A64([[0u64; 8]; 2]);
            for h in 0..2 {
                let q = b.add(56 * h);
                let idx = _mm512_ternarylogic_epi64::<0xF8>(_mm512_cvtepu8_epi16(_mm256_loadu_si256(q.cast())), iq1m_nibbles(q), _mm512_set1_epi16(0x700));
                _mm512_store_si512(t.0[h].as_mut_ptr().cast(), idx);
            }
            let t: *const u64 = t.0.as_ptr().cast();
            let o = grid.0[p].as_mut_ptr();
            for k in 0..16 {
                // (volatile: else the compiler takes the indices out of the vectors and puts the entries together in others, on
                // the ports the products need)
                let v = t.add(k).read_volatile();
                for e in 0..4 {
                    o.add(4 * k + e).write_volatile(*GRID8.0.as_ptr().add((v >> (16 * e)) as usize & 0xffff));
                }
            }
        }
        let mut acc = [_mm512_setzero_ps(); R];
        for p in 0..np {
            let b = at(p);
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1088).cast());
            let mut u = [_mm512_setzero_si512(); 8];
            let mut ls = [_mm512_setzero_si512(); 8];
            let mut d = [0f32; 2];
            for h in 0..2 {
                let q = b.add(56 * h);
                // +1 or -1 in the high byte of each group's 16 bits
                let delta = _mm512_or_si512(_mm512_srai_epi16::<15>(_mm512_slli_epi16::<4>(iq1m_nibbles(q))), one);
                let sc = q.add(48).cast::<u64>().read_unaligned();
                d[h] = half(_pext_u64(sc, 0xf000_f000_f000_f000) as u16) * 0.125;
                let l = _mm512_multishift_epi64_epi8(scale3, _mm512_set1_epi64((sc << 1) as i64));
                let l = _mm512_ternarylogic_epi64::<0xF8>(one, l, _mm512_set1_epi8(0xe));
                for c in 0..4 {
                    let dl = _mm512_permutexvar_epi8(group[c], delta);
                    u[4 * h + c] = _mm512_add_epi8(_mm512_load_si512(grid.0[p].as_ptr().add(32 * h + 8 * c).cast()), dl);
                    ls[4 * h + c] = _mm512_and_si512(_mm512_permutexvar_epi8(first16[c], l), low);
                }
            }
            let two = _mm512_mask_broadcastss_ps(_mm512_set1_ps(d[0]), 0xff00, _mm_set_ss(d[1]));
            for r in 0..R {
                for k in 0..2 {
                    let (d0, d1) = (*ds[r][k].add(2 * p), *ds[r][k].add(2 * p + 1));
                    if k == 0 || d0 != 0.0 || d1 != 0.0 {
                        // a block's 4 vectors' scaled lane sums, then the two blocks side by side (block 0 in lanes 0-7)
                        let mut blk = [_mm512_setzero_si512(); 2];
                        for (j, u) in u.iter().enumerate() {
                            let v = _mm512_dpbusd_epi32(_mm512_load_si512(ss[r][k].add(128 * p + 16 * j).cast()), *u, _mm512_load_si512(qs[r][k].add(512 * p + 64 * j).cast()));
                            blk[j / 4] = _mm512_add_epi32(blk[j / 4], _mm512_madd_epi16(v, ls[j]));
                        }
                        // (lanes 0-7 hold block 0's halves summed, 8-15 block 1's: the float scales a block)
                        let lo = _mm512_add_epi32(blk[0], _mm512_shuffle_i64x2::<0x4E>(blk[0], blk[0]));
                        let hi = _mm512_add_epi32(blk[1], _mm512_shuffle_i64x2::<0x4E>(blk[1], blk[1]));
                        let both = _mm512_mask_blend_epi64(0xf0, lo, hi);
                        acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(both), _mm512_mul_ps(two, _mm512_mask_broadcastss_ps(_mm512_set1_ps(d0), 0xff00, _mm_set_ss(d1))), acc[r]);
                    }
                }
            }
        }
        for r in 0..R {
            *out[r].add(i) = hsum(acc[r]);
        }
    }
}

pub(super) type Rows = unsafe fn(*const u8, usize, usize, usize, &[&Act], &[*mut f32]);

/// The product of `r` (1 to 8) activation rows with a matrix of `ty`
pub fn kernel(ty: i32, r: usize) -> Option<Rows> {
    macro_rules! pick {
        ($f:ident) => {
            match r {
                1 => $f::<1>,
                2 => $f::<2>,
                3 => $f::<3>,
                4 => $f::<4>,
                5 => $f::<5>,
                6 => $f::<6>,
                7 => $f::<7>,
                8 => $f::<8>,
                _ => return None,
            }
        };
    }
    Some(match ty {
        IQ2_XXS => pick!(iq2xxs_rows),
        IQ2_XS => pick!(iq2xs_rows),
        IQ1_M => pick!(iq1m_rows),
        MXFP4 => pick!(mxfp4_rows),
        Q2_K => pick!(q2k_rows),
        _ => return None,
    })
}
