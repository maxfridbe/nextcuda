//! The expert products on AVX-512 (F, BW, VL, VNNI, VBMI, and GFNI): IQ2_XXS, IQ2_XS and IQ2_S matrices in the GGUF's own layout
//! against 1 to 8 activation rows at once. The weights are decoded to unsigned bytes once and multiplied with every row
//! (`vpdpbusd`, the activation the signed side), so the rows share the read from memory and the decoding. Integer sums a
//! block are exact; blocks are added in float32 lanes, a row's bits the same whatever its neighbours.
//!
//! IQ2_XXS and IQ2_XS as deepseek41 has them (llm/deepseek41/src/cpu/x86.rs: the codebooks read from in-register tables, after the
//! Ergo engine); IQ2_S's this engine's on the same plan.

use super::blocks::{IQ2_S, IQ2_XS, IQ2_XXS};
use super::grids::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID};
use super::{Act, UP};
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

/// IQ2_S's 1024 entries, two bits a value (the magnitudes' codes 0 / 1 / 2): table 0 has values 0 to 3 of every entry, table 1 values 4 to 7
static CODES3: A64<[[u8; 1024]; 2]> = {
    let mut t = [[0u8; 1024]; 2];
    let mut i = 0;
    while i < 1024 {
        let mut j = 0;
        while j < 8 {
            let c = match (IQ2S_GRID[i] >> (8 * j)) as u8 {
                8 => 0u8,
                25 => 1,
                _ => 2,
            };
            t[j / 4][i] |= c << (2 * (j % 4));
            j += 1;
        }
        i += 1;
    }
    A64(t)
};

/// Maps over GF(2) of a byte: bits 2 k and 2 k + 1 to bits 0 and 1 (a value's code out of CODES3), and bit j to bit 2 (its sign). (The
/// matrix's byte 7 - i gives output bit i.)
static CODE_OF: [i64; 4] = {
    let mut t = [0i64; 4];
    let mut k = 0;
    while k < 4 {
        t[k] = (((1u64 << (2 * k)) << 56) | ((2u64 << (2 * k)) << 48)) as i64;
        k += 1;
    }
    t
};
static SIGN_OF: [i64; 8] = {
    let mut t = [0i64; 8];
    let mut j = 0;
    while j < 8 {
        t[j] = ((1u64 << j) << 40) as i64;
        j += 1;
    }
    t
};

/// a pair's 16 bytes of high index bits, each at its piece's 4 places; and the two bits of it that are each place's
static QUAD: A64<[u8; 64]> = A64({
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = i as u8 / 4;
        i += 1;
    }
    t
});

/// A byte of 64 entries of a table of 1024, the entries' bits 0-7 in idx, 8 and 9 as masks (7 as one too)
#[inline(always)]
unsafe fn look<const K: usize>(t: &[[__m512i; 16]; 2], idx: __m512i, b7: u64, b8: u64, b9: u64) -> __m512i {
    let t = &t[K];
    let q = |i: usize| _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(t[i], idx, t[i + 1]), b7, _mm512_permutex2var_epi8(t[i + 2], idx, t[i + 3]));
    let lo = _mm512_mask_mov_epi8(q(0), b8, q(4));
    let hi = _mm512_mask_mov_epi8(q(8), b8, q(12));
    _mm512_mask_mov_epi8(lo, b9, hi)
}

/// The same for IQ2_S: 64 entries a pair of blocks (8 low bits in a byte, 2 high ones in a shared byte), their 8 signs a byte, and a 4-bit scale
/// a 16 values as IQ2_XS has. The 1024 entries as two bits a value, so that two look-ups in 16 tables answer for all 8 values
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn iq2s_rows<const R: usize>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    // (an odd number of blocks: the last pair from a copy whose second block is 0)
    let (np, full) = (cols.div_ceil(512), cols / 512);
    let mut tail = [0u8; 164];
    let qs: [[*const u8; 2]; R] = std::array::from_fn(|r| [x[r].q[0].as_ptr().cast(), x[r].q[1].as_ptr().cast()]);
    let ss: [[*const i32; 2]; R] = std::array::from_fn(|r| [x[r].s[0].as_ptr().cast(), x[r].s[1].as_ptr().cast()]);
    let ds: [[*const f32; 2]; R] = std::array::from_fn(|r| [x[r].d[0].as_ptr(), x[r].d[1].as_ptr()]);
    let t = CODES3.0.as_ptr().cast::<u8>();
    let code: [[__m512i; 16]; 2] = std::array::from_fn(|k| std::array::from_fn(|q| z(t.add(1024 * k + 64 * q))));
    let pick: [__m512i; 4] = std::array::from_fn(|k| _mm512_set1_epi64(CODE_OF[k]));
    let sign: [__m512i; 8] = std::array::from_fn(|j| _mm512_set1_epi64(SIGN_OF[j]));
    let (values, small, quad) = (z(VALUES.0.as_ptr()), _mm512_load_ps(SMALL.0.as_ptr()), z(QUAD.0.as_ptr()));
    // of each piece's byte of high bits: entry l's bit 8 is bit 2 l, its bit 9 bit 2 l + 1
    let (bit8, bit9) = (_mm512_set1_epi32(0x4010_0401), _mm512_set1_epi32(0x8020_0802u32 as i32));
    let two = |a: f32, b: f32| _mm512_mask_broadcastss_ps(_mm512_set1_ps(a), 0xff00, _mm_set_ss(b));
    let both = |a: *const u8, b: *const u8| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_loadu_si256(a.cast())), _mm256_loadu_si256(b.cast()));
    let (first, second) = (0x3333_3333_3333_3333u64, 0xcccc_cccc_cccc_cccc_u64);
    for i in 0..n {
        let row = w.add(i * rb);
        if np > full {
            std::ptr::copy_nonoverlapping(row.add(full * 164), tail.as_mut_ptr(), 82);
        }
        let mut acc = [_mm512_setzero_ps(); R];
        for p in 0..np {
            let b = if p < full { row.add(p * 164) } else { tail.as_ptr() };
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1088).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1152).cast());
            let (idx, sg) = (both(b.add(2), b.add(84)), both(b.add(34), b.add(116)));
            let qh = _mm512_permutexvar_epi8(quad, _mm512_castsi128_si512(_mm_unpacklo_epi64(_mm_loadl_epi64(b.add(66).cast()), _mm_loadl_epi64(b.add(148).cast()))));
            let (b7, b8, b9) = (_mm512_movepi8_mask(idx), _mm512_test_epi8_mask(qh, bit8), _mm512_test_epi8_mask(qh, bit9));
            let c = [look::<0>(&code, idx, b7, b8, b9), look::<1>(&code, idx, b7, b8, b9)];
            let u: [__m512i; 8] = std::array::from_fn(|j| {
                let v = _mm512_or_si512(_mm512_gf2p8affine_epi64_epi8::<0>(c[j / 4], pick[j % 4]), _mm512_gf2p8affine_epi64_epi8::<0>(sg, sign[j]));
                _mm512_shuffle_epi8(values, v)
            });
            let d = two(half(b.cast::<u16>().read_unaligned()), half(b.add(82).cast::<u16>().read_unaligned()));
            let sc = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(_mm_loadl_epi64(b.add(74).cast()), _mm_loadl_epi64(b.add(156).cast())));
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
        IQ2_S => pick!(iq2s_rows),
        _ => return None,
    })
}
