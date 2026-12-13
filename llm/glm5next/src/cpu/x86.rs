//! The expert products on AVX-512 (F, BW, VL, VNNI, VBMI, and GFNI): IQ2_XXS and Q2_K matrices in the GGUF's own layout
//! against 1 to 8 activation rows at once. The weights are decoded to unsigned bytes once and multiplied with every row
//! (`vpdpbusd`, the activation the signed side), so the rows share the read from memory and the decoding. Integer sums a
//! block are exact; blocks are added in float32 lanes, a row's bits the same whatever its neighbours.
//!
//! The IQ2_XXS decoding is the Ergo engine's (llm/ergo/src/cpu/x86.rs): magnitudes from in-register tables (256 entries of
//! 8 two-bit codes), as gathers are slow on this CPU family.

use super::blocks::{IQ2_XXS, Q2_K};
use super::grids::IQ2XXS_GRID;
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
struct A64<T>(T);

/// IQ2_XXS's codebook as two-bit codes of the magnitudes 8 / 25 / 43 (0 / 1 / 2): values 0-3 of every entry, then 4-7
static CODES: A64<[[u8; 256]; 2]> = {
    let mut t = [[0u8; 256]; 2];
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
            t[j / 4][i] |= c << (2 * (j % 4));
            j += 1;
        }
        i += 1;
    }
    A64(t)
};

const fn bytes64(f: [u8; 64]) -> A64<[u8; 64]> {
    A64(f)
}

/// 64 entries of mag[i & 3]: `vpermb` reads an index's low 6 bits, so the codes above the wanted one need no mask
static MAGS: A64<[u8; 64]> = bytes64({
    let m = [8u8, 25, 43, 0];
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = m[i & 3];
        i += 1;
    }
    t
});

/// bit offsets 0, 2 .. 14 of each 8 bytes
static SHIFTS: A64<[u8; 64]> = bytes64({
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = 2 * (i as u8 & 7);
        i += 1;
    }
    t
});

/// for each 8 of the 64 groups: the group's two code bytes (first table's, second table's) all over its 8 bytes
static SPREAD: A64<[[u8; 64]; 8]> = {
    let mut t = [[0u8; 64]; 8];
    let mut c = 0;
    while c < 8 {
        let mut i = 0;
        while i < 64 {
            t[c][i] = (8 * c + i / 8) as u8 | ((i as u8 & 1) << 6);
            i += 1;
        }
        c += 1;
    }
    A64(t)
};

/// a vector's bytes taken from entry c * (64 / of) + (its place / of) of `step`-byte entries, their byte `at`
const fn spread(of: usize, step: usize, at: usize) -> A64<[[u8; 64]; 8]> {
    let mut t = [[0u8; 64]; 8];
    let mut c = 0;
    while c < 8 {
        let mut i = 0;
        while i < 64 {
            t[c][i] = (((c * 64 + i) / of * step + at) & 63) as u8;
            i += 1;
        }
        c += 1;
    }
    A64(t)
}
/// each 32: the low byte of its 32-bit entry
static DWORD: A64<[[u8; 64]; 8]> = spread(32, 4, 0);

/// bit offsets of the four 7-bit sign codes in each word of 32
static SIGN7: A64<[u8; 64]> = bytes64({
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = 7 * (i as u8 & 3) + 32 * ((i as u8 >> 2) & 1);
        i += 1;
    }
    t
});

// (The helpers below carry no target features of their own: they are always inlined into `rows`, which has them.)

/// Two IQ2_XXS blocks decoded: 8 vectors of 64 weights + UP (unsigned bytes), each lane of 4 weights' small scale, the
/// blocks' float scales
struct Pair {
    w: [__m512i; 8],
    ls: [__m512i; 8],
    d: [f32; 2],
}

#[inline(always)]
unsafe fn half(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[inline(always)]
unsafe fn z(p: *const u8) -> __m512i {
    _mm512_loadu_si512(p.cast())
}

#[inline(always)]
unsafe fn iq2xxs(b: *const u8, o: &mut Pair) {
    o.d = [half(b.cast::<u16>().read_unaligned()) * 0.125, half(b.add(66).cast::<u16>().read_unaligned()) * 0.125];
    // 8 pieces of (4 index bytes, a word of 4 x 7 sign bits and a 4-bit scale) a block
    let (a, c) = (z(b.add(2)), z(b.add(68)));
    let ev = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    let idx = _mm512_permutex2var_epi32(a, ev, c);
    let aux = _mm512_permutex2var_epi32(a, _mm512_or_si512(ev, _mm512_set1_epi32(1)), c);
    let hi = _mm512_movepi8_mask(idx);
    let t = CODES.0.as_ptr().cast::<u8>();
    let look = |t: *const u8| {
        let l = _mm512_permutex2var_epi8(z(t), idx, z(t.add(64)));
        let h = _mm512_permutex2var_epi8(z(t.add(128)), idx, z(t.add(192)));
        _mm512_mask_blend_epi8(hi, l, h)
    };
    let (c0, c1) = (look(t), look(t.add(256)));
    // the sign codes' eighth bit is the parity of the seven: an affine map over GF(2), bit 7 from all of bits 0-6
    let s = _mm512_multishift_epi64_epi8(z(SIGN7.0.as_ptr()), aux);
    // (the matrix's byte 7 - i gives output bit i)
    let s = _mm512_gf2p8affine_epi64_epi8::<0>(s, _mm512_set1_epi64(0x0102_0408_1020_407fu64 as i64));
    let mut sg = A64([0u64; 8]);
    _mm512_store_si512(sg.0.as_mut_ptr().cast(), s);
    let ls = _mm512_or_si512(_mm512_slli_epi32::<1>(_mm512_srli_epi32::<28>(aux)), _mm512_set1_epi32(1));
    let (mags, sh) = (z(MAGS.0.as_ptr()), z(SHIFTS.0.as_ptr()));
    let (zero, up) = (_mm512_setzero_si512(), _mm512_set1_epi8(UP as i8));
    for i in 0..8 {
        let codes = _mm512_permutex2var_epi8(c0, z(SPREAD.0[i].as_ptr()), c1);
        let m = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(sh, codes), mags);
        o.w[i] = _mm512_add_epi8(_mm512_mask_sub_epi8(m, sg.0[i], zero, m), up);
        o.ls[i] = _mm512_maskz_permutexvar_epi8(0x1111_1111_1111_1111, z(DWORD.0[i].as_ptr()), ls);
    }
}

/// out[r][i] = row i of the IQ2_XXS matrix at w . activation row r, for R rows of x and n rows of the matrix
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn iq2xxs_rows<const R: usize>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    let np = cols / 512;
    let qs: [[*const u8; 2]; R] = std::array::from_fn(|r| [x[r].q[0].as_ptr().cast(), x[r].q[1].as_ptr().cast()]);
    let ss: [[*const i32; 2]; R] = std::array::from_fn(|r| [x[r].s[0].as_ptr().cast(), x[r].s[1].as_ptr().cast()]);
    let ds: [[*const f32; 2]; R] = std::array::from_fn(|r| [x[r].d[0].as_ptr(), x[r].d[1].as_ptr()]);
    let zero = _mm512_setzero_si512();
    for i in 0..n {
        let row = w.add(i * rb);
        let mut acc = [_mm512_setzero_ps(); R];
        for p in 0..np {
            let b = row.add(p * 132);
            // the lines ahead: the matrix is read straight through
            _mm_prefetch::<_MM_HINT_T0>(b.add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.add(1088).cast());
            let mut o = Pair { w: [zero; 8], ls: [zero; 8], d: [0.0; 2] };
            iq2xxs(b, &mut o);
            for r in 0..R {
                for h in 0..2 {
                    // part k of the activation; what the weights have too much is taken back by its sums (a lane's 4
                    // products fit 16 bits: 4 x 43 x 127)
                    let sum = |k: usize| {
                        let mut v = zero;
                        for c in 0..4 {
                            let at = 8 * p + 4 * h + c;
                            let t = _mm512_load_si512(ss[r][k].add(16 * at).cast());
                            let t = _mm512_dpbusd_epi32(t, o.w[4 * h + c], _mm512_load_si512(qs[r][k].add(64 * at).cast()));
                            v = _mm512_dpwssd_epi32(v, t, o.ls[4 * h + c]);
                        }
                        _mm512_cvtepi32_ps(v)
                    };
                    for k in 0..2 {
                        // (the second part only where a block has one: the same for every row of the matrix, a branch
                        // the CPU learns)
                        let d = *ds[r][k].add(2 * p + h);
                        if k == 0 || d != 0.0 {
                            acc[r] = _mm512_fmadd_ps(sum(k), _mm512_set1_ps(o.d[h] * d), acc[r]);
                        }
                    }
                }
            }
        }
        for r in 0..R {
            *out[r].add(i) = _mm512_reduce_add_ps(acc[r]);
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
            _mm_prefetch::<_MM_HINT_T0>(p.add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(p.add(1088).cast());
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
            *out[r].add(i) = _mm512_reduce_add_ps(acc[r]);
        }
    }
}

type Rows = unsafe fn(*const u8, usize, usize, usize, &[&Act], &[*mut f32]);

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
        Q2_K => pick!(q2k_rows),
        _ => return None,
    })
}
