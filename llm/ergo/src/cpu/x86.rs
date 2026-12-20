//! The expert products on AVX-512 (F, BW, VL, VNNI, VBMI, and GFNI): IQ1_M, IQ2_XXS and IQ1_S matrices
//! in the GGUF's own layout against 1 to 8 activation rows at once.
//!
//! A pair of blocks (2 x 256 values) is decoded to int8 once and multiplied with every row: with the activation kept
//! as unsigned bytes a row costs one `vpdpbusd` and one multiply by the block's small scales per 64 values, so what
//! the rows share - the read from memory and the decoding - is paid once. Integer sums a block are exact; blocks are
//! added in float32 lanes. IQ2_XXS's magnitudes come from in-register tables (256 entries of 8 two-bit codes), the
//! ternary codebook's 2048 entries from 8 plain loads a vector: gathers are slow on this CPU family (the
//! microcode's fix for data sampling).

use super::blocks::{IQ1_M, IQ1_S, IQ2_XXS};
use super::grids::{IQ1S_GRID, IQ2XXS_GRID};
use super::Act;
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

/// The ternary codebook times 8: with the block's delta (+-1/8) as +-1 a weight is a small integer
static GRID8: A64<[u64; 2048]> = {
    let mut t = [0u64; 2048];
    let mut i = 0;
    while i < 2048 {
        let mut j = 0;
        while j < 8 {
            let v = ((IQ1S_GRID[i] >> (8 * j)) & 0xff) as u8 as i8;
            t[i] |= ((v * 8) as u8 as u64) << (8 * j);
            j += 1;
        }
        i += 1;
    }
    A64(t)
};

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

/// bit offsets of the 16 3-bit scales in IQ1_M's 4 words of 4 (moved up by one: a scale n stands for 2n + 1)
static SCALE3: A64<[u8; 64]> = bytes64({
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = 16 * (i as u8 >> 2 & 3) + 3 * (i as u8 & 3);
        i += 1;
    }
    t
});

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
/// each group of 8: the high byte of its 16-bit entry
static GROUP: A64<[[u8; 64]; 8]> = spread(8, 2, 1);
/// each 16: its byte
static FIRST16: A64<[[u8; 64]; 8]> = spread(16, 1, 0);
/// each 32: the high byte of its 16-bit entry
static WORD: A64<[[u8; 64]; 8]> = spread(32, 2, 1);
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

/// Two blocks decoded: 8 vectors of 64 int8 weights, each weight's small scale as a byte beside it, the blocks' float scales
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
    let zero = _mm512_setzero_si512();
    for i in 0..8 {
        let codes = _mm512_permutex2var_epi8(c0, z(SPREAD.0[i].as_ptr()), c1);
        let m = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(sh, codes), mags);
        o.w[i] = _mm512_mask_sub_epi8(m, sg.0[i], zero, m);
        o.ls[i] = _mm512_permutexvar_epi8(z(DWORD.0[i].as_ptr()), ls);
    }
}

/// A row's ternary entries, 512 values a pair of blocks, written one by one before the pass that multiplies them: a vector
/// put together from 8 entries costs 7 shuffles on the one port that does them, and one read just after its 8 stores
/// would wait for them
type Grids = A64<[[u64; 64]; 16]>;

/// The indices of two blocks of `bytes` bytes, as 16-bit values, to their entries
#[inline(always)]
unsafe fn grids(idx: [__m512i; 2], o: *mut u64) {
    let mut t = A64([[0u64; 8]; 2]);
    let t: *mut u64 = t.0.as_mut_ptr().cast();
    _mm512_store_si512(t.cast(), idx[0]);
    _mm512_store_si512(t.add(8).cast(), idx[1]);
    for i in 0..16 {
        // (volatile, here and below: else the compiler takes the indices out of the vectors and puts the entries
        // together in others, all on the ports the products need)
        let v = t.add(i).read_volatile();
        for k in 0..4 {
            o.add(4 * i + k).write_volatile(*GRID8.0.as_ptr().add((v >> (16 * k)) as usize & 0xffff));
        }
    }
}

#[inline(always)]
unsafe fn iq1m_grids(b: *const u8, o: *mut u64) {
    let v = |p: *const u8| {
        let h = nibbles(p);
        _mm512_ternarylogic_epi64::<0xF8>(_mm512_cvtepu8_epi16(_mm256_loadu_si256(p.cast())), h, _mm512_set1_epi16(0x700))
    };
    grids([v(b), v(b.add(56))], o);
}

/// An IQ1_M block's 32 nibbles (3 high index bits, the delta's sign), each in bits 8-11 of 16
#[inline(always)]
unsafe fn nibbles(p: *const u8) -> __m512i {
    let h = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(32).cast()));
    _mm512_or_si512(_mm512_slli_epi32::<8>(h), _mm512_slli_epi32::<20>(h))
}

#[inline(always)]
unsafe fn iq1s_grids(b: *const u8, o: *mut u64) {
    let v = |p: *const u8| {
        // (the wanted 3 bits are each 16's high byte, read at bit offsets 0, 3, 6, 9)
        let h = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0900_0600_0300_0000), _mm512_cvtepu16_epi64(_mm_loadu_si128(p.add(34).cast())));
        _mm512_ternarylogic_epi64::<0xF8>(_mm512_cvtepu8_epi16(_mm256_loadu_si256(p.add(2).cast())), h, _mm512_set1_epi16(0x700))
    };
    grids([v(b), v(b.add(50))], o);
}

#[inline(always)]
unsafe fn iq1m(b: *const u8, g: *const u64, o: &mut Pair) {
    // a block: 32 low bytes of grid indices, 16 bytes of a nibble a group (3 high bits, the delta's sign), 4 words of
    // 4 x 3-bit scales whose top nibbles are the block's half scale
    let one = _mm512_set1_epi8(1);
    for i in 0..2 {
        let p = b.add(56 * i);
        // +1 or -1 in the high byte of each group's 16 bits
        let neg = _mm512_srai_epi16::<15>(_mm512_slli_epi16::<4>(nibbles(p)));
        let delta = _mm512_or_si512(neg, one);
        let sc = p.add(48).cast::<u64>().read_unaligned();
        o.d[i] = half(_pext_u64(sc, 0xf000_f000_f000_f000) as u16) * 0.125;
        let ls = _mm512_multishift_epi64_epi8(z(SCALE3.0.as_ptr()), _mm512_set1_epi64((sc << 1) as i64));
        let ls = _mm512_ternarylogic_epi64::<0xF8>(one, ls, _mm512_set1_epi8(0xe));
        for c in 0..4 {
            let d = _mm512_permutexvar_epi8(z(GROUP.0[c].as_ptr()), delta);
            o.w[4 * i + c] = _mm512_add_epi8(_mm512_load_si512(g.add(32 * i + 8 * c).cast()), d);
            o.ls[4 * i + c] = _mm512_permutexvar_epi8(z(FIRST16.0[c].as_ptr()), ls);
        }
    }
}

#[inline(always)]
unsafe fn iq1s(b: *const u8, g: *const u64, o: &mut Pair) {
    // a block: the half scale, 32 low bytes of grid indices, 8 words a 32: 4 x 3 high bits, a 3-bit scale, the delta's sign
    let one = _mm512_set1_epi8(1);
    for i in 0..2 {
        let p = b.add(50 * i);
        o.d[i] = half(p.cast::<u16>().read_unaligned()) * 0.125;
        let q = _mm512_broadcast_i32x4(_mm_loadu_si128(p.add(34).cast()));
        let delta = _mm512_or_si512(_mm512_srai_epi16::<15>(q), one);
        let ls = _mm512_ternarylogic_epi64::<0xF8>(one, _mm512_srli_epi16::<11>(q), _mm512_set1_epi8(0xe));
        for c in 0..4 {
            let d = _mm512_permutexvar_epi8(z(WORD.0[c].as_ptr()), delta);
            o.w[4 * i + c] = _mm512_add_epi8(_mm512_load_si512(g.add(32 * i + 8 * c).cast()), d);
            o.ls[4 * i + c] = _mm512_permutexvar_epi8(_mm512_sub_epi8(z(WORD.0[c].as_ptr()), one), ls);
        }
    }
}

/// out[r][i] = row i of the matrix at w . activation row r, for R rows of x and n rows of the matrix
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn rows<const TY: i32, const R: usize, const BIAS: bool>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    let np = cols / 512;
    assert!(np <= 16, "rows of up to 8192 values");
    let bytes = rb / np;
    let qs: [*const u8; R] = std::array::from_fn(|r| x[r].qs.as_ptr().cast());
    let ds: [*const f32; R] = std::array::from_fn(|r| x[r].d.as_ptr());
    // the second parts (read only where a block's scale of them is not 0)
    let fs: [*const u8; R] = std::array::from_fn(|r| x[r].fine.as_ptr().cast());
    let fd: [*const f32; R] = std::array::from_fn(|r| x[r].fd.as_ptr());
    let zero = _mm512_setzero_si512();
    for i in 0..n {
        let row = w.add(i * rb);
        let mut acc = [_mm512_setzero_ps(); R];
        let mut g: std::mem::MaybeUninit<Grids> = std::mem::MaybeUninit::uninit();
        let g: *mut u64 = g.as_mut_ptr().cast();
        for p in 0..np {
            let b = row.add(p * bytes);
            match TY {
                IQ1_M => iq1m_grids(b, g.add(64 * p)),
                IQ1_S => iq1s_grids(b, g.add(64 * p)),
                _ => break,
            }
        }
        for p in 0..np {
            let b = row.add(p * bytes);
            // the rows' next page and the lines ahead: a row is 1 to 2 KB, the matrix read straight through
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1024).cast());
            _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1088).cast());
            let mut o = Pair { w: [zero; 8], ls: [zero; 8], d: [0.0; 2] };
            match TY {
                IQ2_XXS => iq2xxs(b, &mut o),
                IQ1_M => iq1m(b, g.add(64 * p), &mut o),
                IQ1_S => iq1s(b, g.add(64 * p), &mut o),
                _ => unreachable!(),
            }
            // a lane's sum of 4 products fits 16 bits (IQ1: 4 x 9 x 255; IQ2_XXS: 4 x 43 x 190, the bound the
            // unbiased activations are made for), so `vpmaddwd` multiplies it by its scale; a biased one under
            // IQ2_XXS does not fit and takes the 32-bit multiply
            let wide = TY == IQ2_XXS && BIAS;
            // a vector's scales as int32 lanes: a lane's 4 weights share one
            let lanes: [__m512i; 8] = std::array::from_fn(|k| _mm512_and_si512(o.ls[k], _mm512_set1_epi32(0xff)));
            let dot = |q: __m512i, k: usize| {
                let v = _mm512_dpbusd_epi32(zero, q, o.w[k]);
                if wide { _mm512_mullo_epi32(v, lanes[k]) } else { _mm512_madd_epi16(v, lanes[k]) }
            };
            // what the activations' 128 adds: 128 x the sum of scale x weight, the scales as the unsigned side
            let mut sb = [zero; 2];
            if BIAS {
                for (k, (ls, w)) in o.ls.iter().zip(&o.w).enumerate() {
                    sb[k / 4] = _mm512_dpbusd_epi32(sb[k / 4], *ls, *w);
                }
                sb = sb.map(|v| _mm512_slli_epi32::<7>(v));
            }
            for r in 0..R {
                for h in 0..2 {
                    let sum = |q: *const u8| {
                        let at = |c: usize| dot(z(q.wrapping_add(512 * p + 64 * (4 * h + c))), 4 * h + c);
                        let v = _mm512_add_epi32(_mm512_add_epi32(at(0), at(1)), _mm512_add_epi32(at(2), at(3)));
                        _mm512_cvtepi32_ps(if BIAS { _mm512_sub_epi32(v, sb[h]) } else { v })
                    };
                    acc[r] = _mm512_fmadd_ps(sum(qs[r]), _mm512_set1_ps(o.d[h] * *ds[r].add(2 * p + h)), acc[r]);
                    // (the same blocks for every row of the matrix: a branch the CPU learns)
                    let f = *fd[r].add(2 * p + h);
                    if f != 0.0 {
                        acc[r] = _mm512_fmadd_ps(sum(fs[r]), _mm512_set1_ps(o.d[h] * f), acc[r]);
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
pub fn kernel(ty: i32, r: usize, bias: bool) -> Option<Rows> {
    macro_rules! pick {
        ($ty:ident, $b:literal) => {
            match r {
                1 => rows::<$ty, 1, $b>,
                2 => rows::<$ty, 2, $b>,
                3 => rows::<$ty, 3, $b>,
                4 => rows::<$ty, 4, $b>,
                5 => rows::<$ty, 5, $b>,
                6 => rows::<$ty, 6, $b>,
                7 => rows::<$ty, 7, $b>,
                8 => rows::<$ty, 8, $b>,
                _ => return None,
            }
        };
    }
    Some(match (ty, bias) {
        (IQ1_M, true) => pick!(IQ1_M, true),
        (IQ1_M, false) => pick!(IQ1_M, false),
        (IQ1_S, true) => pick!(IQ1_S, true),
        (IQ1_S, false) => pick!(IQ1_S, false),
        (IQ2_XXS, true) => pick!(IQ2_XXS, true),
        (IQ2_XXS, false) => pick!(IQ2_XXS, false),
        _ => return None,
    })
}
