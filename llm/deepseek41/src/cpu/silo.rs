//! The CPU kernels tuned for this model (its silo, as kernels/llm/deepseek41/silo is for the card's): each starts as a copy
//! of the plain kernel in x86.rs, which stays the reference, and gives the same bits. Taken with NS_DS41_CPU_SILO=1
//! (NS_SILO=0 keeps the plain ones).
//!
//! IQ1_M: the block's delta (+-1 a group of 8) folded into the codebook. The plain kernel looks a group's 8 weights up
//! from its 11-bit index, then adds the delta's +-1 to every byte with two permutes a vector; here the index takes the
//! delta's sign as a 12th bit (mask 0xf00, not 0x700) and the 4096-entry table holds 8 * v + UP1 + delta already.

use super::x86::{half, hsum, iq1m_nibbles, z, Rows, A64, FIRST16, GRID8, SCALE3};
use super::{blocks::IQ1_M, Act};
use std::arch::x86_64::*;

/// IQ1_M's codebook times 8 plus UP1, plus the delta: entry i | 2048 with -1 a byte, entry i with +1
pub(super) static GRID8D: A64<[u64; 4096]> = {
    let mut t = [0u64; 4096];
    let mut i = 0;
    while i < 4096 {
        let (e, d) = (GRID8.0[i & 2047], if i & 2048 != 0 { 0xffu8 } else { 1u8 });
        let mut j = 0;
        while j < 8 {
            let b = ((e >> (8 * j)) & 0xff) as u8;
            t[i] |= (b.wrapping_add(d) as u64) << (8 * j);
            j += 1;
        }
        i += 1;
    }
    A64(t)
};

/// NS_DS41_CPU_SILO=1 (and not NS_SILO=0): the kernels here for what they cover
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_CPU_SILO").as_deref() == Ok("1") && std::env::var("NS_SILO").as_deref() != Ok("0"))
}

/// x86::iq1m_rows with the delta in the table (see the module's text); everything else as there
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,gfni,f16c,fma,bmi2")]
unsafe fn iq1m_rows<const R: usize>(w: *const u8, rb: usize, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    let (np, full) = (cols.div_ceil(512), cols / 512);
    assert!(np <= 16, "rows of up to 8192 values");
    let mut tail = [0u8; 112];
    let qs: [[*const u8; 2]; R] = std::array::from_fn(|r| [x[r].q[0].as_ptr().cast(), x[r].q[1].as_ptr().cast()]);
    let ss: [[*const i32; 2]; R] = std::array::from_fn(|r| [x[r].s[0].as_ptr().cast(), x[r].s[1].as_ptr().cast()]);
    let ds: [[*const f32; 2]; R] = std::array::from_fn(|r| [x[r].d[0].as_ptr(), x[r].d[1].as_ptr()]);
    let (one, low) = (_mm512_set1_epi8(1), _mm512_set1_epi32(0xff));
    let (scale3, first16) = (z(SCALE3.0.as_ptr()), FIRST16.0.map(|v| z(v.as_ptr())));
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
                // (the 3 high index bits and the delta's sign: 12 bits)
                let idx = _mm512_ternarylogic_epi64::<0xF8>(_mm512_cvtepu8_epi16(_mm256_loadu_si256(q.cast())), iq1m_nibbles(q), _mm512_set1_epi16(0xf00));
                _mm512_store_si512(t.0[h].as_mut_ptr().cast(), idx);
            }
            let t: *const u64 = t.0.as_ptr().cast();
            let o = grid.0[p].as_mut_ptr();
            for k in 0..16 {
                // (volatile: as in x86.rs)
                let v = t.add(k).read_volatile();
                for e in 0..4 {
                    o.add(4 * k + e).write_volatile(*GRID8D.0.as_ptr().add((v >> (16 * e)) as usize & 0xffff));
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
                let sc = q.add(48).cast::<u64>().read_unaligned();
                d[h] = half(_pext_u64(sc, 0xf000_f000_f000_f000) as u16) * 0.125;
                let l = _mm512_multishift_epi64_epi8(scale3, _mm512_set1_epi64((sc << 1) as i64));
                let l = _mm512_ternarylogic_epi64::<0xF8>(one, l, _mm512_set1_epi8(0xe));
                for c in 0..4 {
                    u[4 * h + c] = _mm512_load_si512(grid.0[p].as_ptr().add(32 * h + 8 * c).cast());
                    ls[4 * h + c] = _mm512_and_si512(_mm512_permutexvar_epi8(first16[c], l), low);
                }
            }
            let two = _mm512_mask_broadcastss_ps(_mm512_set1_ps(d[0]), 0xff00, _mm_set_ss(d[1]));
            for r in 0..R {
                for k in 0..2 {
                    let (d0, d1) = (*ds[r][k].add(2 * p), *ds[r][k].add(2 * p + 1));
                    if k == 0 || d0 != 0.0 || d1 != 0.0 {
                        let mut blk = [_mm512_setzero_si512(); 2];
                        for (j, u) in u.iter().enumerate() {
                            let v = _mm512_dpbusd_epi32(_mm512_load_si512(ss[r][k].add(128 * p + 16 * j).cast()), *u, _mm512_load_si512(qs[r][k].add(512 * p + 64 * j).cast()));
                            blk[j / 4] = _mm512_add_epi32(blk[j / 4], _mm512_madd_epi16(v, ls[j]));
                        }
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

/// The silo's product of `r` (1 to 8) activation rows with a matrix of `ty`, where it has one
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
    match ty {
        IQ1_M => Some(pick!(iq1m_rows)),
        _ => None,
    }
}
