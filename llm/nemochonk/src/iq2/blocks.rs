//! The GGUF blocks of the routed experts, read one value at a time: the plain definitions the vector products (x86.rs)
//! and the GPU kernels are checked against. Slow on purpose. (glm5next's, with IQ2_XS and IQ1_M after ggml-quants.c's
//! dequantize_row_iq2_xs / _iq1_m, the same float operations in the same order.)

use super::grids::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID};

pub const Q2_K: i32 = 10;
pub const IQ2_XXS: i32 = 16;
pub const IQ2_XS: i32 = 17;
pub const IQ1_M: i32 = 29;
pub const MXFP4: i32 = 39;

/// MXFP4's values, twice those of E2M1 (the scale is halved for it)
pub const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Half an E8M0 scale, 2^(e - 128) (ggml's ggml_e8m0_to_fp32_half)
pub fn e8m0_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000 << e } else { ((e as u32) - 1) << 23 })
}

/// Bytes a block of 256 values
pub fn block(ty: i32) -> Option<usize> {
    Some(match ty {
        Q2_K => 84,
        IQ2_XXS => 66,
        IQ2_XS => 74,
        IQ1_M => 56,
        // (8 blocks of 32, a scale byte and 16 bytes of nibbles each)
        MXFP4 => 136,
        _ => return None,
    })
}

/// The bytes of n values of `ty` (n whole blocks)
pub fn row_bytes(ty: i32, n: usize) -> usize {
    let b = block(ty).expect("a type with a product here");
    assert!(n.is_multiple_of(256));
    n / 256 * b
}

pub fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

/// A finite half's value
pub fn half(h: u16) -> f32 {
    let v = f32::from_bits(((h & 0x7fff) as u32) << 13) * f32::from_bits(0x7780_0000);
    f32::from_bits(v.to_bits() | ((h & 0x8000) as u32) << 16)
}

/// The values of whole blocks of `ty`
pub fn dequant(ty: i32, src: &[u8], out: &mut [f32]) {
    assert_eq!(src.len(), row_bytes(ty, out.len()));
    match ty {
        Q2_K => {
            // 16 bytes of (scale, min) nibbles a 16 values, 64 bytes of two-bit values, the block's half scale and min
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(84)) {
                let (d, m) = (half(u16_at(b, 80)), half(u16_at(b, 82)));
                for (j, v) in o.iter_mut().enumerate() {
                    // 128 at a time: 32 bytes hold four planes of 32 values
                    let (n, k, l) = (j / 128, j % 128 / 32, j % 32);
                    let (q, s) = (b[16 + 32 * n + l] >> (2 * k) & 3, b[j / 16]);
                    *v = d * (s & 15) as f32 * q as f32 - m * (s >> 4) as f32;
                }
            }
        }
        IQ2_XXS => {
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(66)) {
                let d = half(u16_at(b, 0));
                for (j, v) in o.iter_mut().enumerate() {
                    let (s, g) = (j / 32, j % 32 / 8);
                    let aux = u16_at(b, 6 + 8 * s) as u32 | (u16_at(b, 8 + 8 * s) as u32) << 16;
                    // 7 sign bits a group of 8, the eighth making their count even
                    let k = aux >> (7 * g) & 127;
                    let neg = (k | (k.count_ones() & 1) << 7) >> (j % 8) & 1 == 1;
                    let w = (IQ2XXS_GRID[b[2 + 8 * s + g] as usize] >> (8 * (j % 8))) as u8 as f32;
                    *v = d * (0.5 + (aux >> 28) as f32) * 0.25 * if neg { -w } else { w };
                }
            }
        }
        IQ2_XS => {
            // a half scale, 32 words of (9-bit codebook entry, 7 sign bits), 8 bytes of two 4-bit scales a 32
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(74)) {
                let d = half(u16_at(b, 0));
                for (j, v) in o.iter_mut().enumerate() {
                    let (s, l) = (j / 32, j % 32 / 8);
                    let q = u16_at(b, 2 + 2 * (4 * s + l)) as u32;
                    let sc = (b[66 + s] >> (4 * (l / 2)) & 15) as f32;
                    let db = d * (0.5 + sc) * 0.25;
                    let k = q >> 9;
                    let neg = (k | (k.count_ones() & 1) << 7) >> (j % 8) & 1 == 1;
                    let w = (IQ2XS_GRID[(q & 511) as usize] >> (8 * (j % 8))) as u8 as f32;
                    *v = db * w * if neg { -1.0 } else { 1.0 };
                }
            }
        }
        IQ1_M => {
            // 32 bytes of codebook entries' low 8 bits, 16 of (3 high bits and a delta sign) a two entries, 8 of 3-bit scales a
            // 16 whose top nibbles make the half scale
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(56)) {
                let sc = |i: usize| u16_at(b, 48 + 2 * i);
                let d = half((sc(0) >> 12) | ((sc(1) >> 8) & 0x00f0) | ((sc(2) >> 4) & 0x0f00) | (sc(3) & 0xf000));
                for (j, v) in o.iter_mut().enumerate() {
                    let (ib, l) = (j / 32, j % 32 / 8);
                    let s = sc(ib / 2) >> (6 * (ib % 2) + 3 * (l / 2)) & 7;
                    let dl = d * (2 * s + 1) as f32;
                    let qh = b[32 + 2 * ib + l / 2];
                    let idx = b[4 * ib + l] as usize | ((qh as usize) << (if l % 2 == 0 { 8 } else { 4 }) & 0x700);
                    let delta = if qh & (if l % 2 == 0 { 0x08 } else { 0x80 }) != 0 { -0.125f32 } else { 0.125 };
                    let g = (IQ1S_GRID[idx] >> (8 * (j % 8))) as u8 as i8;
                    *v = dl * (g as f32 + delta);
                }
            }
        }
        MXFP4 => {
            // value j of a block of 32: the low nibble of byte j, j - 16's high
            for (o, b) in out.chunks_exact_mut(32).zip(src.chunks_exact(17)) {
                let d = e8m0_half(b[0]);
                for (j, v) in o.iter_mut().enumerate() {
                    *v = FP4[(b[1 + j % 16] >> (4 * (j / 16)) & 15) as usize] as f32 * d;
                }
            }
        }
        _ => unreachable!(),
    }
}
