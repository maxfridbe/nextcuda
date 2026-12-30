//! The GGUF blocks of the routed experts, read one value at a time: the plain definitions the vector products (x86.rs)
//! and the GPU kernels are checked against. Slow on purpose. (deepseek41's, with IQ2_S after ggml-quants.c's dequantize_row_iq2_s,
//! the same float operations in the same order.)

use super::grids::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID};

pub const IQ2_XXS: i32 = 16;
pub const IQ2_XS: i32 = 17;
pub const IQ2_S: i32 = 22;

/// Bytes a block of 256 values
pub fn block(ty: i32) -> Option<usize> {
    Some(match ty {
        IQ2_XXS => 66,
        IQ2_XS => 74,
        IQ2_S => 82,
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
        IQ2_S => {
            // a half scale, 32 bytes of codebook entries' low 8 bits, 32 of signs (all 8), 8 of the entries' 2 high bits (4 a byte), 8 of two
            // 4-bit scales a 32
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(82)) {
                let d = half(u16_at(b, 0));
                for (j, v) in o.iter_mut().enumerate() {
                    let (s, l) = (j / 32, j % 32 / 8);
                    let q = b[2 + 4 * s + l] as usize | ((b[66 + s] as usize) << (8 - 2 * l) & 0x300);
                    let db = d * (0.5 + (b[74 + s] >> (4 * (l / 2)) & 15) as f32) * 0.25;
                    let neg = b[34 + 4 * s + l] >> (j % 8) & 1 == 1;
                    let w = (IQ2S_GRID[q] >> (8 * (j % 8))) as u8 as f32;
                    *v = db * w * if neg { -1.0 } else { 1.0 };
                }
            }
        }
        _ => unreachable!(),
    }
}
