//! The GGUF blocks of the routed experts, read one value at a time: the plain definitions the vector products (x86.rs)
//! and the GPU kernels are checked against. Slow on purpose.

use super::grids::IQ2XXS_GRID;

pub const Q2_K: i32 = 10;
pub const IQ2_XXS: i32 = 16;

/// Bytes a block of 256 values
pub fn block(ty: i32) -> Option<usize> {
    Some(match ty {
        Q2_K => 84,
        IQ2_XXS => 66,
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
        _ => unreachable!(),
    }
}
