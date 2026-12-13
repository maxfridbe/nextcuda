//! The GGUF blocks Ergo's tensors are stored in, read one value at a time: the plain definitions the vector products
//! (iq1s.rs) and the GPU kernels are checked against. Slow on purpose.

use super::grids::{IQ1S_GRID, IQ2XXS_GRID};

pub const F32: i32 = 0;
pub const Q8_0: i32 = 8;
pub const Q6_K: i32 = 14;
pub const IQ2_XXS: i32 = 16;
pub const IQ1_S: i32 = 19;
pub const IQ1_M: i32 = 29;

/// (values a block, bytes a block)
pub fn block(ty: i32) -> Option<(usize, usize)> {
    Some(match ty {
        F32 => (1, 4),
        Q8_0 => (32, 34),
        Q6_K => (256, 210),
        IQ2_XXS => (256, 66),
        IQ1_S => (256, 50),
        IQ1_M => (256, 56),
        _ => return None,
    })
}

/// The bytes of n values of `ty` (n whole blocks)
pub fn row_bytes(ty: i32, n: usize) -> usize {
    let (q, b) = block(ty).expect("a type Ergo's tensors are stored in");
    assert!(n.is_multiple_of(q));
    n / q * b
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
        F32 => {
            for (o, b) in out.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        Q8_0 => {
            for (o, b) in out.chunks_exact_mut(32).zip(src.chunks_exact(34)) {
                let d = half(u16_at(b, 0));
                for j in 0..32 {
                    o[j] = b[2 + j] as i8 as f32 * d;
                }
            }
        }
        Q6_K => {
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(210)) {
                let d = half(u16_at(b, 208));
                for (j, v) in o.iter_mut().enumerate() {
                    // 128 at a time: 32 low nibbles, 32 more, then the same bytes' high nibbles; 2 high bits each
                    let (n, k, l) = (j / 128, j % 128 / 32, j % 32);
                    let lo = b[64 * n + 32 * (k & 1) + l] >> (4 * (k >> 1)) & 15;
                    let hi = b[128 + 32 * n + l] >> (2 * k) & 3;
                    *v = d * b[192 + j / 16] as i8 as f32 * ((lo | hi << 4) as i32 - 32) as f32;
                }
            }
        }
        IQ1_S => {
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(50)) {
                let d = half(u16_at(b, 0));
                for (j, v) in o.iter_mut().enumerate() {
                    let (s, g) = (j / 32, j % 32 / 8);
                    let qh = u16_at(b, 34 + 2 * s) as usize;
                    let idx = b[2 + 4 * s + g] as usize | (qh >> (3 * g) & 7) << 8;
                    let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                    let w = (IQ1S_GRID[idx] >> (8 * (j % 8))) as u8 as i8;
                    *v = d * (2 * (qh >> 12 & 7) + 1) as f32 * (w as f32 + delta);
                }
            }
        }
        IQ1_M => {
            for (o, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(56)) {
                let sc: [u16; 4] = std::array::from_fn(|i| u16_at(b, 48 + 2 * i));
                let d = half(sc[0] >> 12 | (sc[1] >> 8 & 0xf0) | (sc[2] >> 4 & 0xf00) | (sc[3] & 0xf000));
                for (j, v) in o.iter_mut().enumerate() {
                    // a nibble a group of 8: 3 high bits of the grid index, the delta's sign
                    let (g, h) = (j / 8, j / 16);
                    let qh = (b[32 + h] >> (4 * (g & 1)) & 15) as usize;
                    let idx = b[g] as usize | (qh & 7) << 8;
                    let delta = if qh & 8 != 0 { -0.125 } else { 0.125 };
                    let w = (IQ1S_GRID[idx] >> (8 * (j % 8))) as u8 as i8;
                    *v = d * (2 * (sc[h / 4] >> (3 * (h % 4)) & 7) + 1) as f32 * (w as f32 + delta);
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
