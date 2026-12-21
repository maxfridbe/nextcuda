//! Positions: Cosmos3's unified 3-D multimodal RoPE (Qwen3-VL's interleaved layout). Every token has a (t, h, w)
//! position; head features pair (i, 64 + i) and frequency i turns by the position on its axis: h for i = 1, 4 .. 58, w
//! for i = 2, 5 .. 59, t for the rest (rope_axes_dim [24, 20, 20]). Text token j sits at (j, j, j); the vision tokens
//! start 15,000 past the text on t, their h and w from 0 (`unified_3d_mrope_reset_spatial_ids`), and with fps
//! modulation a latent frame's t is its index scaled by fps / 24 (the model's base) - fractional positions.

pub const HEAD: usize = 128;
pub const THETA: f64 = 1e8;
pub const AXES: [usize; 3] = [24, 20, 20];
/// the gap between the text's last t and the first vision token's
pub const MODALITY_MARGIN: f32 = 15000.0;
pub const BASE_FPS: f32 = 24.0;
pub const TEMPORAL_COMPRESSION: f32 = 4.0;

/// inv_freq[i] = 1 / theta^(2i / 128), float32 as the reference makes it
pub fn inv_freq() -> Vec<f32> {
    (0..HEAD / 2).map(|i| (1.0 / THETA.powf((2 * i) as f64 / HEAD as f64)) as f32).collect()
}

/// which axis (0 t, 1 h, 2 w) frequency i turns by
pub fn axis(i: usize) -> usize {
    if i < AXES[1] * 3 && i % 3 == 1 {
        1
    } else if i < AXES[2] * 3 && i % 3 == 2 {
        2
    } else {
        0
    }
}

/// Positions of `n` text tokens from 0: (j, j, j)
pub fn text(n: usize) -> Vec<[f32; 3]> {
    (0..n).map(|j| [j as f32; 3]).collect()
}

/// Positions of a latent video's patch tokens [t, h, w] in frame-major order, from `offset` on t. `fps`: the clip's
/// frame rate when the model modulates by it and there is more than one latent frame (a picture has none).
pub fn vision(t: usize, h: usize, w: usize, offset: f32, fps: Option<f32>, start_frame: usize, tcf: f32) -> Vec<[f32; 3]> {
    let mut v = Vec::with_capacity(t * h * w);
    for f in 0..t {
        let pt = match fps {
            Some(fps) if t > 1 => {
                let tps = fps / tcf;
                let base_tps = BASE_FPS / TEMPORAL_COMPRESSION;
                (f as f32 + start_frame as f32) / tps * base_tps + offset
            }
            _ => (f + start_frame) as f32 + offset.trunc(),
        };
        for y in 0..h {
            for x in 0..w {
                v.push([pt, y as f32, x as f32]);
            }
        }
    }
    v
}

/// The next free t past a set of positions: ceil(max) + 1
pub fn next_offset(p: &[[f32; 3]]) -> f32 {
    let m = p.iter().flat_map(|q| q.iter().copied()).fold(f32::MIN, f32::max);
    m.ceil() + 1.0
}

/// The (cos, sin) table the rotation kernel reads: float32 [n, 64, 2], each value rounded to bfloat16 as the
/// reference's tables are (they are cast to the activations' type)
pub fn table(pos: &[[f32; 3]]) -> Vec<f32> {
    let inv = inv_freq();
    let mut cs = Vec::with_capacity(pos.len() * HEAD);
    for p in pos {
        for (i, f) in inv.iter().enumerate() {
            let a = p[axis(i)] * f;
            cs.push(crate::weights::bf16_round(a.cos()));
            cs.push(crate::weights::bf16_round(a.sin()));
        }
    }
    cs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axes_split_24_20_20() {
        let mut n = [0; 3];
        for i in 0..64 {
            n[axis(i)] += 1;
        }
        assert_eq!(n, [24, 20, 20]);
        assert_eq!((axis(0), axis(1), axis(2), axis(58), axis(59), axis(60)), (0, 1, 2, 1, 2, 0));
    }

    #[test]
    fn fps_modulation_is_identity_at_24() {
        let p = vision(3, 1, 1, 100.0, Some(24.0), 0, 4.0);
        assert_eq!(p.iter().map(|q| q[0]).collect::<Vec<_>>(), vec![100.0, 101.0, 102.0]);
        let p = vision(2, 1, 1, 100.0, Some(12.0), 0, 4.0);
        assert_eq!(p[1][0], 102.0);
    }
}
