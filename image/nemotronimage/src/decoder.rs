//! The L24SQ decoder (Nemotron-Labs-Image-Tokenizer, `l24sq_vit`): codebook indices on a grid of 16 x 16 patches to
//! pixels. Each index picks a row of the 196,560-entry codebook (24 features: the Leech lattice's shortest vectors),
//! L2-normalized; `post_quant_embed` takes it to 1,024; 24 pre-norm blocks (RMS norm, attention over every patch of the
//! picture with 2-D rotary positions - each head's halves rotated by the patch's row and its column -, RMS norm, a
//! SwiGLU MLP of 2,752); the final RMS norm, a linear to 3,072 with tanh, a linear to the patch's 3 x 16 x 16 values,
//! clamped to [-1, 1]. As modeling_l24sq_vit.py's `pack_decode` (NVIDIA, Apache-2.0), float32 on the card.

use std::sync::Arc;

use nextcuda_core::{DevBuf, Gpu};
use nextcuda_diffusion::kernels::{none, Dt, Nsd};
use nextcuda_gguf::safetensors::SafeTensors;
use nextcuda_image::{Error, Result};

use crate::ffi::{self, check};

pub const PATCH: usize = 16;
const EPS: f32 = 1e-6;
const THETA: f32 = 10000.0;

struct Lin {
    w: DevBuf,
    b: Option<DevBuf>,
    n: usize,
    k: usize,
}

struct Block {
    norm1: DevBuf,
    /// q | k | v stacked: [3 width, width]
    qkv: Lin,
    out: Lin,
    norm2: DevBuf,
    /// gate | up stacked: [2 hidden, width]
    gate_up: Lin,
    down: Lin,
}

pub struct Decoder {
    gpu: Arc<Gpu>,
    nsd: Nsd,
    k: &'static ffi::Api,
    /// the codebook, rows L2-normalized, on the host [codes, dim]
    codebook: Vec<f32>,
    pub codes: usize,
    dim: usize,
    width: usize,
    heads: usize,
    post: Lin,
    blocks: Vec<Block>,
    norm: DevBuf,
    ffn: Lin,
    conv_out: Lin,
    pub bytes: u64,
}

fn ge(e: impl std::fmt::Display) -> Error {
    Error(e.to_string())
}

/// The 2-D rotary tables for a grid of gh x gw patches, as build_2d_rope_cache makes them: (cos, sin) each [gh gw, d]
/// - the first half the row's angles (a quarter repeated twice), the second the column's
pub fn rope_tables(gh: usize, gw: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let (half, quarter) = (d / 2, d / 4);
    let inv: Vec<f32> = (0..quarter).map(|i| 1.0 / THETA.powf((2 * i) as f32 / half as f32)).collect();
    let (mut c, mut s) = (vec![0f32; gh * gw * d], vec![0f32; gh * gw * d]);
    for y in 0..gh {
        for x in 0..gw {
            let r = (y * gw + x) * d;
            for (i, f) in inv.iter().enumerate() {
                let (ah, aw) = (y as f32 * f, x as f32 * f);
                for (o, a) in [(0, ah), (quarter, ah), (half, aw), (half + quarter, aw)] {
                    c[r + o + i] = a.cos();
                    s[r + o + i] = a.sin();
                }
            }
        }
    }
    (c, s)
}

/// A codebook row L2-normalized (F.normalize: over max(norm, 1e-12))
pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
}

impl Decoder {
    pub fn load(st: &SafeTensors, gpu: &Arc<Gpu>, heads: usize) -> Result<Decoder> {
        let f = |n: &str| st.f32(n).map_err(|e| ge(e.0));
        let shape = |n: &str| -> Result<Vec<usize>> { Ok(st.need(n).map_err(|e| ge(e.0))?.shape.iter().map(|x| *x as usize).collect()) };
        let dev = |v: &[f32]| DevBuf::from_f32(gpu, v);
        let lin = |p: &str, bias: bool| -> Result<Lin> {
            let s = shape(&format!("{p}.weight"))?;
            Ok(Lin { w: dev(&f(&format!("{p}.weight"))?)?, b: if bias { Some(dev(&f(&format!("{p}.bias"))?)?) } else { None }, n: s[0], k: s[1] })
        };
        let stacked = |ps: &[String]| -> Result<Lin> {
            let mut w = Vec::new();
            let mut n = 0;
            let mut k = 0;
            for p in ps {
                let s = shape(&format!("{p}.weight"))?;
                n += s[0];
                k = s[1];
                w.extend(f(&format!("{p}.weight"))?);
            }
            Ok(Lin { w: dev(&w)?, b: None, n, k })
        };
        let cb_shape = shape("quantize.embedding.weight")?;
        let (codes, dim) = (cb_shape[0], cb_shape[1]);
        let mut codebook = f("quantize.embedding.weight")?;
        for row in codebook.chunks_mut(dim) {
            normalize(row);
        }
        let post = lin("post_quant_embed", true)?;
        let width = post.n;
        if post.k != dim || !width.is_multiple_of(heads) || !(width / heads).is_multiple_of(4) {
            return Err(Error(format!("the decoder's post_quant_embed [{}, {}] for a codebook of {dim}, {heads} heads", post.n, post.k)));
        }
        let mut blocks = Vec::new();
        for i in 0.. {
            let p = format!("decoder.blocks.{i}");
            if st.tensor(&format!("{p}.norm1.weight")).is_none() {
                break;
            }
            blocks.push(Block {
                norm1: dev(&f(&format!("{p}.norm1.weight"))?)?,
                qkv: stacked(&[format!("{p}.attn.q_proj"), format!("{p}.attn.k_proj"), format!("{p}.attn.v_proj")])?,
                out: lin(&format!("{p}.attn.out_proj"), false)?,
                norm2: dev(&f(&format!("{p}.norm2.weight"))?)?,
                gate_up: stacked(&[format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")])?,
                down: lin(&format!("{p}.mlp.down_proj"), false)?,
            });
        }
        if blocks.is_empty() {
            return Err(Error("the decoder has no blocks (decoder.blocks.0)".into()));
        }
        let norm = dev(&f("decoder.norm.weight")?)?;
        let ffn = lin("decoder.ffn.0", true)?;
        let conv_out = lin("decoder.conv_out", true)?;
        if conv_out.n != 3 * PATCH * PATCH || ffn.n != conv_out.k {
            return Err(Error(format!("the decoder's output: ffn {} to conv_out [{}, {}] (3 x {PATCH} x {PATCH} wanted)", ffn.n, conv_out.n, conv_out.k)));
        }
        let per_block = (3 + 1) * width * width + 3 * blocks[0].down.k * width + 2 * width;
        let bytes = 4 * (per_block * blocks.len() + width * dim + width * ffn.n + ffn.n * conv_out.n) as u64;
        Ok(Decoder { nsd: Nsd::new(gpu)?, k: ffi::api()?, gpu: gpu.clone(), codebook, codes, dim, width, heads, post, blocks, norm, ffn, conv_out, bytes })
    }

    fn lin(&self, x: &DevBuf, m: usize, l: &Lin, out: &DevBuf) -> Result<()> {
        self.nsd.linear(x.ptr(), Dt::F32, m, l.k, l.w.ptr(), l.n, l.b.as_ref().map_or(none(), |b| b.ptr().cast_const()), out.ptr(), Dt::F32)
    }

    fn rms(&self, x: &DevBuf, m: usize, w: &DevBuf, out: &DevBuf) -> Result<()> {
        self.nsd.rms_norm_mod(x.ptr(), Dt::F32, m, self.width, w.ptr(), EPS, none(), none(), none(), out.ptr(), Dt::F32)
    }

    /// The picture of a grid of gh x gw codes (row-major): RGB bytes [gh 16][gw 16][3]
    pub fn decode(&self, codes: &[u32], gh: usize, gw: usize) -> Result<Vec<u8>> {
        let m = gh * gw;
        if codes.len() != m {
            return Err(Error(format!("{} codes for a grid of {gh} x {gw}", codes.len())));
        }
        let (c, d) = (self.width, self.width / self.heads);
        // the codebook rows, normalized, then post_quant_embed
        let mut z = Vec::with_capacity(m * self.dim);
        for &i in codes {
            let i = i as usize;
            if i >= self.codes {
                return Err(Error(format!("code {i} of a codebook of {}", self.codes)));
            }
            z.extend_from_slice(&self.codebook[i * self.dim..(i + 1) * self.dim]);
        }
        let g = &self.gpu;
        let zb = DevBuf::from_f32(g, &z)?;
        let x = DevBuf::f32(g, m * c)?;
        self.lin(&zb, m, &self.post, &x)?;
        let (cs, sn) = rope_tables(gh, gw, d);
        let (cs, sn) = (DevBuf::from_f32(g, &cs)?, DevBuf::from_f32(g, &sn)?);
        let hid = self.blocks[0].down.k;
        let h = DevBuf::f32(g, m * c)?;
        let qkv = DevBuf::f32(g, m * 3 * c)?;
        let att = DevBuf::f32(g, m * c)?;
        let tmp = DevBuf::f32(g, m * c)?;
        let ff = DevBuf::f32(g, m * 2 * hid)?;
        let act = DevBuf::f32(g, m * hid)?;
        for b in &self.blocks {
            self.rms(&x, m, &b.norm1, &h)?;
            self.lin(&h, m, &b.qkv, &qkv)?;
            // SAFETY: qkv holds m rows of 3c; the tables m rows of d.
            check(unsafe { (self.k.rope2d)(g.raw(), qkv.fp(), m as i64, self.heads as i64, d as i64, (3 * c) as i64, cs.fp(), sn.fp()) }, "2-D rope")?;
            let q = qkv.ptr().cast_const();
            let kk = qkv.fp().wrapping_add(c).cast_const().cast();
            let v = qkv.fp().wrapping_add(2 * c).cast_const().cast();
            self.nsd.attention_batch(q, kk, v, Dt::F32, 1, m, self.heads, d, 3 * c, att.ptr(), Dt::F32)?;
            self.lin(&att, m, &b.out, &tmp)?;
            self.nsd.gate_add(x.ptr(), Dt::F32, m, c, tmp.ptr().cast_const(), Dt::F32, none(), none())?;
            self.rms(&x, m, &b.norm2, &h)?;
            self.lin(&h, m, &b.gate_up, &ff)?;
            self.nsd.swiglu(ff.ptr().cast_const(), Dt::F32, m, hid, act.ptr(), Dt::F32)?;
            self.lin(&act, m, &b.down, &tmp)?;
            self.nsd.gate_add(x.ptr(), Dt::F32, m, c, tmp.ptr().cast_const(), Dt::F32, none(), none())?;
        }
        self.rms(&x, m, &self.norm, &h)?;
        let f1 = DevBuf::f32(g, m * self.ffn.n)?;
        self.lin(&h, m, &self.ffn, &f1)?;
        // SAFETY: f1 holds m rows of ffn.n.
        check(unsafe { (self.k.tanh)(g.raw(), f1.fp(), (m * self.ffn.n) as i64) }, "tanh")?;
        let px = DevBuf::f32(g, m * self.conv_out.n)?;
        self.lin(&f1, m, &self.conv_out, &px)?;
        self.nsd.wait()?;
        let p = px.to_f32()?;
        Ok(unpatchify(&p, gh, gw))
    }
}

/// A token's (c sh sw) values to the picture's pixels (`rearrange "(hh ww) (c sh sw) -> c (hh sh) (ww sw)"`), clamped to
/// [-1, 1] and to bytes ((v + 1) / 2 * 255, rounded): RGB [gh 16][gw 16][3]
pub fn unpatchify(p: &[f32], gh: usize, gw: usize) -> Vec<u8> {
    let (w, hgt) = (gw * PATCH, gh * PATCH);
    let mut out = vec![0u8; w * hgt * 3];
    for ty in 0..gh {
        for tx in 0..gw {
            let tok = &p[(ty * gw + tx) * 3 * PATCH * PATCH..][..3 * PATCH * PATCH];
            for ch in 0..3 {
                for sy in 0..PATCH {
                    for sx in 0..PATCH {
                        let v = tok[ch * PATCH * PATCH + sy * PATCH + sx].clamp(-1.0, 1.0);
                        let (yy, xx) = (ty * PATCH + sy, tx * PATCH + sx);
                        out[(yy * w + xx) * 3 + ch] = ((v + 1.0) / 2.0 * 255.0).round() as u8;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rotary_tables_are_build_2d_rope_caches() {
        // grid 2 x 3, head 8: quarter 2, inv_freq = [1, 1/100]; patch (1, 2): row angle 1 x f, column angle 2 x f
        let (c, s) = rope_tables(2, 3, 8);
        let r = (3 + 2) * 8;
        let want_h = [1.0f32, 0.01, 1.0, 0.01];
        let want_w = [2.0f32, 0.02, 2.0, 0.02];
        for i in 0..4 {
            assert!((c[r + i] - want_h[i].cos()).abs() < 1e-6 && (s[r + i] - want_h[i].sin()).abs() < 1e-6);
            assert!((c[r + 4 + i] - want_w[i].cos()).abs() < 1e-6 && (s[r + 4 + i] - want_w[i].sin()).abs() < 1e-6);
        }
    }

    #[test]
    fn a_token_becomes_its_patch() {
        // one token: channel 0 all -1 (0), channel 1 all 1 (255), channel 2 one value 0 (128 rounded)
        let mut p = vec![0f32; 3 * PATCH * PATCH];
        p[..PATCH * PATCH].fill(-1.0);
        p[PATCH * PATCH..2 * PATCH * PATCH].fill(2.0);
        let px = unpatchify(&p, 1, 1);
        assert_eq!(&px[..3], &[0, 255, 128]);
        assert_eq!(px.len(), 16 * 16 * 3);
    }

    /// The decoder on the card against a reference: NLI_DECODER (the tokenizer's model.safetensors), NLI_CODES (codes,
    /// comma-separated, row-major), NLI_GRID ("gh,gw") - the pixels to NLI_OUT (RGB bytes) and the token values before
    /// the bytes to NLI_OUT.f32. `cargo test -p nextcuda-image-nemotronimage -- --ignored real_decoder` on the GPU box.
    #[test]
    #[ignore]
    fn real_decoder() {
        let path = std::env::var("NLI_DECODER").expect("NLI_DECODER");
        let codes: Vec<u32> = std::env::var("NLI_CODES").expect("NLI_CODES").split(',').map(|x| x.trim().parse().unwrap()).collect();
        let grid: Vec<usize> = std::env::var("NLI_GRID").expect("NLI_GRID").split(',').map(|x| x.trim().parse().unwrap()).collect();
        let out = std::env::var("NLI_OUT").expect("NLI_OUT");
        nextcuda_core::use_kind("image");
        let gpu = Arc::new(Gpu::open(0).unwrap());
        let st = SafeTensors::open(std::path::Path::new(&path)).unwrap();
        let d = Decoder::load(&st, &gpu, 16).unwrap();
        let t = std::time::Instant::now();
        let px = d.decode(&codes, grid[0], grid[1]).unwrap();
        eprintln!("decoded {} x {} in {:.3} s", grid[0], grid[1], t.elapsed().as_secs_f64());
        std::fs::write(&out, &px).unwrap();
    }
}
