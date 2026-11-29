//! Janus's picture decoder: LlamaGen's VQ-16 (`gen_vision_model`), from 24 x 24 codebook indices to a 384 x 384
//! picture. The codebook's rows (16,384 of 8, L2-normalized) at each index, a 1x1 conv to 256 channels, then the
//! decoder (taming's, as FLUX's VAE, other widths): everything channels-last half on the GPU, on the shared kernels
//! (nsd: convolutions, group norm + SiLU, the attention, the linears) and Z-Image's group norm and 2x upsample.
//!
//! ```text
//!   z [24, 24, 8] -> post_quant_conv 1x1 (256) -> conv_in 3x3 (512)
//!   mid: resnet, attention (one head of every channel over every pixel), resnet
//!   conv_blocks: 3 x (resnet + attention) at 512, up; 3 resnets 256, up; 3 resnets 256, up; 3 resnets 128, up; 3 resnets 128
//!   group norm, silu, conv_out 3x3 -> RGB in [-1, 1]
//! resnet: x + conv(silu(gn(conv(silu(gn(x)))))), a 1x1 conv (nin_shortcut) on the shortcut when the width changes
//! ```

use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::{none, Dt, Nsd};
use nextcuda_gguf::safetensors::SafeTensors;

use crate::ffi;

const EPS: f32 = 1e-6;
const GROUPS: usize = 32;
const P: &str = "gen_vision_model";

struct Conv {
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    co: usize,
    k: usize,
}

struct Gn {
    w: DevBuf,
    b: DevBuf,
}

struct Resnet {
    norm1: Gn,
    conv1: Conv,
    norm2: Gn,
    conv2: Conv,
    shortcut: Option<Conv>,
}

struct Att {
    norm: Gn,
    /// q, k and v stacked [3c, c] half, their biases float32 [3c]
    qkv: (DevBuf, DevBuf),
    o: (DevBuf, DevBuf),
}

struct Level {
    res: Vec<Resnet>,
    att: Vec<Att>,
    up: Option<Conv>,
}

pub struct Vq {
    gpu: Arc<Gpu>,
    /// the codebook, rows L2-normalized, float32 [n][dim] on the host
    codebook: Vec<f32>,
    pub dim: usize,
    post: Conv,
    conv_in: Conv,
    mid: (Resnet, Att, Resnet),
    levels: Vec<Level>,
    out_norm: Gn,
    conv_out: Conv,
    pub bytes: u64,
}

fn ge(e: nextcuda_gguf::Error) -> Error {
    Error(e.0)
}

impl Vq {
    pub fn load(st: &SafeTensors, nsd: &Nsd) -> Result<Vq> {
        let gpu = nsd.gpu.clone();
        let bytes = std::cell::Cell::new(0u64);
        let half_of = |v: &[f32]| -> Result<DevBuf> {
            let f = DevBuf::from_f32(&gpu, v)?;
            let out = DevBuf::new(&gpu, v.len() * 2)?;
            nsd.dequant(f.ptr(), 0, v.len(), out.ptr(), Dt::F16)?;
            nsd.wait()?;
            bytes.set(bytes.get() + v.len() as u64 * 2);
            Ok(out)
        };
        let has = |name: &str| st.tensor(name).is_some();
        let shape = |name: &str| -> Result<Vec<u64>> { Ok(st.need(name).map_err(ge)?.shape.clone()) };
        let floats = |name: &str| -> Result<Vec<f32>> { st.f32(name).map_err(ge) };
        let vec = |name: &str| -> Result<DevBuf> {
            let v = floats(name)?;
            bytes.set(bytes.get() + v.len() as u64 * 4);
            DevBuf::from_f32(&gpu, &v)
        };
        let conv = |p: &str| -> Result<Conv> {
            let s = shape(&format!("{p}.weight"))?;
            let (co, ci, k) = (s[0] as usize, s[1] as usize, *s.last().unwrap_or(&1) as usize);
            Ok(Conv { w: half_of(&floats(&format!("{p}.weight"))?)?, b: vec(&format!("{p}.bias"))?, ci, co, k })
        };
        let gn = |p: &str| -> Result<Gn> { Ok(Gn { w: vec(&format!("{p}.weight"))?, b: vec(&format!("{p}.bias"))? }) };
        let resnet = |p: &str| -> Result<Resnet> {
            Ok(Resnet {
                norm1: gn(&format!("{p}.norm1"))?,
                conv1: conv(&format!("{p}.conv1"))?,
                norm2: gn(&format!("{p}.norm2"))?,
                conv2: conv(&format!("{p}.conv2"))?,
                shortcut: if has(&format!("{p}.nin_shortcut.weight")) { Some(conv(&format!("{p}.nin_shortcut"))?) } else { None },
            })
        };
        let att = |p: &str| -> Result<Att> {
            let mut w = floats(&format!("{p}.q.weight"))?;
            w.extend(floats(&format!("{p}.k.weight"))?);
            w.extend(floats(&format!("{p}.v.weight"))?);
            let mut b = floats(&format!("{p}.q.bias"))?;
            b.extend(floats(&format!("{p}.k.bias"))?);
            b.extend(floats(&format!("{p}.v.bias"))?);
            Ok(Att { norm: gn(&format!("{p}.norm"))?, qkv: (half_of(&w)?, DevBuf::from_f32(&gpu, &b)?),
                     o: (half_of(&floats(&format!("{p}.proj_out.weight"))?)?, vec(&format!("{p}.proj_out.bias"))?) })
        };
        let d = format!("{P}.decoder");
        let mut levels = Vec::new();
        for i in 0.. {
            let p = format!("{d}.conv_blocks.{i}");
            if !has(&format!("{p}.res.0.conv1.weight")) {
                break;
            }
            let n = (0..).take_while(|j| has(&format!("{p}.res.{j}.conv1.weight"))).count();
            let na = (0..).take_while(|j| has(&format!("{p}.attn.{j}.q.weight"))).count();
            levels.push(Level {
                res: (0..n).map(|j| resnet(&format!("{p}.res.{j}"))).collect::<Result<_>>()?,
                att: (0..na).map(|j| att(&format!("{p}.attn.{j}"))).collect::<Result<_>>()?,
                up: if has(&format!("{p}.upsample.conv.weight")) { Some(conv(&format!("{p}.upsample.conv"))?) } else { None },
            });
        }
        if levels.is_empty() {
            return Err(Error(format!("no {d}.conv_blocks: not Janus's VQ decoder")));
        }
        let cb = st.need(&format!("{P}.quantize.embedding.weight")).map_err(ge)?;
        let dim = cb.shape[1] as usize;
        let mut codebook = floats(&format!("{P}.quantize.embedding.weight"))?;
        for row in codebook.chunks_mut(dim) {
            let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|v| *v /= n);
        }
        let vq = Vq {
            gpu: gpu.clone(),
            codebook,
            dim,
            post: conv(&format!("{P}.post_quant_conv"))?,
            conv_in: conv(&format!("{d}.conv_in"))?,
            mid: (resnet(&format!("{d}.mid.0"))?, att(&format!("{d}.mid.1"))?, resnet(&format!("{d}.mid.2"))?),
            levels,
            out_norm: gn(&format!("{d}.norm_out"))?,
            conv_out: conv(&format!("{d}.conv_out"))?,
            bytes: 0,
        };
        Ok(Vq { bytes: bytes.get(), ..vq })
    }

    pub fn codes(&self) -> usize {
        self.codebook.len() / self.dim
    }

    fn conv(&self, nsd: &Nsd, c: &Conv, x: &DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let out = DevBuf::new(&self.gpu, h * w * c.co * 2)?;
        nsd.conv2d(x.ptr(), Dt::F16, 1, h, w, c.ci, c.w.ptr(), c.co, c.k, c.b.fp().cast(), out.ptr())?;
        Ok(out)
    }

    fn norm_silu(&self, nsd: &Nsd, x: &DevBuf, px: usize, c: usize, g: &Gn) -> Result<DevBuf> {
        let out = DevBuf::new(&self.gpu, px * c * 2)?;
        nsd.group_norm_silu(x.ptr(), Dt::F16, 1, px, c, GROUPS, g.w.ptr(), g.b.ptr(), EPS, out.ptr())?;
        Ok(out)
    }

    fn resnet(&self, nsd: &Nsd, r: &Resnet, x: DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let px = h * w;
        let a1 = self.norm_silu(nsd, &x, px, r.conv1.ci, &r.norm1)?;
        let a2 = self.conv(nsd, &r.conv1, &a1, h, w)?;
        let a3 = self.norm_silu(nsd, &a2, px, r.conv1.co, &r.norm2)?;
        let out = self.conv(nsd, &r.conv2, &a3, h, w)?;
        let short = match &r.shortcut {
            Some(c) => self.conv(nsd, c, &x, h, w)?,
            None => x,
        };
        nsd.gate_add(out.ptr(), Dt::F16, px, r.conv2.co, short.ptr(), Dt::F16, none(), none())?;
        nsd.wait()?;
        Ok(out)
    }

    /// x + proj_out(attention(q, k, v of gn(x))), one head of every channel over every pixel
    fn attention(&self, nsd: &Nsd, a: &Att, x: DevBuf, h: usize, w: usize, c: usize) -> Result<DevBuf> {
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let px = h * w;
        let n = DevBuf::new(gpu, px * c * 2)?;
        // SAFETY: px x c halves each way, c floats of weight and bias.
        ffi::check(unsafe { (k.group_norm)(gpu.raw(), x.ptr(), px as i64, c as i64, GROUPS as i64, a.norm.w.fp(), a.norm.b.fp(), EPS, n.ptr()) }, "group norm")?;
        let qkv = DevBuf::new(gpu, px * 3 * c * 2)?;
        nsd.linear(n.ptr(), Dt::F16, px, c, a.qkv.0.ptr(), 3 * c, a.qkv.1.fp().cast(), qkv.ptr(), Dt::F16)?;
        let at = |i: usize| -> *const std::ffi::c_void { qkv.ptr().cast::<u16>().wrapping_add(i * c).cast() };
        nsd.attention_batch(at(0), at(1), at(2), Dt::F16, 1, px, 1, c, 3 * c, n.ptr(), Dt::F16)?;
        let o = DevBuf::new(gpu, px * c * 2)?;
        nsd.linear(n.ptr(), Dt::F16, px, c, a.o.0.ptr(), c, a.o.1.fp().cast(), o.ptr(), Dt::F16)?;
        nsd.gate_add(x.ptr(), Dt::F16, px, c, o.ptr(), Dt::F16, none(), none())?;
        nsd.wait()?;
        Ok(x)
    }

    /// RGB bytes [H, W, 3] of a grid of codebook indices (rows of `side`), as Janus makes them: ((x + 1) / 2 * 255)
    /// clamped, truncated
    pub fn decode(&self, nsd: &Nsd, codes: &[u32], side: usize) -> Result<(Vec<u8>, usize)> {
        let gpu = &self.gpu;
        let kz = ffi::api()?;
        let mut z = Vec::with_capacity(codes.len() * self.dim);
        for c in codes {
            let c = *c as usize;
            if c >= self.codes() {
                return Err(Error(format!("picture token {c} past the codebook ({})", self.codes())));
            }
            z.extend_from_slice(&self.codebook[c * self.dim..(c + 1) * self.dim]);
        }
        let zf = DevBuf::from_f32(gpu, &z)?;
        let x = DevBuf::new(gpu, z.len() * 2)?;
        nsd.dequant(zf.ptr(), 0, z.len(), x.ptr(), Dt::F16)?;
        let (mut h, mut w) = (side, side);
        let x = self.conv(nsd, &self.post, &x, h, w)?;
        let x = self.conv(nsd, &self.conv_in, &x, h, w)?;
        let x = self.resnet(nsd, &self.mid.0, x, h, w)?;
        let x = self.attention(nsd, &self.mid.1, x, h, w, self.conv_in.co)?;
        let mut x = self.resnet(nsd, &self.mid.2, x, h, w)?;
        for lv in &self.levels {
            for (i, r) in lv.res.iter().enumerate() {
                x = self.resnet(nsd, r, x, h, w)?;
                if let Some(a) = lv.att.get(i) {
                    x = self.attention(nsd, a, x, h, w, r.conv2.co)?;
                }
            }
            if let Some(c) = &lv.up {
                let u = DevBuf::new(gpu, 4 * h * w * c.ci * 2)?;
                // SAFETY: x holds h x w x ci halves, u four times that.
                ffi::check(unsafe { (kz.up2)(gpu.raw(), x.ptr(), h as i64, w as i64, c.ci as i64, u.ptr()) }, "upsample")?;
                nsd.wait()?;
                drop(x);
                h *= 2;
                w *= 2;
                x = self.conv(nsd, c, &u, h, w)?;
                nsd.wait()?;
            }
        }
        let a = self.norm_silu(nsd, &x, h * w, self.conv_out.ci, &self.out_norm)?;
        let img = self.conv(nsd, &self.conv_out, &a, h, w)?;
        let f = DevBuf::f32(gpu, h * w * 3)?;
        // SAFETY: h x w x 3 halves in, as many floats out.
        ffi::check(unsafe { (kz.to_float)(gpu.raw(), img.ptr(), f.fp(), (h * w * 3) as i64) }, "to float")?;
        nsd.wait()?;
        let v = f.to_f32()?;
        Ok((v.iter().map(|x| ((x + 1.0) / 2.0 * 255.0).clamp(0.0, 255.0) as u8).collect(), h))
    }
}
