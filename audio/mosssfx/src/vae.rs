//! The decoder: DAC's (the descript-audio-codec generator as MOSS-SoundEffect trains it: continuous, 128 latent channels
//! at 50 Hz, mono 48 kHz), float32 throughout from the extras GGUF's weights (bfloat16 there, the weight norm folded;
//! the snakes' alpha and 1 / (alpha + 1e-9) float32).
//!
//! ```text
//!   z [128, T] -> post_quant (1 x 1) -> conv k7 to 2048 channels
//!   5 blocks (strides 8, 5, 4, 3, 2; channels halved each): snake, transposed conv (k 2s, padding ceil(s / 2), output
//!     padding s mod 2), residual units at dilations 1, 3, 9 (snake, conv k7, snake, conv k1, + x)
//!   snake, conv k7 to 1 channel, tanh  -> [T x 960]
//! ```
//!
//! The whole latent is decoded at once, as the reference does (no windows). The convolutions are nsd's (an unfolding
//! and one cuBLAS GEMM a tile, float32 without TF32); the snake is ACE-Step's kernel (x + inv sin^2(alpha x)).

use std::sync::Arc;

use nextcuda_audio::{Error, Result};
use nextcuda_core::{DevBuf, Gpu};
use nextcuda_diffusion::kernels::none;
use nextcuda_gguf::Gguf;

use crate::ffi;
use crate::nn::{f32_bytes, read_f32, Loader, Ops, Scratch, M, P};

pub const RATE: u32 = 48_000;

struct Conv {
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    co: usize,
    k: usize,
}

struct Snake {
    alpha: DevBuf,
    inv: DevBuf,
    c: usize,
}

struct Res {
    s1: Snake,
    c1: Conv,
    s2: Snake,
    c2: Conv,
    dil: usize,
}

struct Block {
    s: Snake,
    up: Conv,
    stride: usize,
    res: Vec<Res>,
}

pub struct Vae {
    post: Conv,
    conv_in: Conv,
    blocks: Vec<Block>,
    s_out: Snake,
    conv_out: Conv,
    pub latent: usize,
    pub hop: usize,
    pub bytes: u64,
}

fn conv(l: &Loader, p: &str, transposed: bool) -> Result<Conv> {
    let mut shape = l.shape(&format!("{p}.weight"))?;
    let bias = l.host(&format!("{p}.bias"))?;
    // the GGUF's shapes lose an outermost 1: [co = 1, ci, k] reads [ci, k], a 1 x 1 [co, ci, 1] reads [co, ci]
    if shape.len() == 2 && !transposed {
        shape = if shape[0] == bias.len() && bias.len() != 1 { vec![shape[0], shape[1], 1] } else { vec![1, shape[0], shape[1]] };
    }
    if shape.len() != 3 {
        return Err(Error(format!("{p}.weight: {shape:?} (a 1-D convolution's [out, in, k] expected)")));
    }
    let w = l.host(&format!("{p}.weight"))?;
    // a convolution [co, ci, k]; a transposed one [ci, co, k]
    let (ci, co) = if transposed { (shape[0], shape[1]) } else { (shape[1], shape[0]) };
    if co != bias.len() || w.len() != ci * co * shape[2] {
        return Err(Error(format!("{p}: weight {shape:?} beside a bias of {}", bias.len())));
    }
    Ok(Conv { w: l.upload(f32_bytes(&w))?, b: l.floats(&bias)?, ci, co, k: shape[2] })
}

fn snake(l: &Loader, p: &str) -> Result<Snake> {
    let alpha = l.host(&format!("{p}.alpha"))?;
    let inv = if l.has(&format!("{p}.inv")) { l.host(&format!("{p}.inv"))? } else { alpha.iter().map(|a| 1.0 / (a + 1e-9)).collect() };
    Ok(Snake { c: alpha.len(), alpha: l.floats(&alpha)?, inv: l.floats(&inv)? })
}

impl Vae {
    pub fn load(g: &Gguf, gpu: &Arc<Gpu>) -> Result<Vae> {
        let rates: Vec<usize> = g.meta("moss.vae.decoder_rates").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|y| y as usize)).collect())
            .ok_or_else(|| Error("the extras: no moss.vae.decoder_rates".into()))?;
        let hop = rates.iter().product::<usize>();
        if g.meta("moss.vae.hop").and_then(|v| v.as_u64()).is_some_and(|h| h as usize != hop) || g.meta("moss.sampling_rate").and_then(|v| v.as_u64()) != Some(RATE as u64) {
            return Err(Error(format!("the extras: decoder rates {rates:?} at {:?} Hz (a hop of moss.vae.hop at 48 kHz expected)", g.meta("moss.sampling_rate").map(|v| v.brief()))));
        }
        let l = Loader::new(g, gpu);
        let mut blocks = Vec::new();
        for (i, s) in rates.iter().enumerate() {
            let p = format!("moss.vae.dec.{}", i + 1);
            let mut res = Vec::new();
            for (j, dil) in [1, 3, 9].into_iter().enumerate() {
                let r = format!("{p}.res.{j}");
                res.push(Res { s1: snake(&l, &format!("{r}.snake1"))?, c1: conv(&l, &format!("{r}.conv1"), false)?, s2: snake(&l, &format!("{r}.snake2"))?,
                               c2: conv(&l, &format!("{r}.conv2"), false)?, dil });
            }
            blocks.push(Block { s: snake(&l, &format!("{p}.snake"))?, up: conv(&l, &format!("{p}.up"), true)?, stride: *s, res });
        }
        let post = conv(&l, "moss.vae.post_quant", false)?;
        Ok(Vae { latent: post.ci, post, conv_in: conv(&l, "moss.vae.dec.in", false)?, blocks, s_out: snake(&l, "moss.vae.dec.out.snake")?,
                 conv_out: conv(&l, "moss.vae.dec.out", false)?, hop, bytes: l.bytes.get() })
    }

    fn snake(ops: &Ops, s: &Snake, x: P, l: usize, out: M) -> Result<()> {
        // SAFETY: x and out hold s.c x l floats.
        ffi::check(unsafe { (ops.k.snake)(ops.gpu.raw(), x.cast(), s.c as i64, l as i64, s.alpha.fp(), s.inv.fp(), out.cast()) }, "snake")
    }

    fn conv(ops: &Ops, c: &Conv, x: P, l: usize, dil: usize, pad: usize, out: M) -> Result<usize> {
        let lo = l + 2 * pad - dil * (c.k - 1);
        ops.nsd.conv1d(x, 1, c.ci, l, c.w.ptr(), c.co, c.k, c.b.ptr() as P, 1, dil, pad, out, lo)?;
        Ok(lo)
    }

    /// The latents [128, T] (channel-major) to mono [T x hop] in [-1, 1]
    pub fn decode(&self, ops: &Ops, s: &mut Scratch, z: &[f32]) -> Result<Vec<f32>> {
        let frames = z.len() / self.latent;
        let g = &ops.gpu;
        // the biggest activation: channels x length is largest at the last two blocks; + a sample of slack each side
        let mut big = self.conv_in.co * frames;
        let mut l = frames;
        for b in &self.blocks {
            l *= b.stride;
            big = big.max((b.up.co * (l + 2)).max(b.up.ci * (l / b.stride)));
        }
        let names = ["v0", "v1", "v2"];
        let bufs = [s.get(g, "v0", big * 4)?, s.get(g, "v1", big * 4)?, s.get(g, "v2", big * 4)?];
        let zin = ops.put_f32(s, "vz", z)?;
        let (mut x, a, mut b) = (0usize, 1usize, 2usize);
        Self::conv(ops, &self.post, zin, frames, 1, 0, bufs[a])?;
        let mut l = Self::conv(ops, &self.conv_in, bufs[a], frames, 1, 3, bufs[x])?;
        for blk in &self.blocks {
            Self::snake(ops, &blk.s, bufs[x], l, bufs[a])?;
            // the transposed convolution with output padding (s mod 2): padded one less each side, then the first
            // sample dropped - the samples PyTorch keeps, the extra one at the end included
            let (st, k) = (blk.stride, blk.up.k);
            let pad = st.div_ceil(2);
            let op = st % 2;
            let lo = (l - 1) * st - 2 * pad + k + op;
            if op == 0 {
                ops.nsd.conv_transpose1d(bufs[a], 1, blk.up.ci, l, blk.up.w.ptr(), blk.up.co, k, blk.up.b.ptr() as P, st, pad, bufs[b], lo)?;
            } else {
                let wide = (l - 1) * st - 2 * (pad - 1) + k;
                ops.nsd.conv_transpose1d(bufs[a], 1, blk.up.ci, l, blk.up.w.ptr(), blk.up.co, k, blk.up.b.ptr() as P, st, pad - 1, bufs[x], wide)?;
                s.buf(names[b]).copy_2d(0, lo * 4, s.buf(names[x]), 4, wide * 4, lo * 4, blk.up.co)?;
            }
            l = lo;
            std::mem::swap(&mut x, &mut b);
            for r in &blk.res {
                Self::snake(ops, &r.s1, bufs[x], l, bufs[a])?;
                Self::conv(ops, &r.c1, bufs[a], l, r.dil, 3 * r.dil, bufs[b])?;
                Self::snake(ops, &r.s2, bufs[b], l, bufs[b])?;
                Self::conv(ops, &r.c2, bufs[b], l, 1, 0, bufs[a])?;
                ops.nsd.gate_add(bufs[x], nextcuda_diffusion::kernels::Dt::F32, 1, r.c1.co * l, bufs[a], nextcuda_diffusion::kernels::Dt::F32, none(), none())?;
            }
        }
        Self::snake(ops, &self.s_out, bufs[x], l, bufs[a])?;
        Self::conv(ops, &self.conv_out, bufs[a], l, 1, 3, bufs[b])?;
        let mut wav = read_f32(s.buf(names[b]), l)?;
        for v in wav.iter_mut() {
            *v = v.tanh();
        }
        Ok(wav)
    }
}
