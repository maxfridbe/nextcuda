//! Wan 2.2's video VAE (diffusers' autoencoder_kl_wan.py `AutoencoderKLWan`, the TI2V-5B one Cosmos3 ships): 48
//! latent channels, x16 in space (a 2 x 2 patchify, then three halvings) and x4 in time (two halvings), causal in time.
//!
//! ```text
//!   encoder (base 160): patchify 3 -> 12 | conv_in -> 160 | down blocks 160->160 (2d), 160->320 (3d), 320->640 (3d), 640->640
//!                       (two residual blocks each, an AvgDown3D shortcut) | mid: res, attention, res | norm, SiLU, conv_out -> 96
//!                       | quant_conv; the mean is the first 48 channels
//!   decoder (base 256): post_quant_conv | conv_in 48 -> 1024 | mid | up blocks 1024->1024 (3d), 1024->1024 (3d), 1024->512 (2d),
//!                       512->256 (three residual blocks each, a DupUp3D shortcut) | norm, SiLU, conv_out -> 12 | unpatchify, clamp
//! ```
//!
//! Every convolution is causal in time: padded with two frames of the past (zeros at the start). The reference runs a
//! clip a chunk at a time - the encoder 1 frame, then 4 at a time; the decoder one latent frame at a time - with each
//! convolution keeping the last two frames it saw, and the first chunk is special in the temporal resamplers (the
//! encoder's keeps its frames untouched, the decoder's makes one frame of it, not four). This does the same, chunk by
//! chunk, so the results are the reference's. bfloat16, channels-last volumes [T, H, W, C].

use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::{Dt, Nsd};

use crate::ffi;
use crate::pool::{PBuf, Pool};
use crate::weights::{self, Weights};

pub const Z: usize = 48;

/// A convolution's weights (bfloat16 [co, ci, kt, kh, kw]) and float32 bias
struct Conv {
    w: DevBuf,
    b: DevBuf,
    co: usize,
    ci: usize,
    k: (usize, usize, usize),
    /// the silo's card when the weights are reordered for its convolution ([co, kt, kh, kw, ci])
    silo: Option<Arc<Gpu>>,
}

impl Conv {
    fn load(wt: &Weights, gpu: &Arc<Gpu>, name: &str) -> Result<Conv> {
        let s = wt.shape(&format!("{name}.weight"))?;
        let k = match s.len() {
            5 => (s[2] as usize, s[3] as usize, s[4] as usize),
            4 => (1, s[2] as usize, s[3] as usize),
            _ => return Err(Error(format!("{name}: shape {s:?}"))),
        };
        let (co, ci) = (s[0] as usize, s[1] as usize);
        let mut w = wt.bf16(gpu, &format!("{name}.weight"))?;
        let mut silo = None;
        if let Some(sl) = ffi::silo() {
            // SAFETY: a pure check on two numbers.
            if k != (1, 1, 1) && unsafe { (sl.conv3d_takes)(ci as i64, co as i64) } == 1 {
                let r = DevBuf::new(gpu, w.len)?;
                // SAFETY: w and r hold co * ci * k bfloat16 values on this card.
                ffi::check(unsafe { (sl.conv3d_weights)(gpu.raw(), w.ptr(), co as i64, ci as i64, k.0 as i64, k.1 as i64, k.2 as i64, r.ptr()) }, "the silo's weights")?;
                gpu.sync()?;
                w = r;
                silo = Some(gpu.clone());
            }
        }
        Ok(Conv { w, b: wt.f32_dev(gpu, &format!("{name}.bias"))?, co, ci, k, silo })
    }

    /// No padding, strides s: x [t, h, w, ci] -> out
    fn run(&self, nsd: &Nsd, x: *const std::ffi::c_void, thw: (usize, usize, usize), s: (usize, usize, usize), out: *mut std::ffi::c_void) -> Result<()> {
        if let (Some(g), Some(sl)) = (&self.silo, ffi::silo()) {
            let (k, c) = (self.k, |v: usize| v as i64);
            // SAFETY: x holds thw voxels of ci channels, out the output's, the weights reordered for the silo at load.
            let rc = unsafe {
                (sl.conv3d)(g.raw(), x, c(thw.0), c(thw.1), c(thw.2), c(self.ci), self.w.ptr(), c(self.co), c(k.0), c(k.1), c(k.2), c(s.0), c(s.1), c(s.2), self.b.ptr() as *const f32, out)
            };
            return match rc {
                0 => Ok(()),
                1 => Err(Error(format!("the silo's convolution refused {:?} x {} -> {} (its weights are reordered for it)", thw, self.ci, self.co))),
                _ => ffi::check(rc, "the silo's convolution"),
            };
        }
        nsd.conv3d_ex(x, Dt::BF16, thw, self.ci, self.w.ptr(), self.co, self.k, s, self.b.ptr(), out)
    }

    /// A 1 x 1 x 1 convolution over `m` voxels: a linear
    fn pointwise(&self, nsd: &Nsd, x: *const std::ffi::c_void, m: usize, out: *mut std::ffi::c_void) -> Result<()> {
        nsd.linear(x, Dt::BF16, m, self.ci, self.w.ptr(), self.co, self.b.ptr(), out, Dt::BF16)
    }
}

/// A volume on the card: [t, h, w, c] bfloat16
pub struct Vol {
    pub d: PBuf,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Vol {
    fn new(pool: &Arc<Pool>, t: usize, h: usize, w: usize, c: usize) -> Result<Vol> {
        Ok(Vol { d: pool.get(t * h * w * c * 2)?, t, h, w, c })
    }
    fn voxels(&self) -> usize {
        self.t * self.h * self.w
    }
    fn frame_bytes(&self) -> usize {
        self.h * self.w * self.c * 2
    }
}

/// The convolutions' memories across chunks, in the order the network meets them (the reference's feat_cache)
#[derive(Default)]
pub struct Cache {
    slots: Vec<Slot>,
    at: usize,
}

enum Slot {
    Empty,
    /// the decoder's temporal upsampler after the first chunk (no time convolution yet; zeros as its past)
    Rep,
    Frames(PBuf),
}

impl Cache {
    fn begin(&mut self) {
        self.at = 0;
    }
    fn next(&mut self) -> usize {
        if self.at == self.slots.len() {
            self.slots.push(Slot::Empty);
        }
        self.at += 1;
        self.at - 1
    }
}

struct Res {
    n1: DevBuf,
    c1: Conv,
    n2: DevBuf,
    c2: Conv,
    short: Option<Conv>,
}

struct Attn {
    norm: DevBuf,
    qkv: Conv,
    proj: Conv,
}

enum Resample {
    None,
    Down2d(Conv),
    Down3d(Conv, Conv),
    Up2d(Conv),
    Up3d(Conv, Conv),
}

struct Block {
    res: Vec<Res>,
    resample: Resample,
    /// the shortcut's factors (time, space) and channels in -> out: AvgDown3D in the encoder, DupUp3D in the decoder
    short: Option<(usize, usize, usize, usize)>,
}

struct Mid {
    r0: Res,
    attn: Attn,
    r1: Res,
}

struct Encoder {
    conv_in: Conv,
    blocks: Vec<Block>,
    mid: Mid,
    norm_out: DevBuf,
    conv_out: Conv,
}

struct Decoder {
    conv_in: Conv,
    mid: Mid,
    blocks: Vec<Block>,
    norm_out: DevBuf,
    conv_out: Conv,
}

pub struct Vae {
    pub gpu: Arc<Gpu>,
    pool: Arc<Pool>,
    enc: Option<Encoder>,
    dec: Decoder,
    quant: Conv,
    post_quant: Conv,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub bytes: u64,
}

fn gamma(wt: &Weights, gpu: &Arc<Gpu>, name: &str) -> Result<DevBuf> {
    wt.f32_dev(gpu, &format!("{name}.gamma"))
}

impl Res {
    fn load(wt: &Weights, gpu: &Arc<Gpu>, p: &str) -> Result<Res> {
        Ok(Res {
            n1: gamma(wt, gpu, &format!("{p}.norm1"))?,
            c1: Conv::load(wt, gpu, &format!("{p}.conv1"))?,
            n2: gamma(wt, gpu, &format!("{p}.norm2"))?,
            c2: Conv::load(wt, gpu, &format!("{p}.conv2"))?,
            short: if wt.has(&format!("{p}.conv_shortcut.weight")) { Some(Conv::load(wt, gpu, &format!("{p}.conv_shortcut"))?) } else { None },
        })
    }
}

impl Mid {
    fn load(wt: &Weights, gpu: &Arc<Gpu>, p: &str) -> Result<Mid> {
        Ok(Mid {
            r0: Res::load(wt, gpu, &format!("{p}.resnets.0"))?,
            attn: Attn {
                norm: gamma(wt, gpu, &format!("{p}.attentions.0.norm"))?,
                qkv: Conv::load(wt, gpu, &format!("{p}.attentions.0.to_qkv"))?,
                proj: Conv::load(wt, gpu, &format!("{p}.attentions.0.proj"))?,
            },
            r1: Res::load(wt, gpu, &format!("{p}.resnets.1"))?,
        })
    }
}

/// The config's numbers (vae/config.json of Cosmos3: base 160, decoder base 256, dim_mult 1 2 4 4, two residual blocks,
/// temporal downsample F T T)
const ENC_DIMS: [usize; 5] = [160, 160, 320, 640, 640];
const DEC_DIMS: [usize; 5] = [1024, 1024, 1024, 512, 256];
const TEMPORAL_DOWN: [bool; 3] = [false, true, true];

impl Vae {
    /// The VAE from vae/ onto `gpu`; `encoder`: load the encoder too (image or video conditioning)
    pub fn load(dir: &std::path::Path, gpu: &Arc<Gpu>, encoder: bool) -> Result<Vae> {
        let wt = Weights::open(dir)?;
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error(format!("vae/config.json: {e}")))?)
            .map_err(|e| Error(format!("vae/config.json: {e}")))?;
        let floats = |k: &str| -> Vec<f32> { cfg[k].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()).unwrap_or_default() };
        let (mean, std) = (floats("latents_mean"), floats("latents_std"));
        if mean.len() != Z || std.len() != Z || cfg["z_dim"].as_u64() != Some(Z as u64) {
            return Err(Error("vae/config.json: not Wan 2.2's 48-channel VAE".into()));
        }
        let enc = if encoder {
            let mut blocks = Vec::new();
            for i in 0..4 {
                let p = format!("encoder.down_blocks.{i}");
                let res = (0..2).map(|j| Res::load(&wt, gpu, &format!("{p}.resnets.{j}"))).collect::<Result<Vec<_>>>()?;
                let down = i != 3;
                let temporal = down && TEMPORAL_DOWN[i];
                let resample = if !down {
                    Resample::None
                } else if temporal {
                    Resample::Down3d(Conv::load(&wt, gpu, &format!("{p}.downsampler.resample.1"))?, Conv::load(&wt, gpu, &format!("{p}.downsampler.time_conv"))?)
                } else {
                    Resample::Down2d(Conv::load(&wt, gpu, &format!("{p}.downsampler.resample.1"))?)
                };
                blocks.push(Block { res, resample, short: Some((if temporal { 2 } else { 1 }, if down { 2 } else { 1 }, ENC_DIMS[i], ENC_DIMS[i + 1])) });
            }
            Some(Encoder {
                conv_in: Conv::load(&wt, gpu, "encoder.conv_in")?,
                blocks,
                mid: Mid::load(&wt, gpu, "encoder.mid_block")?,
                norm_out: gamma(&wt, gpu, "encoder.norm_out")?,
                conv_out: Conv::load(&wt, gpu, "encoder.conv_out")?,
            })
        } else {
            None
        };
        let mut blocks = Vec::new();
        // temporal upsample: the downsample's flags reversed (T T F)
        let up_t = [TEMPORAL_DOWN[2], TEMPORAL_DOWN[1], TEMPORAL_DOWN[0]];
        for i in 0..4 {
            let p = format!("decoder.up_blocks.{i}");
            let res = (0..3).map(|j| Res::load(&wt, gpu, &format!("{p}.resnets.{j}"))).collect::<Result<Vec<_>>>()?;
            let up = i != 3;
            let temporal = up && up_t[i];
            let resample = if !up {
                Resample::None
            } else if temporal {
                Resample::Up3d(Conv::load(&wt, gpu, &format!("{p}.upsampler.resample.1"))?, Conv::load(&wt, gpu, &format!("{p}.upsampler.time_conv"))?)
            } else {
                Resample::Up2d(Conv::load(&wt, gpu, &format!("{p}.upsampler.resample.1"))?)
            };
            let short = if up { Some((if temporal { 2 } else { 1 }, 2, DEC_DIMS[i], DEC_DIMS[i + 1])) } else { None };
            blocks.push(Block { res, resample, short });
        }
        let dec = Decoder {
            conv_in: Conv::load(&wt, gpu, "decoder.conv_in")?,
            mid: Mid::load(&wt, gpu, "decoder.mid_block")?,
            blocks,
            norm_out: gamma(&wt, gpu, "decoder.norm_out")?,
            conv_out: Conv::load(&wt, gpu, "decoder.conv_out")?,
        };
        let bytes = std::fs::metadata(dir.join("diffusion_pytorch_model.safetensors")).map(|m| m.len()).unwrap_or(0);
        Ok(Vae { gpu: gpu.clone(), pool: Pool::new(gpu), enc, dec, quant: Conv::load(&wt, gpu, "quant_conv")?, post_quant: Conv::load(&wt, gpu, "post_quant_conv")?, mean, std, bytes })
    }

    /// The pool's buffers back to the card (after a decode)
    pub fn release(&self) {
        self.pool.clear();
    }

    /// What the pool holds free (bytes)
    pub fn held(&self) -> usize {
        self.pool.held()
    }

    pub fn has_encoder(&self) -> bool {
        self.enc.is_some()
    }

    // ---- the operations ------------------------------------------------------------------------------------------

    /// A causal 3 x 3 x 3 convolution (or (3, 1, 1) when the kernel is so) with its two frames of the past
    fn causal(&self, nsd: &Nsd, conv: &Conv, x: &Vol, cache: &mut Cache) -> Result<Vol> {
        let g = &self.gpu;
        let slot = cache.next();
        let (pt, ph) = (conv.k.0 - 1, conv.k.1 / 2);
        let (hp, wp) = (x.h + 2 * ph, x.w + 2 * ph);
        let fb = hp * wp * x.c * 2;
        let p = self.pool.get((pt + x.t) * fb)?;
        match &cache.slots[slot] {
            Slot::Frames(h) => p.copy_within(0, h, 0, pt * fb)?,
            _ => {
                if pt > 0 {
                    p.view(0, pt * fb)?.fill(0)?;
                }
            }
        }
        // SAFETY: the past's frames are before the offset, the chunk's after it
        let dst = unsafe { p.ptr().cast::<u8>().add(pt * fb).cast() };
        if ph > 0 {
            ffi::pad_hw(g, x.d.ptr(), x.t, x.h, x.w, x.c, ph, ph, ph, ph, dst)?;
        } else {
            let v = p.view(pt * fb, x.t * fb)?;
            v.copy_within(0, &x.d, 0, x.t * fb)?;
        }
        let out = Vol::new(&self.pool, x.t, x.h, x.w, conv.co)?;
        conv.run(nsd, p.ptr(), (pt + x.t, hp, wp), (1, 1, 1), out.d.ptr())?;
        if pt > 0 {
            let h = self.pool.get(pt * fb)?;
            h.copy_within(0, &p, x.t * fb, pt * fb)?;
            cache.slots[slot] = Slot::Frames(h);
        }
        Ok(out)
    }

    fn rms(&self, x: &Vol, gamma: &DevBuf, silu: bool) -> Result<Vol> {
        let o = Vol::new(&self.pool, x.t, x.h, x.w, x.c)?;
        ffi::rms_ch(&self.gpu, x.d.ptr(), x.voxels(), x.c, gamma.fp(), silu, o.d.ptr())?;
        Ok(o)
    }

    fn pointwise(&self, nsd: &Nsd, conv: &Conv, x: &Vol) -> Result<Vol> {
        let o = Vol::new(&self.pool, x.t, x.h, x.w, conv.co)?;
        conv.pointwise(nsd, x.d.ptr(), x.voxels(), o.d.ptr())?;
        Ok(o)
    }

    fn res(&self, nsd: &Nsd, r: &Res, x: &Vol, cache: &mut Cache) -> Result<Vol> {
        let h = match &r.short {
            Some(c) => Some(self.pointwise(nsd, c, x)?),
            None => None,
        };
        let y = self.rms(x, &r.n1, true)?;
        let y = self.causal(nsd, &r.c1, &y, cache)?;
        let y = self.rms(&y, &r.n2, true)?;
        let y = self.causal(nsd, &r.c2, &y, cache)?;
        let s = h.as_ref().unwrap_or(x);
        ffi::add(&self.gpu, y.d.ptr(), s.d.ptr(), y.voxels() * y.c)?;
        Ok(y)
    }

    /// The single-head attention over each frame's pixels
    fn attn(&self, nsd: &Nsd, a: &Attn, x: &Vol) -> Result<Vol> {
        let g = &self.gpu;
        let (c, hw) = (x.c, x.h * x.w);
        let n = self.rms(x, &a.norm, false)?;
        let qkv = self.pool.get(hw * 3 * c * 2)?;
        let o = self.pool.get(hw * c * 2)?;
        let out = Vol::new(&self.pool, x.t, x.h, x.w, c)?;
        for f in 0..x.t {
            let fb = hw * c * 2;
            // SAFETY: frame f of n and out
            let (nf, of) = unsafe { (n.d.ptr().cast::<u8>().add(f * fb).cast(), out.d.ptr().cast::<u8>().add(f * fb).cast()) };
            a.qkv.pointwise(nsd, nf, hw, qkv.ptr())?;
            // SAFETY: q, k, v are the row's three C-wide parts
            let (q, k, v) = unsafe { (qkv.ptr(), qkv.ptr().cast::<u8>().add(c * 2).cast(), qkv.ptr().cast::<u8>().add(2 * c * 2).cast()) };
            nsd.attention_qk(q, hw, 3 * c, k, v, hw, 3 * c, Dt::BF16, 1, c, o.ptr(), Dt::BF16)?;
            a.proj.pointwise(nsd, o.ptr(), hw, of)?;
        }
        ffi::add(g, out.d.ptr(), x.d.ptr(), x.voxels() * c)?;
        Ok(out)
    }

    fn mid(&self, nsd: &Nsd, m: &Mid, x: &Vol, cache: &mut Cache) -> Result<Vol> {
        let y = self.res(nsd, &m.r0, x, cache)?;
        let y = self.attn(nsd, &m.attn, &y)?;
        self.res(nsd, &m.r1, &y, cache)
    }

    /// 3 x 3 spatial convolution after a zero border on the bottom and right, stride 2
    fn down2(&self, nsd: &Nsd, conv: &Conv, x: &Vol) -> Result<Vol> {
        let g = &self.gpu;
        let p = self.pool.get(x.t * (x.h + 1) * (x.w + 1) * x.c * 2)?;
        ffi::pad_hw(g, x.d.ptr(), x.t, x.h, x.w, x.c, 0, 1, 0, 1, p.ptr())?;
        let (ho, wo) = ((x.h + 1 - 3) / 2 + 1, (x.w + 1 - 3) / 2 + 1);
        let o = Vol::new(&self.pool, x.t, ho, wo, conv.co)?;
        conv.run(nsd, p.ptr(), (x.t, x.h + 1, x.w + 1), (1, 2, 2), o.d.ptr())?;
        Ok(o)
    }

    /// nearest x2, then a 3 x 3 convolution (zero padded)
    fn up2(&self, nsd: &Nsd, conv: &Conv, x: &Vol) -> Result<Vol> {
        let g = &self.gpu;
        let u = Vol::new(&self.pool, x.t, 2 * x.h, 2 * x.w, x.c)?;
        ffi::up2(g, x.d.ptr(), x.t, x.h, x.w, x.c, u.d.ptr())?;
        let o = Vol::new(&self.pool, x.t, u.h, u.w, conv.co)?;
        let (u_h, u_w) = (u.h, u.w);
        if conv.silo.is_some() {
            // the silo's convolution has no padding: a zero border first (its weights are reordered for it)
            let p = self.pool.get(x.t * (u.h + 2) * (u.w + 2) * x.c * 2)?;
            ffi::pad_hw(g, u.d.ptr(), x.t, u.h, u.w, x.c, 1, 1, 1, 1, p.ptr())?;
            drop(u);
            conv.run(nsd, p.ptr(), (x.t, u_h + 2, u_w + 2), (1, 1, 1), o.d.ptr())?;
        } else {
            nsd.conv2d(u.d.ptr(), Dt::BF16, x.t, u.h, u.w, x.c, conv.w.ptr(), conv.co, 3, conv.b.ptr(), o.d.ptr())?;
        }
        Ok(o)
    }

    fn block(&self, nsd: &Nsd, b: &Block, x: Vol, cache: &mut Cache, first: bool, encoder: bool) -> Result<Vol> {
        let g = &self.gpu;
        let mut y = x;
        let mut kept: Option<Vol> = None;
        if b.short.is_some() {
            let k = Vol::new(&self.pool, y.t, y.h, y.w, y.c)?;
            k.d.copy_within(0, &y.d, 0, y.d.len)?;
            kept = Some(k);
        }
        for r in &b.res {
            y = self.res(nsd, r, &y, cache)?;
        }
        y = match &b.resample {
            Resample::None => y,
            Resample::Down2d(c) => self.down2(nsd, c, &y)?,
            Resample::Down3d(c, tc) => {
                let s = self.down2(nsd, c, &y)?;
                let slot = cache.next();
                let fb = s.frame_bytes();
                let out = match &cache.slots[slot] {
                    Slot::Frames(last) => {
                        // the previous chunk's last frame before this one's, a (3, 1, 1) convolution of stride 2
                        let p = self.pool.get((1 + s.t) * fb)?;
                        p.copy_within(0, last, 0, fb)?;
                        p.view(fb, s.t * fb)?.copy_within(0, &s.d, 0, s.t * fb)?;
                        let to = (1 + s.t - 3) / 2 + 1;
                        let o = Vol::new(&self.pool, to, s.h, s.w, tc.co)?;
                        tc.run(nsd, p.ptr(), (1 + s.t, s.h, s.w), (2, 1, 1), o.d.ptr())?;
                        o
                    }
                    _ => {
                        let o = Vol::new(&self.pool, s.t, s.h, s.w, s.c)?;
                        o.d.copy_within(0, &s.d, 0, s.d.len)?;
                        o
                    }
                };
                let last = self.pool.get(fb)?;
                last.copy_within(0, &s.d, (s.t - 1) * fb, fb)?;
                cache.slots[slot] = Slot::Frames(last);
                out
            }
            Resample::Up2d(c) => self.up2(nsd, c, &y)?,
            Resample::Up3d(c, tc) => {
                let slot = cache.next();
                let y2 = match cache.slots[slot] {
                    Slot::Empty => {
                        cache.slots[slot] = Slot::Rep;
                        y
                    }
                    _ => {
                        // a causal (3, 1, 1) convolution to twice the channels, its past zeros after the first chunk
                        cache.at -= 1;
                        let t = self.causal(nsd, tc, &y, cache)?;
                        let s = Vol::new(&self.pool, 2 * y.t, y.h, y.w, y.c)?;
                        ffi::time_split(g, t.d.ptr(), y.t, y.h, y.w, y.c, s.d.ptr())?;
                        s
                    }
                };
                self.up2(nsd, c, &y2)?
            }
        };
        if let (Some((ft, fs, ci, co)), Some(k)) = (b.short, kept) {
            let s = if encoder {
                // AvgDown3D: zero frames in front up to a multiple of ft
                let padt = (ft - k.t % ft) % ft;
                let src = if padt > 0 {
                    let p = Vol::new(&self.pool, k.t + padt, k.h, k.w, k.c)?;
                    p.d.view(0, padt * k.frame_bytes())?.fill(0)?;
                    p.d.view(padt * k.frame_bytes(), k.d.len)?.copy_within(0, &k.d, 0, k.d.len)?;
                    p
                } else {
                    k
                };
                let o = Vol::new(&self.pool, src.t / ft, src.h / fs, src.w / fs, co)?;
                ffi::avg_down(g, src.d.ptr(), src.t, src.h, src.w, ci, ft, fs, co, o.d.ptr())?;
                o
            } else {
                let drop = if first { ft - 1 } else { 0 };
                let o = Vol::new(&self.pool, k.t * ft - drop, k.h * fs, k.w * fs, co)?;
                ffi::dup_up(g, k.d.ptr(), k.t, k.h, k.w, ci, ft, fs, co, drop, o.d.ptr())?;
                o
            };
            if (s.t, s.h, s.w, s.c) != (y.t, y.h, y.w, y.c) {
                return Err(Error(format!("vae: the shortcut's {:?} against {:?}", (s.t, s.h, s.w, s.c), (y.t, y.h, y.w, y.c))));
            }
            ffi::add(g, y.d.ptr(), s.d.ptr(), y.voxels() * y.c)?;
        }
        Ok(y)
    }

    // ---- the networks ---------------------------------------------------------------------------------------------

    /// Frames float32 [f, H, W, 3] in [-1, 1] (f = 1 + 4k) -> the normalized latents' means [48, 1 + k, H/16, W/16]
    pub fn encode(&self, nsd: &Nsd, frames: &[f32], f: usize, hh: usize, ww: usize) -> Result<Vec<f32>> {
        let e = self.enc.as_ref().ok_or("vae: loaded without its encoder")?;
        if (f - 1) % 4 != 0 || hh % 16 != 0 || ww % 16 != 0 {
            return Err(Error(format!("vae: {f} frames of {ww}x{hh} (1 + 4k frames, sides multiples of 16)")));
        }
        let (h2, w2) = (hh / 2, ww / 2);
        let mut cache = Cache::default();
        let mut outs: Vec<Vol> = Vec::new();
        let chunks = 1 + (f - 1) / 4;
        for i in 0..chunks {
            let (f0, n) = if i == 0 { (0, 1) } else { (1 + 4 * (i - 1), 4) };
            // patchify: channel c * 4 + dx * 2 + dy
            let mut p = vec![0f32; n * h2 * w2 * 12];
            for t in 0..n {
                for y in 0..h2 {
                    for x in 0..w2 {
                        for c in 0..3 {
                            for dx in 0..2 {
                                for dy in 0..2 {
                                    p[((t * h2 + y) * w2 + x) * 12 + c * 4 + dx * 2 + dy] = frames[(((f0 + t) * hh + 2 * y + dy) * ww + 2 * x + dx) * 3 + c];
                                }
                            }
                        }
                    }
                }
            }
            let x = Vol::new(&self.pool, n, h2, w2, 12)?;
            x.d.write(0, &weights::to_bf16_bytes(&p))?;
            cache.begin();
            let mut y = self.causal(nsd, &e.conv_in, &x, &mut cache)?;
            for b in &e.blocks {
                y = self.block(nsd, b, y, &mut cache, i == 0, true)?;
            }
            y = self.mid(nsd, &e.mid, &y, &mut cache)?;
            let y = self.rms(&y, &e.norm_out, true)?;
            let y = self.causal(nsd, &e.conv_out, &y, &mut cache)?;
            outs.push(y);
        }
        // the chunks' frames together, quant_conv, the mean's 48 channels
        let (lh, lw) = (hh / 16, ww / 16);
        let lt: usize = outs.iter().map(|v| v.t).sum();
        let all = Vol::new(&self.pool, lt, lh, lw, 2 * Z)?;
        let mut at = 0;
        for v in &outs {
            all.d.copy_within(at, &v.d, 0, v.d.len)?;
            at += v.d.len;
        }
        let q = self.pointwise(nsd, &self.quant, &all)?;
        let raw = weights::read_bf16(&q.d, lt * lh * lw * 2 * Z)?;
        // (mu - mean) * (1 / std), bfloat16 at each step, to [48, t, h, w]
        let mut out = vec![0f32; Z * lt * lh * lw];
        for t in 0..lt {
            for p in 0..lh * lw {
                for c in 0..Z {
                    let mu = raw[(t * lh * lw + p) * 2 * Z + c];
                    let m = weights::bf16_round(self.mean[c]);
                    let inv = weights::bf16_round(1.0 / self.std[c]);
                    out[(c * lt + t) * lh * lw + p] = weights::bf16_round(weights::bf16_round(mu - m) * inv);
                }
            }
        }
        Ok(out)
    }

    /// The normalized latents [48, t, h, w] -> frames [1 + 4 (t - 1), 16 h, 16 w, 3] in [-1, 1], a latent frame at a
    /// time; `frame` gets each chunk's frames as they come (float32 [n, H, W, 3])
    pub fn decode(&self, nsd: &Nsd, lat: &[f32], t: usize, h: usize, w: usize, frame: &mut dyn FnMut(usize, Vec<f32>) -> Result<()>) -> Result<()> {
        let g = &self.gpu;
        let d = &self.dec;
        // z = latents / (1 / std) + mean, in bfloat16; channels-last
        let mut z = vec![0f32; t * h * w * Z];
        for f in 0..t {
            for p in 0..h * w {
                for c in 0..Z {
                    let v = weights::bf16_round(lat[(c * t + f) * h * w + p]);
                    let inv = weights::bf16_round(1.0 / self.std[c]);
                    z[(f * h * w + p) * Z + c] = weights::bf16_round(weights::bf16_round(v / inv) + weights::bf16_round(self.mean[c]));
                }
            }
        }
        let zv = Vol::new(&self.pool, t, h, w, Z)?;
        zv.d.write(0, &weights::to_bf16_bytes(&z))?;
        let zq = self.pointwise(nsd, &self.post_quant, &zv)?;
        let mut cache = Cache::default();
        let fb = zq.frame_bytes();
        for i in 0..t {
            let x = Vol::new(&self.pool, 1, h, w, Z)?;
            x.d.copy_within(0, &zq.d, i * fb, fb)?;
            cache.begin();
            let mut y = self.causal(nsd, &d.conv_in, &x, &mut cache)?;
            y = self.mid(nsd, &d.mid, &y, &mut cache)?;
            for b in &d.blocks {
                y = self.block(nsd, b, y, &mut cache, i == 0, false)?;
            }
            let y = self.rms(&y, &d.norm_out, true)?;
            let y = self.causal(nsd, &d.conv_out, &y, &mut cache)?;
            let px = weights::read_bf16(&y.d, y.voxels() * 12)?;
            // unpatchify: pixel (2y + dy, 2x + dx) channel c from c * 4 + dx * 2 + dy; clamp to [-1, 1]
            let (fh, fw) = (2 * y.h, 2 * y.w);
            let mut out = vec![0f32; y.t * fh * fw * 3];
            for f in 0..y.t {
                for yy in 0..y.h {
                    for xx in 0..y.w {
                        for c in 0..3 {
                            for dx in 0..2 {
                                for dy in 0..2 {
                                    let v = px[((f * y.h + yy) * y.w + xx) * 12 + c * 4 + dx * 2 + dy];
                                    out[((f * fh + 2 * yy + dy) * fw + 2 * xx + dx) * 3 + c] = v.clamp(-1.0, 1.0);
                                }
                            }
                        }
                    }
                }
            }
            frame(y.t, out)?;
        }
        g.sync()
    }
}
