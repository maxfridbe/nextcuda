//! Everything around the block stack, and the sampler: from the text conditioning and a starting noise to the
//! finished latents (what the video and audio decoders then turn into pixels and sound).
//!
//! One call of the network (`Denoiser::net`), on video latents [24, T, H, W] and audio latents [32, 2, T_audio]:
//!
//! ```text
//!   video rows = 2x2 patches of the video latent          [T * H/2 * W/2, 96]   (host)
//!   audio rows = one row per stereo channel and frame     [2 * T_audio, 32]     (host)
//!   x = [ text | audio rows . W_audio | video rows . W_video ]                  one sequence, bfloat16
//!   x = 50 blocks (dit.rs)
//!   out = linear(norm(x) * (1 + scale[t]) + shift[t])  on the audio rows and on the video rows, float32
//! ```
//!
//! The text comes from the text encoder (5120 features a token) through a projection and a two-block "refiner" -
//! the same kind of block without the timestep tables or the position rotation - once per clip (`TextRefiner`).
//!
//! The sampler (`sample`) is Euler over a fixed list of noise levels (sigmas, 1 down to 0): the network predicts a
//! velocity, `denoised = x - velocity * sigma`, and each step moves x to the next noise level along it. The audio
//! stream runs on a schedule of its own (less noisy than the video at the same step); the sampler carries it
//! rescaled so one sigma serves both, and the wrapper below converts on the way in and out - this follows the
//! reference pipeline (ComfyUI's MiniMax H3 model) exactly, because the network was trained on it.

use std::sync::Arc;

use crate::device::{Device, Tensor};
use crate::dit::{host, small, Blocks, Config, Scratch, Step};
use crate::dtype::{f32_to_bf16, DType};
use crate::layout::{time_shift_sigma, Kind, Layout, Timesteps};
use crate::ops::{self, Linear, Mod, Rows};
use crate::safetensors::Checkpoint;
use crate::{load, Ctx, Error, Result};

/// Video latent features per 2x2 patch row, and audio latent features per row.
const PATCH: usize = 2;

/// The final layer runs over the streams' rows this many at a time, so its float32 intermediates stay small.
const FINAL_CHUNK: usize = 4096;

/// A weight as float32, on the device: the int8 checkpoint stores these in float32; a GGUF one in half, or as a
/// k-quant (expanded on the device).
fn f32_weight(dev: &Arc<Device>, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let e = ck.get(name)?;
    let bytes = ck.read(name)?;
    match e.kquant {
        Some(kind) => ops::expand(&Tensor::from_bytes(dev, DType::U8, &[e.bytes], &bytes)?, kind, &e.shape, DType::F32),
        None => Tensor::from_bytes(dev, DType::F32, &e.shape, &f32_bytes(&crate::dtype::bytes_to_f32(&bytes, e.dtype)?)),
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f32_to_bf16(*f).to_le_bytes()).collect()
}

/// The small parts around the blocks: the patch projections in, the final layer out, the timestep curve and the
/// rotation frequencies. A few MiB; loaded with the blocks and kept.
pub struct Outer {
    video_patch: Linear,
    audio_patch: Linear,
    final_norm: Tensor,
    /// [2 * hidden, t_dim] and its bias: shift, then scale
    final_w: Vec<f32>,
    final_b: Vec<f32>,
    video_out: Linear,
    audio_out: Linear,
    /// [grid, t_dim]: the timestep embedding curve
    pub t_table: Vec<f32>,
    pub inv_freq: Vec<f32>,
    pub video_c: usize,
    pub audio_c: usize,
    pub final_eps: f32,
}

impl Outer {
    pub fn load(dev: &Arc<Device>, ck: &Checkpoint) -> Result<Outer> {
        let linear = |name: &str| -> Result<Linear> {
            Ok(Linear { weight: f32_weight(dev, ck, &format!("{name}.weight"))?, bias: Some(small(dev, ck, &format!("{name}.bias"))?) })
        };
        let video_patch = linear("video_patch_proj")?;
        let audio_patch = linear("audio_patch_proj")?;
        if video_patch.weight.dtype != DType::F32 || audio_patch.weight.dtype != DType::F32 {
            return Err(Error("the patch projections are expected in float32".into()));
        }
        let video_c = video_patch.inputs() / (PATCH * PATCH);
        Ok(Outer {
            video_c,
            audio_c: audio_patch.inputs(),
            video_patch,
            audio_patch,
            final_norm: small(dev, ck, "final_layer.norm.weight")?,
            final_w: host(ck, "final_layer.adaln_proj.linear.weight")?,
            final_b: host(ck, "final_layer.adaln_proj.linear.bias")?,
            video_out: linear("final_layer.video_out")?,
            audio_out: linear("final_layer.audio_out")?,
            t_table: host(ck, "adaln_t_table").ctx("only the timestep-curve form of the checkpoint is supported")?,
            inv_freq: host(ck, "rope.inv_freq")?,
            final_eps: 1e-5,
        })
    }

    /// The final layer's shift and scale tables [R, hidden] for the timestep embeddings [R, t_dim].
    fn final_tables(&self, cfg: &Config, t_emb: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (c, td) = (cfg.hidden, cfg.t_dim);
        let r = t_emb.len() / td;
        let (mut shift, mut scale) = (vec![0f32; r * c], vec![0f32; r * c]);
        for ri in 0..r {
            let t = &t_emb[ri * td..(ri + 1) * td];
            for o in 0..2 * c {
                let v = self.final_b[o] + self.final_w[o * td..(o + 1) * td].iter().zip(t).map(|(a, b)| a * b).sum::<f32>();
                if o < c {
                    shift[ri * c + o] = v;
                } else {
                    scale[ri * c + o - c] = v;
                }
            }
        }
        (shift, scale)
    }
}

/// A refiner matrix: 16-bit, or int8 ConvRot (a finetune's int8 file stores the refiner so too: run by the int8 product)
enum Lin {
    F(Linear),
    Q(crate::ops::Int8Linear),
}

impl Lin {
    fn forward(&self, x: &Tensor, out: &Tensor) -> Result<()> {
        match self {
            Lin::F(l) => l.forward(x, out),
            Lin::Q(l) => l.forward(x, out),
        }
    }
}

struct RefinerBlock {
    norm1: Tensor,
    norm2: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    qkv: Lin,
    out_proj: Lin,
    fc1: Lin,
    fc2: Lin,
}

/// The text side: projection to the model's width, then two plain blocks over the text tokens alone. About 1.6 GiB
/// of 16-bit weights for a step that runs once per clip, so it is loaded for that and dropped.
pub struct TextRefiner {
    proj: Linear,
    blocks: Vec<RefinerBlock>,
    final_norm: Tensor,
}

impl TextRefiner {
    pub fn load(dev: &Arc<Device>, ck: &Checkpoint, threads: usize) -> Result<TextRefiner> {
        const LIN: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];
        let wanted = |name: &str| {
            name == "condition_proj.weight"
                || name.strip_prefix("token_refiner.blocks.").and_then(|r| r.split_once('.')).is_some_and(|(_, t)| LIN.iter().any(|l| t == format!("{l}.weight") || t == format!("{l}.weight_scale")))
        };
        let mut big = load::load(dev, ck, threads, wanted).ctx("loading the text refiner")?.tensors;
        // a GGUF checkpoint's k-quant matrices: expanded to bfloat16 here (the int8 checkpoint stores them so)
        for (name, t) in big.iter_mut() {
            let e = ck.get(name)?;
            if e.dtype == DType::I8 || name.ends_with(".weight_scale") {
                continue; // int8 ConvRot: kept as is, run by the int8 product
            }
            if let Some(kind) = e.kquant {
                *t = ops::expand(t, kind, &e.shape, DType::BF16)?;
            } else if e.dtype != DType::BF16 {
                return Err(Error(format!("{name}: the text refiner's matrices are expected in bfloat16 or a k-quant, not {:?}", e.dtype)));
            }
        }
        let mut take = |k: String| big.remove(&k).ok_or_else(|| Error(format!("{k} was not loaded")));
        let proj = Linear { weight: take("condition_proj.weight".into())?, bias: Some(small(dev, ck, "condition_proj.bias")?) };
        let n = ck.entries.keys().filter_map(|k| k.strip_prefix("token_refiner.blocks.")?.split('.').next()?.parse::<usize>().ok()).max().map_or(0, |m| m + 1);
        let mut blocks = Vec::with_capacity(n);
        for i in 0..n {
            let p = format!("token_refiner.blocks.{i}");
            let mut lin = |l: &str| -> Result<Lin> {
                let w = take(format!("{p}.{l}.weight"))?;
                if w.dtype != DType::I8 {
                    return Ok(Lin::F(Linear { weight: w, bias: None }));
                }
                let q = ck.quant(&format!("{p}.{l}"))?.ok_or_else(|| Error(format!("{p}.{l}: an int8 matrix without its quantization record")))?;
                Ok(Lin::Q(crate::ops::Int8Linear::new(w, take(format!("{p}.{l}.weight_scale"))?, None, q.convrot.then_some(q.group))?))
            };
            blocks.push(RefinerBlock {
                qkv: lin(LIN[0])?,
                out_proj: lin(LIN[1])?,
                fc1: lin(LIN[2])?,
                fc2: lin(LIN[3])?,
                norm1: small(dev, ck, &format!("{p}.norm1.weight"))?,
                norm2: small(dev, ck, &format!("{p}.norm2.weight"))?,
                q_norm: small(dev, ck, &format!("{p}.attn.q_norm.weight"))?,
                k_norm: small(dev, ck, &format!("{p}.attn.k_norm.weight"))?,
            });
        }
        Ok(TextRefiner { proj, blocks, final_norm: small(dev, ck, "token_refiner.final_norm.weight")? })
    }

    /// The text encoder's states [L, text_dim] (in the weights' type) -> the text tokens [L, hidden]. `lora`: LoRAs on
    /// the refiner's blocks, if any.
    pub fn run(&self, cfg: &Config, context: &Tensor, lora: Option<&[crate::lora::BlockLora]>) -> Result<Tensor> {
        let dev = context.buf.device();
        let l = context.shape[0];
        let dt = self.proj.weight.dtype;
        let x = Tensor::new(dev, dt, &[l, cfg.hidden])?;
        self.proj.forward(context, &x)?;
        let w = cfg.heads * cfg.head_dim;
        let s = Scratch::whole(dev, cfg, l, dt)?;
        let no_rotation = Tensor::new(dev, DType::F32, &[1])?;
        for (bi, b) in self.blocks.iter().enumerate() {
            let lo = lora.and_then(|l| l.get(bi));
            ops::rms_norm_mod(&x, &b.norm1, cfg.norm_eps, None, &s.h)?;
            b.qkv.forward(&s.h, &s.qkv)?;
            crate::dit::side(lo, 0, &s.h, &s.qkv, &s.lora)?;
            let part = |i: usize| Rows { t: &s.qkv, offset: i * w, stride: 3 * w, tokens: l, heads: cfg.heads, dim: cfg.head_dim };
            ops::rms_rope(part(0), &b.q_norm, cfg.qk_eps, &no_rotation, 0)?;
            ops::rms_rope(part(1), &b.k_norm, cfg.qk_eps, &no_rotation, 0)?;
            ops::attention(part(0), part(1), part(2), &s.att)?;
            b.out_proj.forward(&s.att, &s.proj)?;
            crate::dit::side(lo, 1, &s.att, &s.proj, &s.lora)?;
            ops::add(&x, &s.proj)?;
            ops::rms_norm_mod(&x, &b.norm2, cfg.norm_eps, None, &s.h)?;
            b.fc1.forward(&s.h, &s.fc1)?;
            crate::dit::side(lo, 2, &s.h, &s.fc1, &s.lora)?;
            ops::swiglu(&s.fc1, &s.act)?;
            b.fc2.forward(&s.act, &s.proj)?;
            crate::dit::side(lo, 3, &s.act, &s.proj, &s.lora)?;
            ops::add(&x, &s.proj)?;
        }
        ops::rms_norm_mod(&x, &self.final_norm, cfg.norm_eps, None, &x)?;
        Ok(x)
    }
}

/// Video latent [C, T, H, W] -> rows [T * H/2 * W/2, C * 4]: one row per 2x2 patch, features (c, dy, dx).
pub fn patchify(v: &[f32], c: usize, t: usize, h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / PATCH, w / PATCH);
    let mut out = vec![0f32; v.len()];
    for ti in 0..t {
        for yi in 0..hp {
            for xi in 0..wp {
                let row = (ti * hp + yi) * wp + xi;
                for ci in 0..c {
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            out[row * c * 4 + ci * 4 + dy * 2 + dx] = v[((ci * t + ti) * h + yi * 2 + dy) * w + xi * 2 + dx];
                        }
                    }
                }
            }
        }
    }
    out
}

/// The inverse of `patchify`.
pub fn unpatchify(rows: &[f32], c: usize, t: usize, h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / PATCH, w / PATCH);
    let mut out = vec![0f32; rows.len()];
    for ti in 0..t {
        for yi in 0..hp {
            for xi in 0..wp {
                let row = (ti * hp + yi) * wp + xi;
                for ci in 0..c {
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            out[((ci * t + ti) * h + yi * 2 + dy) * w + xi * 2 + dx] = rows[row * c * 4 + ci * 4 + dy * 2 + dx];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Audio latent [C, 2, T] -> rows [2 * T, C], channel-major (every frame of the left channel, then the right).
pub fn pack_audio(a: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0f32; a.len()];
    for ch in 0..2 {
        for ti in 0..t {
            for ci in 0..c {
                out[(ch * t + ti) * c + ci] = a[(ci * 2 + ch) * t + ti];
            }
        }
    }
    out
}

/// The inverse of `pack_audio`.
pub fn unpack_audio(rows: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows.len()];
    for ch in 0..2 {
        for ti in 0..t {
            for ci in 0..c {
                out[(ci * 2 + ch) * t + ti] = rows[(ch * t + ti) * c + ci];
            }
        }
    }
    out
}

/// The sizes of one clip's latents.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// video latent frames, height, width
    pub t: usize,
    pub h: usize,
    pub w: usize,
    /// audio latent frames
    pub audio_t: usize,
}

/// The noise schedule's two shifts (video, audio) and how the sampler carries the audio.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub shift_video: f32,
    pub shift_audio: f32,
    pub audio_scale: f32,
}

impl Default for Schedule {
    fn default() -> Self {
        Schedule { shift_video: 12.0, shift_audio: 3.0, audio_scale: 4.0 }
    }
}

/// A timestep `t` in 0..=1 on the flow's shifted schedule.
pub fn shifted(t: f32, shift: f32) -> f32 {
    shift * t / (1.0 + (shift - 1.0) * t)
}

/// The noise levels of a run of `steps` steps, 1 down to 0 ("simple" schedule over the shifted 1000-level table).
pub fn sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let table: Vec<f32> = (1..=1000).map(|i| shifted(i as f32 / 1000.0, shift)).collect();
    let stride = table.len() as f64 / steps as f64;
    let mut s: Vec<f32> = (0..steps).map(|x| table[table.len() - 1 - (x as f64 * stride) as usize]).collect();
    s.push(0.0);
    s
}

/// Called before each block with its index (cancel checks, progress).
pub type Between<'a> = &'a mut dyn FnMut(usize) -> Result<()>;

/// A keyframe: latents pinned at a pixel frame of the clip, presented to every step and never denoised. A video
/// keyframe is one latent frame (a picture, or a previous clip's last latent) or several (a moving guide: the
/// last frames of a previous clip); an audio keyframe is a stretch of sound (a previous clip's room tone and
/// voice tail).
pub struct KeyframeIn {
    /// pixel frame of the clip the keyframe starts at (24 fps)
    pub frame_index: usize,
    /// normalized video latents [24, vt, H, W] and vt (the clip's H and W)
    pub video: Option<(Vec<f32>, usize)>,
    /// normalized audio latents [32, 2, rt] and rt
    pub audio: Option<(Vec<f32>, usize)>,
}

/// The final layer on rows [start, start + n) of the stream `x`, in chunks: the norm with each row's scale and shift
/// (`t_rows`: its timestep's row of the tables), then `lin`
#[allow(clippy::too_many_arguments)]
fn final_head(dev: &Arc<Device>, o: &Outer, hidden: usize, x: &Tensor, start: usize, n: usize, t_rows: &[i32], lin: &Linear, shift: &Tensor, scale: &Tensor) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(n * lin.outputs());
    let mut done = 0;
    while done < n {
        let m = FINAL_CHUNK.min(n - done);
        let rows = Tensor::new(dev, DType::BF16, &[m, hidden])?;
        rows.copy_rows(0, x, start + done, m)?;
        let table = Tensor::from_bytes(dev, DType::I32, &[m], &t_rows[done..done + m].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let h = Tensor::new(dev, DType::F32, &[m, hidden])?;
        ops::rms_norm_mod(&rows, &o.final_norm, o.final_eps, Some(&Mod { rows: &table, scale, shift }), &h)?;
        let y = Tensor::new(dev, DType::F32, &[m, lin.outputs()])?;
        lin.forward(&h, &y)?;
        out.extend(y.to_f32()?);
        done += m;
    }
    Ok(out)
}

/// A conditioning latent's rows mixed with their noise, drawn afresh from `seed` for every keyframe: a row + (1 - a) noise
fn augment(mut rows: Vec<f32>, a: f32, seed: u64) -> Vec<f32> {
    if a < 1.0 {
        let noise = crate::noise::Mt19937::new(seed).randn(rows.len());
        rows.iter_mut().zip(noise).for_each(|(r, n)| *r = a * *r + (1.0 - a) * n);
    }
    rows
}

/// A video keyframe's rows as the denoiser is given them: its latent [c, vt, h, w] in 2x2 patches, augmented
pub fn keyframe_rows(v: &[f32], c: usize, (vt, h, w): (usize, usize, usize), aug: f32, seed: u64) -> Vec<f32> {
    augment(patchify(v, c, vt, h, w), aug, seed)
}

/// What a clip is conditioned on besides its text: keyframes, and how much the denoiser is told to trust them.
pub struct Conditions {
    pub keyframes: Vec<KeyframeIn>,
    /// a keyframe's video rows are mixed `aug * latent + (1 - aug) * noise` and presented at timestep
    /// max(t, aug) (0.999 by default; lower: trust a degraded anchor less)
    pub visual_aug: f32,
    /// the same for audio rows (1.0: no noise)
    pub audio_aug: f32,
    /// the sampling seed (the augmentation noise is drawn from it, as the reference does)
    pub seed: u64,
    /// the references (ref2va), in the order the prompt presents them
    pub refs: Vec<RefIn>,
    /// the keyframes' and references' latents come mixed with their noise already (P-H3-Image draws it as diffusers
    /// does, from the request's one generator, before the starting noise); `visual_aug` then sets only the timestep
    /// they are presented at
    pub mixed: bool,
}

/// A reference's normalized latents
pub enum RefIn {
    /// a sound (a voice): [32, 2, t]
    Audio { latent: Vec<f32>, t: usize },
    /// a picture: [24, 1, h, w] at its own size
    Image { latent: Vec<f32>, h: usize, w: usize },
    /// a clip: [24, t, h, w], and its sound [32, 2, rt] when it brings one
    Video { latent: Vec<f32>, t: usize, h: usize, w: usize, audio: Option<(Vec<f32>, usize)> },
}

impl RefIn {
    fn block(&self) -> crate::layout::RefBlock {
        use crate::layout::RefBlock;
        match self {
            RefIn::Audio { t, .. } => RefBlock::Audio { t: *t },
            RefIn::Image { h, w, .. } => RefBlock::Image { h: *h, w: *w },
            RefIn::Video { t, h, w, audio, .. } => RefBlock::Video { t: *t, h: *h, w: *w, audio_t: audio.as_ref().map_or(0, |a| a.1) },
        }
    }
}

impl Default for Conditions {
    fn default() -> Self {
        Conditions {
            keyframes: Vec::new(),
            visual_aug: crate::layout::VISUAL_COND_TIMESTEP as f32,
            audio_aug: crate::layout::AUDIO_COND_TIMESTEP as f32,
            seed: 0,
            refs: Vec::new(),
            mixed: false,
        }
    }
}

/// One clip's network: the text tokens, the token layout and the buffers, for the block stack loaded in `blocks`.
pub struct Denoiser<'a> {
    pub blocks: &'a Blocks,
    pub outer: &'a Outer,
    pub shape: Shape,
    pub layout: Layout,
    pub schedule: Schedule,
    pub(crate) text: Tensor,
    text_tags: Option<Vec<i32>>,
    x: Tensor,
    scratch: Scratch,
    /// the stream and the scratch on each further card the blocks are split over (nextcuda: `Blocks::load_split`)
    tail: Vec<(Tensor, Scratch)>,
    /// LoRAs on the blocks, if any
    pub lora: Option<&'a crate::lora::LoraSet>,
    /// the keyframes' rows, embedded once: (first row in the sequence, rows)
    cond_rows: Vec<(usize, Tensor)>,
    /// the timesteps conditioning rows are presented at
    cond_t: (f64, f64),
    /// a masked run's token masks
    pub masks: Option<RowMasks>,
    /// the sampler starts from the noise itself rather than the noise at the first level's scale (pi-H3)
    pub pure_noise: bool,
    /// keep the half-res video rows' states after this block, float32 (MPEG-Diffusion's region head)
    pub capture: Option<(usize, Vec<f32>)>,
    /// a two-track call keeps this block's raw qkv and attention output (the checks of mpeg.rs)
    pub taps: Option<(usize, Vec<(String, Vec<f32>)>)>,
    /// the first call keeps the stages of these blocks (`Trace`)
    pub trace: Option<Trace>,
    /// the call at this noise level keeps what a DWD head decodes (pi-H3)
    pub dwd: Option<DwdCapture>,
    /// a ControlNet and what it runs on (`set_control`)
    control: Option<ControlRun<'a>>,
    /// this load's first clip: measures what it leaves on the cards (`Blocks::warm`). Last, so it drops after every
    /// buffer above is freed
    #[allow(dead_code)] // held for its drop
    warm_probe: Option<WarmProbe<'a>>,
}

/// Each card's free bytes before the first clip of a load took its buffers; on drop (the clip's buffers freed), what
/// is no longer free is what the clip left behind for good - the kernels loaded on first launch, cuBLAS's workspaces -
/// kept in `Blocks::warm`, at most the margin it came out of. A later clip of the same size is the same work with that
/// already paid: without it, the room check refused the second of four identical pictures that the first had fitted
/// (a 2336x1760 edit on the 5070 + 3060 pair: 1.85 GiB free before the first, 1.5 after, the clip needs 0.9 + 0.75;
/// the platform's tjktorop.j1, 2026-12-05). Measured once, right after the clip, so another process's memory does not
/// pass for it
struct WarmProbe<'a> {
    blocks: &'a Blocks,
    cards: Vec<Arc<Device>>,
    before: Vec<u64>,
    margin: u64,
}

impl Drop for WarmProbe<'_> {
    fn drop(&mut self) {
        let mut w = self.blocks.warm.lock().unwrap_or_else(|e| e.into_inner());
        if w.is_none() {
            *w = Some(self.cards.iter().zip(&self.before).map(|(d, b)| warm_left(*b, d.free_or_guess(), self.margin)).collect());
        }
    }
}

/// A ControlNet's per-clip state: its hint rows per video-like segment (on control block 0's card), the audio rows it
/// leaves alone, and the buffers of its stream - on each card a control block is on (`None` on the others)
struct ControlRun<'a> {
    net: &'a crate::control::Control,
    rows: Vec<(usize, Tensor)>,
    audio: Vec<(usize, usize)>,
    zeros: Vec<Option<Tensor>>,
    stream: Vec<Option<Tensor>>,
}

/// What a DWD head decodes (`dwd.rs`): the video rows' hidden states after the last block at the last step, bfloat16
/// [video rows, hidden] in the rows' (t, y, x) order, and the curve point [t_dim] of their timestep
#[derive(Default)]
pub struct DwdCapture {
    /// the noise level of the call to keep (the schedule's last before 0)
    pub at: f32,
    pub hidden: Vec<u8>,
    pub temb: Vec<f32>,
}

/// The stages of some blocks in a run's first call, for a check against arithmetic done elsewhere: `blocks.N.STAGE` as
/// `Blocks::block` names them (`x0` the stream before it, `expert` a MoE block's choices), and the call's `t_emb`
#[derive(Default)]
pub struct Trace {
    pub blocks: Vec<usize>,
    pub done: bool,
    pub kept: std::collections::BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

/// Room a clip keeps free on each card beyond its buffers: the attention workspace, the previous step's tables still
/// alive while the next is made (and, on a load's first clip, the kernels and workspaces that then stay: `WarmProbe`)
const MARGIN: u64 = 768 << 20;

/// The bytes a clip of `tokens` takes on a card: the stream, the scratch, the step's rotation table and rows
pub fn clip_bytes(cfg: &Config, tokens: usize) -> u64 {
    tokens as u64 * 2 * (cfg.hidden + cfg.rot_dim * 4 + 4) as u64 + Scratch::bytes(cfg, tokens)
}

/// A clip's token layout: the prompt's tokens, the canvas, the keyframes and the references
pub fn layout_of(text: usize, shape: Shape, cond: &Conditions) -> Result<Layout> {
    let kfs: Vec<crate::layout::Keyframe> = cond
        .keyframes
        .iter()
        .map(|k| crate::layout::Keyframe { frame_index: k.frame_index as f64, video_latent_t: k.video.as_ref().map(|v| v.1), audio_latent_t: k.audio.as_ref().map(|a| a.1) })
        .collect();
    let refs: Vec<crate::layout::RefBlock> = cond.refs.iter().map(RefIn::block).collect();
    Layout::new(text, shape.t, shape.h, shape.w, shape.audio_t, &kfs, &refs)
}

/// The bytes the text refiner takes while it runs over `text` tokens (its matrices in bfloat16)
pub fn refiner_room(ck: &Checkpoint, cfg: &Config, text: usize) -> u64 {
    let big: usize = ck.entries.values().filter(|e| e.name.starts_with("token_refiner.") || e.name.starts_with("condition_proj.")).map(|e| e.shape.iter().product::<usize>() * 2).sum();
    // (loaded matrix by matrix: the widest one's k-quant bytes beside its expansion; the rest of it is the buffers)
    big as u64 + (text * 2 * (3 * cfg.hidden + 4 * cfg.heads * cfg.head_dim + 3 * cfg.ffn)) as u64 + (512 << 20)
}

/// `clip_bytes` with the margin a clip keeps free: what must be left beside `blocks` (none yet: the
/// whole margin) on their card
pub fn clip_room(cfg: &Config, tokens: usize, blocks: Option<&Blocks>) -> u64 {
    let warm = blocks.and_then(|b| b.warm.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|w| w.first().copied()));
    clip_bytes(cfg, tokens) + margin_left(MARGIN, warm)
}

/// What a first clip left behind on a card: its free bytes before the clip took its buffers less what is free once
/// they are freed, at most the margin it came out of (never below nothing: a card that has more free after is warm)
fn warm_left(before: u64, after: u64, margin: u64) -> u64 {
    before.saturating_sub(after).min(margin)
}

/// The margin a clip still needs on a card, the part an earlier clip left resident taken off
fn margin_left(margin: u64, warm: Option<u64>) -> u64 {
    margin - warm.unwrap_or(0).min(margin)
}

#[cfg(test)]
mod warm_tests {
    use super::{margin_left, warm_left, MARGIN};
    const M: u64 = 1 << 20;

    #[test]
    fn a_second_clip_of_the_same_size_fits_where_the_first_did() {
        // the 5070 on 2026-12-05: 1.85 GiB free before the first clip, 1.5 after; the clip's buffers 0.9 GiB
        let (before, after, buffers) = (1894 * M, 1546 * M, 922 * M);
        assert!(buffers + margin_left(MARGIN, None) <= before, "the first fits");
        assert!(buffers + margin_left(MARGIN, None) > after, "without the warm figure the same clip is refused");
        let w = warm_left(before, after, MARGIN);
        assert_eq!(w, 348 * M);
        assert!(buffers + margin_left(MARGIN, Some(w)) <= after, "with it, it fits");
        // a larger clip is still refused: the warm figure is room once paid, not more room
        assert!(1300 * M + margin_left(MARGIN, Some(w)) > after);
    }

    #[test]
    fn the_warm_figure_never_passes_the_margin_nor_goes_below_nothing() {
        assert_eq!(warm_left(4000 * M, 1000 * M, MARGIN), MARGIN, "another process's memory cannot pass for more than the margin");
        assert_eq!(warm_left(1000 * M, 1200 * M, MARGIN), 0);
        assert_eq!(margin_left(MARGIN, Some(2 * MARGIN)), 0);
        assert_eq!(margin_left(MARGIN, None), MARGIN);
    }
}

/// A tensor's bytes into another of the same size on another card (through host memory)
fn across(src: &Tensor, dst: &Tensor) -> Result<()> {
    dst.buf.write(0, &src.to_bytes()?)
}

impl<'a> Denoiser<'a> {
    /// `text`: the refined text tokens [L, hidden]; `text_tags`: per text token, the modality whose tables it uses
    /// (1 = text; the reference marks some tokens otherwise), or `None` for all text.
    pub fn new(blocks: &'a Blocks, outer: &'a Outer, text: Tensor, text_tags: Option<Vec<i32>>, shape: Shape, schedule: Schedule, cond: &Conditions) -> Result<Denoiser<'a>> {
        let cfg = &blocks.cfg;
        let dev = text.buf.device().clone();
        let layout = layout_of(text.shape[0], shape, cond)?;
        // the keyframes' rows: patches (or stereo rows) through the projections once, the augmentation noise drawn
        // from the seed afresh for every keyframe (the reference restarts the same stream each time; audio rows
        // from seed + 1)
        let mut cond_rows = Vec::new();
        {
            let embed = |rows: Vec<f32>, lin: &Linear| -> Result<Tensor> {
                let n = rows.len() / lin.inputs();
                let input = Tensor::from_bytes(&dev, DType::F32, &[n, lin.inputs()], &f32_bytes(&rows))?;
                let out = Tensor::new(&dev, DType::BF16, &[n, cfg.hidden])?;
                lin.forward(&input, &out)?;
                Ok(out)
            };
            let aug = |rows: Vec<f32>, a: f32, seed: u64| if cond.mixed { rows } else { augment(rows, a, seed) };
            let mut segs = layout.segments.iter().filter(|s| matches!(s.kind, Kind::Cond | Kind::CondAudio | Kind::RefAudio | Kind::RefImg));
            for k in &cond.keyframes {
                if let Some((v, vt)) = &k.video {
                    if v.len() != outer.video_c * vt * shape.h * shape.w {
                        return Err(Error(format!("a video keyframe of {} values for {} x {vt} x {} x {}", v.len(), outer.video_c, shape.h, shape.w)));
                    }
                    let s = segs.next().ok_or("keyframe rows missing from the layout")?;
                    let rows = aug(patchify(v, outer.video_c, *vt, shape.h, shape.w), cond.visual_aug, cond.seed);
                    cond_rows.push((s.start, embed(rows, &outer.video_patch)?));
                }
                if let Some((a, rt)) = &k.audio {
                    if a.len() != outer.audio_c * 2 * rt {
                        return Err(Error(format!("an audio keyframe of {} values for {} x 2 x {rt}", a.len(), outer.audio_c)));
                    }
                    let s = segs.next().ok_or("keyframe rows missing from the layout")?;
                    let rows = aug(pack_audio(a, outer.audio_c, *rt), cond.audio_aug, cond.seed + 1);
                    cond_rows.push((s.start, embed(rows, &outer.audio_patch)?));
                }
            }
            // the references in order (a clip's sound before its pictures), each with the same augmentation
            let sound = |a: &[f32], rt: usize, s: &crate::layout::Segment| -> Result<(usize, Tensor)> {
                if a.len() != outer.audio_c * 2 * rt {
                    return Err(Error(format!("a reference sound of {} values for {} x 2 x {rt}", a.len(), outer.audio_c)));
                }
                Ok((s.start, embed(aug(pack_audio(a, outer.audio_c, rt), cond.audio_aug, cond.seed + 1), &outer.audio_patch)?))
            };
            let picture = |v: &[f32], (t, h, w): (usize, usize, usize), s: &crate::layout::Segment| -> Result<(usize, Tensor)> {
                if v.len() != outer.video_c * t * h * w {
                    return Err(Error(format!("a reference of {} values for {} x {t} x {h} x {w}", v.len(), outer.video_c)));
                }
                Ok((s.start, embed(aug(patchify(v, outer.video_c, t, h, w), cond.visual_aug, cond.seed), &outer.video_patch)?))
            };
            for r in &cond.refs {
                let mut next = || segs.next().ok_or_else(|| Error("reference rows missing from the layout".into()));
                match r {
                    RefIn::Audio { latent, t } if *t > 0 => cond_rows.push(sound(latent, *t, next()?)?),
                    RefIn::Audio { .. } => {}
                    RefIn::Image { latent, h, w } => cond_rows.push(picture(latent, (1, *h, *w), next()?)?),
                    RefIn::Video { latent, t, h, w, audio } => {
                        if let Some((a, rt)) = audio.as_ref().filter(|a| a.1 > 0) {
                            cond_rows.push(sound(a, *rt, next()?)?);
                        }
                        cond_rows.push(picture(latent, (*t, *h, *w), next()?)?);
                    }
                }
            }
        }
        if text.dtype != DType::BF16 || text.shape[1] != cfg.hidden {
            return Err(Error(format!("the text tokens must be bfloat16 [L, {}], got {:?} {:?}", cfg.hidden, text.dtype, text.shape)));
        }
        if text_tags.as_ref().is_some_and(|t| t.len() != text.shape[0] || t.iter().any(|v| !(0..3).contains(v))) {
            return Err(Error("text_tags: one modality (0, 1 or 2) per text token".into()));
        }
        let s = layout.tokens();
        // room for the clip's buffers on each card, asked before anything is allocated: a clip too long for the cards
        // ran 20 steps' worth of setup and then died on a small allocation ("the device refused 42 MiB") with the
        // card full of its own buffers
        {
            let buffers = clip_bytes(cfg, s);
            let cards: Vec<&Arc<Device>> = if blocks.devs.len() > 1 { blocks.devs.iter().collect() } else { vec![&dev] };
            let margin = MARGIN;
            // what an earlier clip of this load left resident came out of this margin, and is still there to use
            let warm = blocks.warm.lock().unwrap_or_else(|e| e.into_inner()).clone();
            for (i, d) in cards.iter().enumerate() {
                // (what the device reports: its cap's rest, never past what the card has free with every process counted)
                let free = d.free_or_guess();
                let left = margin_left(margin, warm.as_ref().and_then(|w| w.get(i).copied()));
                let need = buffers + left;
                if need > free {
                    let fit = free.saturating_sub(left) / (buffers / s as u64);
                    return Err(Error(format!(
                        "this clip has {s} tokens and its buffers need {:.1} GiB on each card; {} has {:.1} GiB free beside the denoiser: at most about {fit} tokens fit (a shorter clip or a smaller canvas)",
                        buffers as f64 / 1073741824.0, d.name(), free as f64 / 1073741824.0)));
                }
            }
        }
        let warm_cards: Vec<Arc<Device>> = if blocks.devs.len() > 1 { blocks.devs.clone() } else { vec![dev.clone()] };
        let measure_warm = blocks.warm.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let warm_before: Vec<u64> = if measure_warm { warm_cards.iter().map(|d| d.free_or_guess()).collect() } else { Vec::new() };
        if blocks.devs.len() > 1 && !blocks.devs[0].same(&dev) {
            return Err(Error("the text tokens must be on the first card of the split denoiser".into()));
        }
        let tail = blocks.devs.iter().skip(1)
            .map(|d| -> Result<(Tensor, Scratch)> { Ok((Tensor::new(d, DType::BF16, &[s, cfg.hidden])?, Scratch::new(d, cfg, s, DType::BF16)?)) })
            .collect::<Result<_>>()?;
        Ok(Denoiser {
            x: Tensor::new(&dev, DType::BF16, &[s, cfg.hidden])?,
            scratch: Scratch::new(&dev, cfg, s, DType::BF16)?,
            tail,
            blocks,
            outer,
            shape,
            layout,
            schedule,
            text,
            text_tags,
            lora: None,
            cond_rows,
            cond_t: (cond.visual_aug as f64, cond.audio_aug as f64),
            masks: None,
            pure_noise: false,
            trace: None,
            capture: None,
            taps: None,
            dwd: None,
            control: None,
            // last: built only once every buffer above was allocated (a refused allocation measures nothing)
            warm_probe: measure_warm.then(|| WarmProbe { blocks, cards: warm_cards, before: warm_before, margin: MARGIN }),
        })
    }

    /// A ControlNet on this clip: `hint` [channels, T, H, W] on the target's latent grid (its channels padded with
    /// zeros to the net's 49); the conditioning rows get zero hints
    pub fn set_control(&mut self, net: &'a crate::control::Control, hint: &[f32], channels: usize) -> Result<()> {
        let sh = self.shape;
        if hint.len() != channels * sh.t * sh.h * sh.w || channels > net.in_dim {
            return Err(Error(format!("a control hint of {} values, {channels} channels, for a {} x {} x {} latent (at most {})", hint.len(), sh.t, sh.h, sh.w,
                                     net.in_dim)));
        }
        // the denoiser's cards (one, unless split); the control blocks are placed among them
        let devs: Vec<Arc<Device>> = if self.blocks.devs.len() > 1 { self.blocks.devs.clone() } else { vec![self.x.buf.device().clone()] };
        if net.dev_of.iter().any(|d| *d >= devs.len()) {
            return Err(Error(format!("the control blocks' cards {:?} are not among the denoiser's {}", net.dev_of, devs.len())));
        }
        let dev = devs[net.card_of(0)].clone();
        let cols = net.in_dim * 4;
        let mut rows = Vec::new();
        for seg in self.layout.segments.iter().filter(|s| matches!(s.kind, Kind::Cond | Kind::RefImg | Kind::Video)) {
            let n = seg.stop - seg.start;
            let mut r = vec![0f32; n * cols];
            if seg.kind == Kind::Video {
                // channel-major patches: the hint's channels first, the rest of the 49 zero
                let p = patchify(hint, channels, sh.t, sh.h, sh.w);
                let w = channels * 4;
                for i in 0..n {
                    r[i * cols..i * cols + w].copy_from_slice(&p[i * w..(i + 1) * w]);
                }
            }
            rows.push((seg.start, Tensor::from_bytes(&dev, DType::F32, &[n, cols], &f32_bytes(&r))?));
        }
        let audio: Vec<(usize, usize)> = self.layout.segments.iter().filter(|s| matches!(s.kind, Kind::Audio | Kind::CondAudio | Kind::RefAudio))
            .map(|s| (s.start, s.stop - s.start)).collect();
        let longest = audio.iter().map(|a| a.1).max().unwrap_or(1).max(1);
        let hidden = self.blocks.cfg.hidden;
        let s = self.layout.tokens();
        let on = |f: &dyn Fn(&Arc<Device>) -> Result<Tensor>| -> Result<Vec<Option<Tensor>>> {
            devs.iter().enumerate().map(|(d, dv)| if net.dev_of.contains(&d) { f(dv).map(Some) } else { Ok(None) }).collect()
        };
        self.control = Some(ControlRun {
            net,
            rows,
            audio,
            zeros: on(&|d| Tensor::from_bytes(d, DType::BF16, &[longest, hidden], &vec![0u8; longest * hidden * 2]))?,
            stream: on(&|d| Tensor::new(d, DType::BF16, &[s, hidden]))?,
        });
        Ok(())
    }

    pub fn tokens(&self) -> usize {
        self.layout.tokens()
    }

    /// Each token's table row and the distinct timesteps at video noise level `sigma`, and per target row (video,
    /// audio) the timestep index the final layer uses.
    fn timesteps(&self, sigma: f32) -> (Timesteps, Vec<i32>, Vec<i32>) {
        let mut ts = Timesteps::with_cond(&self.layout, sigma as f64, self.schedule.shift_video as f64, self.schedule.shift_audio as f64, self.cond_t.0, self.cond_t.1);
        if let (Some(tags), Some(seg)) = (&self.text_tags, self.layout.segment(Kind::Text)) {
            let base = ts.rows[seg.start] - Kind::Text.modality();
            for (r, tag) in ts.rows[seg.start..seg.stop].iter_mut().zip(tags) {
                *r = base + tag;
            }
        }
        let (sv, sa) = (self.layout.segment(Kind::Video).expect("video rows"), self.layout.segment(Kind::Audio).expect("audio rows"));
        let mut fv = vec![ts.video_index as i32; sv.stop - sv.start];
        let mut fa = vec![ts.audio_index as i32; sa.stop - sa.start];
        let Some(m) = &self.masks else { return (ts, fv, fa) };
        // masked rows run at their own timestep: 1 - m * sigma, at most the conditioning timestep (in float32)
        let sigma_v = sigma.max(1e-6);
        let (t_v, t_a) = (ts.values[ts.video_index] as f32, ts.values[ts.audio_index] as f32);
        let pin_v = (t_v as f64).max(self.cond_t.0) as f32;
        let pin_a = (t_a as f64).max(self.cond_t.1) as f32;
        let sigma_a = 1.0 - t_a;
        let rv: Vec<f32> = m.video_rows.iter().map(|m| (1.0 - m * sigma_v).min(pin_v)).collect();
        let ra: Vec<f32> = m.audio_rows.iter().map(|m| (1.0 - m * sigma_a).min(pin_a)).collect();
        let video_masked = m.video_rows.iter().any(|v| *v < 1.0 - 1e-3);
        let audio_masked = m.audio_rows.iter().any(|v| *v < 1.0 - 1e-3);
        let mut values = ts.values.clone();
        if video_masked {
            values.extend(rv.iter().map(|v| *v as f64));
        }
        if audio_masked {
            values.extend(ra.iter().map(|v| *v as f64));
        }
        values.sort_by(f64::total_cmp);
        values.dedup();
        let index = |t: f64| values.iter().position(|v| *v == t).expect("every timestep is in the list") as i32;
        for r in ts.rows.iter_mut() {
            let (old, modality) = (*r / 3, *r % 3);
            *r = index(ts.values[old as usize]) * 3 + modality;
        }
        if video_masked {
            for (i, t) in rv.iter().enumerate() {
                let k = index(*t as f64);
                ts.rows[sv.start + i] = k * 3 + Kind::Video.modality();
                fv[i] = k;
            }
        } else {
            fv.iter_mut().for_each(|f| *f = index(ts.values[ts.video_index]));
        }
        if audio_masked {
            for (i, t) in ra.iter().enumerate() {
                let k = index(*t as f64);
                ts.rows[sa.start + i] = k * 3 + Kind::Audio.modality();
                fa[i] = k;
            }
        } else {
            fa.iter_mut().for_each(|f| *f = index(ts.values[ts.audio_index]));
        }
        ts.video_index = index(ts.values[ts.video_index]) as usize;
        ts.audio_index = index(ts.values[ts.audio_index]) as usize;
        ts.values = values;
        (ts, fv, fa)
    }

    /// The network at video noise level `sigma`: latents in, velocities out (video [C, T, H, W], audio [C, 2, T]),
    /// with the reference's sign (it returns the negated head outputs).
    pub fn net(&mut self, video: &[f32], audio: &[f32], sigma: f32, between: Between) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = self.blocks.cfg;
        let (o, sh) = (self.outer, self.shape);
        let dev = self.x.buf.device().clone();
        let (ts, final_v, final_a) = self.timesteps(sigma);
        let t_emb = ts.embeddings(&o.t_table, cfg.t_dim);
        let step = Step::new(&dev, self.blocks, &ts.rows, &self.layout.positions, &o.inv_freq, &t_emb)?;

        // embed: the patch projections write bfloat16 rows, copied into place after the text
        let seg = |k: Kind| self.layout.segment(k).ok_or_else(|| Error(format!("no {k:?} rows in the layout")));
        let (ts_text, ts_audio, ts_video) = (seg(Kind::Text)?, seg(Kind::Audio)?, seg(Kind::Video)?);
        // (a few thousand rows at a time, straight into the stream: a long clip's in one piece were another 0.8 GB)
        let embed = |rows: Vec<f32>, start: usize, n: usize, lin: &Linear| -> Result<()> {
            let k = lin.inputs();
            for at in (0..n).step_by(FINAL_CHUNK) {
                let m = FINAL_CHUNK.min(n - at);
                let input = Tensor::from_bytes(&dev, DType::F32, &[m, k], &f32_bytes(&rows[at * k..(at + m) * k]))?;
                lin.forward(&input, &*self.x.rows(start + at, m)?)?;
            }
            Ok(())
        };
        let nv = ts_video.stop - ts_video.start;
        let na = ts_audio.stop - ts_audio.start;
        self.x.copy_rows(ts_text.start, &self.text, 0, ts_text.stop - ts_text.start)?;
        embed(pack_audio(audio, o.audio_c, sh.audio_t), ts_audio.start, na, &o.audio_patch)?;
        embed(patchify(video, o.video_c, sh.t, sh.h, sh.w), ts_video.start, nv, &o.video_patch)?;
        for (start, rows) in &self.cond_rows {
            self.x.copy_rows(*start, rows, 0, rows.shape[0])?;
        }

        // the ControlNet, where it acts at this noise level: its own tables for the same rows and positions
        let control = self.control.as_ref().filter(|c| c.net.active(sigma));
        let cstep = match control {
            Some(c) => {
                // the stream before block 0, onto control block 0's card
                let first = c.stream[c.net.card_of(0)].as_ref().ok_or("no control stream on control block 0's card")?;
                if c.net.card_of(0) == 0 {
                    first.copy_rows(0, &self.x, 0, self.layout.tokens())?;
                } else {
                    across(&self.x, first)?;
                }
                Some(Step::new(&dev, &c.net.blocks, &ts.rows, &self.layout.positions, &o.inv_freq, &t_emb)?)
            }
            None => None,
        };
        // the card the control stream is on now
        let mut ccard = control.map_or(0, |c| c.net.card_of(0));
        // the stream to card `to` from card `from` (through host memory: a step's rows, twice a step when split)
        let move_to = |from: usize, to: usize, x0: &Tensor, tail: &[(Tensor, Scratch)]| -> Result<()> {
            let src = if from == 0 { x0 } else { &tail[from - 1].0 };
            let dst = if to == 0 { x0 } else { &tail[to - 1].0 };
            dst.buf.write(0, &src.to_bytes()?)
        };
        let mut card = 0;
        for i in 0..self.blocks.blocks.len() {
            between(i)?;
            let lora = self.lora.and_then(|l| l.blocks.get(i));
            let c = self.blocks.card_of(i);
            if c != card {
                move_to(card, c, &self.x, &self.tail)?;
                card = c;
            }
            let (x, sc) = if card == 0 { (&self.x, &self.scratch) } else { (&self.tail[card - 1].0, &self.tail[card - 1].1) };
            match self.trace.as_mut().filter(|t| !t.done && t.blocks.contains(&i)) {
                None => self.blocks.block(i, x, &step, sc, lora, None)?,
                Some(t) => {
                    let mut keep = |name: &str, v: &Tensor| -> Result<()> {
                        t.kept.insert(format!("blocks.{i}.{name}"), (v.shape.clone(), v.to_f32()?));
                        Ok(())
                    };
                    keep("x0", x)?;
                    self.blocks.block(i, x, &step, sc, lora, Some(&mut keep))?;
                    if let Some(c) = self.blocks.moe.as_ref().and_then(|m| m.chosen(i)) {
                        t.kept.insert(format!("blocks.{i}.expert"), (vec![c.len()], c.iter().map(|e| *e as f32).collect()));
                    }
                    t.kept.insert("t_emb".into(), (vec![t_emb.len() / cfg.t_dim, cfg.t_dim], t_emb.clone()));
                    t.kept.insert("rows".into(), (vec![ts.rows.len()], ts.rows.iter().map(|r| *r as f32).collect()));
                }
            }
            if let Some((_, states)) = self.capture.as_mut().filter(|(b, _)| *b == i) {
                *states = x.rows(ts_video.start, nv)?.to_f32()?;
            }
            if let (Some(c), Some(cs)) = (control, cstep.as_ref()) {
                if let Some(k) = c.net.at.iter().position(|l| *l == i) {
                    let kc = c.net.card_of(k);
                    fn pick(v: &[Option<Tensor>], d: usize) -> Result<&Tensor> {
                        v[d].as_ref().ok_or_else(|| Error(format!("no control buffer on card {d}")))
                    }
                    if kc != ccard {
                        across(pick(&c.stream, ccard)?, pick(&c.stream, kc)?)?;
                        ccard = kc;
                    }
                    let stream = pick(&c.stream, kc)?;
                    // the control card's scratch: its projection buffer is free between blocks, so it holds start's
                    // copy and each block's addition (a 12 GB card has no room for two more streams' worth)
                    let ksc = if kc == 0 { &self.scratch } else { &self.tail[kc - 1].1 };
                    if k == 0 {
                        let rows: Vec<(usize, &Tensor)> = c.rows.iter().map(|(a, t)| (*a, t)).collect();
                        c.net.start(stream, &*ksc.between(cfg.hidden)?, &rows)?;
                    }
                    let skip = &*ksc.between(cfg.hidden)?;
                    c.net.addition(k, stream, skip, cs, ksc, (&c.audio, pick(&c.zeros, kc)?))?;
                    // added where the denoiser's stream is: this card, or the other through host memory (its scratch's
                    // projection, free between blocks)
                    if kc == card {
                        ops::add(x, skip)?;
                    } else {
                        let here = sc.between(cfg.hidden)?;
                        across(skip, &here)?;
                        ops::add(x, &here)?;
                    }
                }
            }
        }

        if card != 0 {
            move_to(card, 0, &self.x, &self.tail)?;
        }
        if let Some(c) = self.dwd.as_mut().filter(|c| c.at == sigma) {
            c.hidden = self.x.rows(ts_video.start, nv)?.to_bytes()?;
            c.temb = t_emb[ts.video_index * cfg.t_dim..][..cfg.t_dim].to_vec();
        }
        // final layer, per stream, in chunks of rows
        let (shift, scale) = o.final_tables(&cfg, &t_emb);
        let r = ts.values.len();
        let shift = Tensor::from_bytes(&dev, DType::F32, &[r, cfg.hidden], &f32_bytes(&shift))?;
        let scale = Tensor::from_bytes(&dev, DType::F32, &[r, cfg.hidden], &f32_bytes(&scale))?;
        let head = |start: usize, n: usize, t_rows: &[i32], lin: &Linear| final_head(&dev, o, cfg.hidden, &self.x, start, n, t_rows, lin, &shift, &scale);
        let v = head(ts_video.start, nv, &final_v, &o.video_out)?;
        let a = head(ts_audio.start, na, &final_a, &o.audio_out)?;
        if let Some(t) = self.trace.as_mut().filter(|t| !t.done) {
            t.done = true;
            for (name, start, n, rows, out) in [("video", ts_video.start, nv, &final_v, &v), ("audio", ts_audio.start, na, &final_a, &a)] {
                t.kept.insert(format!("final.{name}.in"), (vec![n, cfg.hidden], self.x.rows(start, n)?.to_f32()?));
                t.kept.insert(format!("final.{name}.rows"), (vec![n], rows.iter().map(|r| *r as f32).collect()));
                t.kept.insert(format!("final.{name}.out"), (vec![n, out.len() / n], out.clone()));
            }
        }
        let mut v = unpatchify(&v, o.video_c, sh.t, sh.h, sh.w);
        let mut a = unpack_audio(&a, o.audio_c, sh.audio_t);
        v.iter_mut().chain(a.iter_mut()).for_each(|x| *x = -*x);
        Ok((v, a))
    }

    /// MPEG-Diffusion's network call (mpeg.rs): the half-res clip `lr` [C, T, H, W] (this denoiser's shape), the
    /// full-res latent `hr` [C, T, 2H, 2W] of which only `tt`'s region is in the sequence, the sound, at `sigma` ->
    /// velocities (half-res video, full-res video - zero outside the region -, audio), with the reference's sign
    pub fn net_two_track(&mut self, tt: &crate::mpeg::TwoTrack, lr: &[f32], hr: &[f32], audio: &[f32], sigma: f32, between: Between)
                         -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let cfg = self.blocks.cfg;
        let (o, sh) = (self.outer, self.shape);
        let dev = self.x.buf.device().clone();
        if self.masks.is_some() || self.control.is_some()
            || self.layout.segments.iter().any(|s| matches!(s.kind, Kind::RefImg | Kind::RefAudio)) {
            return Err(Error("two-track steps take text, keyframes and sound: no references, masks or ControlNet".into()));
        }
        let (ts, final_v, final_a) = self.timesteps(sigma);
        let p = &tt.plan;
        let nh = p.hr_count();
        let mut rows = ts.rows.clone();
        rows.extend(std::iter::repeat_n(ts.video_index as i32 * 3 + Kind::Video.modality(), nh));
        // the keyframes' full-res rows: their half-res rows' table row (the conditioning timestep, video-like)
        rows.extend(tt.cond.table_from.iter().map(|r| ts.rows[*r]));
        let t_emb = ts.embeddings(&o.t_table, cfg.t_dim);
        let step = Step::new(&dev, self.blocks, &rows, &tt.positions, &o.inv_freq, &t_emb)?;
        let seg = |k: Kind| self.layout.segment(k).ok_or_else(|| Error(format!("no {k:?} rows in the layout")));
        let (ts_text, ts_audio, ts_video) = (seg(Kind::Text)?, seg(Kind::Audio)?, seg(Kind::Video)?);
        let x = &tt.x;
        // (in chunks, straight into the stream, as `net` does)
        let embed = |rows: &[f32], start: usize, n: usize, lin: &Linear| -> Result<()> {
            let k = lin.inputs();
            for at in (0..n).step_by(FINAL_CHUNK) {
                let m = FINAL_CHUNK.min(n - at);
                let input = Tensor::from_bytes(&dev, DType::F32, &[m, k], &f32_bytes(&rows[at * k..(at + m) * k]))?;
                lin.forward(&input, &*x.rows(start + at, m)?)?;
            }
            Ok(())
        };
        let nv = ts_video.stop - ts_video.start;
        let na = ts_audio.stop - ts_audio.start;
        let pw = o.video_c * PATCH * PATCH;
        let hr_all = patchify(hr, o.video_c, sh.t, 2 * sh.h, 2 * sh.w);
        let hr_rows: Vec<f32> = p.hr_index.iter().flat_map(|i| hr_all[i * pw..(i + 1) * pw].iter().copied()).collect();
        x.copy_rows(ts_text.start, &self.text, 0, ts_text.stop - ts_text.start)?;
        embed(&pack_audio(audio, o.audio_c, sh.audio_t), ts_audio.start, na, &o.audio_patch)?;
        embed(&patchify(lr, o.video_c, sh.t, sh.h, sh.w), ts_video.start, nv, &o.video_patch)?;
        // the keyframes' half-res rows (and the sound's), embedded once, as `net` puts them in place
        for (start, rows) in &self.cond_rows {
            x.copy_rows(*start, rows, 0, rows.shape[0])?;
        }
        if nh > 0 {
            embed(&hr_rows, ts_video.stop, nh, &o.video_patch)?;
        }
        let nc = tt.cond.rows();
        if nc > 0 {
            if tt.cond.patches.len() != nc * pw {
                return Err(Error(format!("the keyframes' full-res rows: {} values for {nc} rows", tt.cond.patches.len())));
            }
            embed(&tt.cond.patches, ts_video.stop + nh, nc, &o.video_patch)?;
        }
        for i in 0..self.blocks.blocks.len() {
            between(i)?;
            let lora = self.lora.and_then(|l| l.blocks.get(i));
            if self.taps.as_ref().is_some_and(|(b, _)| *b == i) {
                let mut got = Vec::new();
                let mut keep = |name: &str, t: &Tensor| -> Result<()> {
                    if name == "qkv" || name == "att" {
                        got.push((name.to_string(), t.to_f32()?));
                    }
                    Ok(())
                };
                self.blocks.block_split(i, x, &step, &tt.scratch, lora, Some(&mut keep), Some(tt))?;
                if let Some((_, v)) = self.taps.as_mut() {
                    v.extend(got);
                }
            } else {
                self.blocks.block_split(i, x, &step, &tt.scratch, lora, None, Some(tt))?;
            }
        }
        let (shift, scale) = o.final_tables(&cfg, &t_emb);
        let r = ts.values.len();
        let shift = Tensor::from_bytes(&dev, DType::F32, &[r, cfg.hidden], &f32_bytes(&shift))?;
        let scale = Tensor::from_bytes(&dev, DType::F32, &[r, cfg.hidden], &f32_bytes(&scale))?;
        let v = final_head(&dev, o, cfg.hidden, x, ts_video.start, nv, &final_v, &o.video_out, &shift, &scale)?;
        let vh = final_head(&dev, o, cfg.hidden, x, ts_video.stop, nh, &vec![ts.video_index as i32; nh], &o.video_out, &shift, &scale)?;
        let a = final_head(&dev, o, cfg.hidden, x, ts_audio.start, na, &final_a, &o.audio_out, &shift, &scale)?;
        let mut full = vec![0f32; 4 * nv * pw];
        for (k, i) in p.hr_index.iter().enumerate() {
            full[i * pw..(i + 1) * pw].copy_from_slice(&vh[k * pw..(k + 1) * pw]);
        }
        let mut v = unpatchify(&v, o.video_c, sh.t, sh.h, sh.w);
        let mut vh = unpatchify(&full, o.video_c, sh.t, 2 * sh.h, 2 * sh.w);
        let mut a = unpack_audio(&a, o.audio_c, sh.audio_t);
        v.iter_mut().chain(vh.iter_mut()).chain(a.iter_mut()).for_each(|x| *x = -*x);
        Ok((v, vh, a))
    }

    /// `denoised` for a two-track step: (half-res x, full-res x, audio as the sampler carries it) -> their denoised
    /// estimates (the full-res one equal to x outside the region: its velocity is zero there)
    pub fn denoised_two_track(&mut self, tt: &crate::mpeg::TwoTrack, xv: &[f32], xh: &[f32], xa: &[f32], sigma: f32, between: Between)
                              -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let sc = self.schedule;
        let sigma_v = (sigma * 1000.0 / 1000.0).max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v as f64, sc.shift_video as f64, sc.shift_audio as f64) as f32;
        let carry = sigma_a / sigma_v;
        let audio_in: Vec<f32> = xa.iter().map(|x| x * carry).collect();
        let (out_v, out_h, out_a) = self.net_two_track(tt, xv, xh, &audio_in, sigma, between)?;
        let k = 1.0 + (sc.audio_scale - 1.0) * sigma_a;
        let dv = xv.iter().zip(&out_v).map(|(x, o)| x - o * sigma).collect();
        let dh = xh.iter().zip(&out_h).map(|(x, o)| x - o * sigma).collect();
        let da = xa.iter().zip(audio_in.iter().zip(&out_a)).map(|(x, (ai, o))| x - ((1.0 - sc.audio_scale) * ai + k * o) * sigma).collect();
        Ok((dv, dh, da))
    }

    /// The model as the sampler sees it: x (video, and audio as the sampler carries it) at `sigma` -> the denoised
    /// estimates, in the same spaces.
    pub fn denoised(&mut self, xv: &[f32], xa: &[f32], sigma: f32, between: Between) -> Result<(Vec<f32>, Vec<f32>)> {
        let sc = self.schedule;
        // the model receives sigma as timestep = sigma * 1000 and divides again, in float32
        let sigma_v = (sigma * 1000.0 / 1000.0).max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v as f64, sc.shift_video as f64, sc.shift_audio as f64) as f32;
        let carry = sigma_a / sigma_v;
        let audio_in: Vec<f32> = xa.iter().map(|x| x * carry).collect();
        let (mut out_v, mut out_a) = self.net(xv, &audio_in, sigma, between)?;
        if let Some(m) = &self.masks {
            // masked rows predict at mask * sigma: their velocity scaled to match the outer conversion
            let n = m.video_px.len();
            out_v.iter_mut().enumerate().for_each(|(i, v)| *v *= m.video_px[i % n]);
            let at = m.audio_px.len();
            out_a.iter_mut().enumerate().for_each(|(i, v)| *v *= m.audio_px[i % at]);
        }
        let k = 1.0 + (sc.audio_scale - 1.0) * sigma_a;
        let dv = xv.iter().zip(&out_v).map(|(x, o)| x - o * sigma).collect();
        let da = xa.iter().zip(audio_in.iter().zip(&out_a)).map(|(x, (ai, o))| x - ((1.0 - sc.audio_scale) * ai + k * o) * sigma).collect();
        Ok((dv, da))
    }
}

/// A masked run (regenerate part of a clip, or extend one): the source latents, and per latent pixel / audio frame
/// whether to generate it (1) or keep the source (0). As the reference does it (ComfyUI's inpainting sampler with
/// H3's `scale_latent_inpaint` and per-token timesteps): the kept parts are put back, almost clean, before every
/// step and in every estimate; the model sees them at the conditioning timestep and its velocity there is zeroed.
pub struct Inpaint {
    /// normalized video latents [24, T, H, W] and audio latents [32, 2, At] (the model's own scale)
    pub source_v: Vec<f32>,
    pub source_a: Vec<f32>,
    /// [T, H, W] and [At], 1 = generate
    pub mask_v: Vec<f32>,
    pub mask_a: Vec<f32>,
}

/// The masks pooled to the tokens: a video token (2x2 latent pixels) generates if any of its pixels does.
pub struct RowMasks {
    /// per video token row, per audio row (channel-major, both channels alike)
    pub video_rows: Vec<f32>,
    pub audio_rows: Vec<f32>,
    /// the token mask back on the latent pixels [T, H, W]; per audio frame [At]
    pub video_px: Vec<f32>,
    pub audio_px: Vec<f32>,
}

impl RowMasks {
    pub fn new(inp: &Inpaint, sh: Shape) -> RowMasks {
        let (t, h, w) = (sh.t, sh.h, sh.w);
        let (hp, wp) = (h / PATCH, w / PATCH);
        let mut video_rows = vec![0f32; t * hp * wp];
        let mut video_px = vec![0f32; t * h * w];
        for ti in 0..t {
            for y in 0..hp {
                for x in 0..wp {
                    let mut m = 0f32;
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            m = m.max(inp.mask_v[(ti * h + y * 2 + dy) * w + x * 2 + dx]);
                        }
                    }
                    let m = (m * 256.0).ceil() / 256.0;
                    video_rows[(ti * hp + y) * wp + x] = m;
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            video_px[(ti * h + y * 2 + dy) * w + x * 2 + dx] = m;
                        }
                    }
                }
            }
        }
        let audio_px: Vec<f32> = inp.mask_a.iter().map(|m| (m * 256.0).ceil() / 256.0).collect();
        let audio_rows = (0..2).flat_map(|_| audio_px.iter().copied()).collect();
        RowMasks { video_rows, audio_rows, video_px, audio_px }
    }
}

/// Called after each sampler step with its index and the denoised video and audio.
pub type OnStep<'a> = &'a mut dyn FnMut(usize, &[f32], &[f32]) -> Result<()>;

/// Euler sampling from noise (video [C, T, H, W], audio [C, 2, T]) over `sigmas`. `on_step(i, denoised video,
/// denoised audio)` after each step; `between(step, block)` before each block. Returns the latents, the audio back
/// in the model's own scale.
pub fn sample(
    d: &mut Denoiser,
    noise_v: &[f32],
    noise_a: &[f32],
    sigmas: &[f32],
    on_step: OnStep,
    between: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    sample_masked(d, noise_v, noise_a, sigmas, None, on_step, between)
}

/// `sample`, with a masked run when `inpaint` is given (the denoiser's `masks` must be set from it).
pub fn sample_masked(
    d: &mut Denoiser,
    noise_v: &[f32],
    noise_a: &[f32],
    sigmas: &[f32],
    inpaint: Option<&Inpaint>,
    on_step: OnStep,
    between: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (sv, sa) = start_scales(d.pure_noise, d.schedule, sigmas[0]);
    let xv: Vec<f32> = noise_v.iter().map(|n| n * sv).collect();
    let xa: Vec<f32> = noise_a.iter().map(|n| n * sa).collect();
    sample_from(d, xv, xa, noise_v, sigmas, inpaint, on_step, between)
}

/// What the starting noise is multiplied by, video and audio as the sampler carries them: the first level (ComfyUI's
/// start), or with `pure_noise` the noise itself in both streams' own spaces (LakonLab's) - the audio then carried at
/// `sigma0 / sigma0_audio`, the sampler's audio being the audio latent times sigma / sigma_audio
pub fn start_scales(pure_noise: bool, sc: Schedule, s0: f32) -> (f32, f32) {
    if !pure_noise {
        return (s0, s0);
    }
    let sa = time_shift_sigma(s0.max(1e-6) as f64, sc.shift_video as f64, sc.shift_audio as f64) as f32;
    (1.0, s0.max(1e-6) / sa)
}

/// `sample_masked` from a given start at `sigmas[0]` rather than noise alone: an img2img's `(1 - s0) x + s0 noise`
/// (the audio in the sampler's space, as the noise is)
#[allow(clippy::too_many_arguments)]
pub fn sample_from(
    d: &mut Denoiser,
    mut xv: Vec<f32>,
    mut xa: Vec<f32>,
    noise_v: &[f32],
    sigmas: &[f32],
    inpaint: Option<&Inpaint>,
    on_step: OnStep,
    between: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let scale = d.schedule.audio_scale;
    for i in 0..sigmas.len() - 1 {
        let (s, next) = (sigmas[i], sigmas[i + 1]);
        let (dv, da) = estimate(d, &xv, &xa, s, inpaint, noise_v, &mut |b| between(i, b))?;
        on_step(i, &dv, &da)?;
        for (x, dn) in xv.iter_mut().zip(&dv).chain(xa.iter_mut().zip(&da)) {
            let slope = (*x - dn) / s;
            *x += slope * (next - s);
        }
    }
    xa.iter_mut().for_each(|x| *x /= scale);
    Ok((xv, xa))
}

/// The denoised estimates at (x, sigma), as the sampler sees them; with a masked run the kept parts put back (as
/// ComfyUI's inpainting wrapper does around the model) before the model and in its estimates
fn estimate(d: &mut Denoiser, xv: &[f32], xa: &[f32], s: f32, inpaint: Option<&Inpaint>, noise_v: &[f32], between: Between)
            -> Result<(Vec<f32>, Vec<f32>)> {
    let scale = d.schedule.audio_scale;
    match (inpaint, &d.masks) {
        (Some(p), Some(m)) => {
            // the source in the sampler's space (the audio carried x audio_scale)
            let li_a: Vec<f32> = p.source_a.iter().map(|v| v * scale).collect();
            // the kept parts put back almost clean: 0.999 source + 0.001 noise (video), the audio rescaled for the
            // model to see it clean; inside a partly generated token the kept pixels follow x
            let aug = crate::layout::VISUAL_COND_TIMESTEP as f32;
            let (n, at) = (m.video_px.len(), p.mask_a.len());
            let xv2: Vec<f32> = (0..xv.len())
                .map(|j| {
                    let (mk, tok) = (p.mask_v[j % n], m.video_px[j % n]);
                    let mut inj = aug * p.source_v[j] + (1.0 - aug) * noise_v[j];
                    if mk < 1.0 {
                        let wgt = ((tok - mk) / (1.0 - mk).max(1e-6)).clamp(0.0, 1.0);
                        inj += wgt * (xv[j] - inj);
                    }
                    xv[j] * mk + inj * (1.0 - mk)
                })
                .collect();
            let sigma_v = s.max(1e-6);
            let sigma_a = time_shift_sigma(sigma_v as f64, d.schedule.shift_video as f64, d.schedule.shift_audio as f64) as f32;
            let factor = (sigma_v / sigma_a) / scale;
            let xa2: Vec<f32> = (0..xa.len()).map(|j| {
                let mk = p.mask_a[j % at];
                xa[j] * mk + li_a[j] * factor * (1.0 - mk)
            }).collect();
            let (dv, da) = d.denoised(&xv2, &xa2, s, between)?;
            let dv = (0..dv.len()).map(|j| dv[j] * p.mask_v[j % n] + p.source_v[j] * (1.0 - p.mask_v[j % n])).collect::<Vec<f32>>();
            let da = (0..da.len()).map(|j| da[j] * p.mask_a[j % at] + li_a[j] * (1.0 - p.mask_a[j % at])).collect::<Vec<f32>>();
            Ok((dv, da))
        }
        _ => d.denoised(xv, xa, s, between),
    }
}

/// `sample_masked` with any of the shared samplers (ComfyUI's, nextcuda_diffusion::samplers): the video and the
/// carried audio stepped as one vector; `seed` seeds the stochastic samplers' draws. Euler takes the path above.
#[allow(clippy::too_many_arguments)]
pub fn sample_with(
    d: &mut Denoiser,
    sampler: nextcuda_diffusion::Sampler,
    noise_v: &[f32],
    noise_a: &[f32],
    sigmas: &[f32],
    inpaint: Option<&Inpaint>,
    seed: u64,
    on_step: OnStep,
    between: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if sampler == nextcuda_diffusion::Sampler::Euler {
        return sample_masked(d, noise_v, noise_a, sigmas, inpaint, on_step, between);
    }
    let scale = d.schedule.audio_scale;
    let nv = noise_v.len();
    let s0 = sigmas[0];
    let x: Vec<f32> = noise_v.iter().chain(noise_a).map(|n| n * s0).collect();
    let step = std::cell::Cell::new(0usize);
    let last = std::cell::RefCell::new((Vec::new(), Vec::new()));
    let failed = std::cell::RefCell::new(None::<Error>);
    let mut model = |x: &[f32], s: f32| -> std::result::Result<Vec<f32>, String> {
        let i = step.get();
        let (dv, da) = estimate(d, &x[..nv], &x[nv..], s, inpaint, noise_v, &mut |b| between(i, b)).map_err(|e| e.0)?;
        let out = dv.iter().chain(&da).copied().collect();
        *last.borrow_mut() = (dv, da);
        Ok(out)
    };
    let mut rng = crate::rng::Rng::new(seed ^ 0x5eed_5a3d);
    let mut noise = |m: usize| -> Vec<f32> { (0..m).map(|_| rng.normal()).collect() };
    let mut progress = |i: usize| {
        step.set(i + 1);
        if failed.borrow().is_none() {
            let l = last.borrow();
            if let Err(e) = on_step(i, &l.0, &l.1) {
                *failed.borrow_mut() = Some(e);
            }
        }
    };
    let out = nextcuda_diffusion::samplers::sample(sampler, &mut model, x, sigmas, &mut noise, &mut progress).map_err(Error);
    if let Some(e) = failed.into_inner() {
        return Err(e);
    }
    let out = out?;
    let lastsig = *sigmas.last().unwrap_or(&0.0);
    let k = if lastsig > 0.0 { 1.0 / (1.0 - lastsig) } else { 1.0 };
    let xv = out[..nv].iter().map(|v| v * k).collect();
    let xa = out[nv..].iter().map(|v| v * k / scale).collect();
    Ok((xv, xa))
}

/// The outer parts must fit the blocks they were loaded with.
pub fn check_fits(cfg: &Config, o: &Outer) -> Result<()> {
    if o.video_patch.outputs() != cfg.hidden || o.audio_patch.outputs() != cfg.hidden || o.final_w.len() != 2 * cfg.hidden * cfg.t_dim {
        return Err(Error("the patch projections or the final layer do not fit the blocks".into()));
    }
    if o.inv_freq.len() * 6 != cfg.rot_dim {
        return Err(Error("the rotation frequencies do not fit the blocks".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_round_trip() {
        let (c, t, h, w) = (3, 2, 4, 6);
        let v: Vec<f32> = (0..c * t * h * w).map(|i| i as f32).collect();
        let rows = patchify(&v, c, t, h, w);
        // row 0 is the top-left patch of frame 0; its first four features are channel 0's 2x2
        assert_eq!(&rows[..4], &[0.0, 1.0, 6.0, 7.0]);
        assert_eq!(unpatchify(&rows, c, t, h, w), v);
        let a: Vec<f32> = (0..4 * 2 * 5).map(|i| i as f32).collect();
        let r = pack_audio(&a, 4, 5);
        // row 1 = left channel, frame 1: a[c, 0, 1] for c in 0..4
        assert_eq!(&r[4..8], &[1.0, 11.0, 21.0, 31.0]);
        assert_eq!(unpack_audio(&r, 4, 5), a);
    }

    #[test]
    fn sigma_schedule_matches_the_reference() {
        // the reference's 8-step schedule at shift 12 (from a run dump)
        let want = [1.0, 0.988_235_3, 0.972_973, 0.952_381, 0.923_076_9, 0.878_048_8, 0.8, 0.631_578_9, 0.0];
        let got = sigmas(8, 12.0);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
    }

    #[test]
    fn pika_flex_knots_go_through_the_video_shift() {
        // Pika H3 Flex: knots 1000/750/500/250/100/40/0 at video shift 12
        let got: Vec<f32> = [1000.0, 750.0, 500.0, 250.0, 100.0, 40.0, 0.0].iter().map(|k| shifted(k / 1000.0, 12.0)).collect();
        let want = [1.0, 0.972_973, 0.923_076_9, 0.8, 0.571_428_6, 0.333_333_3, 0.0];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
    }
}
