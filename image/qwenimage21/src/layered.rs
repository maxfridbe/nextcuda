//! Qwen-Image-Layered in Rust and CUDA: one picture taken apart into RGBA layers (diffusers'
//! QwenImageLayeredPipeline; nextsycl's `image/qwenimagelayered` is the port this follows, docs/ports there). It is the
//! Qwen-Image 20B MMDiT (`q2512::dit`, the blocks that fit on the card and the rest streamed from host memory each
//! step) with a layer-aware RoPE and an "is RGB" timestep embedding, the Qwen2.5-VL 7B text encoder as a GGUF (the same
//! weights as Qwen-Image's, streamed a layer at a time) and an RGBA VAE (`q2512::vae` reading diffusers' names).
//!
//! ```text
//!   picture (RGBA) -> scaled to about resolution^2 pixels (the pipeline's sides, floored to the 16-pixel grid)
//!   caption -> chat template -> Qwen2.5-VL 7B -> last hidden state, the template's 34 tokens dropped, 512 at most
//!   picture -> VAE encoder -> normalized latents -> 2 x 2 patches                                  (one frame)
//!   noise [layers + 1 frames] (seeded) -> the transformer sees [noise frames | the picture's frame]: frame f at RoPE
//!     frame position f, the picture's at -1; text from max(h/2, w/2, layers + 1) on every axis
//!   Euler over sigmas linspace(1, 0) shifted by mu = sqrt(picture tokens / 256) (linear time shift), true guidance with
//!     each token's norm put back; the velocity of the noise frames only
//!   latents -> VAE decoder, frames 1.. (frame 0 is the model's read-back of the picture, dropped) -> RGBA layers
//! ```
//!
//! The caption is the request's: the server writes one with a describer when the caller gives none (no captioner is
//! loaded beside the transformer on a 12 GB card).

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{DevBuf, Gpu};
use nextcuda_diffusion::kernels::Nsd;
use nextcuda_gguf::Gguf;
use nextcuda_image::{At, Defaults, EngineOption, Error, ImageEngine, ImageRequest, LayersOutput, LayersRequest, LoadOptions, ModelFiles, Picture, Result,
                     Sampler, Schedule, Step};
use nextcuda_qwen3vl::GgufTextEncoder;

use crate::ffi;
use crate::q2512::{dit, vae, PREFIX};
use crate::rust::noise;

pub const ARCH: &str = "qwen-image-layered";
pub const ROLES: &[&str] = &["transformer", "text-encoder", "vae"];

/// the latent channels of a frame
const Z: usize = 16;
/// at most this many caption tokens (the pipeline's max_sequence_length)
const MAX_TEXT: usize = 512;
const STEPS: u32 = 50;
const CFG: f32 = 4.0;

pub const OPTIONS: &[EngineOption] = &[EngineOption {
    name: "reserve",
    env: "NC_QIL_RESERVE_GIB",
    value: "GiB",
    help: "card memory kept for a request's activations and the VAE when the transformer's blocks are placed (the rest of the blocks stream from host memory; default 4.5: 640 px with up to 8 layers)",
    at: At::Load,
}];

/// The pipeline's calculate_dimensions: `area` at aspect `ratio` (width / height), sides rounded to multiples of 32
/// (Python's round: halves to even)
pub fn dims(area: f64, ratio: f64) -> (usize, usize) {
    let w = (area * ratio).sqrt();
    let h = w / ratio;
    let r = |x: f64| -> usize {
        let q = x / 32.0;
        let f = q.floor();
        let n = if (q - f - 0.5).abs() < 1e-12 { if f as i64 % 2 == 0 { f } else { f + 1.0 } } else { q.round() };
        (n as usize).max(1) * 32
    };
    (r(w), r(h))
}

/// The working size of a `w` x `h` picture at `resolution`: the pipeline's dimensions, floored to the 16-pixel grid
pub fn working_size(w: u32, h: u32, resolution: u32) -> (usize, usize) {
    let (cw, ch) = dims((resolution * resolution) as f64, w as f64 / h.max(1) as f64);
    (cw / 16 * 16, ch / 16 * 16)
}

/// The image tokens' RoPE positions: `layers + 1` noise frames (frame positions 0..), then the picture's frame
/// (position -1), each h x w patches with rows and columns centred; and the first text position
pub fn positions(layers: usize, h: usize, w: usize) -> (Vec<[i64; 3]>, i64) {
    let mut p = Vec::with_capacity((layers + 2) * h * w);
    let hp = |i: usize| -> i64 { i as i64 - (h - h / 2) as i64 };
    let wp = |i: usize| -> i64 { i as i64 - (w - w / 2) as i64 };
    for f in 0..layers + 2 {
        let fp = if f == layers + 1 { -1 } else { f as i64 };
        for y in 0..h {
            for x in 0..w {
                p.push([fp, hp(y), wp(x)]);
            }
        }
    }
    let start = (h / 2).max(w / 2).max(layers + 1) as i64;
    (p, start)
}

/// mu for a picture of `tokens` patches (the pipeline: sqrt(tokens / 256))
pub fn mu(tokens: usize) -> f64 {
    (tokens as f64 / 256.0).sqrt()
}

/// The `steps` + 1 sigmas (the last 0): linspace(1, 0, steps + 1)[:-1] as float32, shifted linearly by `mu`
pub fn sigmas(steps: usize, mu: f64) -> Vec<f32> {
    let mut s: Vec<f32> = (0..steps)
        .map(|i| {
            let t = (1.0 - i as f64 / steps as f64) as f32 as f64;
            (mu / (mu + (1.0 / t - 1.0))) as f32
        })
        .collect();
    s.push(0.0);
    s
}

pub struct Layered {
    nsd: Nsd,
    te: GgufTextEncoder,
    dit: dit::Dit,
    vae: vae::Vae,
    gpu_name: String,
    load_s: f64,
    busy: Mutex<()>,
    embeds: Mutex<Vec<(String, Arc<dit::Text>)>>,
}

fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

impl Layered {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Layered> {
        let t0 = Instant::now();
        nextcuda_core::use_kind("image");
        let nsd = Nsd::new(gpu)?;
        let te = GgufTextEncoder::load(role(files, "text-encoder")?, gpu, log)?;
        let vae = vae::Vae::load(role(files, "vae")?, &nsd, log)?;
        if vae.channels() != 4 {
            return Err(Error(format!("{ARCH}: the vae file makes {} channels; Qwen-Image-Layered's makes RGBA", vae.channels())));
        }
        let reserve = o.setting("NC_QIL_RESERVE_GIB").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.5);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        let keep = (reserve * (1u64 << 30) as f64) as u64;
        let budget = free.saturating_sub(keep + (1u64 << 28));
        if budget < (2u64 << 30) {
            return Err(nextcuda_image::no_room_error(gpu.index, ((2u64 << 30) - budget) >> 20,
                                                     &format!("{ARCH} needs at least {:.1} GiB free on {}; {:.1} GiB are", (keep + (9u64 << 28)) as f64 / (1u64 << 30) as f64,
                                                              gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let f = Gguf::open(role(files, "transformer")?).map_err(|e| Error(e.0))?;
        if f.tensor("time_text_embed.addition_t_embedding.weight").is_none() {
            return Err(Error(format!("{ARCH}: {} has no addition_t_embedding (not Qwen-Image-Layered's transformer)", f.paths[0].display())));
        }
        let dit = dit::Dit::load(&f, &nsd, budget, log)?;
        Ok(Layered { nsd, te, dit, vae, gpu_name: gpu.name.clone(), load_s: t0.elapsed().as_secs_f64(), busy: Mutex::new(()), embeds: Mutex::new(Vec::new()) })
    }

    /// The prompt's encoder states after the template's opening (at most 512): float32 [T, 3584] on the card
    fn encode(&self, prompt: &str) -> Result<Arc<dit::Text>> {
        if let Some((_, e)) = self.embeds.lock().unwrap().iter().find(|(p, _)| p == prompt) {
            return Ok(e.clone());
        }
        let ids = self.te.tokenize(&format!("{PREFIX}{prompt}<|im_end|>\n<|im_start|>assistant\n"));
        let drop = self.te.tokenize(PREFIX).len();
        let all = self.te.encode_normed(&self.nsd, &ids)?;
        let t = (ids.len() - drop).min(MAX_TEXT);
        let d = self.te.hidden;
        let emb = DevBuf::f32(&self.nsd.gpu, t * d)?;
        emb.copy_within(0, &all, drop * d * 4, t * d * 4)?;
        self.nsd.gpu.sync()?;
        let e = Arc::new(dit::Text { emb, tokens: t });
        let mut c = self.embeds.lock().unwrap();
        c.push((prompt.to_string(), e.clone()));
        if c.len() > 8 {
            c.remove(0);
        }
        Ok(e)
    }
}

impl ImageEngine for Layered {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 640, height: 640, steps: STEPS, cfg: CFG, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn samplers(&self) -> Vec<Sampler> {
        vec![Sampler::Euler]
    }
    fn schedules(&self) -> Vec<Schedule> {
        vec![Schedule::Shift]
    }
    fn guidance(&self) -> bool {
        true
    }
    fn transparent(&self) -> bool {
        true
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn generate(&self, _req: &ImageRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(Error(format!("{ARCH} takes a picture apart (image.layers); it does not draw from a prompt")))
    }
    fn decomposes(&self) -> bool {
        true
    }

    fn decompose(&self, req: &LayersRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<LayersOutput> {
        let _one = self.busy.lock().unwrap();
        let t0 = Instant::now();
        let resolution = req.resolution.unwrap_or(640);
        if resolution != 640 && resolution != 1024 {
            return Err(Error(format!("resolution {resolution}: 640 or 1024 (the model's buckets)")));
        }
        if !(2..=10).contains(&req.layers) {
            return Err(Error(format!("layers {}: 2 to 10 (the model was trained on 3 to 8)", req.layers)));
        }
        let caption = req.caption.as_deref().map(str::trim).filter(|c| !c.is_empty())
            .ok_or_else(|| Error(format!("{ARCH}: a caption is needed (image.layers writes one with a describer when none is given)")))?;
        let layers = req.layers as usize;
        let steps = req.steps.unwrap_or(STEPS).max(1) as usize;
        let cfg = req.cfg.filter(|c| *c > 0.0).unwrap_or(CFG);
        let (ww, wh) = working_size(req.picture.width, req.picture.height, resolution);
        let pic = req.picture.rgba().resize_lanczos(ww as u32, wh as u32);
        let gpu = &self.nsd.gpu;
        let k = ffi::api()?;
        progress(Step { picture: 0, at: 0, of: steps as u32, seconds: 0.0 })?;
        // the picture's latents, then the prompts
        let px: Vec<f32> = pic.data.iter().map(|&b| b as f32 / 127.5 - 1.0).collect();
        let (lh, lw) = (wh / 8, ww / 8);
        let image_tokens = vae::pack(&self.vae.encode(&self.nsd, &px, wh, ww)?, lh, lw);
        self.nsd.trim()?;
        let pos = self.encode(caption)?;
        let neg = crate::guidance_negative(cfg, req.negative.as_deref()).map(|n| self.encode(n)).transpose()?;
        self.nsd.trim()?;
        let texts: Vec<&dit::Text> = std::iter::once(pos.as_ref()).chain(neg.as_deref()).collect();
        // [noise frames | the picture's frame] as one buffer: the steps change the noise frames' rows only
        let (hp, wp) = (lh / 2, lw / 2);
        let per = hp * wp;
        let n_noise = (layers + 1) * per;
        let (img_pos, txt0) = positions(layers, hp, wp);
        let mut all = noise(req.seed, n_noise * dit::LATENT);
        all.truncate(n_noise * dit::LATENT);
        all.extend_from_slice(&image_tokens);
        let lat = DevBuf::from_f32(gpu, &all)?;
        let sig = sigmas(steps, mu(per));
        let normalize = req.cfg_normalize.unwrap_or(true);
        let nv = n_noise * dit::LATENT;
        for i in 0..steps {
            let v = self.dit.velocity_at(&self.nsd, &texts, &lat, &img_pos, txt0, n_noise, sig[i])?;
            let v0 = &v[0];
            if v.len() > 1 {
                if normalize {
                    // v_neg + cfg (v - v_neg), each token's norm put back to v's
                    // SAFETY: nv floats each, rows of 64 values.
                    ffi::check(unsafe { (k.cfg_rescale)(gpu.raw(), v0.fp(), v[1].fp(), n_noise as i64, dit::LATENT as i64, cfg, v0.fp()) }, "guidance")?;
                } else {
                    let (c, u) = (v0.to_f32()?, v[1].to_f32()?);
                    let g: Vec<f32> = c.iter().zip(&u).map(|(c, u)| u + cfg * (c - u)).collect();
                    v0.write(0, &g.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                }
            }
            // SAFETY: the first nv floats of lat, nv of v0.
            ffi::check(unsafe { (k.axpy)(gpu.raw(), lat.fp(), v0.fp(), nv as i64, sig[i + 1] - sig[i]) }, "euler step")?;
            gpu.sync()?;
            progress(Step { picture: 0, at: i as u32 + 1, of: steps as u32, seconds: t0.elapsed().as_secs_f64() })?;
        }
        self.nsd.trim()?;
        // frames 1..=layers decoded (frame 0 is the model's read-back of the picture)
        let x = lat.to_f32()?;
        let frame = per * dit::LATENT;
        let mut out = Vec::with_capacity(layers);
        for f in 1..=layers {
            let lv = vae::unpack(&x[f * frame..(f + 1) * frame], lh, lw);
            let (rgba, pw, ph) = self.vae.decode(&self.nsd, &lv, lh, lw)?;
            self.nsd.trim()?;
            out.push(Picture { width: pw as u32, height: ph as u32, channels: 4, data: rgba });
        }
        debug_assert!(Z * 4 == dit::LATENT);
        Ok(LayersOutput { layers: out, caption: caption.to_string(), width: ww as u32, height: wh as u32, steps: steps as u32, seconds: t0.elapsed().as_secs_f64() })
    }

    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} in Rust and CUDA on {} ({} of {} blocks on the card)", self.gpu_name, self.dit.resident, self.dit.blocks())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pipelines_sizes() {
        assert_eq!(working_size(1000, 1000, 640), (640, 640));
        assert_eq!(dims(640.0 * 640.0, 1.5), (768, 512));
        assert_eq!(working_size(1500, 1000, 640), (768, 512));
    }

    #[test]
    fn rope_positions_center_the_grid_and_put_the_picture_at_minus_one() {
        let (p, start) = positions(2, 4, 4);
        assert_eq!(p.len(), 4 * 16);
        assert_eq!(p[0], [0, -2, -2]);
        assert_eq!(p[15], [0, 1, 1]);
        assert_eq!(p[2 * 16][0], 2);
        assert_eq!(p[3 * 16][0], -1);
        assert_eq!(start, 3);
    }

    #[test]
    fn the_schedule_runs_from_one_to_zero_shifted_by_mu() {
        assert!((mu(1600) - 2.5).abs() < 1e-12);
        let s = sigmas(2, 2.5);
        assert_eq!(s.len(), 3);
        assert!((s[0] - 1.0).abs() < 1e-6);
        assert!((s[1] as f64 - 2.5 / 3.5).abs() < 1e-6);
        assert_eq!(s[2], 0.0);
    }
}
