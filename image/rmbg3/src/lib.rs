//! RMBG-3.0 (Bria): background removal by a picture editor. Bria's Fibo 2.0, a few-step diffusion transformer, was
//! trained on one instruction - draw this picture's alpha matte - and that drawing is the mask: soft, with hair, fur and
//! see-through things in greys. Diffusers' BriaFibo2Pipeline in Rust and CUDA, on Bria's own int8 files.
//!
//! ```text
//!   picture -> about a megapixel, sides multiples of 16 (the trained size nearest its shape)
//!     -> at most 768 a side -> Qwen3-VL-4B with the instruction around it -> six bundles of its states    (encoder.rs)
//!     -> FLUX.2's VAE -> the picture's patches                                                                (vae.rs)
//!   noise (a CPU generator seeded 0: the same picture gives the same matte) -> 4 Euler steps of the transformer, the
//!     picture's patches beside the noisy ones, no guidance                                                    (dit.rs)
//!   -> the VAE's decoder -> grey -> Lanczos to the picture's size: the alpha
//! ```
//!
//! Two 12 GB cards, every weight resident: the transformer on the first, the text encoder and the VAE on the second. The
//! picture is scaled to the working size whole (the reference crops what its shape misses by, under a percent or two: a
//! matte has to lie on its picture edge to edge).

pub mod check;
pub mod dit;
pub mod encoder;
pub mod ffi;
pub mod mat;
pub mod vae;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{DevBuf, Gpu};
use nextcuda_diffusion::kernels::Nsd;
use nextcuda_image::matte::{post_process_mask, with_alpha};
use nextcuda_image::{Defaults, Error, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule, Step};

pub const ARCH: &str = "rmbg3";
/// Bria's int8 transformer, its int8 Qwen3-VL-4B, FLUX.2's VAE, Qwen's tokenizer (`vocab.json`; `merges.txt` and
/// `tokenizer_config.json` beside it)
pub const ROLES: &[&str] = &["transformer", "text-encoder", "vae", "tokenizer"];
/// the steps the model is distilled for
pub const STEPS: usize = 4;
/// a side is a multiple of this: the VAE's 8 times the 2 x 2 patch
const GRID: u32 = 16;
const AREA: u32 = 1024 * 1024;
/// the picture's longer side as the text encoder sees it
const SEEN: u32 = 768;
/// what the cards must have free to load: the weights and the working buffers at a megapixel (docs/ports/rmbg-3.0.md)
const DIT_NEED: u64 = 103 * (1 << 30) / 10;
const REST_NEED: u64 = 73 * (1 << 30) / 10;

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "background removal: RMBG-3.0 (Fibo 2.0's 8B DiT drawing the matte, Qwen3-VL-4B, FLUX.2's VAE; 4 steps; Rust + CUDA)", roles: ROLES, load, options: &[] }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    Ok(Box::new(Rmbg3::load(files, gpus, log)?))
}

fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// The noise levels: linspace(1, 1/4, 4) under FlowMatchEuler's exponential shift for a picture of `tokens` patches (mu
/// from 0.5 at 256 patches to 1.15 at 4,096, a line beyond), then 0
pub fn sigmas(tokens: usize) -> Vec<f32> {
    let m = (1.15 - 0.5) / (4096.0 - 256.0);
    let e = (tokens as f64 * m + 0.5 - m * 256.0).exp();
    (0..STEPS).map(|i| {
        let s = 1.0 - i as f64 * (1.0 - 1.0 / STEPS as f64) / (STEPS - 1) as f64;
        (e / (e + (1.0 / s - 1.0))) as f32
    }).chain([0.0]).collect()
}

/// The (width, height) the model was trained at that a picture's shape misses least: sides multiples of 16 from 64,
/// within a tenth of a megapixel, then the one nearest a megapixel, then the wider
pub fn working_size(w: u32, h: u32) -> (u32, u32) {
    let aspect = w as f64 / h as f64;
    let min = 4 * GRID;
    let mut best = ((f64::INFINITY, 0u32, 0i64), (1024, 1024));
    for cw in (min..2 * AREA / min).step_by(GRID as usize) {
        for ch in (min..2 * AREA / cw).step_by(GRID as usize) {
            let a = cw * ch;
            if (a as f64) < 0.9 * AREA as f64 || a as f64 > 1.1 * AREA as f64 {
                continue;
            }
            let r = cw as f64 / ch as f64;
            let crop = ((1.0 - (r / aspect).min(aspect / r)) * 1e9).round_ties_even();
            let key = (crop, a.abs_diff(AREA), -(cw as i64));
            if key < best.0 {
                best = (key, (cw, ch));
            }
        }
    }
    best.1
}

/// Pillow's Image.thumbnail size for a longer side of at most `side`
fn thumbnail(w: u32, h: u32, side: u32) -> (u32, u32) {
    if w <= side && h <= side {
        return (w, h);
    }
    let aspect = w as f64 / h as f64;
    let near = |x: f64, off: &dyn Fn(f64) -> f64| -> u32 { if off(x.floor()) <= off(x.ceil()) { x.floor().max(1.0) as u32 } else { x.ceil() as u32 } };
    if aspect <= 1.0 {
        (near(side as f64 * aspect, &|n| (aspect - n / side as f64).abs()), side)
    } else {
        (side, near(side as f64 / aspect, &|n| if n == 0.0 { f64::INFINITY } else { (aspect - side as f64 / n).abs() }))
    }
}

/// Qwen's smart_resize: sides the nearest multiples of 32, at least 65,536 pixels
fn smart_resize(w: u32, h: u32) -> (u32, u32) {
    let f = 32.0;
    let near = |v: u32| ((v as f64 / f).round_ties_even() * f).max(f);
    let (bw, bh) = (near(w), near(h));
    if bw * bh < 65536.0 {
        let b = (65536.0 / (w as f64 * h as f64)).sqrt();
        return (((w as f64 * b / f).ceil() * f) as u32, ((h as f64 * b / f).ceil() * f) as u32);
    }
    (bw as u32, bh as u32)
}

/// The text encoder's copy of the working picture
pub fn seen_copy(p: &Picture) -> Picture {
    let (w, h) = thumbnail(p.width, p.height, SEEN);
    let t = p.resize_bicubic(w, h);
    let (w, h) = smart_resize(w, h);
    t.resize_bicubic(w, h)
}

/// The decoder's picture as grey bytes (Pillow's "L" of its bytes)
pub fn grey(rgb: &[f32], w: u32, h: u32) -> Picture {
    let byte = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round_ties_even() as u32;
    Picture { width: w, height: h, channels: 1,
              data: rgb.chunks_exact(3).map(|p| ((byte(p[0]) * 19595 + byte(p[1]) * 38470 + byte(p[2]) * 7471 + 0x8000) >> 16) as u8).collect() }
}

pub struct Rmbg3 {
    /// the transformer's card, and the encoder's and the VAE's
    nsd: Nsd,
    nsd2: Nsd,
    dit: dit::Dit,
    enc: encoder::Encoder,
    vae: vae::Vae,
    load_s: f64,
    busy: Mutex<()>,
}

/// Seconds a stage of one picture took
#[derive(Default, Debug)]
pub struct Times {
    pub encoder: f64,
    pub vae_in: f64,
    pub text: f64,
    pub steps: Vec<f64>,
    pub vae_out: f64,
}

impl Rmbg3 {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<Rmbg3> {
        let t0 = Instant::now();
        nextcuda_core::use_kind("image");
        let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?.clone();
        let gpu2 = gpus.get(1).cloned().unwrap_or_else(|| gpu.clone());
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let room = |g: &Gpu, need: u64, what: &str| -> Result<()> {
            let (total, free) = g.memory()?;
            let free = free.unwrap_or(total);
            if free < need {
                return Err(Error(format!("{ARCH}: {what} needs about {:.0} GiB on {}; {:.1} GiB are free (two 12 GB cards hold the model)", gib(need), g.name, gib(free))));
            }
            Ok(())
        };
        if gpu.index == gpu2.index {
            room(&gpu, DIT_NEED + REST_NEED, "the whole model")?;
        } else {
            room(&gpu, DIT_NEED, "the transformer")?;
            room(&gpu2, REST_NEED, "the text encoder with the VAE")?;
        }
        let (nsd, nsd2) = (Nsd::new(&gpu)?, Nsd::new(&gpu2)?);
        let tok = role(files, "tokenizer")?;
        let tok = if tok.is_file() { tok.parent().unwrap_or(tok) } else { tok };
        let vae = vae::Vae::load(role(files, "vae")?, &nsd2, log)?;
        let enc = encoder::Encoder::load(role(files, "text-encoder")?, tok, &nsd2, log)?;
        let dit = dit::Dit::load(&mat::open(role(files, "transformer")?)?, &nsd, log)?;
        Ok(Rmbg3 { nsd, nsd2, dit, enc, vae, load_s: t0.elapsed().as_secs_f64(), busy: Mutex::new(()) })
    }

    /// The matte's patches from the picture's and the text's: `STEPS` Euler steps from `start`
    pub fn sample(&self, bundles: &[Vec<f32>], pic: &[f32], start: &[f32], hw: (usize, usize), times: &mut Times) -> Result<Vec<f32>> {
        let gpu = &self.nsd.gpu;
        let t = Instant::now();
        let text = self.dit.text(&self.nsd, bundles)?;
        let clean = self.dit.mods(&self.nsd, 0.0)?;
        times.text = t.elapsed().as_secs_f64();
        let pic = DevBuf::from_f32(gpu, pic)?;
        let mut lat = start.to_vec();
        let sig = sigmas(hw.0 * hw.1);
        for s in sig.windows(2) {
            let t = Instant::now();
            let noisy = self.dit.mods(&self.nsd, s[0] as f64 * 1000.0)?;
            let v = self.dit.velocity(&self.nsd, &text, &DevBuf::from_f32(gpu, &lat)?, &pic, hw, &noisy, &clean, None)?.to_f32()?;
            lat.iter_mut().zip(&v).for_each(|(l, v)| *l += (s[1] - s[0]) * v);
            times.steps.push(t.elapsed().as_secs_f64());
        }
        Ok(lat)
    }

    /// The matte of a picture at its working size, at that size
    pub fn matte(&self, p: &Picture, seed: u64) -> Result<(Picture, Times)> {
        let mut times = Times::default();
        let (w, h) = (p.width as usize, p.height as usize);
        let t = Instant::now();
        let seen = seen_copy(p);
        let bytes: Vec<f32> = seen.data.iter().map(|v| *v as f32).collect();
        let bundles = self.enc.encode(&self.nsd2, &bytes, seen.height as usize, seen.width as usize)?;
        times.encoder = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let rgb: Vec<f32> = p.data.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
        let pic = self.vae.encode(&self.nsd2, &rgb, h, w)?;
        times.vae_in = t.elapsed().as_secs_f64();
        let hw = (h / GRID as usize, w / GRID as usize);
        let start = dit::patchify(&nextcuda_diffusion::torch_rng::Mt19937::new(seed).randn(vae::CH * (h / 8) * (w / 8)), h / 8, w / 8);
        let lat = self.sample(&bundles, &pic, &start, hw, &mut times)?;
        let t = Instant::now();
        let out = self.vae.decode(&self.nsd2, &lat, hw.0, hw.1)?;
        times.vae_out = t.elapsed().as_secs_f64();
        Ok((grey(&out, p.width, p.height), times))
    }
}

impl ImageEngine for Rmbg3 {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 0, height: 0, steps: STEPS as u32, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Simple, shift: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, _req: &ImageRequest, _p: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(Error("rmbg-3.0 removes backgrounds (image.remove_background); it does not draw".into()))
    }
    fn removes_background(&self) -> bool {
        true
    }
    fn remove_background(&self, pic: &Picture, post_process: bool) -> Result<(Picture, Picture)> {
        let _one = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        let t0 = Instant::now();
        let (w, h) = working_size(pic.width, pic.height);
        let (matte, t) = self.matte(&pic.rgb().resize_lanczos(w, h), 0).map_err(|e| Error(nextcuda_image::tag_device_oom(&e.0, None)))?;
        let mut mask = matte.resize_lanczos(pic.width, pic.height);
        if post_process {
            mask = post_process_mask(&mask);
        }
        eprintln!("{ARCH}: {}x{} at {w}x{h} in {:.2} s (encoder {:.2}, vae {:.2} + {:.2}, text {:.2}, steps {})", pic.width, pic.height, t0.elapsed().as_secs_f64(), t.encoder, t.vae_in,
                  t.vae_out, t.text, t.steps.iter().map(|s| format!("{s:.2}")).collect::<Vec<_>>().join(" "));
        Ok((with_alpha(pic, &mask), mask))
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} in Rust and CUDA: the transformer (int8) on {}, the text encoder (Qwen3-VL-4B, int8) and the VAE on {}", self.nsd.gpu.name, self.nsd2.gpu.name)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_sizes_are_the_pipelines() {
        // BriaFibo2ImageProcessor.get_image_size of the same shapes
        assert_eq!(working_size(1024, 1024), (1024, 1024));
        assert_eq!(working_size(300, 300), (1024, 1024));
        let (w, h) = working_size(3000, 2000);
        assert!(w % 16 == 0 && h % 16 == 0 && (w as f64 / h as f64 - 1.5).abs() < 0.01, "{w}x{h}");
    }

    #[test]
    fn levels_end_at_zero_and_fall() {
        let s = sigmas(4096);
        assert_eq!((s.len(), s[0], s[4]), (5, 1.0, 0.0));
        // mu 1.15 at 4,096 patches: e / (e + 1 / 0.75 - 1)
        let e = 1.15f64.exp();
        assert!((s[1] as f64 - e / (e + 1.0 / 3.0)).abs() < 1e-6);
        assert!(s.windows(2).all(|p| p[0] > p[1]));
    }

    #[test]
    fn the_encoders_copy_is_qwens_size() {
        assert_eq!(thumbnail(1024, 1024, 768), (768, 768));
        assert_eq!(thumbnail(1248, 832, 768), (768, 512));
        assert_eq!(thumbnail(640, 480, 768), (640, 480));
        assert_eq!(smart_resize(768, 512), (768, 512));
        assert_eq!(smart_resize(768, 580), (768, 576));
        let (w, h) = smart_resize(768, 30);
        assert!(w * h >= 65536 && w % 32 == 0 && h % 32 == 0);
    }

    #[test]
    fn grey_is_pillows() {
        let p = grey(&[1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0], 3, 1);
        assert_eq!(p.data, [255, 0, 76]);
    }
}
