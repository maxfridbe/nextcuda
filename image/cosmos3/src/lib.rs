//! Cosmos3-Edge (NVIDIA's 4B omni world model) as an image engine: text to image, one latent frame through the same
//! transformer and VAE as its video (the foundation's crates/cosmos3). The pipeline's text-to-image mode: `num_frames`
//! 1, the image system prompt's metadata sentence ("This image is of HxW resolution."), no fps modulation of the
//! positions; the defaults NVIDIA serves it with (SGLang): 640 x 640, guidance 7, flow shift 3.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::Gpu;
use nextcuda_cosmos3::dit::Taps;
use nextcuda_cosmos3::{Model, Request};
use nextcuda_image::{Defaults, Error, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule, SizePresets, Step};

pub const ARCH: &str = "cosmos3-image";
const NAME: &str = "Cosmos3-Edge";
/// the transformer's shards, the VAE (and its config), the tokenizer: the video engine's files
pub const ROLES: &[&str] = &["transformer", "transformer-2", "vae", "vae-config", "tokenizer"];
pub const STEPS: u32 = 35;
pub const CFG: f32 = 7.0;
pub const SHIFT: f32 = 3.0;
/// a side is a multiple of this: the VAE's 16 times the 2 x 2 patch
pub const GRID: u32 = 32;
/// the trained sizes are 256p and 480p (832 x 480, 640 x 640 ...); quality falls off above them
const RATIOS: &[&str] = &["9:16", "3:4", "1:1", "4:3", "16:9"];
const PIXELS: &[u32] = &[65_536, 409_600];
pub const MAX_PIXELS: u32 = 1_048_576;

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "Cosmos3-Edge text to image (4B two-pathway transformer, Wan 2.2's VAE; Rust + CUDA)", roles: ROLES, load, options: &[] }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    // the video model's silo (kernels/video/cosmos3/silo: the VAE's convolutions)
    nextcuda_cosmos3::ffi::bind_silo(nextcuda_core::silo("cosmos3").map_err(ce)?);
    Ok(Box::new(Cosmos3Image::load(files, gpus, log)?))
}

fn ce(e: nextcuda_core::Error) -> Error {
    Error(e.0)
}

pub struct Cosmos3Image {
    model: Model,
    gpu: Arc<Gpu>,
    dir: PathBuf,
    loaded: Instant,
    load_s: f64,
    busy: Mutex<()>,
}

impl Cosmos3Image {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<Cosmos3Image> {
        let t0 = Instant::now();
        nextcuda_core::use_kind("image");
        let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?.clone();
        let t = files.get("transformer").ok_or_else(|| Error(format!("{ARCH}: no transformer file")))?;
        let dir = t.parent().and_then(Path::parent).ok_or_else(|| Error("the checkpoint's folder".into()))?.to_path_buf();
        let model = Model::load(&dir, &gpu, false, log).map_err(ce)?;
        Ok(Cosmos3Image { model, gpu, dir, loaded: Instant::now(), load_s: t0.elapsed().as_secs_f64(), busy: Mutex::new(()) })
    }
}

impl ImageEngine for Cosmos3Image {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 640, height: 640, steps: STEPS, cfg: CFG, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: SHIFT }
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
    fn negative(&self) -> bool {
        true
    }
    fn shift(&self) -> bool {
        true
    }
    fn takes_loras(&self) -> bool {
        false
    }
    fn grid(&self) -> u32 {
        GRID
    }
    fn size_presets(&self) -> Option<SizePresets> {
        Some(SizePresets { ratios: RATIOS, pixels: PIXELS })
    }
    fn sides(&self) -> (u32, u32) {
        (256, 1280)
    }
    fn max_pixels(&self) -> Option<u32> {
        Some(MAX_PIXELS)
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }

    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        let _one = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        let t0 = Instant::now();
        let d = self.defaults();
        if req.edit.is_some() {
            return Err(Error(format!("{NAME} makes pictures from text here: it takes no picture to edit (image to video is the video engine's)")));
        }
        if !req.loras.is_empty() {
            return Err(Error(format!("{NAME} takes no LoRAs")));
        }
        if req.sampler.is_some_and(|s| s != Sampler::Euler) || req.schedule.is_some_and(|s| s != Schedule::Shift) {
            return Err(Error(format!("{NAME} samples with its own UniPC over the shifted flow schedule (sampler euler, schedule shift)")));
        }
        if req.rgba {
            return Err(Error(format!("{NAME} makes opaque pictures (RGB): no rgba")));
        }
        let steps = req.steps.unwrap_or(STEPS);
        if !(1..=100).contains(&steps) {
            return Err(Error(format!("steps {steps}: 1 to 100")));
        }
        let (w, h) = (req.width.unwrap_or(d.width), req.height.unwrap_or(d.height));
        let (lo, hi) = self.sides();
        if w % GRID != 0 || h % GRID != 0 || w < lo || h < lo || w > hi || h > hi || w * h > MAX_PIXELS {
            return Err(Error(format!("{w}x{h}: sides multiples of {GRID} from {lo} to {hi}, at most {MAX_PIXELS} pixels (trained: 640x640, 832x480, 480x832, 640x480 ...)")));
        }
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(Error("prompt: what to draw".into()));
        }
        let shift = req.shift.unwrap_or(SHIFT);
        let cfg = req.cfg.unwrap_or(CFG);
        let mut out = Vec::new();
        for p in 0..req.n.max(1) {
            let r = Request {
                prompt: prompt.to_string(),
                negative: req.negative.clone(),
                width: w as usize,
                height: h as usize,
                frames: 1,
                steps: steps as usize,
                cfg,
                shift,
                seed: req.seed + p as u64,
                templates: !prompt.starts_with('{'),
                ..Request::default()
            };
            let mut err = None;
            let mut prog = |stage: &'static str, i: usize, _n: usize| {
                if stage == "denoise" && err.is_none() {
                    if let Err(e) = progress(Step { picture: p, at: i as u32, of: steps, seconds: t0.elapsed().as_secs_f64() }) {
                        err = Some(e);
                    }
                }
            };
            let tag = |e: nextcuda_core::Error| Error(nextcuda_image::tag_device_oom(&e.0, Some(self.gpu.index)));
            let o = self.model.generate(&r, &mut prog, &|| false, &mut Taps::default()).map_err(tag)?;
            if let Some(e) = err {
                return Err(e);
            }
            let mut px = Vec::new();
            self.model.decode(&o, &mut |_s, _i, _n| {}, &mut |f| {
                px = f;
                Ok(())
            }).map_err(tag)?;
            out.push(nextcuda_cosmos3::gen::to_pictures(&px, w as usize, h as usize).remove(0));
        }
        eprintln!("{ARCH}: {} picture(s) {w}x{h}, {steps} steps, cfg {cfg}, shift {shift}, in {:.1} s", out.len(), t0.elapsed().as_secs_f64());
        Ok(out)
    }

    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} in Rust and CUDA: the transformer and VAE on {} from {} (loaded {:.0} s ago)", self.gpu.name, self.dir.display(),
                     self.loaded.elapsed().as_secs_f64())]
    }
}
