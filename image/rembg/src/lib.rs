//! Background removal as an image engine (`image.remove_background`): a picture in, the picture as RGBA (its own RGB,
//! straight alpha) and its mask out, both at the picture's size.
//!
//! - `birefnet`: the foundation's remover (`nextcuda-remover`: ZhengPeng7/BiRefNet, Swin-L, float32 on the GPU), the
//!   one the 3D engines cut their pictures out with.
//! - `isnet`: IS-Net general-use as rembg runs it (`isnet.rs`), its preparation and mask rembg's own: Pillow's Lanczos
//!   to 1024, divided by the picture's largest value, less 0.5; the prediction scaled to its own [min, max], 8 bits,
//!   Lanczos back to the picture's size.
//!
//! `post_process` is rembg's post_process_mask for either: an opening (OpenCV's 3 x 3 ellipse, a cross), OpenCV's
//! 5 x 5 Gaussian (sigma 2, borders reflected 101), a threshold at 127 - the platform asked rembg for it.

pub mod check;
pub mod ffi;
pub mod isnet;
pub mod onnx;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::Gpu;
use nextcuda_image::{Defaults, Error, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule, Step};
pub use nextcuda_image::matte::{post_process_mask, with_alpha};
use nextcuda_remover::Remover;

pub const ARCH_BIREFNET: &str = "birefnet";
pub const ARCH_ISNET: &str = "isnet";

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH_BIREFNET, ARCH_ISNET], name: "background removal: BiRefNet, IS-Net general-use (Rust + CUDA)", roles: &["remover"], load, options: &[] }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    let gpu = gpus.first().cloned().ok_or_else(|| Error("a background remover needs a GPU".into()))?;
    if let Some(p) = files.get("isnet") {
        let t0 = Instant::now();
        let m = onnx::Model::open(p)?;
        let net = isnet::IsNet::load(&m, &gpu)?;
        let secs = t0.elapsed().as_secs_f64();
        log(format!("isnet: loaded in {secs:.1} s on {} ({:.0} MB)", gpu.name, net.bytes as f64 / 1e6));
        return Ok(Box::new(IsNetEngine { net: Mutex::new(net), load_secs: secs }));
    }
    let path: PathBuf = files.get("remover").or_else(|| files.values().next()).cloned()
        .ok_or_else(|| Error("birefnet: no remover file (the card names it)".into()))?;
    let r = Remover::load(&path, &gpu)?;
    log(format!("birefnet: loaded in {:.1} s on {}", r.load_seconds, gpu.name));
    Ok(Box::new(BiRefNet { load_secs: r.load_seconds, r: Mutex::new(r) }))
}

pub struct BiRefNet {
    r: Mutex<Remover>,
    load_secs: f64,
}

impl ImageEngine for BiRefNet {
    fn arch(&self) -> &'static str {
        ARCH_BIREFNET
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 0, height: 0, steps: 1, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Simple, shift: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_secs
    }
    fn generate(&self, _req: &ImageRequest, _p: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(Error("birefnet removes backgrounds (image.remove_background); it does not draw".into()))
    }
    fn removes_background(&self) -> bool {
        true
    }
    fn remove_background(&self, pic: &Picture, post_process: bool) -> Result<(Picture, Picture)> {
        let r = self.r.lock().unwrap_or_else(|p| p.into_inner());
        let mut mask = r.mask(pic)?;
        if post_process {
            mask = post_process_mask(&mask);
        }
        Ok((with_alpha(pic, &mask), mask))
    }
}

pub struct IsNetEngine {
    net: Mutex<isnet::IsNet>,
    load_secs: f64,
}

impl IsNetEngine {
    /// rembg's input: Pillow's Lanczos to 1024 x 1024, divided by its largest value, less 0.5 (std 1), channels-last
    pub fn input(pic: &Picture) -> Vec<f32> {
        let r = pic.rgb().resize_lanczos(isnet::SIDE as u32, isnet::SIDE as u32);
        let mx = (*r.data.iter().max().unwrap_or(&0) as f32 / 255.0).max(1e-6);
        // rembg: im / 255 is not done; its array of bytes is divided by its own max (so 255 -> 1)
        let mxb = (mx * 255.0).max(1e-6);
        r.data.iter().map(|&v| v as f32 / mxb - 0.5).collect()
    }

    /// rembg's mask from the prediction: scaled to its [min, max], times 255 truncated, Lanczos to w x h
    pub fn mask_of(pred: &[f32], w: u32, h: u32) -> Picture {
        let (mi, ma) = pred.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let d = ma - mi;
        let m = Picture { width: isnet::SIDE as u32, height: isnet::SIDE as u32, channels: 1,
                          data: pred.iter().map(|&v| (((v - mi) / d) * 255.0) as u8).collect() };
        m.resize_lanczos(w, h)
    }
}

impl ImageEngine for IsNetEngine {
    fn arch(&self) -> &'static str {
        ARCH_ISNET
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 0, height: 0, steps: 1, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Simple, shift: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_secs
    }
    fn generate(&self, _req: &ImageRequest, _p: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(Error("isnet removes backgrounds (image.remove_background); it does not draw".into()))
    }
    fn removes_background(&self) -> bool {
        true
    }
    fn remove_background(&self, pic: &Picture, post_process: bool) -> Result<(Picture, Picture)> {
        let net = self.net.lock().unwrap_or_else(|p| p.into_inner());
        let pred = net.forward(&Self::input(pic))?;
        let mut mask = Self::mask_of(&pred, pic.width, pic.height);
        if post_process {
            mask = post_process_mask(&mask);
        }
        Ok((with_alpha(pic, &mask), mask))
    }
}
