//! ProPainter (sczhou/ProPainter, ICCV 2023; S-Lab License 1.0: non-commercial) in Rust and CUDA: video inpainting -
//! what a mask covers in each frame taken out and filled from the rest of the clip, by flow-guided propagation and a
//! sparse video transformer. The official inference (inference_propainter.py's video_inpainting) without Python:
//!
//! ```text
//!   frames + masks (dilated 4 steps) -> RAFT flow both ways between neighbours (raft.rs)
//!   -> the flow under the masks completed (flowcomp.rs) -> pixels propagated along it (gen.rs: img_propagation)
//!   -> windows of 10 frames + references through the generator (gen.rs) -> composed into the frames
//! ```
//!
//! A clip of any length runs as a stream with the official sub-video schedule (pipeline.rs), so the output is the
//! script's whole-clip output frame for frame, holding a few hundred frames on the host. Float32 on the card, as the
//! script runs by default.
//!
//! Source: `net.rs` the layers, `raft.rs`, `flowcomp.rs`, `gen.rs` the networks, `pipeline.rs` the schedule, `check.rs`
//! the check against reference/propainter/ref.py.

pub mod check;
pub mod ffi;
pub mod flowcomp;
pub mod gen;
pub mod net;
pub mod pipeline;
pub mod raft;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{At, EngineOption, Gpu};
use nextcuda_gguf::pth::Pth;
use nextcuda_image::{ClipInpaintRequest, Defaults, Error, ImageEngine, ImageKind, ImageRequest, InpaintInfo, LoadOptions, ModelFiles, Picture, Result,
                     Sampler, Schedule, Step};

use crate::net::Ctx;
use crate::pipeline::{Nets, Settings, Stream};

pub const ARCH: &str = "propainter";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "subvideo_length", env: "", value: "N", help: "the flow completion's sub-videos, in frames (default 80; the propagation's are min(100, N)); also how far the references reach (N / ref_stride of them)", at: At::Request },
    EngineOption { name: "neighbor_length", env: "", value: "N", help: "the local frames of a window (default 10: the window every 5 frames)", at: At::Request },
    EngineOption { name: "ref_stride", env: "", value: "N", help: "the references' spacing in frames (default 10)", at: At::Request },
    EngineOption { name: "raft_iter", env: "", value: "N", help: "RAFT's iterations (default 20)", at: At::Request },
    EngineOption { name: "mask_dilation", env: "", value: "N", help: "the masks grown by N pixels before use (default 4)", at: At::Request },
    EngineOption { name: "precision", env: "NC_PROPAINTER_PRECISION", value: "half|float", help: "the matrix products in half precision on the tensor cores (default half: the script's --fp16) or float32 throughout (the script's default; the check's)", at: At::Load },
    EngineOption { name: "arena_gib", env: "NC_PROPAINTER_ARENA", value: "GIB", help: "the card's arena for small temporaries (default 1 GiB; the large activations are allocated apart)", at: At::Load },
];

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "ProPainter video inpainting (RAFT flow, flow completion, propagation and a sparse video transformer; Rust + CUDA)",
                roles: &["raft", "flow-completion", "generator"], load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    let arena = o.setting("NC_PROPAINTER_ARENA").and_then(|v| v.parse::<f64>().ok());
    let half = match o.setting("NC_PROPAINTER_PRECISION").as_deref() {
        None | Some("half") => true,
        Some("float") => false,
        Some(v) => return Err(Error(format!("NC_PROPAINTER_PRECISION is half or float, not {v:?}"))),
    };
    Ok(Box::new(ProPainter::load(files, gpus, arena, half, log)?))
}

pub struct ProPainter {
    nets: Nets,
    ctx: Mutex<Ctx>,
    load_secs: f64,
}

fn file<'a>(files: &'a ModelFiles, role: &str) -> Result<&'a Path> {
    files.get(role).map(|p| p.as_path()).ok_or_else(|| Error(format!("propainter: no {role} file")))
}

impl ProPainter {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], arena_gib: Option<f64>, half: bool, log: &mut dyn FnMut(String)) -> Result<ProPainter> {
        let t0 = Instant::now();
        let gpu = gpus.first().ok_or_else(|| Error("propainter: no GPU".into()))?;
        let open = |r: &str| Pth::open(file(files, r)?).map_err(|e| Error(format!("propainter {r}: {}", e.0)));
        let nets = Nets { raft: raft::Raft::load(gpu, &open("raft")?)?, fc: flowcomp::FlowComp::load(gpu, &open("flow-completion")?)?,
                          gen: gen::Generator::load(gpu, &open("generator")?)? };
        let free = gpu.free_or_guess()? as f64;
        // the arena holds the small temporaries and the convolutions' columns; the large activations are allocations
        // of their own (net.rs: Ctx::t), so the rest of the card is theirs
        let bytes = match arena_gib {
            Some(g) => g * (1u64 << 30) as f64,
            None => (1.0 * (1u64 << 30) as f64).min(free * 0.2),
        };
        if bytes < (0.4 * (1u64 << 30) as f64) {
            return Err(Error(format!("propainter: {:.1} GiB free on {} - not enough to work in", free / (1u64 << 30) as f64, gpu.name)));
        }
        let ctx = Ctx::new(gpu, bytes as usize, half)?;
        let load_secs = t0.elapsed().as_secs_f64();
        log(format!("propainter: loaded on {} in {load_secs:.1} s, {:.1} GiB arena, {}", gpu.name, bytes / (1u64 << 30) as f64, if half { "half-precision products" } else { "float32" }));
        Ok(ProPainter { nets, ctx: Mutex::new(ctx), load_secs })
    }

    pub fn settings(extra: &nextcuda_image::Given) -> Result<Settings> {
        let mut s = Settings::default();
        let num = |k: &str, d: usize| -> Result<usize> {
            match extra.get(k) {
                Some(v) => v.trim().parse().map_err(|_| Error(format!("propainter: {k} is a whole number, not {v:?}"))),
                None => Ok(d),
            }
        };
        s.subvideo = num("subvideo_length", s.subvideo)?;
        s.neighbor = num("neighbor_length", s.neighbor)?;
        s.ref_stride = num("ref_stride", s.ref_stride)?;
        s.raft_iters = num("raft_iter", s.raft_iters)?;
        s.dilation = num("mask_dilation", s.dilation)?;
        Ok(s)
    }

    /// The clip through the stream (`keep`: hold everything, for the check; `grab` sees the stages)
    #[allow(clippy::too_many_arguments)]
    pub fn run<'g>(&'g self, set: Settings, w: usize, h: usize, keep: bool, next: &mut dyn FnMut() -> Result<Option<(Vec<u8>, Vec<u8>)>>,
                   emit: &mut dyn FnMut(usize, Vec<u8>) -> Result<()>, grab: Option<Box<dyn FnMut(&str, usize, &[f32]) -> Result<()> + 'g>>) -> Result<usize> {
        let ctx = self.ctx.lock().map_err(|_| Error("propainter: a run failed in the middle before this one".into()))?;
        ctx.arena.reset();
        let mut st = Stream::new(&self.nets, &ctx, set, w, h, keep)?;
        st.grab = grab;
        while let Some((rgb, mask)) = next()? {
            st.push(rgb, &mask, emit)?;
        }
        st.finish(emit)?;
        Ok(st.done())
    }
}

impl ImageEngine for ProPainter {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 0, height: 0, steps: 1, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Simple, shift: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_secs
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn generate(&self, _req: &ImageRequest, _p: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(Error("propainter inpaints clips (video.inpaint); it does not draw".into()))
    }
    fn inpaints_clips(&self) -> bool {
        true
    }
    fn inpaint_clip(&self, req: &ClipInpaintRequest, next: &mut dyn FnMut() -> Result<Option<(Vec<u8>, Vec<u8>)>>, emit: &mut dyn FnMut(Picture) -> Result<()>,
                    progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<InpaintInfo> {
        let t0 = Instant::now();
        let set = Self::settings(&req.extra)?;
        let (w, h) = (req.width as usize, req.height as usize);
        let of = req.frames.unwrap_or(0);
        let n = self.run(set, w, h, false, next, &mut |i, rgb| {
            emit(Picture { width: w as u32, height: h as u32, channels: 3, data: rgb })?;
            progress(Step { picture: 0, at: i as u32 + 1, of, seconds: t0.elapsed().as_secs_f64() })
        }, None)?;
        Ok(InpaintInfo { frames: n as u32, seconds: t0.elapsed().as_secs_f64() })
    }
}
