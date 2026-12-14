//! MiniMax H3 on CUDA: text, pictures, a voice and other clips to video with sound. H3's model core - the device,
//! the checkpoints, the denoiser, the encoders and decoders, the jobs - is the foundation's `nextcuda-h3` (P-H3-Image's
//! image engine runs the same denoiser); this crate is H3 behind the video contract.
//!
//! The contract (`nextcuda_video::VideoEngine`): `generate` for a clip from a request, and H3's jobs by kind
//! (`run_job`: generate, encode, decode, denoise, check-block, bench-blocks, bench-silo) for the daemon and `nextcuda video job`.

// the core's modules and error type under this crate's name, as they were before the core moved down
pub use nextcuda_h3::*;

// ---- the engine behind the video contract -----------------------------------------------------------------------

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use nextcuda_video::{At, Clip, Defaults, EngineOption, Gpu, JobCtl, LoadOptions, ModelFiles, Progress, Sampler, Schedule, VideoEngine,
                     VideoKind, VideoRequest};
use serde_json::{json, Value};

pub const ARCH: &str = "minimax-h3";

/// The files it takes, by role (the denoiser at load; the others go into each job, where a job does not name its own)
pub const ROLES: &[&str] = &["denoiser", "text-encoder", "tokenizer", "vae", "audio-vae", "vision", "controlnet", "te-standin", "te-key-ridge", "te-key-lora",
                             "te-sink", "moe-experts", "pi-adapter", "mpeg-maps", "region-head"];

/// A role and the job key it fills
const ROLE_KEYS: &[(&str, &str)] = &[("text-encoder", "te"), ("tokenizer", "tokenizer"), ("vae", "vae"), ("audio-vae", "audio_vae"),
                                     ("upscaler", "upscaler"), ("pixel-upscaler", "pixel_upscaler"), ("vision", "te_visual"), ("controlnet", "controlnet"),
                                     // the stand-in text encoder (a request's te_key: ridge | lora): its donor, keys and the 32B's sink row
                                     ("te-standin", "te_standin"), ("te-key-ridge", "te_key_ridge"), ("te-key-lora", "te_key_lora"), ("te-sink", "te_sink"),
                                     ("mpeg-maps", "mpeg_maps"), ("region-head", "region_head")];

/// MPEG-Diffusion's settings a model card may set (H3_MPEG=1 turns it on): the variable and the generate job's key
const MPEG_SETTINGS: &[(&str, &str)] = &[("H3_MPEG_SWITCH", "mpeg_switch"), ("H3_MPEG_HR_STEPS", "mpeg_hr_steps"), ("H3_MPEG_ALPHA", "mpeg_alpha"),
                                         ("H3_MPEG_FLOOR", "mpeg_floor"), ("H3_MPEG_FEATHER", "mpeg_feather")];

/// The options it takes (`--opt-NAME`): at load the variables they set; per request the generate job's own keys
pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "threads", env: "H3_THREADS", value: "N", help: "threads reading the checkpoint at load (default 8)", at: At::Load },
    EngineOption { name: "te-pin", env: "H3_TE_PIN", value: "0|1", help: "keep the text encoder in pinned host memory between clips (default 1)", at: At::Load },
    EngineOption { name: "vae-attn-per-tile", env: "H3_VAE_ATTN_PER_TILE", value: "0|1", help: "the video decoder's attention a tile at a time", at: At::Load },
    EngineOption { name: "attn", env: "NSD_ATTN", value: "sage|onednn", help: "long sequences' attention: SageAttention (int8 q, k) or oneDNN's", at: At::Load },
    EngineOption { name: "sage-min-s", env: "NSD_SAGE_MIN_S", value: "TOKENS", help: "the shortest sequence Sage takes (default 8192)", at: At::Load },
    EngineOption { name: "attn-rows", env: "NSD_ATTN_ROWS", value: "N", help: "query rows a fused attention call takes", at: At::Load },
    EngineOption { name: "mem-fraction", env: "NSD_MEM_FRACTION", value: "F", help: "the share of the card the kernels may hold (default 0.94)", at: At::Load },
    EngineOption { name: "moe-experts", env: "H3_MOE_EXPERTS", value: "FILE", help: "H3's MoE experts (Agnes: a shared expert + 1 of 8 in blocks 15-34, Winnougan/MiniMax-H3-MoE-Experts): the prebuilt int8 file cut from this very denoiser; overrides the card's moe-experts file (docs/h3-moe-experts.md)", at: At::Load },
    EngineOption { name: "moe-force", env: "H3_MOE_FORCE", value: "0|1", help: "run the experts though the file names another base than the denoiser (a renamed file, a GGUF of the same finetune; untested quality)", at: At::Load },
    EngineOption { name: "moe-resident", env: "H3_MOE_RESIDENT", value: "N", help: "at most N blocks' experts (0.84 GiB each) stay on the cards, the rest stream from pinned host memory (default: as many as fit)", at: At::Load },
    EngineOption { name: "pi-adapter", env: "H3_PI_ADAPTER", value: "FILE", help: "a pi-H3 adapter (Lakonik/pi-H3's *_dwd_adapter_int8_convrot files): H3 in 2 or 4 steps, its frames from the last step's hidden states; overrides the card's pi-adapter file (docs/ports/pi-h3.md)", at: At::Load },
    EngineOption { name: "pi-steps", env: "H3_PI_STEPS", value: "2|4", help: "the steps the pi-H3 adapter was distilled for (default: from its file name)", at: At::Load },
    EngineOption { name: "pi-try-steps", env: "H3_PI_TRY_STEPS", value: "6", help: "an experiment of this engine, not LakonLab's: 6 steps with the pi-H3 adapter distilled for 4 (unset: the adapter's own steps; docs/ports/pi-h3.md)", at: At::Load },
    EngineOption { name: "mpeg", env: "H3_MPEG", value: "0|1", help: "MPEG-Diffusion: every clip made on two tracks - half resolution, then full-resolution tokens on a region the model picks (needs the mpeg-maps and region-head files; the minimax-h3-mpeg card)", at: At::Load },
    EngineOption { name: "mpeg-switch", env: "H3_MPEG_SWITCH", value: "N", help: "with mpeg: half-resolution steps before the region joins (default 16, of 20)", at: At::Load },
    EngineOption { name: "mpeg-hr-steps", env: "H3_MPEG_HR_STEPS", value: "N", help: "with mpeg: two-track steps after the switch, linear in sigma (default 6; 0: the schedule's rest)", at: At::Load },
    EngineOption { name: "mpeg-alpha", env: "H3_MPEG_ALPHA", value: "X", help: "with mpeg: the region's threshold m + alpha (p - m) (default 0.5; higher: a smaller region)", at: At::Load },
    EngineOption { name: "mpeg-floor", env: "H3_MPEG_FLOOR", value: "X", help: "with mpeg: a clip whose 99th-percentile score is under this stays half-resolution (default none)", at: At::Load },
    EngineOption { name: "mpeg-feather", env: "H3_MPEG_FEATHER", value: "N", help: "with mpeg: the paste's ramp inside the region's edge, full-res latent pixels (default 4)", at: At::Load },
    EngineOption { name: "reserve-gib", env: "H3_RESERVE_GIB", value: "G", help: "memory kept free on each card beside the denoiser's blocks for a clip's buffers (default 2: ~11k tokens; ~3 for 16k and more - with the MoE experts it comes out of their staging buffers' room)", at: At::Load },
    EngineOption { name: "profile", env: "NSD_PROFILE", value: "", help: "the kernels' and decoders' times by part, on stderr", at: At::Load },
    EngineOption { name: "first_frame", env: "", value: "PNG", help: "the clip starts on this picture (a clip: its last frame, a still - no motion; guide_clip carries motion)", at: At::Request },
    EngineOption { name: "last_frame", env: "", value: "PNG", help: "the clip ends on this picture", at: At::Request },
    EngineOption { name: "first_frame_ref", env: "", value: "PNG", help: "exposure match: the first and last frame pictures rescaled to this picture's luminance (a chain's drift; clip 1's frame)", at: At::Request },
    EngineOption { name: "first_latent", env: "", value: "FILE", help: "continue from a clip's last latent (.lastlat) - jumps lighter or darker with false texture: chain a PNG", at: At::Request },
    EngineOption { name: "guide_clip", env: "", value: "MP4[:N[:I]]", help: "a clip's last N frames (5, 22, 39: 17k + 5) as a moving keyframe at frame I - motion across a cut (22 frames + a 0.9167 s first_audio)", at: At::Request },
    EngineOption { name: "first_audio", env: "", value: "FILE", help: "continue a clip's sound (.lastaud)", at: At::Request },
    EngineOption { name: "first_audio_s", env: "", value: "S", help: "seconds of it (default 1, at least 0.75; a guide's length with guide_clip) - the join must overlap exactly this", at: At::Request },
    EngineOption { name: "ref_audio", env: "", value: "WAV[,WAV...]", help: "a voice to hold (up to three)", at: At::Request },
    EngineOption { name: "source", env: "", value: "MP4", help: "a clip to regenerate part of", at: At::Request },
    EngineOption { name: "regen", env: "", value: "FROM-TO", help: "the seconds of the source to regenerate", at: At::Request },
    EngineOption { name: "regen_box", env: "", value: "X0,Y0,X1,Y1", help: "the region of the source to regenerate (pixels: left, top, right, bottom)", at: At::Request },
    EngineOption { name: "cond_noise_aug", env: "", value: "X", help: "DO NOT USE: noise added to the keyframes, which are never denoised - it decodes as coloured confetti (seen at 0.03)", at: At::Request },
    EngineOption { name: "knots", env: "", value: "T,T,..", help: "a distilled model's own noise levels, as timesteps of 1000 from 1000 down to 0 (Pika H3 Flex: 1000,750,500,250,100,40,0 with the lcm sampler); the run takes a step between two", at: At::Request },
    EngineOption { name: "shift_video", env: "", value: "X", help: "the video schedule's shift (default 12)", at: At::Request },
    EngineOption { name: "shift_audio", env: "", value: "X", help: "the audio schedule's shift (default 3)", at: At::Request },
    EngineOption { name: "pixel_upscaler", env: "", value: "FILE", help: "an ESRGAN network to enlarge the frames (instead of the latents)", at: At::Request },
    EngineOption { name: "te_key", env: "", value: "native|ridge|lora|FILE", help: "the text encoder: the 32B (native, the default) or a stand-in - Qwen3.5-9B through a Plato's Key (ridge: one layer; lora: six layers and a LoRA on the donor, the one for speech); a prompt that shows the encoder pictures (te_pictures) still takes the 32B", at: At::Request },
];

/// This engine's registry entry
pub fn kind() -> VideoKind {
    VideoKind { archs: &[ARCH], name: "MiniMax H3 (50-block DiT, Qwen3-VL 32B text encoder, video + audio VAEs, upscalers)", roles: ROLES, load,
                options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> nextcuda_video::Result<Box<dyn VideoEngine>> {
    let denoiser = files.get("denoiser").ok_or_else(|| nextcuda_video::Error(format!("{ARCH}: no denoiser file")))?;
    let threads = o.setting("H3_THREADS").and_then(|v| v.parse().ok()).unwrap_or(8);
    let t0 = std::time::Instant::now();
    // its own context on each GPU (H3's device), as each worker process had; given two, the denoiser's blocks and
    // the text encoder are split over them (nextcuda's 12 GB pair: models that fit, nothing streamed)
    let idx: Vec<usize> = if gpus.is_empty() { vec![0] } else { gpus.iter().map(|g| g.index).collect() };
    for i in &idx {
        nextcuda_h3::silo::bind(*i, nextcuda_core::silo_for(nextcuda_h3::silo::NAME, *i).map_err(|e| nextcuda_video::Error(e.0))?).map_err(ve)?;
    }
    let devs = idx.iter().map(|i| device::Device::open_index(*i)).collect::<Result<Vec<_>>>().map_err(ve)?;
    // the MoE experts: the option's file, else the model card's `moe-experts`
    let moe = o.setting("H3_MOE_EXPERTS").filter(|f| !f.is_empty()).map(PathBuf::from).or_else(|| files.get("moe-experts").cloned()).map(|file| jobs::MoeOptions {
        file,
        force: o.setting("H3_MOE_FORCE").is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
        resident: o.setting("H3_MOE_RESIDENT").and_then(|v| v.parse().ok()),
    });
    let tried = o.setting("H3_PI_TRY_STEPS").filter(|v| !v.is_empty())
        .map(|v| v.parse::<usize>().map_err(|_| nextcuda_video::Error(format!("{ARCH}: H3_PI_TRY_STEPS={v}? (6, or unset)")))).transpose()?;
    // a pi-H3 adapter: the option's file, else the model card's `pi-adapter`
    let adapter = o.setting("H3_PI_ADAPTER").filter(|f| !f.is_empty()).map(PathBuf::from).or_else(|| files.get("pi-adapter").cloned())
        .map(|file| (file, o.setting("H3_PI_STEPS").and_then(|v| v.parse().ok()), tried));
    let mut e = jobs::Engine::load_cards_with(devs, denoiser, None, threads, jobs::Extras { moe, adapter }, log).map_err(ve)?;
    if let Some(g) = o.setting("H3_RESERVE_GIB").and_then(|v| v.parse::<f64>().ok()).filter(|g| *g >= 0.0) {
        e.reserve = (g * 1073741824.0) as u64; // before the blocks are placed (a split engine places them at the first job)
    }
    // MPEG-Diffusion: its card's settings, as the generate job's keys
    let mpeg = o.setting("H3_MPEG").is_some_and(|v| v == "1").then(|| MPEG_SETTINGS.iter().filter_map(|(var, key)| Some((key.to_string(), o.setting(var)?))).collect::<Vec<_>>());
    if let (Some(_), Some(role)) = (&mpeg, ["mpeg-maps", "region-head"].into_iter().find(|r| !files.contains_key(*r))) {
        return Err(nextcuda_video::Error(format!("{ARCH}: H3_MPEG=1 needs the {role} file (the minimax-h3-mpeg card)")));
    }
    Ok(Box::new(H3 { e, files: files.clone(), load_s: t0.elapsed().as_secs_f64(), mpeg }))
}

fn ve(e: Error) -> nextcuda_video::Error {
    nextcuda_video::Error(e.0)
}

pub struct H3 {
    pub e: jobs::Engine,
    files: ModelFiles,
    load_s: f64,
    /// MPEG-Diffusion on (H3_MPEG=1): the card's settings as the generate job's keys
    mpeg: Option<Vec<(String, String)>>,
}

impl H3 {
    /// A job's spec with the model's files for the keys it leaves out
    fn with_files(&self, spec: &Value) -> Value {
        let mut s = spec.clone();
        if let Some(m) = s.as_object_mut() {
            for (role, key) in ROLE_KEYS {
                if let (None, Some(p)) = (m.get(*key), self.files.get(*role)) {
                    // the tokenizer is a directory (vocab.json, merges.txt, tokenizer_config.json): a file's
                    let p = if *role == "tokenizer" && p.is_file() { p.parent().map(Path::to_path_buf).unwrap_or_else(|| p.clone()) } else { p.clone() };
                    m.insert((*key).into(), json!(p));
                }
            }
            // MPEG-Diffusion: the generate job's two-track sampler, unless the request says "mpeg": false
            if let (Some(set), Some("generate")) = (&self.mpeg, m.get("kind").and_then(Value::as_str)) {
                m.entry("mpeg").or_insert(json!(true));
                for (k, v) in set {
                    m.entry(k.clone()).or_insert(json!(v));
                }
            }
            // the effect embeddings (roles embedding-NAME): `embedding:NAME` in a prompt finds them in their directory
            if !m.contains_key("embeddings") {
                if let Some(d) = self.files.iter().find(|(r, _)| r.starts_with("embedding")).and_then(|(_, p)| p.parent()) {
                    m.insert("embeddings".into(), json!(d));
                }
            }
        }
        s
    }
}

impl VideoEngine for H3 {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 384, height: 288, seconds: 2.0, fps: 24.0, steps: 8, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Shift,
                   shift: 12.0, upscale: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn jobs(&self) -> &'static [&'static str] {
        &["generate", "encode", "decode", "denoise", "check-block", "bench-blocks", "bench-silo"]
    }
    fn run_job(&self, spec: &Value, ctl: &mut JobCtl) -> nextcuda_video::Result<Value> {
        let spec = self.with_files(spec);
        let mut c = jobs::Ctl { log: &mut *ctl.log, cancel: ctl.cancel, progress: ctl.progress.as_mut().map(|p| &mut **p as &mut dyn FnMut(usize, usize)) };
        jobs::run(&self.e, &spec, &mut c).map_err(ve)
    }
    fn device_stats(&self) -> Option<(u64, u64, Option<u64>)> {
        Some((self.e.dev.mem_used(), self.e.dev.mem_cap(), self.e.dev.mem_free()))
    }
    /// A clip from a request: H3's generate job (its own keys from the request's options)
    fn generate(&self, req: &VideoRequest, progress: &mut dyn FnMut(Progress), cancel: &dyn Fn() -> bool) -> nextcuda_video::Result<Clip> {
        let d = self.defaults();
        let mut spec = json!({
            "kind": "generate", "prompt": req.prompt, "out": req.out,
            "width": req.width.unwrap_or(d.width), "height": req.height.unwrap_or(d.height),
            "seconds": req.seconds.unwrap_or(d.seconds), "steps": req.steps.unwrap_or(d.steps), "seed": req.seed,
        });
        if let Some(u) = req.upscale.filter(|u| *u > 1.0) {
            spec["upscale"] = json!(u);
        }
        if let Some(x) = req.sampler {
            spec["sampler"] = json!(x.name());
        }
        if let Some(x) = req.schedule {
            spec["schedule"] = json!(x.name());
        }
        if !req.loras.is_empty() {
            spec["lora"] = json!(req.loras.iter().map(|l| format!("{}:{}", l.path.display(), l.scale)).collect::<Vec<_>>().join(","));
        }
        for (k, v) in &req.extra {
            spec[k] = v.parse::<f64>().map_or_else(|_| json!(v), |n| json!(n));
        }
        let flag = AtomicBool::new(false);
        let t0 = std::time::Instant::now();
        let mut log = |l: String| eprintln!("{l}");
        let mut steps = |done: usize, total: usize| {
            if cancel() {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            progress(Progress { stage: "denoise", at: done as u32, of: total as u32, seconds: t0.elapsed().as_secs_f64() });
        };
        let v = self.run_job(&spec, &mut JobCtl { log: &mut log, cancel: &flag, progress: Some(&mut steps) })?;
        let (frames, _, _) = jobs::temporal_shape(req.seconds.unwrap_or(d.seconds) as f64);
        let out = v.get("out").and_then(Value::as_str).map(PathBuf::from).unwrap_or_else(|| req.out.clone());
        let n = |k: &str, dflt: u32| v.get(k).and_then(Value::as_u64).map_or(dflt, |x| x as u32);
        Ok(Clip { path: out, width: n("width", req.width.unwrap_or(d.width)), height: n("height", req.height.unwrap_or(d.height)),
                  frames: n("frames", frames as u32), fps: 24.0, audio: Path::new(&self.files.get("audio-vae").cloned().unwrap_or_default()).exists() })
    }
}
