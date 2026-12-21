//! Cosmos3-Edge (NVIDIA's 4B omni world model) as a video engine: text to video, image to video (the clip starts on a
//! picture), video to video (a clip's first latent frames held, the rest made) and the action modes. The model is
//! the foundation's (crates/cosmos3): its transformer and VAE on one card, bfloat16, resident once loaded; the text's
//! pathway runs once a prompt and every step runs only the generation pathway (docs/ports/cosmos3.md).
//!
//! The contract (`nextcuda_video::VideoEngine`): `generate` for a clip from a request, and jobs (`run_job`):
//! `generate` (the full request as JSON: every mode) and `check` (the stages against reference/cosmos3's dumps).

pub mod check;
pub mod media;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use nextcuda_core::{Error, Result};
use nextcuda_cosmos3::dit::Taps;
use nextcuda_cosmos3::{Model, Request};
use nextcuda_video::{At, Clip, Defaults, EngineOption, Gpu, JobCtl, LoadOptions, ModelFiles, Progress, Sampler, Schedule, VideoEngine, VideoKind,
                     VideoRequest};
use serde_json::{json, Value};

pub const ARCH: &str = "cosmos3";

/// The files it takes, by role: the transformer's shards, the VAE (and its config), the tokenizer, the recommended
/// negative prompt, the reasoner's vision tower. The checkpoint's folder is the transformer's folder's parent.
pub const ROLES: &[&str] = &["transformer", "transformer-2", "vae", "vae-config", "tokenizer", "negative-prompt", "vision-encoder"];

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "image", env: "", value: "PNG", help: "image to video: the clip starts on this picture", at: At::Request },
    EngineOption { name: "video", env: "", value: "MP4", help: "video to video: the clip continues this one's first frames", at: At::Request },
    EngineOption { name: "cond_frames", env: "", value: "LIST", help: "video to video: the latent frames held (default 0,1: the first 5 frames)", at: At::Request },
    EngineOption { name: "shift", env: "", value: "X", help: "the sampler's flow shift (default 12)", at: At::Request },
    EngineOption { name: "templates", env: "", value: "0|1", help: "append the resolution and duration sentences to the prompts (default 1; 0 for a JSON prompt)", at: At::Request },
];

pub fn kind() -> VideoKind {
    VideoKind { archs: &[ARCH], name: "Cosmos3-Edge (4B omni world model: two-pathway transformer, Wan 2.2 VAE)", roles: ROLES, load, options: OPTIONS }
}

fn ve(e: Error) -> nextcuda_video::Error {
    nextcuda_video::Error(e.0)
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> nextcuda_video::Result<Box<dyn VideoEngine>> {
    // the model's silo (kernels/video/cosmos3/silo: the VAE's convolutions), opened here and handed to the model
    nextcuda_cosmos3::ffi::bind_silo(nextcuda_core::silo("cosmos3").map_err(ve)?);
    Ok(Box::new(Cosmos3::new(files, gpus, o, log).map_err(ve)?))
}

pub struct Cosmos3 {
    pub dir: PathBuf,
    pub gpus: Vec<Arc<Gpu>>,
    load_s: f64,
    lock: Mutex<()>,
    pub model: Mutex<Option<Model>>,
}

/// The checkpoint's folder from the files by role
pub fn checkpoint_dir(files: &ModelFiles) -> Result<PathBuf> {
    let t = files.get("transformer").ok_or_else(|| Error(format!("{ARCH}: no transformer file")))?;
    Ok(t.parent().and_then(Path::parent).ok_or("the checkpoint's folder")?.to_path_buf())
}

impl Cosmos3 {
    pub fn new(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, _log: &mut dyn FnMut(String)) -> Result<Cosmos3> {
        let t0 = std::time::Instant::now();
        nextcuda_core::use_kind("video");
        if gpus.is_empty() {
            return Err(Error(format!("{ARCH}: no GPU")));
        }
        Ok(Cosmos3 { dir: checkpoint_dir(files)?, gpus: gpus.to_vec(), load_s: t0.elapsed().as_secs_f64(), lock: Mutex::new(()), model: Mutex::new(None) })
    }

    /// The model, loaded on the first card if it is not
    pub fn with_model<T>(&self, log: &mut dyn FnMut(String), f: impl FnOnce(&Model) -> Result<T>) -> Result<T> {
        let mut g = self.model.lock().unwrap();
        if g.is_none() {
            *g = Some(Model::load(&self.dir, &self.gpus[0], true, log)?);
        }
        f(g.as_ref().unwrap())
    }

    /// The recommended negative prompt (the model's assets/negative_prompt.json, compacted as json.dumps writes it)
    pub fn default_negative(&self) -> Option<String> {
        let t = std::fs::read_to_string(self.dir.join("assets/negative_prompt.json")).ok()?;
        let v: Value = serde_json::from_str(&t).ok()?;
        Some(python_json(&v))
    }

    fn job(&self, spec: &Value, ctl: &mut JobCtl) -> Result<Value> {
        let _g = self.lock.lock().unwrap();
        match spec["kind"].as_str().unwrap_or("") {
            "check" => {
                let dir = PathBuf::from(spec["dir"].as_str().ok_or("check: a reference directory (--dir)")?);
                let worst = check::run(self, &dir, &mut *ctl.log)?;
                Ok(json!({"worst_rel": worst}))
            }
            "generate" => {
                let cancel = || ctl.cancel.load(std::sync::atomic::Ordering::Relaxed);
                let mut prog = ctl.progress.take();
                let mut p = |stage: &'static str, i: usize, n: usize| {
                    if stage == "denoise" {
                        if let Some(f) = prog.as_mut() {
                            f(i, n);
                        }
                    }
                };
                self.generate_spec(spec, &mut *ctl.log, &mut p, &cancel)
            }
            "reason" => {
                // a question about a picture: {prompt, image, max_tokens, temperature, top_p, seed, thinking}
                let q = spec["prompt"].as_str().ok_or("reason: a question (--prompt)")?.to_string();
                let pic = match spec["image"].as_str().filter(|s| !s.is_empty()) {
                    Some(p) => Some(media::read_picture(Path::new(p))?),
                    None => None,
                };
                let num = |k: &str| spec[k].as_f64().or_else(|| spec[k].as_str().and_then(|s| s.parse().ok()));
                let max = num("max_tokens").map_or(4096, |v| v as usize);
                let temp = num("temperature").map_or(1.0, |v| v as f32);
                let top_p = num("top_p").map_or(1.0, |v| v as f32);
                let seed = num("seed").map_or(0, |v| v as u64);
                let thinking = !matches!(&spec["thinking"], Value::Bool(false)) && spec["thinking"].as_str() != Some("0") && spec["thinking"].as_f64() != Some(0.0);
                let t0 = std::time::Instant::now();
                let (full, answer, pt, n) = self.with_model(&mut *ctl.log, |m| m.reason(pic.as_ref(), &q, max, temp, top_p, seed, thinking, &mut |_| {}, None))?;
                let s = t0.elapsed().as_secs_f64();
                (ctl.log)(format!("{ARCH}: reasoned {pt} prompt tokens, wrote {n} in {s:.1} s ({:.1} tokens/s)", n as f64 / s.max(1e-9)));
                Ok(json!({"answer": answer, "text": full, "prompt_tokens": pt, "tokens": n, "seconds": s}))
            }
            k => Err(Error(format!("{ARCH}: no job {k}"))),
        }
    }

    /// The generate job: {prompt, negative, width, height, frames | seconds, fps, steps, cfg, shift, seed, templates,
    /// image, video, cond_frames, keep, out}
    pub fn generate_spec(&self, spec: &Value, log: &mut dyn FnMut(String), progress: &mut dyn FnMut(&'static str, usize, usize), cancel: &dyn Fn() -> bool)
                         -> Result<Value> {
        let t0 = std::time::Instant::now();
        let r = self.request(spec)?;
        let out = PathBuf::from(spec["out"].as_str().ok_or("generate: an output path (--out)")?);
        let fps = r.fps;
        let (frames, denoise_s, decode_s, w, h) = self.with_model(log, |m| {
            let mut taps = Taps::default();
            let o = m.generate(&r, progress, cancel, &mut taps)?;
            // the frames' size: the latents' (an action run's canvas cropped to its content)
            let (w, h) = (o.shape.2 * 16, o.shape.1 * 16);
            let td = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let frames = if r.frames == 1 && r.action.is_none() {
                let mut px = Vec::new();
                m.decode(&o, progress, &mut |f| {
                    px = f;
                    Ok(())
                })?;
                let pic = nextcuda_cosmos3::gen::to_pictures(&px, w, h).remove(0);
                pic.write_png(&out, &[("prompt", r.prompt.clone())]).map_err(Error)?;
                1
            } else {
                let mut mp4 = media::Mp4::start(&out, w, h, fps)?;
                m.decode(&o, progress, &mut |f| mp4.push(&f))?;
                mp4.finish()?
            };
            if let Some(a) = &o.actions {
                let j = json!({"data": a, "shape": [a.len(), a.first().map_or(0, |r| r.len())], "action_mode": r.action.as_ref().map(|x| x.mode.name()),
                               "domain": r.action.as_ref().map(|x| x.domain.clone())});
                std::fs::write(out.with_extension("actions.json"), serde_json::to_string_pretty(&j).unwrap_or_default())
                    .map_err(|e| Error(format!("{}: {e}", out.display())))?;
            }
            Ok((frames, td, t1.elapsed().as_secs_f64(), w, h))
        })?;
        log(format!("{ARCH}: {frames} frames {w}x{h} in {:.1} s (prompt + denoise {denoise_s:.1} s, decode {decode_s:.1} s) -> {}", t0.elapsed().as_secs_f64(),
                    out.display()));
        Ok(json!({"out": out, "width": w, "height": h, "frames": frames, "fps": fps, "seconds": t0.elapsed().as_secs_f64(), "denoise_seconds": denoise_s,
                  "decode_seconds": decode_s, "seed": r.seed}))
    }

    /// A request from a job's JSON
    pub fn request(&self, spec: &Value) -> Result<Request> {
        let d = Request::default();
        let num = |k: &str| spec[k].as_f64().or_else(|| spec[k].as_str().and_then(|s| s.parse().ok()));
        let prompt = spec["prompt"].as_str().ok_or("generate: a prompt")?.to_string();
        let fps = num("fps").map_or(d.fps, |v| v as f32);
        let frames = match (num("frames"), num("seconds")) {
            (Some(f), _) => f as usize,
            (None, Some(s)) => ((s * fps as f64).round() as usize).saturating_sub(1) / 4 * 4 + 1,
            _ => d.frames,
        };
        let json_prompt = prompt.trim_start().starts_with('{');
        // the recommended negative prompt unless one is given (an action run's is empty, as the pipeline's examples)
        let negative = match spec["negative"].as_str() {
            Some(n) => Some(n.to_string()),
            None if spec["action"].as_str().is_some_and(|s| !s.is_empty()) => None,
            None => self.default_negative(),
        };
        let image = match spec["image"].as_str().filter(|s| !s.is_empty()) {
            Some(p) => Some(media::read_picture(Path::new(p))?),
            None => None,
        };
        let video = match spec["video"].as_str().filter(|s| !s.is_empty()) {
            Some(p) => Some(media::read_clip(Path::new(p))?.0),
            None => None,
        };
        let cond_frames = match &spec["cond_frames"] {
            Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect(),
            Value::String(s) => s.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
            _ => d.cond_frames.clone(),
        };
        let templates = match &spec["templates"] {
            Value::Bool(b) => *b,
            v => v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).map_or(!json_prompt, |x| x != 0.0),
        };
        let action = match spec["action"].as_str().filter(|s| !s.is_empty()) {
            Some(m) => {
                let mode = nextcuda_cosmos3::action::Mode::parse(m)?;
                // the actions: inline [[...], ...] or a JSON file of them
                let acts: Vec<Vec<f32>> = match &spec["actions"] {
                    Value::Array(a) => a.iter().map(|r| r.as_array().map(|r| r.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()).unwrap_or_default()).collect(),
                    Value::String(p) if !p.is_empty() => {
                        let v: Value = serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| Error(format!("{p}: {e}")))?).map_err(|e| Error(format!("{p}: {e}")))?;
                        v.as_array().ok_or("actions: a JSON array of action rows")?.iter()
                            .map(|r| r.as_array().map(|r| r.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()).unwrap_or_default()).collect()
                    }
                    _ => Vec::new(),
                };
                Some(nextcuda_cosmos3::action::Action {
                    mode,
                    chunk: num("chunk").map_or(16, |v| v as usize),
                    domain: spec["domain"].as_str().unwrap_or("umi").to_string(),
                    tier: num("tier").map_or(480, |v| v as u32),
                    actions: acts,
                    view_point: spec["view_point"].as_str().unwrap_or("ego_view").to_string(),
                })
            }
            None => None,
        };
        Ok(Request {
            prompt,
            negative,
            width: num("width").map_or(d.width, |v| v as usize),
            height: num("height").map_or(d.height, |v| v as usize),
            frames,
            fps,
            steps: num("steps").map_or(d.steps, |v| v as usize),
            cfg: num("cfg").map_or(d.cfg, |v| v as f32),
            shift: num("shift").map_or(d.shift, |v| v as f32),
            seed: num("seed").map_or(0, |v| v as u64),
            templates,
            system: spec["system"].as_bool().unwrap_or(false),
            image,
            video,
            cond_frames,
            keep_last: spec["keep"].as_str() == Some("last"),
            action,
        })
    }
}

/// A JSON value as Python's json.dumps writes it (", " and ": " separators, non-ASCII escaped)
pub fn python_json(v: &Value) -> String {
    fn s(out: &mut String, x: &str) {
        out.push('"');
        for c in x.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 || (c as u32) > 0x7f => {
                    let mut b = [0u16; 2];
                    for u in c.encode_utf16(&mut b) {
                        out.push_str(&format!("\\u{u:04x}"));
                    }
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }
    fn w(out: &mut String, v: &Value) {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(x) => s(out, x),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    w(out, x);
                }
                out.push(']');
            }
            Value::Object(o) => {
                out.push('{');
                for (i, (k, x)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    s(out, k);
                    out.push_str(": ");
                    w(out, x);
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    w(&mut out, v);
    out
}

impl VideoEngine for Cosmos3 {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 832, height: 480, seconds: 5.0, fps: 24.0, steps: 20, cfg: 6.0, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 12.0,
                   upscale: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn jobs(&self) -> &'static [&'static str] {
        &["generate", "reason", "check"]
    }
    fn run_job(&self, spec: &Value, ctl: &mut JobCtl) -> nextcuda_video::Result<Value> {
        self.job(spec, ctl).map_err(ve)
    }
    fn unload(&self) -> nextcuda_video::Result<()> {
        *self.model.lock().unwrap() = None;
        Ok(())
    }
    fn generate(&self, req: &VideoRequest, progress: &mut dyn FnMut(Progress), cancel: &dyn Fn() -> bool) -> nextcuda_video::Result<Clip> {
        let d = self.defaults();
        let mut spec = json!({
            "kind": "generate", "prompt": req.prompt, "out": req.out,
            "width": req.width.unwrap_or(d.width), "height": req.height.unwrap_or(d.height),
            "seconds": req.seconds.unwrap_or(d.seconds), "seed": req.seed,
        });
        if let Some(n) = &req.negative {
            spec["negative"] = json!(n);
        }
        if let Some(s) = req.steps {
            spec["steps"] = json!(s);
        }
        if let Some(c) = req.cfg {
            spec["cfg"] = json!(c);
        }
        if let Some(s) = req.shift {
            spec["shift"] = json!(s);
        }
        if let Some(k) = req.keyframes.first() {
            // a keyframe at the start: image to video
            let p = std::env::temp_dir().join(format!("cosmos3-first-{}.png", std::process::id()));
            k.picture.write_png(&p, &[]).map_err(nextcuda_video::Error)?;
            spec["image"] = json!(p);
        }
        for (k, v) in &req.extra {
            spec[k] = v.parse::<f64>().map_or_else(|_| json!(v), |n| json!(n));
        }
        let t0 = std::time::Instant::now();
        let mut log = |l: String| eprintln!("{l}");
        let flag = std::sync::atomic::AtomicBool::new(false);
        let mut steps = |done: usize, total: usize| {
            if cancel() {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            progress(Progress { stage: "denoise", at: done as u32, of: total as u32, seconds: t0.elapsed().as_secs_f64() });
        };
        let v = self.run_job(&spec, &mut JobCtl { log: &mut log, cancel: &flag, progress: Some(&mut steps) })?;
        let n = |k: &str| v[k].as_u64().unwrap_or(0) as u32;
        Ok(Clip { path: req.out.clone(), width: n("width"), height: n("height"), frames: n("frames"), fps: v["fps"].as_f64().unwrap_or(24.0) as f32, audio: false })
    }
}
