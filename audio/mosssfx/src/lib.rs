//! MOSS-SoundEffect v2.0 (OpenMOSS, Apache-2.0) on CUDA: sound effects from a description - ambience, cities,
//! creatures, human actions, short musical clips - in English or Chinese, 48 kHz mono, up to 30 s.
//!
//! ```text
//!   description -> text.rs: "{description} duration: {s}s", cleaned -> Qwen3's tokens (at most 512)
//!   -> te.rs: Qwen3-1.7B's last hidden state [n, 2048], zeros to 512 rows (the negative prompt: "" - all zeros)
//!   noise [128, 1500] (torch's CPU randn of the seed) -> 100 flow-match steps (shift 5), the DiT with the prompt and
//!      with the negative one each step, guidance 4 -> dit.rs
//!   -> vae.rs: DAC's decoder, 50 latents a second to 48 kHz, cropped to the seconds asked
//! ```
//!
//! The sampler always denoises 30 s of latents (the pipeline's max_inference_seconds) and the waveform is cropped to
//! the length asked, as the reference does - the duration is in the prompt, the model fills the rest with quiet.
//!
//! The weights are ilintar/moss-soundeffect-gguf's two files (bfloat16 from the official checkpoint): the backbone
//! (Qwen3-1.7B and its tokenizer) and the extras (the DiT, DAC's decoder, the scheduler's settings) - ~6.6 GB on the
//! card. `check` compares the stages with the reference's dumps (reference/mosssfx/ref.py: the official pipeline on
//! the original files).

pub mod check;
pub mod dit;
mod ffi;
pub mod nn;
pub mod te;
pub mod text;
pub mod vae;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions, ModelFiles, Result, Step};
use nextcuda_core::Gpu;
use nextcuda_diffusion::torch_rng::Mt19937;
use nextcuda_gguf::Gguf;
use nextcuda_tok::Tokenizer;

use crate::dit::{Dit, Text, TEXT_ROWS};
use crate::nn::{round_bf, Ops, Scratch};
use crate::te::Qwen3;
use crate::vae::{Vae, RATE};

pub const ARCH: &str = "mosssfx";
pub const ROLES: &[&str] = &["backbone", "extras"];
/// the sampler's length (the pipeline's max_inference_seconds) and so the longest clip
pub const MAX_SECONDS: f32 = 30.0;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "negative", env: "", value: "TEXT", help: "what the sound should not be (the guidance's negative prompt; none: the empty one, as the reference)", at: At::Request },
    EngineOption { name: "shift", env: "NS_SFX_SHIFT", value: "5.0", help: "the flow-match schedule's shift (sigma' = s sigma / (1 + (s - 1) sigma); 5: the model's)", at: At::Both },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "MOSS-SoundEffect v2.0 (sound effects from a description: a 1.3B flow DiT over DAC's latents, 48 kHz mono, up to 30 s)",
                roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(MossSfx::load(files, gpu, o, log)?))
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// The GGUFs' directory as downloaded (ilintar/moss-soundeffect-gguf): its two files by role
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for (r, name) in [("backbone", "moss-soundeffect-2.0.gguf"), ("extras", "moss-soundeffect-2.0.extras.gguf")] {
        let p = dir.join(name);
        if !p.is_file() {
            return Err(Error(format!("{}: no {name} (a MOSS-SoundEffect GGUF directory)", dir.display())));
        }
        f.insert(r.into(), p);
    }
    Ok(f)
}

/// The sigmas of `steps` steps (FlowMatchScheduler, extra_one_step, sigma_min 0): torch.linspace(1, 0, steps + 1)[:-1]
/// in float32, shifted s sigma / (1 + (s - 1) sigma)
pub fn sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let n = steps + 1;
    let (start, end) = (1.0f32, 0.0f32);
    let step = (end - start) / (n - 1) as f32;
    let half = (n / 2) as i64;
    (0..steps).map(|i| {
        // torch's linspace: from the start for the first half, from the end for the rest
        let v = if (i as i64) < half { start + step * i as f32 } else { end - step * (n - 1 - i) as f32 };
        shift * v / (1.0 + (shift - 1.0) * v)
    }).collect()
}

/// What one sound is made from
#[derive(Clone, Debug)]
pub struct Sound {
    pub prompt: String,
    pub negative: String,
    pub seconds: f32,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub seed: u64,
    /// the seconds of latents denoised (MAX_SECONDS; a check's run may be shorter)
    pub full: f32,
}

pub struct MossSfx {
    pub ops: Ops,
    pub te: Qwen3,
    pub dit: Dit,
    pub vae: Vae,
    pub tok: Tokenizer,
    settings: LoadOptions,
    work: Mutex<Scratch>,
    load_s: f64,
}

impl MossSfx {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<MossSfx> {
        let t0 = Instant::now();
        let ops = Ops::new(gpu)?;
        let bb = Gguf::open(&role(files, "backbone")?).map_err(|e| Error(e.0))?;
        let ex = Gguf::open(&role(files, "extras")?).map_err(|e| Error(e.0))?;
        if ex.meta("moss.architecture").and_then(|v| v.as_str()) != Some("moss_soundeffect") {
            return Err(Error(format!("{}: not MOSS-SoundEffect's extras", ex.paths[0].display())));
        }
        let te = Qwen3::load(&bb, gpu)?;
        let tok = Tokenizer::from_gguf(&bb).map_err(Error)?;
        let dit = Dit::load(&ex, gpu)?;
        let vae = Vae::load(&ex, gpu)?;
        if dit.cfg.text_dim != te.hidden || vae.latent != dit.cfg.in_dim {
            return Err(Error(format!("the DiT reads {} text features and {} latent channels; the encoder makes {}, the VAE takes {}", dit.cfg.text_dim,
                                     dit.cfg.in_dim, te.hidden, vae.latent)));
        }
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        log(format!("{ARCH}: the DiT ({} layers) {:.2} GiB, the text encoder {:.2} GiB, the VAE {:.2} GiB on {} - loaded in {:.1} s", dit.cfg.layers,
                    gib(dit.bytes), gib(te.bytes), gib(vae.bytes), gpu.name, t0.elapsed().as_secs_f64()));
        Ok(MossSfx { ops, te, dit, vae, tok, settings: o.clone(), work: Mutex::new(Scratch::default()), load_s: t0.elapsed().as_secs_f64() })
    }

    fn opt(&self, req: &AudioRequest, name: &str, env: &str) -> Option<String> {
        req.extra.get(name).cloned().or_else(|| if env.is_empty() { None } else { self.settings.setting(env) }).filter(|v| !v.trim().is_empty())
    }

    /// The request as a sound: the pipeline's defaults where it says nothing (10 s, 100 steps, guidance 4, shift 5)
    pub fn sound(&self, req: &AudioRequest) -> Result<Sound> {
        if req.prompt.trim().is_empty() {
            return Err(Error("no description of the sound".into()));
        }
        // the pipeline rounds the length to tenths
        let seconds = (req.seconds.unwrap_or(10.0) * 10.0).round() / 10.0;
        if seconds <= 0.0 || seconds > MAX_SECONDS {
            return Err(Error(format!("seconds {seconds}: from 0.1 to {MAX_SECONDS}")));
        }
        let shift = match self.opt(req, "shift", "NS_SFX_SHIFT") {
            Some(v) => v.trim().parse::<f32>().map_err(|_| Error(format!("shift: {v:?} is not a number")))?,
            None => 5.0,
        };
        let steps = req.steps.unwrap_or(100) as usize;
        if steps == 0 || steps > 1000 {
            return Err(Error(format!("steps {steps}: from 1 to 1000")));
        }
        Ok(Sound { prompt: req.prompt.clone(), negative: self.opt(req, "negative", "").unwrap_or_default(), seconds, steps, cfg: req.cfg.unwrap_or(4.0),
                   shift, seed: req.seed, full: MAX_SECONDS })
    }

    /// A text's tokens as the prompter has them (cleaned, at most 512)
    pub fn ids(&self, text: &str) -> Vec<u32> {
        let mut v = self.tok.encode(&text::clean(text));
        v.truncate(TEXT_ROWS);
        v
    }

    /// The prompt embedder's output of a text: [512, 2048], the encoder's rows then zeros
    pub fn context(&self, s: &mut Scratch, text: &str) -> Result<Vec<f32>> {
        let ids = self.ids(text);
        let mut ctx = self.te.encode(&self.ops, s, &ids)?;
        ctx.resize(TEXT_ROWS * self.te.hidden, 0.0);
        Ok(ctx)
    }

    /// torch's CPU randn of the seed [128, frames] (float32, before the pipeline's cast to bfloat16)
    pub fn noise(&self, seed: u64, frames: usize) -> Vec<f32> {
        Mt19937::new(seed).randn(self.dit.cfg.in_dim * frames)
    }

    /// The flow from noise [128, T] (channel-major) under the prompt's and the negative prompt's texts: the latents
    /// [128, T]. `steps_out`: each step's (input, velocity with the prompt, with the negative prompt) (the check's)
    pub fn sample(&self, s: &mut Scratch, sound: &Sound, noise: &[f32], posi: &Text, nega: Option<&Text>, progress: &mut dyn FnMut(usize, usize) -> Result<()>,
                  mut steps_out: Option<&mut Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>>) -> Result<Vec<f32>> {
        let c = self.dit.cfg.in_dim;
        let frames = noise.len() / c;
        // the pipeline's noise is bfloat16; after the first step the latents are float32
        let mut x: Vec<f32> = noise.iter().map(|v| round_bf(*v)).collect();
        let sig = sigmas(sound.steps, sound.shift);
        let tr = |a: &[f32]| -> Vec<f32> {
            let mut o = vec![0f32; a.len()];
            for ch in 0..c {
                for f in 0..frames {
                    o[f * c + ch] = a[ch * frames + f];
                }
            }
            o
        };
        let back = |a: &[f32]| -> Vec<f32> {
            let mut o = vec![0f32; a.len()];
            for f in 0..frames {
                for ch in 0..c {
                    o[ch * frames + f] = a[f * c + ch];
                }
            }
            o
        };
        for (i, &sg) in sig.iter().enumerate() {
            progress(i, sig.len())?;
            let timestep = sg * 1000.0;
            let (t, tm) = self.dit.time(timestep);
            let mods = self.dit.modulations(&self.ops, s, &t, &tm)?;
            let xt = tr(&x);
            let vp = back(&self.dit.forward(&self.ops, s, &xt, posi, mods, None)?);
            let vn = match nega {
                Some(n) if sound.cfg != 1.0 => Some(back(&self.dit.forward(&self.ops, s, &xt, n, mods, None)?)),
                _ => None,
            };
            let next = sig.get(i + 1).copied().unwrap_or(0.0);
            let dt = next - sg;
            let mut v = vp.clone();
            if let Some(vn) = &vn {
                for (o, (p, n)) in v.iter_mut().zip(vp.iter().zip(vn)) {
                    *o = n + sound.cfg * (p - n);
                }
            }
            if let Some(out) = steps_out.as_deref_mut() {
                out.push((x.clone(), vp, vn.unwrap_or_default()));
            }
            for (a, b) in x.iter_mut().zip(&v) {
                *a += b * dt;
            }
        }
        progress(sig.len(), sig.len())?;
        Ok(x)
    }

    /// One sound, start to end
    pub fn make(&self, sound: &Sound, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        let t0 = Instant::now();
        let el = || t0.elapsed().as_secs_f64();
        let mut s = self.work.lock().unwrap_or_else(|p| p.into_inner());
        s.clear();
        progress(Step { phase: "prompt", at: 0, of: 1, seconds: el() })?;
        let prompt = text::with_duration(&sound.prompt, sound.seconds);
        let cp = self.context(&mut s, &prompt)?;
        let posi = self.dit.text(&self.ops, &mut s, &cp)?;
        let nega = if sound.cfg != 1.0 {
            let cn = if sound.negative.trim().is_empty() { vec![0f32; TEXT_ROWS * self.te.hidden] } else { self.context(&mut s, &sound.negative)? };
            Some(self.dit.text(&self.ops, &mut s, &cn)?)
        } else {
            None
        };
        progress(Step { phase: "prompt", at: 1, of: 1, seconds: el() })?;
        let frames = (sound.full * RATE as f32) as usize / self.vae.hop;
        let noise = self.noise(sound.seed, frames);
        let lat = self.sample(&mut s, sound, &noise, &posi, nega.as_ref(), &mut |a, b| progress(Step { phase: "flow", at: a as u32, of: b as u32, seconds: el() }),
                              None)?;
        drop((posi, nega));
        progress(Step { phase: "decode", at: 0, of: 1, seconds: el() })?;
        let mut wav = self.vae.decode(&self.ops, &mut s, &lat)?;
        wav.truncate((RATE as f32 * sound.seconds) as usize);
        progress(Step { phase: "decode", at: 1, of: 1, seconds: el() })?;
        s.clear();
        Ok(Audio { rate: RATE, channels: 1, samples: wav })
    }
}

impl AudioEngine for MossSfx {
    fn arch(&self) -> &'static str {
        ARCH
    }

    fn defaults(&self) -> Defaults {
        Defaults { seconds: 10.0, max_seconds: MAX_SECONDS, steps: 100, cfg: 4.0, rate: RATE }
    }

    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }

    fn load_seconds(&self) -> f64 {
        self.load_s
    }

    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        let sound = self.sound(req)?;
        self.make(&sound, progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sigmas_are_the_schedulers() {
        // the reference run's (reference/mosssfx/ref.py request.json: 4 steps, shift 5)
        let s = sigmas(4, 5.0);
        assert_eq!(s, vec![1.0, 0.9375, 0.833_333_3, 0.625]);
        assert_eq!(sigmas(100, 5.0).len(), 100);
    }
}
