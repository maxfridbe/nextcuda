//! Inworld's Voice Isolator (voice-isolator-v1, Apache-2.0) on CUDA: a recording's foreground voice kept and everything
//! else taken away, at 48 kHz - the offline checkpoint (denoiser.safetensors, 64M parameters), a band-split dual-path
//! network over the STFT, or the causal realtime one (denoiser_realtime.safetensors, 58.2M) rendering the recording as
//! its live stream would: lanes of 6 s crossfaded over 2 s (each lane's attention from empty, its time Mamba from the
//! previous lane's states), the decoder's outputs blended and read 0 / 20 / 40 ms later (the look-ahead, a trained
//! embedding a position). The stream as nextsycl's port renders it (nextsycl 26881d3: the package's stream render).
//!
//! ```text
//!   samples (any rate) -> dsp.rs: 48 kHz (torchaudio's kaiser_best), windows of 8 s overlapping by 2 s
//!   -> each window: its STFT (n_fft 2048, hop 480, Hann, centred) -> 46 bands, a token a band and frame (width 512)
//!   -> net.rs: 7 blocks (time attention + band attention, bidirectional Mamba along time + across bands, alternating)
//!      -> per-band heads: a bounded complex mask and a bounded residual a bin
//!   -> the window + the iSTFT of the change; the windows crossfaded; back to the recording's rate
//! ```
//!
//! The voice and the rest (the recording less the voice) together give the recording back. The weights are the
//! checkpoint's own safetensors (`nextcuda models pull voice-isolator`), float32 on the card. `check` compares the
//! stages with the reference's dumps (reference/voiceisolator/ref.py).

pub mod check;
pub mod dsp;
mod ffi;
pub mod net;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nextcuda_audio::{Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, IsolateRequest, Isolated, Isolator, LoadOptions, ModelFiles, Result,
                     Step};
use nextcuda_core::Gpu;
use nextcuda_gguf::safetensors::SafeTensors;

use crate::dsp::Stft;
use crate::net::{Carry, Config, Lane, Net, Taps, LANE_CROSSFADE, LANE_FRAMES};

pub const ARCH: &str = "voiceisolator";
pub const ROLES: &[&str] = &["model"];
pub const OPTIONS: &[EngineOption] = &[];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "Voice Isolator (a recording's voice kept, the rest taken away; 48 kHz, Inworld)", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(VoiceIsolator::load(files, gpu, o, log)?))
}

/// A checkpoint file (or the directory holding denoiser.safetensors, else denoiser_realtime.safetensors): its files by role
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let p = if dir.is_file() {
        dir.to_path_buf()
    } else {
        ["denoiser.safetensors", "denoiser_realtime.safetensors"].iter().map(|n| dir.join(n)).find(|p| p.is_file()).unwrap_or_else(|| dir.join("denoiser.safetensors"))
    };
    if !p.is_file() {
        return Err(Error(format!("{}: no denoiser.safetensors or denoiser_realtime.safetensors (the voice isolator's checkpoints)", dir.display())));
    }
    let mut f = ModelFiles::new();
    f.insert("model".into(), p);
    Ok(f)
}

pub struct VoiceIsolator {
    pub net: Net,
    pub stft: Stft,
    load_s: f64,
}

impl VoiceIsolator {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<VoiceIsolator> {
        let t0 = Instant::now();
        let path: PathBuf = files.get("model").cloned().ok_or_else(|| Error(format!("{ARCH}: no model file")))?;
        let st = SafeTensors::open(&path).map_err(|e| Error(e.0))?;
        let raw = st.metadata.get("config").ok_or_else(|| Error(format!("{}: no config in its metadata (the release's safetensors carry one)", path.display())))?;
        let v: serde_json::Value = serde_json::from_str(raw).map_err(|e| Error(format!("{}: its config: {e}", path.display())))?;
        let cfg = Config::from_json(&v)?;
        let stft = Stft::new(cfg.n_fft, cfg.hop);
        let net = Net::load(&st, cfg, gpu, log)?;
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("voiceisolator: loaded in {load_s:.1} s"));
        Ok(VoiceIsolator { net, stft, load_s })
    }

    /// The network over one window of 48 kHz audio (model.py forward): the window plus the iSTFT of the heads' change
    /// of its spectrum
    pub fn forward(&self, x: &[f32], taps: Option<&mut Taps>, step: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<Vec<f32>> {
        let spec = self.stft.forward(x);
        let raw = self.net.run(&spec.v, spec.frames, taps, step)?;
        let corr = self.correct(&spec, &raw);
        let d = self.stft.inverse(&corr, x.len());
        Ok(x.iter().zip(&d).map(|(a, b)| a + b).collect())
    }

    /// The change of a spectrum from the heads' output (band-major, as Net::run gives it)
    pub fn correct(&self, spec: &dsp::Spectrum, raw: &[f32]) -> dsp::Spectrum {
        let frames = spec.frames;
        let mut band_of = vec![(0usize, 0usize); spec.bins];
        for &(s, e) in &self.net.edges {
            for b in &mut band_of[s..e] {
                *b = (s, e - s);
            }
        }
        dsp::correction(spec, self.net.cfg.bound, |t, k| {
            let (s, w) = band_of[k];
            let at = 4 * frames * s + t * 4 * w + (k - s) * 4;
            [raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]
        })
    }

    /// 48 kHz audio of any length isolated (model.py enhance): windows of the checkpoint's chunk crossfaded over its
    /// overlap, the last ending at the clip's end
    pub fn enhance(&self, a: &[f32], progress: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<Vec<f32>> {
        self.enhance_with(a, self.net.cfg.chunk_seconds, self.net.cfg.overlap_seconds, progress)
    }

    /// `enhance` with a request's windows (no longer than the work buffers hold: the checkpoint's chunk)
    pub fn enhance_with(&self, a: &[f32], chunk_s: f64, overlap_s: f64, progress: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<Vec<f32>> {
        let rate = self.net.cfg.rate as f64;
        let chunk = (chunk_s * rate) as usize;
        if chunk == 0 || chunk / self.net.cfg.hop + 1 > self.net.max_frames() {
            return Err(Error(format!("chunk_seconds {chunk_s}: more than 0 and at most the checkpoint's {} s", self.net.cfg.chunk_seconds)));
        }
        let overlap = ((overlap_s * rate) as usize).min(chunk / 2);
        let ws = dsp::windows(a.len(), chunk, overlap);
        let n = ws.len();
        if n == 1 && ws[0].1.is_empty() {
            progress(0, 1)?;
            let y = self.forward(a, None, &mut |_, _| Ok(()))?;
            progress(1, 1)?;
            return Ok(y);
        }
        let mut out = vec![0f32; a.len()];
        let mut weight = vec![0f32; a.len()];
        for (i, (s, w)) in ws.iter().enumerate() {
            progress(i, n)?;
            let y = self.forward(&a[*s..s + chunk], None, &mut |_, _| Ok(()))?;
            for (j, (yv, wv)) in y.iter().zip(w).enumerate() {
                out[s + j] += yv * wv;
                weight[s + j] += wv;
            }
        }
        progress(n, n)?;
        Ok(out.iter().zip(&weight).map(|(o, w)| o / w.max(1e-6)).collect())
    }

    /// The look-ahead a request asks for, in frames, and its position among the checkpoint's choices (a streaming
    /// checkpoint; None: its default)
    pub fn lookahead(&self, ms: Option<u32>) -> Result<(usize, usize)> {
        let c = &self.net.cfg;
        let frame_ms = c.hop as f64 * 1000.0 / c.rate as f64;
        let list = || c.lookahead_choices.iter().map(|f| format!("{} ms", *f as f64 * frame_ms)).collect::<Vec<_>>().join(", ");
        let frames = match ms {
            Some(ms) => {
                let f = ms as f64 / frame_ms;
                if (f - f.round()).abs() > 1e-6 {
                    return Err(Error(format!("lookahead_ms {ms}: a whole number of {frame_ms} ms frames ({})", list())));
                }
                f.round() as usize
            }
            None => c.lookahead,
        };
        if c.lookahead_choices.is_empty() {
            return if frames == c.lookahead { Ok((frames, 0)) } else { Err(Error(format!("this checkpoint streams with {} ms of look-ahead only", c.lookahead as f64 * frame_ms))) };
        }
        let i = c.lookahead_choices.iter().position(|x| *x == frames)
            .ok_or_else(|| Error(format!("lookahead_ms {}: this checkpoint was trained at {}", frames as f64 * frame_ms, list())))?;
        Ok((frames, i))
    }

    /// 48 kHz audio rendered as the package's stream renders it (isolator.py's _stream_render with its default windows):
    /// the decoder's outputs of every frame, lane by lane, blended over the crossfades and read `lookahead.0` frames later,
    /// then the correction's inverse overlap-added onto the audio
    pub fn stream(&self, a: &[f32], lookahead: (usize, usize), progress: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<Vec<f32>> {
        let spec = self.stft.forward_padded(a, false);
        let (frames, bins) = (spec.frames, spec.bins);
        let (wf, xf) = (LANE_FRAMES, LANE_CROSSFADE);
        let lane_start = |k: usize| if k == 0 { 0 } else { k * wf - xf };
        let lanes = (0..).take_while(|k| lane_start(*k) < frames).count();
        let cell = bins * 4;
        // the heads' outputs, frame-major [frames, bins, 4]
        let mut raw = vec![0f32; frames * cell];
        let carry: [Carry; 2] = [self.net.carry()?, self.net.carry()?];
        let mut prev: Option<Vec<f32>> = None;
        let edges = self.net.edges.clone();
        for k in 0..lanes {
            progress(k, lanes)?;
            let (s, e) = (lane_start(k), ((k + 1) * wf).min(frames));
            let next = lane_start(k + 1);
            let lf = e - s;
            // the states after the frame before the next lane's crossfade: that lane starts from them
            let lane = Lane { from: (k > 0).then(|| &carry[k % 2]), keep: (next < frames).then(|| (&carry[(k + 1) % 2], next - 1 - s)) };
            let band_major = self.net.run_lane(&spec.v[s * bins..e * bins], lf, lookahead.1, &lane, None, &mut |_, _| Ok(()))?;
            // band-major (band b from 4 frames start_b) to frame-major
            let mut out = vec![0f32; lf * cell];
            for &(bs, be) in &edges {
                let w = be - bs;
                for t in 0..lf {
                    let src = &band_major[4 * lf * bs + t * 4 * w..4 * lf * bs + (t + 1) * 4 * w];
                    out[t * cell + 4 * bs..t * cell + 4 * be].copy_from_slice(src);
                }
            }
            for f in s..e {
                let mine = &out[(f - s) * cell..(f - s + 1) * cell];
                let dst = &mut raw[f * cell..(f + 1) * cell];
                if k > 0 && f < k * wf {
                    // the crossfade into this lane: the previous lane's output blended with this one's
                    let p = prev.as_ref().expect("the lane before");
                    let ps = lane_start(k - 1);
                    let wt = (((f - s + 1) as f32) / xf as f32).clamp(0.0, 1.0);
                    let theirs = &p[(f - ps) * cell..(f - ps + 1) * cell];
                    for i in 0..cell {
                        dst[i] = theirs[i] * (1.0 - wt) + mine[i] * wt;
                    }
                } else {
                    dst.copy_from_slice(mine);
                }
            }
            prev = Some(out);
        }
        progress(lanes, lanes)?;
        // read ahead (the last frame serves those past it), the correction, its inverse added to the audio
        let la = lookahead.0;
        let corr = dsp::correction(&spec, self.net.cfg.bound, |t, k| {
            let at = (t + la).min(frames - 1) * cell + 4 * k;
            [raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]
        });
        let d = self.stft.inverse(&corr, a.len());
        Ok(a.iter().zip(&d).map(|(x, y)| x + y).collect())
    }

    /// A recording's voice (isolator.py isolate): mono at its rate -> 48 kHz -> isolated (offline in windows, or as the
    /// realtime checkpoint's stream) -> the answer's rate; the rest is the recording (at that rate) less the voice
    pub fn run(&self, req: &IsolateRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Isolated> {
        let t0 = Instant::now();
        if req.samples.is_empty() || req.rate == 0 {
            return Err(Error("the audio is empty: there is nothing to isolate".into()));
        }
        if req.samples.iter().any(|v| !v.is_finite()) {
            return Err(Error("the audio holds NaN or infinite samples".into()));
        }
        let model_rate = self.net.cfg.rate;
        let out_rate = req.out_rate.unwrap_or(req.rate);
        let a = dsp::resample(&req.samples, req.rate, model_rate);
        let c = &self.net.cfg;
        let (y, lookahead_ms) = if c.causal {
            if req.chunk_seconds.is_some() || req.overlap_seconds.is_some() {
                return Err(Error("chunk_seconds and overlap_seconds are the offline model's; a stream renders the whole recording".into()));
            }
            let la = self.lookahead(req.lookahead_ms)?;
            let ms = (la.0 * c.hop * 1000 / c.rate as usize) as u32;
            (self.stream(&a, la, &mut |at, of| progress(Step { phase: "stream", at: at as u32, of: of as u32, seconds: t0.elapsed().as_secs_f64() }))?, Some(ms))
        } else {
            if req.lookahead_ms.is_some_and(|m| m > 0) {
                return Err(Error("lookahead_ms: the offline model has no look-ahead (the realtime model, voice-isolator-realtime, streams)".into()));
            }
            let chunk_s = req.chunk_seconds.unwrap_or(c.chunk_seconds);
            let overlap_s = req.overlap_seconds.unwrap_or(c.overlap_seconds);
            if !(chunk_s.is_finite() && overlap_s.is_finite() && chunk_s > 0.0 && overlap_s >= 0.0) {
                return Err(Error(format!("chunk_seconds {chunk_s}, overlap_seconds {overlap_s}: positive, finite seconds")));
            }
            (self.enhance_with(&a, chunk_s, overlap_s, &mut |at, of| progress(Step { phase: "isolate", at: at as u32, of: of as u32, seconds: t0.elapsed().as_secs_f64() }))?,
             None)
        };
        let mut voice = dsp::resample(&y, model_rate, out_rate);
        let mut input = if out_rate == req.rate { req.samples.clone() } else { dsp::resample(&req.samples, req.rate, out_rate) };
        if out_rate == req.rate {
            // fit_length: the recording's own length
            voice.resize(req.samples.len(), 0.0);
        }
        input.resize(voice.len(), 0.0);
        let background: Vec<f32> = input.iter().zip(&voice).map(|(x, v)| x - v).collect();
        Ok(Isolated { voice: Audio { rate: out_rate, channels: 1, samples: voice }, background: Audio { rate: out_rate, channels: 1, samples: background }, lookahead_ms })
    }
}

impl AudioEngine for VoiceIsolator {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 0.0, max_seconds: 0.0, steps: 0, cfg: 1.0, rate: self.net.cfg.rate }
    }
    fn guidance(&self) -> bool {
        false
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, _req: &AudioRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        Err(Error("the voice isolator makes no sound of its own: audio.isolate takes a recording".into()))
    }
    fn isolates(&self) -> bool {
        true
    }
    fn isolator(&self) -> Option<Isolator> {
        let c = &self.net.cfg;
        let ms = |f: usize| (f * c.hop * 1000 / c.rate as usize) as u32;
        Some(if c.causal {
            let mut v: Vec<u32> = c.lookahead_choices.iter().map(|f| ms(*f)).collect();
            if v.is_empty() {
                v.push(ms(c.lookahead));
            }
            Isolator { lookahead_ms: v, default_lookahead_ms: Some(ms(c.lookahead)), chunk_seconds: None, overlap_seconds: None }
        } else {
            Isolator { lookahead_ms: Vec::new(), default_lookahead_ms: None, chunk_seconds: Some(c.chunk_seconds), overlap_seconds: Some(c.overlap_seconds) }
        })
    }
    fn isolate(&self, req: &IsolateRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Isolated> {
        self.run(req, progress)
    }
    fn report(&self) -> Vec<String> {
        vec![format!("voice isolator ({}) on {}: {:.0} MiB of weights", if self.net.cfg.causal { "realtime" } else { "offline" }, self.net.gpu.name,
                     self.net.weight_bytes as f64 / (1u64 << 20) as f64)]
    }
}
