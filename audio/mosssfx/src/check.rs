//! Stage by stage against the reference (reference/mosssfx/ref.py: the official pipeline on the original files, on the
//! CPU in its bfloat16 autocast), each from the reference's own input.
//!
//! ```text
//!   text      request.json's prompt                -> text.json's ids (the prompt's, the negative prompt's)
//!   te        text.json's ids                      -> ctx_posi.npy [512, 2048] (the encoder's rows, zeros after)
//!   dit       step_0_x, ctx_posi / ctx_nega, t_0   -> dit0_t, dit0_tmod, dit0_ctx, dit0_tok, dit0_blk0, dit0_blk29,
//!                                                     step_0_vp, step_0_vn (the first call's insides and outputs)
//!   velocity  step_<i>_x, the contexts             -> step_<i>_vp, step_<i>_vn (every step, each from the reference's x)
//!   noise     request.json's seed                  -> noise.npy
//!   sample    noise.npy, the contexts              -> latents.npy (the whole flow)
//!   vae       latents.npy                          -> audio.npy (the decode, cropped)
//!   sound     request.json                         -> audio.npy (all of it: the text, the encoder, the flow, the decode)
//! ```

use std::path::Path;
use std::time::Instant;

use nextcuda_audio::{Error, Result};
use serde_json::Value;

use crate::dit::TEXT_ROWS;
use crate::nn::Scratch;
use crate::{MossSfx, Sound};

/// A little-endian .npy of float32 (C order): (shape, values)
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error(format!("{}: not a .npy", path.display())));
    }
    let (hl, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let head = String::from_utf8_lossy(&b[at..at + hl]).to_string();
    if !head.contains("'<f4'") {
        return Err(Error(format!("{}: {head} (float32 expected)", path.display())));
    }
    let shape: Vec<usize> = head.split("'shape': (").nth(1).and_then(|s| s.split(')').next())
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let v: Vec<f32> = b[at + hl..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if !head.contains("'fortran_order': True") {
        return Ok((shape, v));
    }
    // a transposed view saved as it lies (Fortran order): back to C order (two dimensions)
    if shape.len() != 2 {
        return Err(Error(format!("{}: Fortran order of {} dimensions", path.display(), shape.len())));
    }
    let (r, c) = (shape[0], shape[1]);
    let mut o = vec![0f32; v.len()];
    for i in 0..r {
        for j in 0..c {
            o[i * c + j] = v[j * r + i];
        }
    }
    Ok((shape, o))
}

fn f32s(dir: &Path, name: &str) -> Result<Vec<f32>> {
    Ok(read_npy(&dir.join(name))?.1)
}

/// (relative L2 error, cosine, max abs difference) of ours against the reference's
pub fn compare(ours: &[f32], refr: &[f32]) -> (f64, f64, f64) {
    let n = ours.len().min(refr.len());
    let (mut d2, mut r2, mut o2, mut dot, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for i in 0..n {
        let (a, b) = (ours[i] as f64, refr[i] as f64);
        d2 += (a - b) * (a - b);
        r2 += b * b;
        o2 += a * a;
        dot += a * b;
        mx = mx.max((a - b).abs());
    }
    ((d2 / r2.max(1e-30)).sqrt(), dot / (r2.sqrt() * o2.sqrt()).max(1e-30), mx)
}

struct Report<'a> {
    log: &'a mut dyn FnMut(String),
    worst: f64,
}

impl Report<'_> {
    fn stage(&mut self, name: &str, ours: &[f32], refr: &[f32]) {
        let (rel, cos, mx) = compare(ours, refr);
        let len = if ours.len() == refr.len() { String::new() } else { format!("  (lengths {} vs {})", ours.len(), refr.len()) };
        (self.log)(format!("{name:<14} rel {rel:.3e}  cos {cos:.6}  max|d| {mx:.3e}{len}"));
        self.worst = self.worst.max(rel);
    }
}

pub fn run(e: &MossSfx, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let req: Value = serde_json::from_slice(&std::fs::read(dir.join("request.json")).map_err(|er| Error(format!("request.json: {er}")))?)
        .map_err(|er| Error(format!("request.json: {er}")))?;
    let text: Value = serde_json::from_slice(&std::fs::read(dir.join("text.json")).map_err(|er| Error(format!("text.json: {er}")))?)
        .map_err(|er| Error(format!("text.json: {er}")))?;
    let num = |k: &str| req[k].as_f64().ok_or_else(|| Error(format!("request.json: no {k}")));
    let sound = Sound { prompt: text["prompt"].as_str().unwrap_or_default().rsplit_once(" duration: ").map_or("", |p| p.0).to_string(),
                        negative: text["negative"].as_str().unwrap_or_default().to_string(), seconds: num("seconds")? as f32, steps: num("steps")? as usize,
                        cfg: num("cfg")? as f32, shift: num("shift")? as f32, seed: num("seed")? as u64, full: num("full")? as f32 };
    let ids = |k: &str| -> Vec<u32> { text[k].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as u32)).collect()).unwrap_or_default() };
    let mut s = Scratch::default();
    let mut r = Report { log, worst: 0.0 };
    let t0 = Instant::now();
    let want = |x: &str| stages.contains(&x);
    let c = e.dit.cfg.in_dim;
    let tr = |a: &[f32], frames: usize| -> Vec<f32> {
        let mut o = vec![0f32; a.len()];
        for ch in 0..c {
            for f in 0..frames {
                o[f * c + ch] = a[ch * frames + f];
            }
        }
        o
    };
    if want("text") {
        let p = text["prompt"].as_str().unwrap_or_default();
        let (ours, theirs) = (e.ids(p), ids("ids"));
        (r.log)(format!("text           prompt ids {}: {} of {} equal; negative {:?} vs {:?}", if ours == theirs { "equal" } else { "DIFFER" },
                        ours.iter().zip(&theirs).filter(|(a, b)| a == b).count(), theirs.len(), e.ids(text["negative"].as_str().unwrap_or_default()), ids("neg_ids")));
        if ours != theirs {
            (r.log)(format!("               ours {ours:?}\n               theirs {theirs:?}"));
            r.worst = r.worst.max(1.0);
        }
        if sigmas_differ(&sound, &req) {
            (r.log)("text           the sigmas DIFFER from request.json's".into());
            r.worst = r.worst.max(1.0);
        }
    }
    if want("te") {
        let n = ids("ids").len();
        let ours = e.te.encode(&e.ops, &mut s, &ids("ids"))?;
        let theirs = f32s(dir, "ctx_posi.npy")?;
        r.stage("te", &ours, &theirs[..n * e.te.hidden]);
        if theirs[n * e.te.hidden..].iter().any(|v| *v != 0.0) {
            (r.log)("te             the reference's rows past the prompt are not zero".into());
        }
    }
    let need_text = ["dit", "velocity", "sample"].iter().any(|x| want(x));
    let texts = if need_text {
        let (cp, cn) = (f32s(dir, "ctx_posi.npy")?, f32s(dir, "ctx_nega.npy")?);
        let tp = e.dit.text(&e.ops, &mut s, &cp)?;
        if want("dit") {
            let ours = e.dit.text_rows(&s, TEXT_ROWS)?;
            r.stage("dit text", &ours, &f32s(dir, "dit0_ctx.npy")?);
        }
        let tn = e.dit.text(&e.ops, &mut s, &cn)?;
        Some((tp, tn))
    } else {
        None
    };
    let timesteps: Vec<f32> = req["timesteps"].as_array().map(|a| a.iter().filter_map(|x| x.as_f64().map(|v| v as f32)).collect()).unwrap_or_default();
    let frames = num("frames")? as usize;
    if want("dit") {
        let (tp, tn) = texts.as_ref().expect("texts");
        let (t, tm) = e.dit.time(timesteps[0]);
        r.stage("dit t", &t, &f32s(dir, "dit0_t.npy")?);
        r.stage("dit t_mod", &tm, &f32s(dir, "dit0_tmod.npy")?);
        let mods = e.dit.modulations(&e.ops, &mut s, &t, &tm)?;
        let x = tr(&f32s(dir, "step_0_x.npy")?, frames);
        let mut trace = Vec::new();
        let vp = e.dit.forward(&e.ops, &mut s, &x, tp, mods, Some(&mut trace))?;
        r.stage("dit tokens", &trace[0], &f32s(dir, "dit0_tok.npy")?);
        r.stage("dit block 0", &trace[1], &f32s(dir, "dit0_blk0.npy")?);
        r.stage("dit block 29", &trace[2], &f32s(dir, "dit0_blk29.npy")?);
        r.stage("dit v posi", &vp, &tr(&f32s(dir, "step_0_vp.npy")?, frames));
        let vn = e.dit.forward(&e.ops, &mut s, &x, tn, mods, None)?;
        r.stage("dit v nega", &vn, &tr(&f32s(dir, "step_0_vn.npy")?, frames));
    }
    if want("velocity") {
        let (tp, tn) = texts.as_ref().expect("texts");
        for (i, ts) in timesteps.iter().enumerate() {
            let (t, tm) = e.dit.time(*ts);
            let mods = e.dit.modulations(&e.ops, &mut s, &t, &tm)?;
            let x = tr(&f32s(dir, &format!("step_{i}_x.npy"))?, frames);
            let vp = e.dit.forward(&e.ops, &mut s, &x, tp, mods, None)?;
            r.stage(&format!("v{i} posi"), &vp, &tr(&f32s(dir, &format!("step_{i}_vp.npy"))?, frames));
            let vn = e.dit.forward(&e.ops, &mut s, &x, tn, mods, None)?;
            r.stage(&format!("v{i} nega"), &vn, &tr(&f32s(dir, &format!("step_{i}_vn.npy"))?, frames));
        }
    }
    if want("noise") {
        let ours = e.noise(sound.seed, frames);
        let theirs = f32s(dir, "noise.npy")?;
        let same = ours == theirs;
        (r.log)(format!("noise          {}", if same { "equal, value for value".to_string() } else { format!("DIFFER (rel {:.3e})", compare(&ours, &theirs).0) }));
        if !same {
            r.worst = r.worst.max(1.0);
        }
    }
    if want("sample") {
        let (tp, tn) = texts.as_ref().expect("texts");
        let noise = f32s(dir, "noise.npy")?;
        let lat = e.sample(&mut s, &sound, &noise, tp, Some(tn), &mut |_, _| Ok(()), None)?;
        r.stage("sample", &lat, &f32s(dir, "latents.npy")?);
    }
    if want("vae") {
        let lat = f32s(dir, "latents.npy")?;
        let mut wav = e.vae.decode(&e.ops, &mut s, &lat)?;
        wav.truncate(num("samples")? as usize);
        r.stage("vae", &wav, &f32s(dir, "audio.npy")?);
    }
    if want("sound") {
        let a = e.make(&sound, &mut |_| Ok(()))?;
        r.stage("sound", &a.samples, &f32s(dir, "audio.npy")?);
    }
    (r.log)(format!("checked in {:.1} s", t0.elapsed().as_secs_f64()));
    Ok(r.worst)
}

fn sigmas_differ(sound: &Sound, req: &Value) -> bool {
    let theirs: Vec<f32> = req["sigmas"].as_array().map(|a| a.iter().filter_map(|x| x.as_f64().map(|v| v as f32)).collect()).unwrap_or_default();
    crate::sigmas(sound.steps, sound.shift) != theirs
}
