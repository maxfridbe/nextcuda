//! The engine against reference/cosmos3's dumps (NVIDIA's Diffusers pipeline on a GPU, bfloat16, the same checkpoint
//! and request): the tokens exactly, the starting latents (the same PyTorch generator), the first step's stages (the
//! timestep's embedding, the generation pathway's input, its rows after layers 0, 13 and 27 and the final norm, the
//! prompt's and the negative's velocities), each step's latents, and the frames - the reference's own final latents
//! through this VAE (its error alone), then this engine's.

use std::path::Path;

use nextcuda_core::{Error, Result};
use nextcuda_cosmos3::dit::Taps;
use serde_json::{json, Value};

use crate::Cosmos3;

/// A .npy as (shape, float32 values): float32, float16, int32 / int64
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error(format!("{}: not a .npy", path.display())));
    }
    let (hl, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let head = String::from_utf8_lossy(&b[at..at + hl]).to_string();
    let shape: Vec<usize> =
        head.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let d = &b[at + hl..];
    let v: Vec<f32> = if head.contains("'<f4'") {
        d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    } else if head.contains("'<f2'") {
        d.chunks_exact(2).map(|c| nextcuda_gguf_f16(u16::from_le_bytes([c[0], c[1]]))).collect()
    } else if head.contains("'<i4'") {
        d.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect()
    } else if head.contains("'<i8'") {
        d.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32).collect()
    } else {
        return Err(Error(format!("{}: {head}", path.display())));
    };
    Ok((shape, v))
}

fn nextcuda_gguf_f16(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// (relative L2 error, max |difference|, cosine)
pub fn compare(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    let (mut e2, mut w2, mut g2, mut dot, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let (g, w) = (*g as f64, *w as f64);
        e2 += (g - w) * (g - w);
        w2 += w * w;
        g2 += g * g;
        dot += g * w;
        mx = mx.max((g - w).abs());
    }
    ((e2 / w2.max(1e-30)).sqrt(), mx, dot / (w2.sqrt() * g2.sqrt()).max(1e-30))
}

fn note(name: &str, got: &[f32], want: &[f32], log: &mut dyn FnMut(String)) -> f64 {
    let (rel, mx, cos) = compare(got, want);
    let len = if got.len() == want.len() { String::new() } else { format!("  LENGTHS {} vs {}", got.len(), want.len()) };
    log(format!("{name:<20} rel {rel:.2e}  max {mx:.3e}  cos {cos:.6}  ({} values){len}", want.len().min(got.len())));
    rel
}

/// PSNR of frames in [0, 1]
fn psnr(got: &[f32], want: &[f32]) -> f64 {
    let n = got.len().min(want.len()).max(1);
    let mse: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / n as f64;
    10.0 * (1.0 / mse.max(1e-20)).log10()
}

/// The request the reference ran, as a job's JSON
fn spec_of(r: &Value) -> Value {
    json!({
        "prompt": r["prompt"], "negative": r["negative"].as_str().unwrap_or(""), "width": r["width"], "height": r["height"], "frames": r["frames"],
        "fps": r["fps"], "steps": r["steps"], "cfg": r["cfg"], "shift": r["shift"], "seed": r["seed"], "templates": r["templates"],
        "image": if matches!(r["mode"].as_str(), Some("i2v" | "fd" | "policy")) { r["image"].clone() } else { Value::Null },
        "video": if r["mode"] == "v2v" || r["mode"] == "id" { r["video"].clone() } else { Value::Null },
        "action": match r["mode"].as_str() { Some("fd") => json!("forward_dynamics"), Some("id") => json!("inverse_dynamics"), Some("policy") => json!("policy"), _ => Value::Null },
        "chunk": r["chunk"], "domain": r["domain"], "tier": r["tier"], "view_point": r["view_point"], "actions": r["actions"],
        "prompt_raw": r["prompt_raw"],
    })
}

/// The reasoner against reference/cosmos3/ref_reason.py's dumps: the prompt's ids, the image's tokens, the first
/// logits, the greedy tokens
pub fn run_reason(e: &Cosmos3, dir: &Path, log: &mut dyn FnMut(String)) -> Result<f64> {
    let rq: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("reason.json")).map_err(|x| Error(format!("reason.json: {x}")))?)
        .map_err(|x| Error(format!("reason.json: {x}")))?;
    let pic = match rq["image"].as_str() {
        Some(p) => Some(crate::media::read_picture(Path::new(p))?),
        None => None,
    };
    let ids = |k: &str| -> Vec<u32> { rq[k].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()).unwrap_or_default() };
    e.with_model(&mut |l| eprintln!("{l}"), |m| {
        let mut t = nextcuda_cosmos3::reason::ReasonTaps::default();
        let t0 = std::time::Instant::now();
        let max = rq["max_tokens"].as_u64().unwrap_or(64) as usize;
        let (full, _, _, n) = m.reason(pic.as_ref(), rq["prompt"].as_str().unwrap_or(""), max, 0.0, 1.0, 0, rq["thinking"].as_bool().unwrap_or(true), &mut |_| {}, Some(&mut t))?;
        log(format!("answered in {:.1} s ({n} tokens)", t0.elapsed().as_secs_f64()));
        let want = ids("ids");
        if t.ids == want {
            log(format!("{:<20} exact ({} tokens)", "prompt ids", want.len()));
        } else {
            let at = t.ids.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(t.ids.len().min(want.len()));
            log(format!("{:<20} DIFFERENT: {} vs {}, first at {at}", "prompt ids", t.ids.len(), want.len()));
        }
        if let Ok((_, img)) = read_npy(&dir.join("image_embeds.npy")) {
            note("image tokens", &t.image, &img, log);
        }
        let rel = note("first logits", &t.logits0, &read_npy(&dir.join("logits0.npy"))?.1, log);
        let wt = ids("tokens");
        let same = t.tokens.iter().zip(&wt).take_while(|(a, b)| a == b).count();
        log(format!("{:<20} the first {same} of {} the same", "greedy tokens", wt.len()));
        log(format!("ours: {}", full.chars().take(400).collect::<String>()));
        Ok(rel)
    })
}

/// Every stage against the dumps in `dir`; the worst relative error of the first step's velocities
pub fn run(e: &Cosmos3, dir: &Path, log: &mut dyn FnMut(String)) -> Result<f64> {
    if dir.join("reason.json").is_file() {
        return run_reason(e, dir, log);
    }
    let rq: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).map_err(|x| Error(format!("request.json: {x}")))?)
        .map_err(|x| Error(format!("request.json: {x}")))?;
    let mut spec = spec_of(&rq);
    // an action run's prompt is its description (the caption is built from it)
    if let Some(p) = rq["prompt_raw"].as_str() {
        spec["prompt"] = json!(p);
    }
    let r = e.request(&spec)?;
    let get = |n: &str| read_npy(&dir.join(format!("{n}.npy")));
    e.with_model(&mut |l| eprintln!("{l}"), |m| {
        // tokens
        let (c, u) = m.tokens(&nextcuda_cosmos3::Model::prepare(&r)?.0);
        let ids = |k: &str| -> Vec<u32> { rq[k].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()).unwrap_or_default() };
        for (name, got, want) in [("cond tokens", &c, ids("cond_ids")), ("uncond tokens", &u, ids("uncond_ids"))] {
            if *got == want {
                log(format!("{name:<20} exact ({} tokens)", got.len()));
            } else {
                let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                log(format!("{name:<20} DIFFERENT: {} vs {} tokens, first at {at}: {:?} vs {:?}", got.len(), want.len(),
                            &got[at.saturating_sub(2)..(at + 4).min(got.len())], &want[at.saturating_sub(2)..(at + 4).min(want.len())]));
            }
        }
        // the whole generation with the first cond pass tapped
        let mut taps = Taps { want: true, keep_steps: true, ..Default::default() };
        let t0 = std::time::Instant::now();
        let o = m.generate(&r, &mut |_s, _i, _n| {}, &|| false, &mut taps)?;
        log(format!("generated in {:.1} s", t0.elapsed().as_secs_f64()));
        let mut worst = 0f64;
        note("start latents", &taps.start, &get("start")?.1, log);
        let (_, te) = get("t0_t_emb")?;
        note("t_emb", &taps.t_emb, &te[..taps.t_emb.len().min(te.len())], log);
        note("gen_in", &taps.gen_in, &get("t0_gen_in")?.1, log);
        for (l, v) in &taps.layers {
            note(&format!("gen after layer {l}"), v, &get(&format!("t0_gen_l{l}"))?.1, log);
        }
        note("gen final norm", &taps.norm, &get("t0_gen_norm")?.1, log);
        worst = worst.max(note("v cond (step 0)", &taps.v_cond, &get("t0_v_cond")?.1, log));
        if let Ok((_, vu)) = get("t0_v_uncond") {
            worst = worst.max(note("v uncond (step 0)", &taps.v_uncond, &vu, log));
        }
        for (i, l) in taps.steps.iter().enumerate() {
            if let Ok((_, want)) = get(&format!("step_{i:02}")) {
                note(&format!("latents step {i}"), l, &want, log);
            }
        }
        let last = (0..rq["steps"].as_u64().unwrap_or(0) as usize).rev().find_map(|i| get(&format!("step_{i:02}")).ok().map(|x| (i, x.1)));
        if let Some((i, want)) = &last {
            note(&format!("latents (step {i})"), &o.latents, want, log);
        }
        // the frames: the reference's final latents through this VAE, then this engine's
        if let (Some(a), Ok((_, want))) = (&o.actions, get("actions")) {
            let got: Vec<f32> = a.iter().flatten().copied().collect();
            note("actions", &got, &want, log);
        }
        if let (Some((_, rl)), Ok((vs, want))) = (&last, get("video")) {
            let decode = |lat: &[f32]| -> Result<Vec<f32>> {
                let out = nextcuda_cosmos3::Output { latents: lat.to_vec(), shape: o.shape, actions: None };
                let mut px = Vec::new();
                m.decode(&out, &mut |_s, _i, _n| {}, &mut |f| {
                    px.extend(f);
                    Ok(())
                })?;
                Ok(px)
            };
            let t1 = std::time::Instant::now();
            let a = decode(rl)?;
            log(format!("decoded in {:.1} s", t1.elapsed().as_secs_f64()));
            note("frames (ref latents)", &a, &want, log);
            log(format!("{:<20} PSNR {:.2} dB  ({vs:?})", "frames (ref latents)", psnr(&a, &want)));
            let b = decode(&o.latents)?;
            note("frames (ours)", &b, &want, log);
            log(format!("{:<20} PSNR {:.2} dB", "frames (ours)", psnr(&b, &want)));
        }
        Ok(worst)
    })
}
