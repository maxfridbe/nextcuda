//! The engine against the reference (reference/propainter/ref.py's dumps): the same frames and masks through the
//! stream, each stage compared (`nextcuda image check DIR --model propainter`). The reference's tensors are PyTorch's
//! [.., C, H, W] (or a conv3d's [C, T, H, W]); the engine's channels-last ones are compared after moving C last.

use std::collections::BTreeMap;
use std::path::Path;

use nextcuda_image::{Error, Result};

use crate::pipeline::Settings;
use crate::ProPainter;

/// A .npy's shape and values (float32 or uint8)
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error(format!("{}: not a .npy", path.display())));
    }
    let (hl, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let head = String::from_utf8_lossy(&b[at..at + hl]).to_string();
    let shape: Vec<usize> = head.split("'shape': (").nth(1).and_then(|s| s.split(')').next())
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let d = &b[at + hl..];
    let v = if head.contains("'<f4'") {
        d.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    } else if head.contains("'|u1'") {
        d.iter().map(|x| *x as f32).collect()
    } else {
        return Err(Error(format!("{}: {head}", path.display())));
    };
    Ok((shape, v))
}

/// The stages grabbed a frame at a time
const PER_FRAME: &[&str] = &["flows_f", "flows_b", "pred_f", "pred_b", "upd_frames"];

/// (relative L2 error, max |difference|)
pub fn compare(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut e2, mut w2, mut mx) = (0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let (g, w) = (*g as f64, *w as f64);
        e2 += (g - w) * (g - w);
        w2 += w * w;
        mx = mx.max((g - w).abs());
    }
    ((e2 / w2.max(1e-30)).sqrt(), mx)
}

/// [n, c, rest...] -> [n, rest..., c] (lead = n, mid = c, tail = the spatial size)
fn c_last(v: &[f32], lead: usize, c: usize, tail: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for n in 0..lead {
        for ch in 0..c {
            for p in 0..tail {
                o[(n * tail + p) * c + ch] = v[(n * c + ch) * tail + p];
            }
        }
    }
    o
}

/// [c, t, h, w] -> [t, h, w, c]
fn ct_last(v: &[f32], c: usize, t: usize, hw: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for ch in 0..c {
        for f in 0..t {
            for p in 0..hw {
                o[(f * hw + p) * c + ch] = v[(ch * t + f) * hw + p];
            }
        }
    }
    o
}

/// Runs the reference's clip (`settings` as it ran: --subvideo_length etc.) and compares; the worst relative error
pub fn run(e: &ProPainter, dir: &Path, set: Settings, log: &mut dyn FnMut(String)) -> Result<f64> {
    let (fs, fr) = read_npy(&dir.join("frames_u8.npy"))?;
    let (_, mr) = read_npy(&dir.join("masks_raw.npy"))?;
    let (t, h, w) = (fs[0], fs[1], fs[2]);
    let per = h * w * 3;
    let mut i = 0;
    let mut got: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut outs: Vec<Vec<u8>> = vec![];
    let grabbed = std::cell::RefCell::new(BTreeMap::<String, Vec<f32>>::new());
    let per_frame = std::cell::RefCell::new(BTreeMap::<String, BTreeMap<usize, Vec<f32>>>::new());
    e.run(set, w, h, true, &mut || {
        if i >= t {
            return Ok(None);
        }
        let rgb: Vec<u8> = fr[i * per..(i + 1) * per].iter().map(|&v| v as u8).collect();
        let m: Vec<u8> = mr[i * h * w..(i + 1) * h * w].iter().map(|&v| v as u8).collect();
        i += 1;
        Ok(Some((rgb, m)))
    }, &mut |_, img| {
        outs.push(img);
        Ok(())
    }, Some(Box::new(|what: &str, i: usize, v: &[f32]| {
        // a per-frame stage arrives frame by frame: kept in frame order under its name
        let mut g = grabbed.borrow_mut();
        if PER_FRAME.contains(&what) {
            per_frame.borrow_mut().entry(what.to_string()).or_default().insert(i, v.to_vec());
        } else {
            g.insert(what.to_string(), v.to_vec());
        }
        Ok(())
    })))?;
    for (n, m) in per_frame.into_inner() {
        got.insert(n, m.into_values().flatten().collect());
    }
    got.extend(grabbed.into_inner());
    let mut worst = 0f64;
    let mut cmp = |name: &str, mine: &[f32], want: &[f32], log: &mut dyn FnMut(String)| {
        if mine.len() != want.len() {
            log(format!("{name:12} size {} against {}", mine.len(), want.len()));
            worst = f64::INFINITY;
            return;
        }
        let (rel, mx) = compare(mine, want);
        log(format!("{name:12} rel {rel:.2e}  max {mx:.3e}"));
        worst = worst.max(rel);
    };
    let ld = |n: &str| read_npy(&dir.join(format!("{n}.npy")));
    let (h8, w8) = (h / 8, w / 8);
    for (n, c, hw) in [("raft_fmap1", 256, h8 * w8), ("raft_fmap2", 256, h8 * w8), ("raft_cnet", 256, h8 * w8), ("raft_delta0", 2, h8 * w8), ("raft_up0", 2, h * w)] {
        let (_, want) = ld(n)?;
        let mine = got.get(n).ok_or_else(|| Error(format!("no {n} grabbed")))?;
        cmp(n, mine, &c_last(&want, 1, c, hw), log);
    }
    for (n, c) in [("flows_f", 2), ("flows_b", 2), ("pred_f", 2), ("pred_b", 2), ("upd_frames", 3)] {
        let (s, want) = ld(n)?;
        let mine = got.get(n).ok_or_else(|| Error(format!("no {n} grabbed")))?;
        cmp(n, mine, &c_last(&want, s[0], c, h * w), log);
    }
    // the flows and the stages after them are kept by the stream (keep = true): taken from its maps through grabs
    for (n, key, c, hw, lead) in [("fc_prop", "fc_prop", 128, h8 * w8, 0usize), ("fc_flow", "fc_flow", 2, h * w, 0)] {
        let (s, want) = ld(n)?;
        let mine = got.get(key).ok_or_else(|| Error(format!("no {key} grabbed")))?;
        let _ = lead;
        cmp(n, mine, &c_last(&want, s[0], c, hw), log);
    }
    for (n, c, hw) in [("fc_x", 32, (h / 2) * (w / 2)), ("fc_e1", 64, (h / 4) * (w / 4)), ("fc_e2", 128, h8 * w8), ("fc_mid", 128, h8 * w8)] {
        let (s, want) = ld(n)?;
        let mine = got.get(n).ok_or_else(|| Error(format!("no {n} grabbed")))?;
        cmp(n, mine, &ct_last(&want, c, s[1], hw), log);
    }
    for k in 0..2 {
        let (h4, w4) = (h / 4, w / 4);
        for (n, c, hw) in [("enc", 128, h4 * w4), ("prop", 128, h4 * w4), ("sc", 128, h4 * w4), ("dec", 3, h * w), ("img", 3, h * w)] {
            let key = format!("w{k}_{n}");
            let (s, want) = ld(&key)?;
            let mine = got.get(&key).ok_or_else(|| Error(format!("no {key} grabbed")))?;
            cmp(&key, mine, &c_last(&want, s[0], c, hw), log);
        }
        for n in ["ss", "tb0", "tb7"] {
            let key = format!("w{k}_{n}");
            let (_, want) = ld(&key)?;
            let mine = got.get(&key).ok_or_else(|| Error(format!("no {key} grabbed")))?;
            cmp(&key, mine, &want, log);
        }
    }
    // the finished frames: bytes, exact or not
    let (_, want) = ld("comp")?;
    let mine: Vec<f32> = outs.iter().flatten().map(|&v| v as f32).collect();
    if mine.len() != want.len() {
        return Err(Error(format!("{} finished values against {}", mine.len(), want.len())));
    }
    let diff = mine.iter().zip(&want).filter(|(a, b)| a != b).count();
    let big = mine.iter().zip(&want).filter(|(a, b)| (**a - **b).abs() > 2.0).count();
    let (rel, mx) = compare(&mine, &want);
    log(format!("comp         {diff} of {} bytes differ ({big} by more than 2), max {mx}, rel {rel:.2e}", mine.len()));
    Ok(worst)
}
