//! Looped Qwen3.8's adapter (sliderforthewin/Looped-Qwen3.8-27B: a `gated_workspace` checkpoint, `ckpt_*.safetensors`
//! and its `ckpt_*.json`), folded for a number of passes T and put on the GPUs, and what it does between and inside the
//! loop's passes (`LoopAdapter`, called by the qwen35 core). After the reference, looped_qwen38.py (MLX) and its vLLM
//! plugin's pre-folded modules (layers.py):
//!
//! ```text
//!   pass 0 of the loop (layers 24-39): the frozen layers alone (bit for bit Qwen3.8 at T = 1)
//!   pass p = 1 .. T-1 (p_idx = p - 1, rem_idx = T - 1 - p, each clamped to the trained slots):
//!     x = anchor + tanh(g_state) (rms_match(norm_s(m_prev), anchor) - anchor) + g_mix B_e A_e [norm_s(m_prev), norm_a(anchor)]
//!     before each of the loop's layers i:  x = x + dk_i x + gamma_i B_i A_i norm_i(m_prev)
//!     the layers' projections + LoRA (rank 16, alpha 32, its rank gated by 1 + pass_delta[p_idx] + rem_delta[rem_idx])
//!   T > 1: LoopCD-Hidden on the last pass's output (h + omega (h - m_{T-2}), rms-matched to h); the first 12 layers
//!   after the loop with their own LoRAs (no pass gates)
//! ```
//!
//! The checkpoint's matrices are transformers' layout: a DeltaNet layer's value heads grouped by key head, where the
//! GGUF (llama.cpp's) tiles them - qkv's v rows, beta's and alpha's rows and out's columns are put in the file's order.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_gguf::safetensors::SafeTensors;
use nextcuda_qwen35::engine::{Cx, Geometry, LoopAdapter, Proj, Qwen35};

use crate::ffi;

/// The checkpoint's `LoopConfig` (its json; the release's values when there is none)
#[derive(Clone, Debug)]
pub struct LoopCfg {
    pub core: (usize, usize),
    pub lora_alpha: f32,
    pub per_pass: bool,
    pub coda_lora_layers: usize,
    /// the last pass slot trained (T_max - 2; None: all of them)
    pub max_slot: Option<usize>,
}

impl LoopCfg {
    fn read(json: &Path) -> Result<LoopCfg> {
        let mut c = LoopCfg { core: (24, 40), lora_alpha: 32.0, per_pass: true, coda_lora_layers: 12, max_slot: None };
        let Ok(raw) = std::fs::read(json) else { return Ok(c) };
        let v: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| Error(format!("{}: {e}", json.display())))?;
        let lc = v.get("loop_config").unwrap_or(&v);
        if lc["mode"].as_str().is_some_and(|m| m != "gated_workspace") {
            return Err(Error(format!("{}: a {} loop (gated_workspace is the one taken)", json.display(), lc["mode"])));
        }
        if v.get("version").and_then(|x| x.as_u64()).unwrap_or(1) < 2 {
            return Err(Error(format!("{}: a version 1 adapter (unscaled, ungated LoRAs): version 2 or later", json.display())));
        }
        let u = |k: &str| lc.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        if let (Some(a), Some(b)) = (u("core_start"), u("core_end")) {
            c.core = (a, b);
        }
        if let Some(a) = lc.get("lora_alpha").and_then(|x| x.as_f64()) {
            c.lora_alpha = a as f32;
        }
        if let Some(p) = lc.get("per_pass_conditioning").and_then(|x| x.as_bool()) {
            c.per_pass = p;
        }
        if let Some(n) = u("coda_lora_layers") {
            c.coda_lora_layers = n;
        }
        let tmax = lc.get("T_max").or_else(|| lc.get("t_max")).or_else(|| v.get("T_max")).and_then(|x| x.as_u64());
        c.max_slot = tmax.filter(|t| *t >= 2).map(|t| t as usize - 2);
        Ok(c)
    }
}

/// The adapter's json beside its safetensors (`ckpt_200.safetensors` -> `ckpt_200.json`)
pub fn json_of(adapter: &Path) -> PathBuf {
    adapter.with_extension("json")
}

/// A checkpoint opened on the host
pub struct Checkpoint {
    pub cfg: LoopCfg,
    st: SafeTensors,
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Checkpoint> {
        let st = SafeTensors::open(path).map_err(|e| Error(format!("the loop adapter {}: {}", path.display(), e.0)))?;
        if st.tensor("workspace_entry.entry_a").is_none() {
            return Err(Error(format!("{}: no workspace_entry.entry_a (a gated_workspace loop adapter: Looped-Qwen3.8's ckpt_*.safetensors)", path.display())));
        }
        Ok(Checkpoint { cfg: LoopCfg::read(&json_of(path))?, st })
    }

    fn has(&self, n: &str) -> bool {
        self.st.tensor(n).is_some()
    }

    fn f32(&self, n: &str) -> Result<Vec<f32>> {
        self.st.f32(n).map_err(|e| Error(e.0))
    }

    fn rows(&self, n: &str) -> Result<usize> {
        Ok(self.st.need(n).map_err(|e| Error(e.0))?.shape[0] as usize)
    }

    /// Slot `idx` of a [slots, n] gate table, clamped to the slots trained (`_clamp_slot`)
    fn slot(&self, n: &str, idx: usize) -> Result<Vec<f32>> {
        let slots = self.rows(n)?;
        let mut cap = slots.saturating_sub(1);
        if let Some(m) = self.cfg.max_slot {
            cap = cap.min(m);
        }
        let i = idx.min(cap);
        let v = self.f32(n)?;
        let w = v.len() / slots;
        Ok(v[i * w..(i + 1) * w].to_vec())
    }

    /// The bytes it puts on the GPUs for T passes (float32): A once a layer, B a pass, the mixers' and the entry's
    pub fn device_bytes(&self, passes: usize) -> u64 {
        let mut b = 0u64;
        for t in &self.st.tensors {
            let n = t.elements() * 4;
            let core = t.name.starts_with("core_steps.");
            if t.name.ends_with(".lora_b") && core {
                b += n * passes.saturating_sub(1) as u64;
            } else if t.name.ends_with(".lora_a") || t.name.ends_with(".lora_b") || t.name.contains(".mix_") || t.name.contains("entry_") {
                b += n;
            }
        }
        b + (64 << 20)
    }
}

/// transformers' grouped value heads to llama.cpp's tiled order (`_reorder_v_heads`): the rows (or columns) of
/// `heads` heads of `dim` each, from head g r + v (g a key head, v of r) to v nk + g
fn tile_heads(x: &[f32], heads: usize, nk: usize, dim: usize, inner: usize) -> Vec<f32> {
    let r = heads / nk;
    let block = dim * inner;
    let mut out = vec![0f32; x.len()];
    for g in 0..nk {
        for v in 0..r {
            let from = (g * r + v) * block;
            let to = (v * nk + g) * block;
            out[to..to + block].copy_from_slice(&x[from..from + block]);
        }
    }
    out
}

/// Each row's place in a `<think>` span from the state before the first (`inside`), and the state after the last: as
/// the vLLM plugin's compute_thinking_token_mask with include_end_token=False - the `<think>` row in, the rows after it
/// in, the `</think>` row out
fn think_mask(ids: (u32, u32), mut inside: bool, tokens: &[u32]) -> (Vec<bool>, bool) {
    let mask = tokens.iter().map(|&tk| {
        if tk == ids.0 {
            inside = true;
        } else if tk == ids.1 {
            inside = false;
        }
        inside
    }).collect();
    (mask, inside)
}

/// The runs [a, b) of true in a mask
fn runs_of(mask: &[bool]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < mask.len() {
        if mask[i] {
            let a = i;
            while i < mask.len() && mask[i] {
                i += 1;
            }
            out.push((a, i));
        } else {
            i += 1;
        }
    }
    out
}

/// One LoRA on the GPU: A [r, k], B [n, r] with the scale and the pass's rank gate in it
struct Lora {
    p: Proj,
    a: Arc<DevBuf>,
    b: DevBuf,
    r: usize,
    n: usize,
    k: usize,
}

/// A pass's cross-pass mixer before one loop layer
struct Mixer {
    norm: Arc<DevBuf>,
    a: Arc<DevBuf>,
    b: Arc<DevBuf>,
    g: DevBuf,
    dk: DevBuf,
    r: usize,
}

/// A pass's workspace entry
struct Entry {
    gs: DevBuf,
    gm: DevBuf,
}

/// The adapter on the GPUs for T passes
pub struct Adapter {
    pub passes: usize,
    pub omega: f32,
    /// LoopCD only on the rows of a `<think>` span (its `<think>` and `</think>` token ids; None: on every row)
    think: Option<(u32, u32)>,
    /// whether a row at a position is inside a span, at the positions a pass may start from (`set_start`, and the
    /// end of each pass the exit saw)
    starts: std::sync::Mutex<Vec<(usize, bool)>>,
    n: usize,
    core: (usize, usize),
    /// the loop's GPU (the entry, the mixers, the loop's LoRAs)
    gpu: Arc<Gpu>,
    norm_s: DevBuf,
    norm_a: DevBuf,
    entry_a: DevBuf,
    entry_b: DevBuf,
    entry_r: usize,
    /// pass p's (1 ..) at p - 1
    entries: Vec<Entry>,
    /// [p - 1][step]
    mixers: Vec<Vec<Mixer>>,
    /// each layer application's LoRAs (by application index)
    loras: Vec<Vec<Lora>>,
    /// each GPU's silo (by GPU index), when it has one
    silos: Vec<(usize, Option<&'static ffi::Silo>)>,
    k: &'static ffi::Api,
    pub bytes: u64,
}

impl Adapter {
    /// The checkpoint folded for `passes` passes onto the core's GPUs; `omega`: LoopCD-Hidden's (0: none)
    /// `think`: LoopCD on the rows of `<think>` spans only (these token ids), as the release's vLLM plugin with its
    /// thinking ids set; None: on every row
    pub fn upload(core: &Qwen35, ck: &Checkpoint, passes: usize, omega: f32, think: Option<(u32, u32)>, log: &mut dyn FnMut(String)) -> Result<Adapter> {
        let g: &Geometry = &core.g;
        let (cs, ce) = ck.cfg.core;
        let steps = ce - cs;
        let n = g.n_embd;
        let k = ffi::api()?;
        let lgpu = core.layer_gpu(cs).clone();
        let mut bytes = 0u64;
        let mut up = |gpu: &Arc<Gpu>, v: &[f32]| -> Result<DevBuf> {
            bytes += v.len() as u64 * 4;
            DevBuf::from_f32(gpu, v)
        };
        // the loop's slots: pass p's (p_idx, rem_idx)
        let slots: Vec<(usize, usize)> = (1..passes).map(|p| (p - 1, passes - 1 - p)).collect();
        let gated = |base: &str, pass: &str, rem: &str, s: (usize, usize)| -> Result<Vec<f32>> {
            let mut v = ck.f32(base)?;
            if ck.cfg.per_pass && ck.has(pass) {
                let (a, b) = (ck.slot(pass, s.0)?, ck.slot(rem, s.1)?);
                for ((x, y), z) in v.iter_mut().zip(&a).zip(&b) {
                    *x += y + z;
                }
            }
            Ok(v)
        };
        // the entry
        let ea = ck.f32("workspace_entry.entry_a")?;
        let entry_r = ck.rows("workspace_entry.entry_a")?;
        if ea.len() != entry_r * 2 * n {
            return Err(Error(format!("workspace_entry.entry_a: {} values, [{entry_r}, {}] wanted", ea.len(), 2 * n)));
        }
        let norm_s = up(&lgpu, &ck.f32("workspace_entry.norm_s.weight")?)?;
        let norm_a = up(&lgpu, &ck.f32("workspace_entry.norm_a.weight")?)?;
        let entry_a = up(&lgpu, &ea)?;
        let entry_b = up(&lgpu, &ck.f32("workspace_entry.entry_b")?)?;
        let mut entries = Vec::new();
        for &s in &slots {
            let gs: Vec<f32> = gated("workspace_entry.g_state_base", "workspace_entry.g_state_pass", "workspace_entry.g_state_rem", s)?.iter().map(|v| v.tanh()).collect();
            let gm = gated("workspace_entry.g_mix_base", "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", s)?;
            entries.push(Entry { gs: up(&lgpu, &gs)?, gm: up(&lgpu, &gm)? });
        }
        // the mixers: a step's norm and matrices shared by the passes, its gates a pass's
        let mut shared = Vec::new();
        for i in 0..steps {
            let p = format!("core_steps.{i}.mixer.");
            let r = ck.rows(&format!("{p}mix_a"))?;
            shared.push((Arc::new(up(&lgpu, &ck.f32(&format!("{p}norm.weight"))?)?), Arc::new(up(&lgpu, &ck.f32(&format!("{p}mix_a"))?)?),
                         Arc::new(up(&lgpu, &ck.f32(&format!("{p}mix_b"))?)?), r));
        }
        let mut mixers = Vec::new();
        for &s in &slots {
            let mut row = Vec::new();
            for (i, (norm, a, b, r)) in shared.iter().enumerate() {
                let p = format!("core_steps.{i}.mixer.");
                let gam = gated(&format!("{p}gamma"), &format!("{p}gamma_pass"), &format!("{p}gamma_rem"), s)?;
                let dk = gated(&format!("{p}delta_kappa"), &format!("{p}dkappa_pass"), &format!("{p}dkappa_rem"), s)?;
                row.push(Mixer { norm: norm.clone(), a: a.clone(), b: b.clone(), g: up(&lgpu, &gam)?, dk: up(&lgpu, &dk)?, r: *r });
            }
            mixers.push(row);
        }
        // the LoRAs: each loop layer's in each pass after the first, the layers' after the loop when T > 1
        let apps = core.apps();
        let mut loras: Vec<Vec<Lora>> = (0..apps.len()).map(|_| Vec::new()).collect();
        let (nk, nv, sd) = (g.k_heads, g.v_heads, g.state);
        let names: [(&str, Proj); 10] = [("linear_attn.in_proj_qkv", Proj::Qkv), ("linear_attn.in_proj_b", Proj::Beta), ("linear_attn.in_proj_a", Proj::Alpha),
                                         ("linear_attn.out_proj", Proj::Out), ("self_attn.q_proj", Proj::Q), ("self_attn.k_proj", Proj::K),
                                         ("self_attn.v_proj", Proj::V), ("self_attn.o_proj", Proj::O), ("mlp.up_proj", Proj::Up), ("mlp.down_proj", Proj::Down)];
        // (prefix in the checkpoint, its layer, its applications with each one's pass slot - None: no gate)
        let mut targets: Vec<(String, usize, Vec<(usize, Option<(usize, usize)>)>)> = Vec::new();
        if passes > 1 {
            for i in 0..steps {
                let at = (1..passes).map(|p| (cs + p * steps + i, Some(slots[p - 1]))).collect();
                targets.push((format!("core_steps.{i}.layer."), cs + i, at));
            }
            for j in 0..ck.cfg.coda_lora_layers.min(g.layers - ce) {
                targets.push((format!("coda.{j}."), ce + j, vec![(cs + passes * steps + j, None)]));
            }
        }
        let mut count = 0;
        for (pre, l, at) in &targets {
            let gpu = core.layer_gpu(*l).clone();
            for (name, p) in names {
                let key = format!("{pre}{name}");
                if !ck.has(&format!("{key}.lora_a")) {
                    continue;
                }
                let mut a = ck.f32(&format!("{key}.lora_a"))?;
                let b = ck.f32(&format!("{key}.lora_b"))?;
                let r = ck.rows(&format!("{key}.lora_a"))?;
                let (kk, nn) = (a.len() / r, b.len() / r);
                // the value heads into the file's order: out's columns; qkv's v rows, beta's and alpha's rows (below)
                if p == Proj::Out {
                    for row in a.chunks_exact_mut(kk) {
                        let t = tile_heads(row, nv, nk, sd, 1);
                        row.copy_from_slice(&t);
                    }
                }
                let tile_b = |b: &mut Vec<f32>| match p {
                    Proj::Qkv => {
                        let r0 = 2 * nk * sd;
                        let t = tile_heads(&b[r0 * r..], nv, nk, sd, r);
                        b[r0 * r..].copy_from_slice(&t);
                    }
                    Proj::Beta | Proj::Alpha => *b = tile_heads(b, nv, nk, 1, r),
                    _ => {}
                };
                let scale = if r > 0 && ck.cfg.lora_alpha > 0.0 { ck.cfg.lora_alpha / r as f32 } else { 1.0 };
                let a = Arc::new(up(&gpu, &a)?);
                for (app, slot) in at {
                    // the rank's gate: 1 + pass_delta[p_idx] + rem_delta[rem_idx]
                    let mut gate = vec![1.0f32; r];
                    if let (Some(s), true) = (slot, ck.cfg.per_pass && ck.has(&format!("{key}.pass_delta"))) {
                        let (pd, rd) = (ck.slot(&format!("{key}.pass_delta"), s.0)?, ck.slot(&format!("{key}.rem_delta"), s.1)?);
                        for ((x, y), z) in gate.iter_mut().zip(&pd).zip(&rd) {
                            *x += y + z;
                        }
                    }
                    let mut be: Vec<f32> = b.iter().enumerate().map(|(i, v)| v * gate[i % r] * scale).collect();
                    tile_b(&mut be);
                    loras[*app].push(Lora { p, a: a.clone(), b: up(&gpu, &be)?, r, n: nn, k: kk });
                    count += 1;
                }
            }
        }
        let mut silos = Vec::new();
        for l in [cs, ce] {
            let gpu = core.layer_gpu(l);
            if !silos.iter().any(|(x, _)| *x == gpu.index) {
                silos.push((gpu.index, ffi::silo_on(gpu.index)?));
                // a prompt's products once now: cuBLAS's handle on that GPU made before a prompt stage is captured
                let (x, w, y) = (DevBuf::f32(gpu, 16 * 32)?, DevBuf::f32(gpu, 16 * 32)?, DevBuf::f32(gpu, 16 * 16)?);
                x.fill(0)?;
                w.fill(0)?;
                // SAFETY: x [16, 32], w [16, 32], y [16, 16] float32 on that GPU.
                ffi::check(unsafe { (k.mm)(gpu.raw(), x.fp(), 32, w.fp(), y.fp(), 16, 16, 32, 0) }, "ns_ql_mm")?;
                gpu.sync()?;
            }
        }
        let silo = match silos.iter().find_map(|(_, s)| *s) {
            Some(s) => format!("its silo {}", s.path.display()),
            None => "no silo (its own kernels)".into(),
        };
        log(format!("qwen35loop: the adapter for {passes} passes: {count} LoRAs, {} mixers, LoopCD omega {omega}; {:.0} MiB; {silo}",
                    mixers.iter().map(|m| m.len()).sum::<usize>(), bytes as f64 / (1u64 << 20) as f64));
        Ok(Adapter { passes, omega, think, starts: std::sync::Mutex::new(Vec::new()), n, core: (cs, ce), gpu: lgpu, norm_s, norm_a, entry_a, entry_b, entry_r, entries, mixers, loras, silos, k, bytes })
    }

    /// The GPU's silo (NS_SILO=0: none - `nextcuda_core::silo_for`)
    fn silo(&self, gpu: &Gpu) -> Option<&'static ffi::Silo> {
        self.silos.iter().find(|(i, _)| *i == gpu.index).and_then(|(_, s)| *s)
    }

    /// y [t, N] (+)= x [t, K] . W^T
    #[allow(clippy::too_many_arguments)]
    fn mm(&self, cx: &Cx, x: &DevBuf, ldx: usize, w: &DevBuf, y: &DevBuf, t: usize, nn: usize, kk: usize, acc: bool) -> Result<()> {
        // SAFETY: x [t, ldx] (K used), w [N, K], y [t, N] float32 on cx's GPU.
        ffi::check(unsafe { (self.k.mm)(cx.gpu.raw(), x.fp(), ldx as i64, w.fp(), y.fp(), t as i64, nn as i64, kk as i64, acc as i32) }, "ns_ql_mm")
    }
}

impl LoopAdapter for Adapter {
    fn entry(&self, cx: &Cx, p: usize, anchor: &DevBuf, prev: &DevBuf, x: &DevBuf, t: usize) -> Result<()> {
        let (n, r) = (self.n, self.entry_r);
        let en = &self.entries[p - 1];
        let cat = cx.arena.f32(t * 2 * n)?;
        let mid = cx.arena.f32(t * r)?;
        let delta = cx.arena.f32(t * n)?;
        let raw = cx.gpu.raw();
        // SAFETY: the buffers as ql.h names them, float32 on the loop's GPU.
        unsafe {
            ffi::check((self.k.rms)(raw, prev.fp(), self.norm_s.fp(), cat.fp(), t as i64, n as i64, 2 * n as i64, 1e-5), "ns_ql_rms")?;
            ffi::check((self.k.rms)(raw, anchor.fp(), self.norm_a.fp(), cat.fp().add(n), t as i64, n as i64, 2 * n as i64, 1e-5), "ns_ql_rms")?;
        }
        self.mm(cx, &cat, 2 * n, &self.entry_a, &mid, t, r, 2 * n, false)?;
        self.mm(cx, &mid, r, &self.entry_b, &delta, t, n, r, false)?;
        // SAFETY: as above; ns the first n of each cat row.
        ffi::check(unsafe { (self.k.entry)(raw, anchor.fp(), cat.fp(), 2 * n as i64, delta.fp(), en.gs.fp(), en.gm.fp(), x.fp(), t as i64, n as i64) },
                   "ns_ql_entry")
    }

    fn mix(&self, cx: &Cx, p: usize, i: usize, x: &DevBuf, prev: &DevBuf, t: usize) -> Result<()> {
        let m = &self.mixers[p - 1][i];
        let (n, r) = (self.n, m.r);
        let raw = cx.gpu.raw();
        let mid = cx.arena.f32(t * r)?;
        if let Some(s) = self.silo(cx.gpu).filter(|s| t as i64 <= unsafe { (s.rows_max)() }) {
            // SAFETY: as silo.h names them.
            return ffi::check(unsafe { (s.mixer)(raw, x.fp(), prev.fp(), m.norm.fp(), m.a.fp(), m.b.fp(), m.dk.fp(), m.g.fp(), t as i64, n as i64, r as i64, 1e-5,
                                                 mid.fp()) }, "ns_qls_mixer");
        }
        let u = cx.arena.f32(t * n)?;
        let delta = cx.arena.f32(t * n)?;
        // SAFETY: the buffers as ql.h names them.
        ffi::check(unsafe { (self.k.rms)(raw, prev.fp(), m.norm.fp(), u.fp(), t as i64, n as i64, n as i64, 1e-5) }, "ns_ql_rms")?;
        self.mm(cx, &u, n, &m.a, &mid, t, r, n, false)?;
        self.mm(cx, &mid, r, &m.b, &delta, t, n, r, false)?;
        // SAFETY: as above.
        ffi::check(unsafe { (self.k.mix)(raw, x.fp(), delta.fp(), m.dk.fp(), m.g.fp(), t as i64, n as i64) }, "ns_ql_mix")
    }

    fn exit(&self, cx: &Cx, x: &DevBuf, prev: &DevBuf, t: usize) -> Result<()> {
        if self.omega == 0.0 {
            return Ok(());
        }
        // the rows it applies to: all, or the runs inside <think> spans
        let runs = match self.think {
            None => vec![(0, t)],
            Some(ids) => {
                let mut st = self.starts.lock().unwrap();
                let at = st.iter().rev().find(|(p, _)| *p == cx.p0).map_or(false, |x| x.1);
                let (mask, end) = think_mask(ids, at, &cx.tokens[..t.min(cx.tokens.len())]);
                st.retain(|(p, _)| *p != cx.p0 + t);
                st.push((cx.p0 + t, end));
                if st.len() > 64 {
                    st.drain(..32);
                }
                runs_of(&mask)
            }
        };
        let n = self.n;
        for (a, b) in runs {
            // SAFETY: rows [a, b) of x, prev [t, n] on the loop's GPU.
            ffi::check(unsafe { (self.k.loopcd)(cx.gpu.raw(), x.fp().add(a * n), prev.fp().add(a * n), (b - a) as i64, n as i64, self.omega, 1) },
                       "ns_ql_loopcd")?;
        }
        Ok(())
    }

    fn proj(&self, cx: &Cx, app: usize, x: &DevBuf, t: usize, ys: &[(Proj, &DevBuf)]) -> Result<()> {
        let Some(all) = self.loras.get(app).filter(|v| !v.is_empty()) else { return Ok(()) };
        let mine: Vec<(&Lora, &DevBuf)> = ys.iter().filter_map(|(p, y)| all.iter().find(|l| l.p == *p).map(|l| (l, *y))).collect();
        if mine.is_empty() {
            return Ok(());
        }
        let raw = cx.gpu.raw();
        // decode rows: the group's LoRAs (one input, one rank) in the silo's two launches
        if let Some(s) = self.silo(cx.gpu).filter(|s| t as i64 <= unsafe { (s.rows_max)() }) {
            let (r, kk) = (mine[0].0.r, mine[0].0.k);
            if mine.iter().all(|(l, _)| l.r == r && l.k == kk) {
                for part in mine.chunks(4) {
                    let a: Vec<*const f32> = part.iter().map(|(l, _)| l.a.fp() as *const f32).collect();
                    let b: Vec<*const f32> = part.iter().map(|(l, _)| l.b.fp() as *const f32).collect();
                    let y: Vec<*mut f32> = part.iter().map(|(_, y)| y.fp()).collect();
                    let nn: Vec<i64> = part.iter().map(|(l, _)| l.n as i64).collect();
                    let mid = cx.arena.f32(t * r * part.len())?;
                    // SAFETY: part.len() (<= 4) LoRAs' A [r, kk] and B [n, r], their outputs [t, n], x [t, kk], mid [t, m r].
                    ffi::check(unsafe { (s.lora_many)(raw, part.len() as i32, x.fp(), kk as i64, a.as_ptr(), b.as_ptr(), y.as_ptr(), nn.as_ptr(), t as i64,
                                                      kk as i64, r as i64, mid.fp()) }, "ns_qls_lora_many")?;
                }
                return Ok(());
            }
        }
        for (l, y) in mine {
            let mid = cx.arena.f32(t * l.r)?;
            self.mm(cx, x, l.k, &l.a, &mid, t, l.r, l.k, false)?;
            self.mm(cx, &mid, l.r, &l.b, y, t, l.n, l.r, true)?;
        }
        Ok(())
    }
}

impl Adapter {
    /// A pass from position `pos` starts inside a `<think>` span or not (the session's state there: the engine's)
    pub fn set_start(&self, pos: usize, inside: bool) {
        let mut st = self.starts.lock().unwrap();
        st.clear();
        st.push((pos, inside));
    }

    /// The span state after `tokens` from `inside` (None ids: always outside)
    pub fn advance(&self, inside: bool, tokens: &[u32]) -> bool {
        self.think.map_or(false, |ids| think_mask(ids, inside, tokens).1)
    }

    /// What the checkpoint fingerprint of a session carries: the passes, LoopCD and the adapter's size
    pub fn fingerprint(&self) -> String {
        format!("loop {}-{} x{} cd {} {}", self.core.0, self.core.1, self.passes, self.omega, self.bytes)
    }

    /// The GPU the loop runs on
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_think_span_takes_its_open_tag_not_its_close() {
        let ids = (7, 8);
        // the plugin's mask (include_end_token=False): <think> in, the rows inside in, </think> out
        assert_eq!(think_mask(ids, false, &[1, 7, 2, 3, 8, 4]), (vec![false, true, true, true, false, false], false));
        // a pass that starts inside a span (decode rows), and one that opens a span at its end (a prompt)
        assert_eq!(think_mask(ids, true, &[5, 6]), (vec![true, true], true));
        assert_eq!(think_mask(ids, false, &[1, 7]).1, true);
        assert_eq!(runs_of(&[false, true, true, false, true]), vec![(1, 3), (4, 5)]);
    }

    #[test]
    fn value_heads_tile_as_llama_cpp() {
        // 4 value heads over 2 key heads, one value a head: grouped [g0v0, g0v1, g1v0, g1v1] -> tiled [g0v0, g1v0, g0v1, g1v1]
        assert_eq!(tile_heads(&[0.0, 1.0, 2.0, 3.0], 4, 2, 1, 1), vec![0.0, 2.0, 1.0, 3.0]);
        // rows of a B [4 heads x 1, rank 2]: each row moves whole
        assert_eq!(tile_heads(&[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], 4, 2, 1, 2), vec![0.0, 0.5, 2.0, 2.5, 1.0, 1.5, 3.0, 3.5]);
    }

    #[test]
    fn the_release_json_reads() {
        let d = std::env::temp_dir().join(format!("qloop-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let j = d.join("ckpt_200.json");
        std::fs::write(&j, r#"{"version": 2, "loop_config": {"core_start": 24, "core_end": 40, "num_passes": 4, "mode": "gated_workspace",
            "lora_alpha": 32.0, "per_pass_conditioning": true, "coda_lora_layers": 12, "max_passes": 8}, "step": 200, "T_max": 4}"#).unwrap();
        let c = LoopCfg::read(&j).unwrap();
        assert_eq!((c.core, c.lora_alpha, c.per_pass, c.coda_lora_layers, c.max_slot), ((24, 40), 32.0, true, 12, Some(2)));
        std::fs::write(&j, r#"{"version": 1, "loop_config": {"core_start": 24, "core_end": 40}}"#).unwrap();
        assert!(LoopCfg::read(&j).is_err());
        // none beside it: the release's values, every slot
        assert_eq!(LoopCfg::read(&d.join("none.json")).unwrap().max_slot, None);
        let _ = std::fs::remove_dir_all(d);
    }
}
