//! Mistral NemoChonk (llama.cpp's `nemochonk`: NemoChonk-Nano-95B-A7B) on one card. Per layer three static
//! hyper-connection streams are read (a weighted sum, an RMS norm) into either a gated delta-product mixer (32 layers: a
//! short conv, three Householder-style delta updates a token over a [24][128][64] state, a gated head norm) or a
//! one-key-head attention without positions (8 layers) whose keys past 2048 are chosen by a lightning indexer; then a
//! dense ReLU-squared FFN (4 layers), nothing (8 layers), or a latent MoE (28 layers: 512 experts in a 768-wide latent,
//! 10 a token by a biased sigmoid router, plus a shared expert), each written back into the streams through a 3x3 mix.
//! After llama.cpp's src/models/nemochonk.cpp (c6d7b7c1b).
//!
//! Placement: the dense weights (attention, delta products, shared experts, router, head: about 2.8 GB) on the card;
//! the routed experts (44.7 GB of Q3_K up and Q4_K down) in pinned host memory, read by the card's own int8 products
//! over the bus (`nc.cu`'s xmv; the host's `cpu` the same arithmetic, bit for bit). Plain first: the tuned forms go in
//! the silo.

mod cpu;
mod ffi;
mod pool;
pub mod selftest;
mod long;
mod mtp;
mod iq2;
mod dflash;
mod vision;
mod vision_run;

use std::any::Any;
use std::ffi::c_int;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{Arena, DevBuf, Error, Gpu, HostBuf};
use nextcuda_gguf::{GType, Gguf, Tensor};
use nextcuda_llm::{At, EngineOption};
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState,
                   Tap};

pub const ARCH: &str = "nemochonk";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "chunk", env: "NS_NC_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default 4096)", at: At::Load },
    EngineOption { name: "reserve-mib", env: "NS_NC_RESERVE_MIB", value: "MIB", help: "VRAM left free when planning the largest context (default 600)", at: At::Load },
    EngineOption { name: "cache-mib", env: "NS_NC_CACHE_MIB", value: "MIB", help: "VRAM for routed experts (default: what is free less the context and the reserve)", at: At::Load },
    EngineOption { name: "cache-ctx", env: "NS_NC_CACHE_CTX", value: "TOKENS", help: "the context the default expert cache leaves room for (default 32768)", at: At::Load },
    EngineOption { name: "cpu", env: "NS_NC_CPU", value: "THREADS", help: "decode: host threads for the experts not on the card (default 8 with AVX-512 VNNI, else 0: uploaded)", at: At::Load },
];

/// NS_NC_Q3K_TILES=1: Q3_K matrices through the int8 tile products too (default: the half expansion)
fn q3k_tiles() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_NC_Q3K_TILES").is_ok_and(|v| v == "1"))
}

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "Mistral NemoChonk (gated delta products, MQA with a lightning indexer, latent MoE, hyper-connections)", load, info,
                 kernels: Some(selftest::kernels), chat: nextcuda_tok::nemochonk_chat, options: OPTIONS, prepare: None }
}

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// The model's shape from the file's metadata
#[derive(Clone, Debug)]
pub struct Geometry {
    pub layers: usize,
    pub n_embd: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub eps: f32,
    pub ln_eps: f32,
    /// attention: query heads, head size
    pub heads: usize,
    pub head: usize,
    /// per layer: an attention layer (else delta products)
    pub attn: Vec<bool>,
    /// per layer: the dense FFN's width (0: none)
    pub n_ff: Vec<usize>,
    /// per layer: the experts' width (0: no MoE)
    pub n_ff_exp: Vec<usize>,
    pub experts: usize,
    pub used: usize,
    pub latent: usize,
    pub w_scale: f32,
    /// delta products: heads (groups), key size, value size
    pub gh: usize,
    pub gk: usize,
    pub gv: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top: usize,
}

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).map(|v| v as f32);
        let need = |k: &str| u(k).ok_or_else(|| format!("{ARCH}.{k} missing"));
        let arr = |k: &str, n: usize| -> std::result::Result<Vec<usize>, String> {
            match f.arch_meta(k) {
                Some(v) => match v.as_array() {
                    Some(a) => Ok(a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()),
                    None => Ok(vec![v.as_u64().unwrap_or(0) as usize; n]),
                },
                None => Err(format!("{ARCH}.{k} missing")),
            }
        };
        let layers = need("block_count")?;
        let kv = arr("attention.head_count_kv", layers)?;
        let g = Geometry {
            layers,
            n_embd: need("embedding_length")?,
            vocab: f.tensor("token_embd.weight").map(|t| rc(t).0).ok_or("token_embd.weight missing")?,
            ctx: u("context_length").unwrap_or(262144),
            eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            ln_eps: fl("attention.layer_norm_epsilon").unwrap_or(1e-6),
            heads: need("attention.head_count")?,
            head: need("attention.key_length")?,
            attn: kv.iter().map(|&k| k > 0).collect(),
            n_ff: arr("feed_forward_length", layers)?,
            n_ff_exp: arr("expert_feed_forward_length", layers)?,
            experts: need("expert_count")?,
            used: need("expert_used_count")?,
            latent: need("moe_latent_size")?,
            w_scale: fl("expert_weights_scale").unwrap_or(1.0),
            gh: need("ssm.group_count")?,
            gk: need("ssm.state_size")?,
            gv: need("ssm.inner_size")? / need("ssm.group_count")?,
            idx_heads: need("attention.indexer.head_count")?,
            idx_dim: need("attention.indexer.key_length")?,
            idx_top: need("attention.indexer.top_k")?,
        };
        if kv.len() != layers || g.n_ff.len() != layers || g.n_ff_exp.len() != layers {
            return Err("per-layer arrays of another length than the layers".into());
        }
        if kv.iter().any(|&k| k > 1) || g.head != 256 || g.gk != 128 || g.gv != 64 || g.n_embd % 256 != 0 || g.latent % 256 != 0 {
            return Err(format!("a shape this engine does not take (kv heads {kv:?}, head {}, state {}, values {})", g.head, g.gk, g.gv));
        }
        if u("hyper_connection.count") != Some(3) {
            return Err("hyper-connections other than 3 streams".into());
        }
        if f.arch_meta("router_bias_space").and_then(|v| v.as_str()) != Some("score") {
            return Err("a router bias on the logits (only the score's is here)".into());
        }
        if g.used > 32 || g.experts > 1024 || g.idx_heads * g.idx_dim > 4096 {
            return Err("more experts or indexer heads than the kernels take".into());
        }
        Ok(g)
    }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = Geometry::read(f)?;
    let na = g.attn.iter().filter(|a| **a).count();
    let nm = g.n_ff_exp.iter().filter(|x| **x > 0).count();
    Ok(format!("{ARCH}: {} layers of {} ({na} attention, {} delta-product; {nm} MoE of {} experts ({} a token, latent {}), {} dense), vocabulary {}, context {}",
               g.layers, g.n_embd, g.layers - na, g.experts, g.used, g.latent, g.n_ff.iter().filter(|x| **x > 0).count(), g.vocab, g.ctx))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(Nc::load(f, gpus, o, log)?))
}

/// A matrix in its stored blocks: [rows][cols]
struct Mat {
    buf: DevBuf,
    ty: GType,
    rows: usize,
    cols: usize,
}

/// The streams' read and write weights: a read's 3, a write's 3 and its 3x3 mix (row o: the new stream o)
#[derive(Clone, Copy, Default)]
struct Hc {
    read: [f32; 3],
    write: [f32; 3],
    mix: [f32; 9],
}

struct Gdp {
    q: Mat,
    k: Mat,
    v: Mat,
    gate: Mat,
    alpha: Mat,
    beta: Mat,
    conv: DevBuf,
    a: DevBuf,
    dt_b: DevBuf,
    norm: DevBuf,
    /// q and k, gate alpha and beta as one matrix each (decode's products of them; grouped so that each group's rows
    /// take the product's shape their own matrices take - nh's mmvq picks it by rows against columns - the same bits)
    qk: Option<Mat>,
    gab: Option<Mat>,
}

struct Mqa {
    q: Mat,
    k: Mat,
    v: Mat,
    idx_k: Mat,
    idx_k_norm: (DevBuf, DevBuf),
    idx_q_norm: (DevBuf, DevBuf),
    idx_q_b: Mat,
    /// k and the indexer's k as one matrix (decode's one product of them, the same bits as above)
    kik: Option<Mat>,
    idx_proj: Mat,
}

enum Ffn {
    None,
    Dense { up: Mat, down: Mat },
    Moe(Box<Moe>),
}

struct Moe {
    moe_read: [f32; 3],
    pre_norm: DevBuf,
    gate_inp: DevBuf,
    bias: DevBuf,
    latent_down: Mat,
    latent_up: Mat,
    routed_norm: DevBuf,
    up_sh: Mat,
    down_sh: Mat,
    /// the experts in pinned host memory: up [experts][n_ff_exp][latent] Q3_K, down [experts][latent][n_ff_exp] Q4_K
    up: HostBuf,
    down: HostBuf,
    up_ty: i32,
    down_ty: i32,
    /// NS_NC_IQ2: the host's copies of the experts from the IQ2_XXS file (up, down, their types and an expert's bytes)
    iq2: Option<Iq2Exp>,
    /// an expert's bytes, and its first byte's address as the card reads it
    up_bytes: usize,
    down_bytes: usize,
    up_dev: u64,
    down_dev: u64,
}

struct Layer {
    attn_norm: DevBuf,
    hc_attn: Hc,
    out: Mat,
    mix: Mix,
    ffn_norm: Option<DevBuf>,
    hc_ffn: Hc,
    ffn: Ffn,
}

enum Mix {
    Gdp(Box<Gdp>),
    Mqa(Box<Mqa>),
}

/// The MoE's first half's results, for its second half
struct Routed {
    latent: DevBuf,
    wts: DevBuf,
    lq: DevBuf,
    ld: DevBuf,
    ticket: i64,
    /// the mapped host buffer's half this layer uses
    side: usize,
    /// the next MoE layer and its predicted picks' count (in the prediction buffer's half `side`), decode only
    pred: Option<(usize, usize)>,
}

/// NS_NC_TIMES=1: decode passes' wall time split without draining the stream - the host waiting for the card's picks and
/// logits (readback), the host's expert products, the rest of the host's time (planning, queueing; the card works or idles);
/// printed every 64 decode passes
struct Times {
    on: bool,
    /// wall, readback, host experts, passes
    acc: Mutex<(f64, f64, f64, u64)>,
    /// decode: distinct experts found on the card, not
    hits: std::sync::atomic::AtomicU64,
    miss: std::sync::atomic::AtomicU64,
}

impl Times {
    fn add(&self, i: usize, dt: f64) {
        if self.on {
            let mut a = self.acc.lock().unwrap();
            match i {
                1 => a.1 += dt,
                _ => a.2 += dt,
            }
        }
    }
    fn pass(&self, wall: f64) {
        if !self.on {
            return;
        }
        let mut a = self.acc.lock().unwrap();
        a.0 += wall;
        a.3 += 1;
        if a.3 == 64 {
            let n = a.3 as f64;
            let calls = ffi::CALLS.swap(0, std::sync::atomic::Ordering::Relaxed);
            let (h, m) = (self.hits.swap(0, std::sync::atomic::Ordering::Relaxed), self.miss.swap(0, std::sync::atomic::Ordering::Relaxed));
            eprintln!("[nc times: 64 decode passes, {:.2} ms a pass: readback waits {:.2} ms, host experts {:.2} ms, the host's other time {:.2} ms; \
                       {:.0} checked calls a pass; card hits {:.1} % of {:.0} experts a pass]",
                      1e3 * a.0 / n, 1e3 * a.1 / n, 1e3 * a.2 / n, 1e3 * (a.0 - a.1 - a.2) / n, calls as f64 / n, 100.0 * h as f64 / (h + m).max(1) as f64,
                      (h + m) as f64 / n);
            *a = (0.0, 0.0, 0.0, 0);
        }
    }
}

/// NS_NC_GAPS (measurement, decode passes): 1 stamps the card at each segment's start (the pass's start, a MoE
/// layer's experts issued) and end (the next MoE layer's picks, the head's read) - the card's time a segment as the
/// host issues it; 2 also holds the card at each start until the host has issued the whole segment - the card's
/// time with every launch queued (what a graph of the segment would come near)
struct Gaps {
    mode: u8,
    flag: Mutex<HostBuf>,
    flag_dev: u64,
    seq: std::sync::atomic::AtomicU32,
    open: Mutex<Option<(i64, Instant)>>,
    pairs: Mutex<Vec<(i64, i64)>>,
    /// card ms, host issue ms, segments, passes
    acc: Mutex<(f64, f64, u64, u64)>,
    /// a MoE layer's tail on the card (from the host's rows put to the next segment's start): its stamps, card ms
    mid: Mutex<Option<i64>>,
    tails: Mutex<(Vec<(i64, i64)>, f64)>,
    /// from a MoE layer's picks to its experts' start on the card (after its stream waits for slot uploads)
    last_r: Mutex<Option<i64>>,
    ups: Mutex<(Vec<(i64, i64)>, f64)>,
    /// the host's time from a layer's picks read to its experts issued (s)
    woke: Mutex<Option<Instant>>,
    plan: Mutex<f64>,
}

impl Gaps {
    fn new(gpu: &Arc<Gpu>) -> Result<Option<Gaps>> {
        let mode = env_usize("NS_NC_GAPS").unwrap_or(0) as u8;
        if mode == 0 {
            return Ok(None);
        }
        let mut flag = HostBuf::new(gpu, 64)?;
        flag.as_mut_slice().fill(0);
        let flag_dev = flag.device_view(0, 64)?.ptr() as u64;
        Ok(Some(Gaps { mode, flag: Mutex::new(flag), flag_dev, seq: 0.into(), open: Mutex::new(None), pairs: Mutex::new(Vec::new()),
                       acc: Mutex::new((0.0, 0.0, 0, 0)), mid: Mutex::new(None), tails: Mutex::new((Vec::new(), 0.0)),
                       last_r: Mutex::new(None), ups: Mutex::new((Vec::new(), 0.0)),
                       woke: Mutex::new(None), plan: Mutex::new(0.0) }))
    }
    fn stamp(gpu: &Gpu) -> Result<i64> {
        let mut t = 0i64;
        // SAFETY: a timing event on the GPU's stream.
        ffi::check(unsafe { (nextcuda_core::api()?.stamp)(gpu.raw(), &mut t) }, "stamp")?;
        Ok(t)
    }
    fn begin(&self, gpu: &Gpu) -> Result<()> {
        if self.mode >= 2 {
            let seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            // SAFETY: the mapped word's device view, the stream held until the host writes seq there.
            ffi::check(unsafe { (ffi::dfk()?.gate)(gpu.raw(), self.flag_dev as *const std::ffi::c_void, seq) }, "gate")?;
        }
        let t0 = Self::stamp(gpu)?;
        if let Some(m) = self.mid.lock().unwrap().take() {
            self.tails.lock().unwrap().0.push((m, t0));
        }
        *self.open.lock().unwrap() = Some((t0, Instant::now()));
        Ok(())
    }
    /// the layer's slot uploads awaited on the card
    fn upl(&self, gpu: &Gpu) -> Result<()> {
        if let Some(r) = self.last_r.lock().unwrap().take() {
            let t = Self::stamp(gpu)?;
            self.ups.lock().unwrap().0.push((r, t));
            if let Some(w) = self.woke.lock().unwrap().take() {
                *self.plan.lock().unwrap() += w.elapsed().as_secs_f64();
            }
        }
        Ok(())
    }
    /// the host's expert rows done: the tail's start
    fn tail(&self, gpu: &Gpu) -> Result<()> {
        *self.mid.lock().unwrap() = Some(Self::stamp(gpu)?);
        Ok(())
    }
    fn end(&self, gpu: &Gpu) -> Result<()> {
        let Some((t0, h0)) = self.open.lock().unwrap().take() else { return Ok(()) };
        let t1 = Self::stamp(gpu)?;
        *self.last_r.lock().unwrap() = Some(t1);
        self.acc.lock().unwrap().1 += h0.elapsed().as_secs_f64();
        if self.mode >= 2 {
            let seq = self.seq.load(std::sync::atomic::Ordering::Relaxed);
            let mut f = self.flag.lock().unwrap();
            // SAFETY: the mapped word, 4 aligned bytes the gate kernel polls.
            unsafe { std::ptr::write_volatile(f.as_mut_slice().as_mut_ptr() as *mut u32, seq) };
        }
        self.pairs.lock().unwrap().push((t0, t1));
        Ok(())
    }
    /// after the pass's last read (its events done)
    fn pass_done(&self, gpu: &Gpu) -> Result<()> {
        let pairs = std::mem::take(&mut *self.pairs.lock().unwrap());
        let mut a = self.acc.lock().unwrap();
        for (t0, t1) in pairs {
            let mut ns = 0f64;
            // SAFETY: two completed events of this stream.
            ffi::check(unsafe { (nextcuda_core::api()?.elapsed)(gpu.raw(), t0, t1, &mut ns) }, "elapsed")?;
            a.0 += ns * 1e-6;
            a.2 += 1;
        }
        let mut tl = self.tails.lock().unwrap();
        for (t0, t1) in std::mem::take(&mut tl.0) {
            let mut ns = 0f64;
            // SAFETY: as above.
            ffi::check(unsafe { (nextcuda_core::api()?.elapsed)(gpu.raw(), t0, t1, &mut ns) }, "elapsed")?;
            tl.1 += ns * 1e-6;
        }
        let mut up = self.ups.lock().unwrap();
        for (t0, t1) in std::mem::take(&mut up.0) {
            let mut ns = 0f64;
            // SAFETY: as above.
            ffi::check(unsafe { (nextcuda_core::api()?.elapsed)(gpu.raw(), t0, t1, &mut ns) }, "elapsed")?;
            up.1 += ns * 1e-6;
        }
        a.3 += 1;
        if a.3 == 64 {
            let n = a.3 as f64;
            eprintln!("[nc gaps (mode {}): 64 passes, {} segments a pass: card {:.2} ms a pass in them, the host issuing them {:.2} ms; \
                       the MoE tails after the host's rows {:.2} ms; picks to the experts' start (slot uploads awaited) {:.2} ms, \
                       of it the host's planning {:.2} ms]",
                      self.mode, a.2 / 64, a.0 / n, 1e3 * a.1 / n, tl.1 / n, up.1 / n, 1e3 * *self.plan.lock().unwrap() / n);
            *self.plan.lock().unwrap() = 0.0;
            *a = (0.0, 0.0, 0, 0);
            tl.1 = 0.0;
            up.1 = 0.0;
        }
        Ok(())
    }
}

/// NS_NC_ROUTE_TRACE=FILE: a 32-byte record a routed row of each MoE layer (see trace_route)
struct RouteTrace {
    f: Mutex<std::io::BufWriter<std::fs::File>>,
    pass: std::sync::atomic::AtomicU32,
    pos: std::sync::atomic::AtomicU32,
}

/// NS_NC_PROFILE=1: wall time by phase (the stream drained at each boundary), printed every 64 passes
struct Prof {
    on: bool,
    /// NS_NC_PROFILE=gpu: the card's time between the marks from timing events (no syncs; needs NS_PROFILE=gpu)
    ev: bool,
    evs: Mutex<Vec<(&'static str, i64, Instant)>>,
    /// (ev) the host's time by section
    host: Mutex<Vec<(&'static str, f64)>>,
    t: std::cell::Cell<Option<Instant>>,
    acc: Mutex<(Vec<(&'static str, f64, u64)>, u64)>,
}

impl Prof {
    fn new() -> Prof {
        let v = std::env::var("NS_NC_PROFILE").unwrap_or_default();
        Prof { on: v == "1" || v == "gpu", ev: v == "gpu", evs: Mutex::new(Vec::new()), host: Mutex::new(Vec::new()), t: std::cell::Cell::new(None), acc: Mutex::new((Vec::new(), 0)) }
    }
    fn mark(&self, gpu: &Gpu, name: &'static str) {
        if !self.on {
            return;
        }
        if self.ev {
            let mut t = 0i64;
            // SAFETY: a timing event on the GPU's stream.
            if let Ok(a) = nextcuda_core::api() {
                if unsafe { (a.stamp)(gpu.raw(), &mut t) } == 0 {
                    self.evs.lock().unwrap().push((name, t, Instant::now()));
                }
            }
            return;
        }
        let _ = gpu.sync();
        let now = Instant::now();
        if let Some(t0) = self.t.get() {
            let mut a = self.acc.lock().unwrap();
            let dt = now.duration_since(t0).as_secs_f64();
            match a.0.iter_mut().find(|x| x.0 == name) {
                Some(x) => {
                    x.1 += dt;
                    x.2 += 1;
                }
                None => a.0.push((name, dt, 1)),
            }
        }
        self.t.set(Some(now));
    }
    fn pass_done(&self, gpu: &Gpu, rows: usize) {
        if !self.on {
            return;
        }
        self.t.set(None);
        let mut a = self.acc.lock().unwrap();
        let evs = std::mem::take(&mut *self.evs.lock().unwrap());
        if let Ok(api) = nextcuda_core::api() {
            for w in evs.windows(2) {
                let mut ns = 0f64;
                // SAFETY: two events of this stream (the later waited for).
                if unsafe { (api.elapsed)(gpu.raw(), w[0].1, w[1].1, &mut ns) } != 0 {
                    continue;
                }
                let (name, dt) = (w[1].0, ns * 1e-9);
                let hd = w[1].2.duration_since(w[0].2).as_secs_f64();
                let mut h = self.host.lock().unwrap();
                match h.iter_mut().find(|x| x.0 == name) {
                    Some(x) => x.1 += hd,
                    None => h.push((name, hd)),
                }
                match a.0.iter_mut().find(|x| x.0 == name) {
                    Some(x) => {
                        x.1 += dt;
                        x.2 += 1;
                    }
                    None => a.0.push((name, dt, 1)),
                }
            }
        }
        a.1 += 1;
        if a.1 % 64 == 0 || rows > 8 {
            let tot: f64 = a.0.iter().map(|x| x.1).sum();
            let mut h = self.host.lock().unwrap();
            let line: Vec<String> = a.0.iter().map(|x| match h.iter().find(|y| y.0 == x.0) {
                Some(y) => format!("{} {:.2} ms (host {:.2})", x.0, 1e3 * x.1 / a.1 as f64, 1e3 * y.1 / a.1 as f64),
                None => format!("{} {:.2} ms ({:.0}%)", x.0, 1e3 * x.1 / a.1 as f64, 100.0 * x.1 / tot),
            }).collect();
            h.clear();
            eprintln!("[nc profile: {} passes (last {rows} rows), {:.2} ms a pass: {}]", a.1, 1e3 * tot / a.1 as f64, line.join(", "));
            a.0.clear();
            a.1 = 0;
        }
    }
}
// SAFETY: the cell is only touched under the engine's work lock.
unsafe impl Sync for Prof {}

/// A layer's experts as the IQ2_XXS file has them, for the host's products (pinned)
struct Iq2Exp {
    up: HostBuf,
    down: HostBuf,
    up_ty: i32,
    down_ty: i32,
    up_bytes: usize,
    down_bytes: usize,
}

/// Routed experts on the card: slots of an expert's up and down blocks, least recently used out
struct Cache {
    slots: DevBuf,
    slot_bytes: usize,
    /// the down blocks' place in a slot
    down_at: usize,
    n: usize,
    /// layer x experts -> slot (-1: not on the card)
    map: Vec<i32>,
    /// slot -> layer x experts (-1: free)
    owner: Vec<i32>,
    stamp: Vec<u64>,
    clock: u64,
    hits: u64,
    swapped: u64,
    direct: u64,
    prefetched: u64,
    /// each slot's copy not yet waited for by the stream (its ticket; 0: none), and the last ticket the stream waited for
    pend: Vec<i64>,
    awaited: i64,
    /// slots lent to a long prompt's arena (the last ones below the long context's mirror; stamp u64::MAX while lent)
    lent: usize,
    /// slots lent to a long context's mirror (the last ones)
    kv_lent: usize,
    /// the copies of the experts uploaded ahead for the next MoE layer (a prompt pass), awaited before its products
    ahead: Vec<i64>,
}

impl Cache {
    /// The least recently used slot not used by the current layer
    fn victim(&self) -> Option<usize> {
        let (mut v, mut vs) = (usize::MAX, u64::MAX);
        for (j, st) in self.stamp.iter().enumerate() {
            if *st < vs {
                vs = *st;
                v = j;
                if vs == 0 {
                    break;
                }
            }
        }
        (v != usize::MAX && vs != self.clock && vs != u64::MAX).then_some(v)
    }

    /// Expert `ex` (its blocks in m's pinned host buffers) into slot v: its two copies added to `jobs`
    fn upload(&mut self, v: usize, key: usize, m: &Moe, ex: usize, jobs: &mut Copies) {
        if self.owner[v] >= 0 {
            self.map[self.owner[v] as usize] = -1;
        }
        self.owner[v] = key as i32;
        self.map[key] = v as i32;
        let base = self.slots.ptr() as usize + v * self.slot_bytes;
        jobs.push(base, m.up.as_slice().as_ptr() as usize + ex * m.up_bytes, m.up_bytes);
        jobs.push(base + self.down_at, m.down.as_slice().as_ptr() as usize + ex * m.down_bytes, m.down_bytes);
    }
}

/// Host-to-card copies gathered for one call (ns_stream_copy_batch, when the core library has it)
#[derive(Default)]
struct Copies {
    dst: Vec<usize>,
    src: Vec<usize>,
    len: Vec<usize>,
}

impl Copies {
    fn push(&mut self, dst: usize, src: usize, len: usize) {
        self.dst.push(dst);
        self.src.push(src);
        self.len.push(len);
    }
    fn is_empty(&self) -> bool {
        self.dst.is_empty()
    }
}

type CopyBatch = unsafe extern "C" fn(*mut std::ffi::c_void, *const *mut std::ffi::c_void, *const *const std::ffi::c_void, *const usize, usize, *const i64, i32, i32, *mut i64) -> i32;

impl Nc {
    /// The gathered copies on the copy lane (sources pinned, alive for the engine's life): the ticket after them all
    fn send(&self, jobs: Copies) -> Result<Option<i64>> {
        if jobs.is_empty() {
            return Ok(None);
        }
        let mut t = 0i64;
        if let Some(cb) = self.copy_batch {
            // SAFETY: n card destinations (cache slots), pinned host sources and lengths, in bounds by construction.
            let rc = unsafe { cb(self.raw(), jobs.dst.as_ptr().cast(), jobs.src.as_ptr().cast(), jobs.len.as_ptr(), jobs.dst.len(), std::ptr::null(), 0, 0, &mut t) };
            if rc != 0 {
                return Err(e(format!("expert copies: {}", nextcuda_core::api().map(|x| x.error()).unwrap_or_default())));
            }
            return Ok(Some(t));
        }
        let c = self.cache.lock().unwrap();
        let slots = &c.as_ref().unwrap().slots;
        let b = slots.ptr() as usize;
        for i in 0..jobs.dst.len() {
            let src = self.layers.iter().filter_map(|l| match &l.ffn {
                Ffn::Moe(m) => [&m.up, &m.down].into_iter().find(|h| {
                    let p = h.as_slice().as_ptr() as usize;
                    jobs.src[i] >= p && jobs.src[i] < p + h.len
                }),
                _ => None,
            }).next().ok_or_else(|| e("expert copy source"))?;
            let sp = src.as_slice().as_ptr() as usize;
            t = slots.copy_from_host_async(jobs.dst[i] - b, src, jobs.src[i] - sp, jobs.len[i], &[])?;
        }
        Ok(Some(t))
    }
}

pub struct Nc {
    g: Geometry,
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    _slab: DevBuf,
    embd: Mat,
    layers: Vec<Layer>,
    head_read: [f32; 3],
    out_norm: DevBuf,
    out: Mat,
    arena: Arena,
    /// the arena's own buffer (passes of up to `resident` rows); a longer pass borrows borrow_bytes of the cache's tail
    arena_home: DevBuf,
    borrow_bytes: usize,
    resident: usize,
    /// the arena's bytes a row and beside the rows
    arena_row: usize,
    arena_fixed: usize,
    chunk: usize,
    work: Mutex<()>,
    load_s: f64,
    load_bytes: u64,
    fit: usize,
    cache: Mutex<Option<Cache>>,
    prof: Prof,
    silo: Option<&'static ffi::Silo>,
    /// mapped pinned host memory, two halves (by layer parity): the picks [rows][used] then the expert tables
    io: Mutex<HostBuf>,
    io_dev: u64,
    io_half: usize,
    io_meta: usize,
    /// a pass of at least these rows runs its routed experts through the silo's grouped products (NS_NC_PROMPT_MOE)
    prompt_moe_rows: usize,
    /// a pass of at least these rows uploads the next MoE layer's experts ahead (NS_NC_PREFETCH_ROWS)
    prefetch_rows: usize,
    copy_batch: Option<CopyBatch>,
    /// a prompt pass's attention through products (NS_NC_ATT_GEMM=0: the plain kernel)
    att_gemm: bool,
    /// decode: a layer's products of one input as one (NS_NC_FUSE=0: one at a time)
    fuse: bool,
    /// decode: the next MoE layer's predicted picks uploaded ahead (NS_NC_PREDICT, 0: none)
    predict_k: usize,
    /// mapped pinned host memory for the predicted picks, two halves of 4 KiB
    pio: Mutex<HostBuf>,
    pio_dev: u64,
    /// NS_NC_TRACE=FILE: each MoE layer's picks, a line a layer of a pass ("layer rows ids")
    trace: Option<Mutex<std::fs::File>>,
    /// decode: the experts not on the card multiplied by the host (NS_NC_CPU, the threads; 0: uploaded and waited for)
    cpu: Option<pool::Pool>,
    /// what the host's experts upload for later at most, a layer (NS_NC_CPU_UPLOAD)
    cpu_upload: usize,
    /// mapped pinned host memory, two halves: the latent rows' int8 form (8 rows), the host's expert rows, their places
    cio: Mutex<HostBuf>,
    cio_dev: u64,
    cio_half: usize,
    /// the host's scratch: the middle rows, their int8 form, scales, sums
    cpu_mid: Mutex<(Vec<f32>, Vec<i8>, Vec<f32>, Vec<i32>)>,
    /// the vision projector (NS_NC_VISION)
    vision: Option<vision::Vision>,
    times: Times,
    gaps: Option<Gaps>,
    /// the host's entries sharing an expert done by the same parts (NS_NC_CPU_GROUP=1; measured no faster)
    cpu_group: bool,
    /// NS_NC_ROUTER=f16: decode's routers as halves (by the float router's address)
    router_f16: bool,
    router_h: Mutex<Vec<(usize, DevBuf)>>,
    /// decode: the host's threads woken before each MoE layer's picks are waited for (NS_NC_CPU_WAKE, on)
    cpu_wake: bool,
    /// the MTP block (NS_NC_MTP: its side file), its draft statistics, the drafts' depth measured in decode
    /// (NS_NC_MTP_MEASURE)
    mtp: Option<mtp::Mtp>,
    /// the DFlash2 drafter (NS_NC_DFLASH: its directory); NS_NC_DRAFT=mtp prefers the MTP block when both are loaded
    df: Option<dflash::Df>,
    draft_mtp: bool,
    /// decode steps, drafts, kept; steps by drafts kept (NS_NC_TIMES prints them every 64 steps)
    draft_stats: Mutex<(u64, u64, u64, [u64; 8], [u64; 8])>,
    mtp_stats: Mutex<mtp::MtpStats>,
    mtp_measure: usize,
    /// the MTP block's drafts a decode step (NS_NC_MTP_DRAFTS, 1)
    mtp_drafts: usize,
    /// the drafts' head: the vocabulary's first rows (NS_NC_MTP_VOCAB, 65536)
    mtp_vocab: usize,
    /// the MTP drafts' running probability threshold (NS_NC_MTP_TAU, 0: always NS_NC_MTP_DRAFTS)
    mtp_tau: f32,
    /// NS_NC_SPLIT=PCIE_US,HOST_US (250,120; 0: off): an expert's copy and host product in microseconds; a verify pass's
    /// misses split between them
    split: Option<(f64, f64)>,
    /// decode with NS_NC_PREDICT: the last predicted picks (layer, experts, the ones uploaded for it) and the counts
    /// (rows' picks, of them predicted, uploads, of them used)
    pred_last: Mutex<(usize, Vec<usize>, Vec<usize>, [u64; 4])>,
    /// the most predicted misses uploaded a layer (NS_NC_PREDICT_UP)
    predict_up: usize,
    route_trace: Option<RouteTrace>,
    /// a session's rows on the card of its own (NS_NC_KV_VRAM); a longer context's in host memory and a mirror
    kv_vram: usize,
    /// a long context's mirror (the cache's last slots), its ring for decode (NS_NC_KV_RING rows)
    kvm: Mutex<Option<long::Mirror>>,
    ring_dec: usize,
    /// the most rows a prompt pass's ring holds (NS_NC_KV_RING_MAX; a check of the host's rows)
    ring_max: usize,
    /// a prompt's attention over more keys than this through the selected rows alone (NS_NC_SPARSE_AT)
    sparse_at: usize,
    /// a decode step's top-k over more keys than this spread over many blocks a row (NS_NC_TOPK_BIG)
    topk_big: usize,
}

/// Per layer of a conversation: a delta-product layer's conv rows [3][channels] and state [heads][64][128]; an
/// attention layer's keys and values [max_ctx][256] and indexer keys [max_ctx][128], half
enum LState {
    Gdp { conv: DevBuf, s: DevBuf },
    Mqa { k: DevBuf, v: DevBuf, ik: DevBuf },
}

pub struct NSession {
    pub pos: usize,
    max_ctx: usize,
    st: Vec<LState>,
    last_rows: usize,
    /// the rows its own buffers on the card hold (NS_NC_KV_VRAM); past them the context is long (`long`)
    own: usize,
    /// a long context: its rows in `host`, read through the mirror (`view` while a pass runs)
    long: bool,
    host: Option<long::Host>,
    view: Option<long::View>,
    /// which session, and which of its contents, the mirror holds
    id: u64,
    gen: u64,
    /// with the MTP block (NS_NC_MTP): its rows for this session
    mtp: Option<Box<mtp::MtpSess>>,
    /// a verify pass's delta-layer states after each row but the last ([row][2 x delta layer + 0 conv / 1 state]), for
    /// a rollback
    snaps: Option<Vec<Vec<DevBuf>>>,
    /// with the DFlash2 drafter (NS_NC_DFLASH): its rows for this session
    df: Option<Box<dflash::DfSess>>,
}

static SESSION_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl SessionState for NSession {
    fn pos(&self) -> usize {
        self.pos
    }
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct NDecoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    /// with the MTP block's drafts; drafted, accepted
    draft: bool,
    made: u64,
    took: u64,
}

impl DecoderState for NDecoder {
    fn drafts(&self) -> (u64, u64) {
        (self.made, self.took)
    }
    fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A conversation in host memory: per layer its buffers (states whole; caches their first pos rows)
struct NCheckpoint {
    pos: usize,
    bufs: Vec<Vec<u8>>,
    bytes: usize,
}

/// The context, in tokens, a session keeps on the card and the default expert cache leaves room for (NS_NC_KV_VRAM,
/// NS_NC_CACHE_CTX): a count of rows, not a card's size - the bytes it costs come from the model's widths and the plan
/// takes them out of what the device reports free
const CTX_ROWS: usize = 32768;
const MAGIC: &[u8; 8] = b"NSNEMOC1";

impl CheckpointState for NCheckpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        w.write_all(&(self.bufs.len() as u64).to_le_bytes())?;
        for b in &self.bufs {
            w.write_all(&(b.len() as u64).to_le_bytes())?;
            w.write_all(b)?;
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn read_checkpoint(r: &mut dyn std::io::Read) -> std::io::Result<NCheckpoint> {
    let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b) as usize)
    };
    let mut m = [0u8; 8];
    r.read_exact(&mut m)?;
    if &m != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a nemochonk checkpoint"));
    }
    let pos = u(r)?;
    let n = u(r)?;
    let mut bufs = Vec::with_capacity(n);
    let mut bytes = 0;
    for _ in 0..n {
        let len = u(r)?;
        let mut v = vec![0u8; len];
        r.read_exact(&mut v)?;
        bytes += len;
        bufs.push(v);
    }
    Ok(NCheckpoint { pos, bufs, bytes })
}

/// Output of a forward pass: either full logits rows or greedy argmax token IDs computed on the GPU.
enum NcOut {
    Logits(Vec<Vec<f32>>),
    Ids(Vec<u32>),
}

/// x's quantized or half forms for the products that read it: (layout, buffer); -1 Q8_1 rows, -2 half
type XQ = Vec<(c_int, DevBuf)>;

fn sess(s: &Session) -> Result<&NSession> {
    s.get::<NSession>().ok_or_else(|| e("a session of another engine"))
}
fn sess_mut(s: &mut Session) -> Result<&mut NSession> {
    s.get_mut::<NSession>().ok_or_else(|| e("a session of another engine"))
}

/// The mapped host-experts half a layer's pass uses
fn rt_cio(rt: &Routed, cio_half: usize) -> usize {
    if rt.side == 0 { 0 } else { cio_half }
}

/// The token rows of the host's entries
fn rt_tokens(host: &[(usize, usize, usize)], kk: usize) -> Vec<usize> {
    let mut v: Vec<usize> = host.iter().map(|h| h.0 / kk).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The distinct experts of a sorted entry list
fn tiles_experts(order: &[usize], idv: &[i32]) -> usize {
    let mut n = 0;
    let mut last = i32::MIN;
    for &i in order {
        if idv[i] != last {
            n += 1;
            last = idv[i];
        }
    }
    n
}

fn env_usize(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok())
}

/// A tensor's (rows, cols): its last two dimensions (this file keeps leading 1s)
fn rc(t: &Tensor) -> (usize, usize) {
    let n = t.shape.len();
    if n < 2 {
        return (1, t.shape.first().copied().unwrap_or(0) as usize);
    }
    (t.shape[n - 2] as usize, t.shape[n - 1] as usize)
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Nc {
    pub fn load(f: &Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Nc> {
        let t0 = Instant::now();
        let mut g = Geometry::read(f).map_err(e)?;
        let k = ffi::api()?;
        let gpu = gpus.last().ok_or_else(|| e("no GPU"))?.clone();
        let silo = ffi::silo_on(gpu.index)?;
        if let Some(sl) = silo {
            log(format!("nemochonk: silo {}", sl.path.display()));
        }
        let get = |name: &str| f.tensor(name).ok_or_else(|| e(format!("{name} missing")));
        // NS_NC_IQ2=FILE: the experts of the same model in IQ2_XXS (aimlapi's file) for the host's products
        let iq2f = match std::env::var("NS_NC_IQ2").ok().filter(|v| !v.is_empty()) {
            Some(p) => {
                let gf = Gguf::open(std::path::Path::new(&p)).map_err(|x| e(format!("{p}: {}", x.0)))?;
                log(format!("nemochonk: host experts from {p} (IQ2_XXS; the outputs change), the vector path {}", iq2::path()));
                Some(gf)
            }
            None => None,
        };
        let small = |name: &str| -> Result<Vec<u8>> { f.read(get(name)?).map_err(|x| e(x.0)) };
        let three = |name: &str| -> Result<[f32; 3]> {
            let v = f32s(&small(name)?);
            v.try_into().map_err(|_| e(format!("{name}: not 3 floats")))
        };
        let mix9 = |name: &str| -> Result<[f32; 9]> {
            let t = get(name)?;
            if t.ty != GType::F16 {
                return Err(e(format!("{name}: {} (F16 expected)", t.ty.name())));
            }
            let b = small(name)?;
            let v: Vec<f32> = b.chunks_exact(2).map(|c| cpu::half(u16::from_le_bytes([c[0], c[1]]))).collect();
            v.try_into().map_err(|_| e(format!("{name}: not 9 values")))
        };
        // the dense tensors, each at a 256-byte boundary of one allocation
        let mut names: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into(), "output.weight".into()];
        for l in 0..g.layers {
            // (the products of one input in a row: one product of them all in decode, `fused`)
            let mut p: Vec<&str> = vec!["attn_norm", "attn_q", "attn_k"];
            if g.attn[l] {
                p.extend(["indexer.attn_k", "attn_v", "attn_output", "indexer.attn_q_b", "indexer.proj"]);
                for n in ["indexer.k_norm", "indexer.q_norm"] {
                    names.push(format!("blk.{l}.{n}.weight"));
                    names.push(format!("blk.{l}.{n}.bias"));
                }
            } else {
                p.extend(["attn_gate", "ssm_alpha", "ssm_beta", "attn_v", "attn_output", "ssm_conv1d", "ssm_a", "ssm_norm"]);
                names.push(format!("blk.{l}.ssm_dt.bias"));
            }
            if g.n_ff[l] > 0 {
                p.extend(["ffn_norm", "ffn_up", "ffn_down"]);
            }
            if g.n_ff_exp[l] > 0 {
                p.extend(["ffn_norm", "ffn_pre_exp_norm", "ffn_gate_inp", "ffn_latent_down", "ffn_latent_up", "ffn_routed_norm", "ffn_up_shexp",
                          "ffn_down_shexp"]);
                names.push(format!("blk.{l}.exp_probs_b.bias"));
            }
            for n in p {
                names.push(format!("blk.{l}.{n}.weight"));
            }
        }
        let mut at = Vec::with_capacity(names.len());
        let mut total = 0usize;
        for n in &names {
            let t = get(n)?;
            // (ssm_beta right after ssm_alpha: the five products of a delta layer's input one matrix)
            if !n.ends_with("ssm_beta.weight") {
                total = total.next_multiple_of(256);
            }
            at.push(total);
            total += t.bytes as usize;
        }
        let slab = DevBuf::new(&gpu, total)?;
        let mut buf = Vec::new();
        for (n, off) in names.iter().zip(&at) {
            let t = get(n)?;
            buf.resize(t.bytes as usize, 0);
            f.read_into(t, 0, &mut buf).map_err(|x| e(x.0))?;
            slab.write(*off, &buf)?;
        }
        let view = |name: &str| -> Result<DevBuf> {
            let i = names.iter().position(|n| n == name).ok_or_else(|| e(format!("{name} not loaded")))?;
            slab.view(at[i], get(name)?.bytes as usize)
        };
        let mat = |name: &str| -> Result<Mat> {
            let t: &Tensor = get(name)?;
            let (rows, cols) = rc(t);
            if t.shape.len() < 2 || rows * cols != t.elements() as usize {
                return Err(e(format!("{name}: not a matrix ({:?})", t.shape)));
            }
            // SAFETY: arithmetic only.
            if unsafe { (k.mmvq_supported)(t.ty.code() as c_int) } == 0 {
                return Err(e(format!("{name}: {} (no product for it)", t.ty.name())));
            }
            Ok(Mat { buf: view(name)?, ty: t.ty, rows, cols })
        };
        // matrices of one type and width one after another in the slab: one matrix of their rows (None: not so)
        let fused = |parts: &[String]| -> Result<Option<Mat>> {
            let ms = parts.iter().map(|p| mat(p)).collect::<Result<Vec<Mat>>>()?;
            let first = names.iter().position(|n| n == &parts[0]).ok_or_else(|| e("fused: not loaded"))?;
            let mut end = at[first];
            for (p, m) in parts.iter().zip(&ms) {
                let i = names.iter().position(|n| n == p).ok_or_else(|| e("fused: not loaded"))?;
                if at[i] != end || m.ty != ms[0].ty || m.cols != ms[0].cols {
                    return Ok(None);
                }
                end += get(p)?.bytes as usize;
            }
            Ok(Some(Mat { buf: slab.view(at[first], end - at[first])?, ty: ms[0].ty, rows: ms.iter().map(|m| m.rows).sum(), cols: ms[0].cols }))
        };
        let vecf = |name: &str| -> Result<DevBuf> {
            let t = get(name)?;
            if t.ty != GType::F32 {
                return Err(e(format!("{name}: {} (float32 expected)", t.ty.name())));
            }
            view(name)
        };
        let mut layers = Vec::with_capacity(g.layers);
        let mut host_bytes = 0usize;
        for l in 0..g.layers {
            let n = |p: &str| format!("blk.{l}.{p}.weight");
            let b = |p: &str| format!("blk.{l}.{p}.bias");
            let hc_attn = Hc { read: three(&n("hc_attn_read"))?, write: three(&n("hc_attn_write"))?, mix: mix9(&n("hc_attn_mix"))? };
            let mix = if g.attn[l] {
                Mix::Mqa(Box::new(Mqa {
                    q: mat(&n("attn_q"))?,
                    k: mat(&n("attn_k"))?,
                    v: mat(&n("attn_v"))?,
                    idx_k: mat(&n("indexer.attn_k"))?,
                    idx_k_norm: (vecf(&n("indexer.k_norm"))?, vecf(&b("indexer.k_norm"))?),
                    idx_q_norm: (vecf(&n("indexer.q_norm"))?, vecf(&b("indexer.q_norm"))?),
                    idx_q_b: mat(&n("indexer.attn_q_b"))?,
                    idx_proj: mat(&n("indexer.proj"))?,
                    kik: fused(&[n("attn_k"), n("indexer.attn_k")])?,
                }))
            } else {
                Mix::Gdp(Box::new(Gdp {
                    q: mat(&n("attn_q"))?,
                    k: mat(&n("attn_k"))?,
                    v: mat(&n("attn_v"))?,
                    gate: mat(&n("attn_gate"))?,
                    alpha: mat(&n("ssm_alpha"))?,
                    beta: mat(&n("ssm_beta"))?,
                    conv: vecf(&n("ssm_conv1d"))?,
                    a: vecf(&n("ssm_a"))?,
                    dt_b: vecf(&b("ssm_dt"))?,
                    norm: vecf(&n("ssm_norm"))?,
                    qk: fused(&[n("attn_q"), n("attn_k")])?,
                    gab: fused(&[n("attn_gate"), n("ssm_alpha"), n("ssm_beta")])?,
                }))
            };
            let has_ffn = g.n_ff[l] > 0 || g.n_ff_exp[l] > 0;
            let hc_ffn = if has_ffn {
                Hc { read: three(&n("hc_ffn_read"))?, write: three(&n("hc_ffn_write"))?, mix: mix9(&n("hc_ffn_mix"))? }
            } else {
                Hc::default()
            };
            let ffn = if g.n_ff_exp[l] > 0 {
                let (tu, td) = (get(&n("ffn_up_exps"))?, get(&n("ffn_down_exps"))?);
                let (ut, dt) = (tu.ty.code() as i32, td.ty.code() as i32);
                if ut != cpu::Q3_K && ut != cpu::Q4_K || dt != cpu::Q3_K && dt != cpu::Q4_K {
                    return Err(e(format!("layer {l}: experts of {} / {} (Q3_K or Q4_K here)", tu.ty.name(), td.ty.name())));
                }
                let mut up = HostBuf::new(&gpu, tu.bytes as usize)?;
                let mut down = HostBuf::new(&gpu, td.bytes as usize)?;
                f.read_into(tu, 0, up.as_mut_slice()).map_err(|x| e(x.0))?;
                f.read_into(td, 0, down.as_mut_slice()).map_err(|x| e(x.0))?;
                host_bytes += (tu.bytes + td.bytes) as usize;
                let iq2 = match &iq2f {
                    Some(gf) => {
                        let tn = |w: &str| gf.tensor(&n(w)).ok_or_else(|| e(format!("the IQ2 file: {} missing", n(w))));
                        let (iu, id) = (tn("ffn_up_exps")?, tn("ffn_down_exps")?);
                        let (iut, idt) = (iu.ty.code() as i32, id.ty.code() as i32);
                        if !iq2::supports(iut) || !iq2::supports(idt) || iu.bytes as usize % g.experts != 0 || id.bytes as usize % g.experts != 0 {
                            return Err(e(format!("layer {l}: IQ2 experts of {} / {}", iu.ty.name(), id.ty.name())));
                        }
                        let mut hu = HostBuf::new(&gpu, iu.bytes as usize)?;
                        let mut hd = HostBuf::new(&gpu, id.bytes as usize)?;
                        gf.read_into(iu, 0, hu.as_mut_slice()).map_err(|x| e(x.0))?;
                        gf.read_into(id, 0, hd.as_mut_slice()).map_err(|x| e(x.0))?;
                        Some(Iq2Exp { up_bytes: iu.bytes as usize / g.experts, down_bytes: id.bytes as usize / g.experts, up: hu, down: hd, up_ty: iut, down_ty: idt })
                    }
                    None => None,
                };
                let up_dev = up.device_view(0, up.len)?.ptr() as u64;
                let down_dev = down.device_view(0, down.len)?.ptr() as u64;
                Ffn::Moe(Box::new(Moe {
                    moe_read: three(&n("hc_moe_read"))?,
                    pre_norm: vecf(&n("ffn_pre_exp_norm"))?,
                    gate_inp: vecf(&n("ffn_gate_inp"))?,
                    bias: vecf(&b("exp_probs_b"))?,
                    latent_down: mat(&n("ffn_latent_down"))?,
                    latent_up: mat(&n("ffn_latent_up"))?,
                    routed_norm: vecf(&n("ffn_routed_norm"))?,
                    up_sh: mat(&n("ffn_up_shexp"))?,
                    down_sh: mat(&n("ffn_down_shexp"))?,
                    up_bytes: tu.bytes as usize / g.experts,
                    down_bytes: td.bytes as usize / g.experts,
                    up,
                    down,
                    up_ty: ut,
                    down_ty: dt,
                    iq2,
                    up_dev,
                    down_dev,
                }))
            } else if g.n_ff[l] > 0 {
                Ffn::Dense { up: mat(&n("ffn_up"))?, down: mat(&n("ffn_down"))? }
            } else {
                Ffn::None
            };
            layers.push(Layer {
                attn_norm: vecf(&n("attn_norm"))?,
                hc_attn,
                out: mat(&n("attn_output"))?,
                mix,
                ffn_norm: if has_ffn { Some(vecf(&n("ffn_norm"))?) } else { None },
                hc_ffn,
                ffn,
            });
            if l % 8 == 7 {
                log(format!("nemochonk: {} layers read ({:.1} GiB of experts pinned, {:.0} s)", l + 1, host_bytes as f64 / (1u64 << 30) as f64,
                            t0.elapsed().as_secs_f64()));
            }
        }
        let embd_t = get("token_embd.weight")?;
        let embd = Mat { buf: view("token_embd.weight")?, ty: embd_t.ty, rows: g.vocab, cols: g.n_embd };
        let out = mat("output.weight")?;
        let out_norm = vecf("output_norm.weight")?;
        let head_read = three("hc_head_read.weight")?;
        // the MTP block (NS_NC_MTP): its experts layer g.layers of the cache's keys
        let mtp = match std::env::var("NS_NC_MTP").ok().filter(|v| !v.is_empty()) {
            Some(p) => {
                let m = mtp::Mtp::load(std::path::Path::new(&p), &gpu, k, &g, log)?;
                host_bytes += m.host_bytes;
                if let Ffn::Moe(mm) = &m.ly.ffn {
                    g.n_ff_exp.push(mm.up_bytes / (g.latent / 256 * 110));
                }
                Some(m)
            }
            None => None,
        };
        let key_layers = g.layers + mtp.is_some() as usize;
        let df = match std::env::var("NS_NC_DFLASH").ok().filter(|v| !v.is_empty()) {
            Some(p) => Some(dflash::Df::load(std::path::Path::new(&p), &gpu, k, &g, log)?),
            None => None,
        };
        // SAFETY: the GPU's handle.
        ffi::check(unsafe { (k.mmq_reserve)(gpu.raw()) }, "the prompt products' room")?;
        // a prompt's passes: NS_NC_CHUNK rows (4096) in an arena borrowed from the expert cache's tail; passes of up to
        // NS_NC_RESIDENT_ROWS (256: decode, short prompts) in the arena's own buffer
        let mut chunk = env_usize("NS_NC_CHUNK").unwrap_or(4096).clamp(16, 8192);
        let resident = env_usize("NS_NC_RESIDENT_ROWS").unwrap_or(256).clamp(16, chunk);
        // the arena: a pass's rows (the streams, the reads, the delta products' or attention's rows, the experts'
        // entries), a half matrix for the prompt products, the indexer's scores, the logits of 64 rows
        let ne = g.n_embd;
        let fmax = g.n_ff.iter().copied().max().unwrap_or(0);
        let fexp = g.n_ff_exp.iter().copied().max().unwrap_or(0);
        let gdp_ch = g.gh * (g.gk + 3 * g.gk + 3 * g.gv);
        let per_row = 4 * (3 * ne + 3 * ne + 2 * gdp_ch + 8 * g.gh * g.gv + 2 * fmax.max(fexp) + g.heads * g.head * 2 + g.experts + 2 * g.latent)
            + g.used * (4 * fexp + fexp + 8 * g.latent + 64)
            + 2 * fmax.max(fexp);
        let wmax = names.iter().filter_map(|n| f.tensor(n)).filter(|t| t.name != "token_embd.weight" && t.name != "output.weight")
                        .map(|t| t.elements() as usize).max().unwrap_or(0);
        // (the prompt attention's products and the experts' grouped products take what is left: 384 MiB)
        let arena_of = |c: usize| c * per_row + 2 * wmax + (64 << 20) + 4 * 64 * g.vocab + (96 << 20) + (384 << 20);
        let arena_bytes = arena_of(resident);
        let arena_fixed = arena_of(0);
        let arena_home = DevBuf::new(&gpu, arena_bytes)?;
        let arena = Arena::on(arena_home.view(0, arena_bytes)?);
        let io_meta = (chunk * g.used * 4).next_multiple_of(256);
        let io_half = (io_meta + chunk * g.used * 24 + chunk * g.used * 8 + 256).next_multiple_of(4096);
        let mut io = HostBuf::new(&gpu, 2 * io_half)?;
        let io_dev = io.device_view(0, 2 * io_half)?.ptr() as u64;
        // the host's experts: 8 rows' int8 latent and scales, then up to 8 x used rows of latent floats and their places
        let cio_half = (8 * g.latent + 8 * g.latent / 256 * 4 + 8 * g.used * g.latent * 4 + 8 * g.used * 4 + 4096).next_multiple_of(4096);
        let mut cio = HostBuf::new(&gpu, 2 * cio_half)?;
        let cio_dev = cio.device_view(0, 2 * cio_half)?.ptr() as u64;
        #[cfg(target_arch = "x86_64")]
        let cpu_default = if cpu::x86::available() { 8 } else { 0 };
        #[cfg(not(target_arch = "x86_64"))]
        let cpu_default = 0;
        let cpu_threads = env_usize("NS_NC_CPU").unwrap_or(cpu_default);
        let cpu = (cpu_threads > 0).then(|| pool::Pool::new(cpu_threads));
        if let Some(p) = &cpu {
            #[cfg(target_arch = "x86_64")]
            let simd = if cpu::x86::available() { "AVX-512 VNNI" } else { "scalar" };
            #[cfg(not(target_arch = "x86_64"))]
            let simd = "scalar";
            log(format!("nemochonk: decode multiplies the experts not on the card on {} host threads ({simd})", p.threads()));
        }
        let gaps = Gaps::new(&gpu)?;
        let mut pio = HostBuf::new(&gpu, 8192)?;
        let pio_dev = pio.device_view(0, 8192)?.ptr() as u64;
        let reserve = env_usize("NS_NC_RESERVE_MIB").unwrap_or(600) << 20;
        let na = g.attn.iter().filter(|a| **a).count();
        let per_token = na * (2 * g.head + g.idx_dim) * 2;
        let fixed = (g.layers - na) * (3 * gdp_ch + g.gh * g.gv * g.gk) * 4;
        // the expert cache: what is free less a context of NS_NC_CACHE_CTX tokens (or the sessions asked for) and the reserve
        let (ub, db) = layers.iter().find_map(|ly| match &ly.ffn { Ffn::Moe(m) => Some((m.up_bytes, m.down_bytes)), _ => None }).unwrap_or((0, 0));
        let down_at = ub.next_multiple_of(256);
        let slot_bytes = (down_at + db).next_multiple_of(256);
        let free0 = gpu.free_or_guess()? as usize;
        // a session's own rows on the card: NS_NC_KV_VRAM (CTX_ROWS) at most; a longer context goes to host memory
        let kv_vram = env_usize("NS_NC_KV_VRAM").unwrap_or(CTX_ROWS).max(4096);
        let ctx_room = if o.kv.0 != usize::MAX && o.kv.0 > 0 { o.kv.0.min(kv_vram) } else { env_usize("NS_NC_CACHE_CTX").unwrap_or(CTX_ROWS) };
        let want = match env_usize("NS_NC_CACHE_MIB") {
            Some(m) => m << 20,
            None => free0.saturating_sub(reserve + fixed + ctx_room * per_token + (256 << 20)),
        };
        let nslots = if slot_bytes > 0 { (want / slot_bytes).min(g.experts * key_layers) } else { 0 };
        // the borrowed tail: what the cache holds beyond three layers' experts
        let mut borrow_bytes = if chunk > resident { arena_of(chunk).next_multiple_of(4096) } else { 0 };
        if borrow_bytes > 0 && (nslots * slot_bytes).saturating_sub(borrow_bytes) < 3 * g.experts * slot_bytes {
            log(format!("nemochonk: the expert cache cannot lend a pass of {chunk} rows: prompts go {resident} rows a pass"));
            borrow_bytes = 0;
            chunk = resident;
        }
        if borrow_bytes > 0 {
            log(format!("nemochonk: prompts of more than {resident} rows borrow {} MiB of the expert cache for passes of {chunk}", borrow_bytes >> 20));
        }
        let cache = if nslots >= g.experts {
            let slots = DevBuf::new(&gpu, nslots * slot_bytes)?;
            Some(Cache { slots, slot_bytes, down_at, n: nslots, map: vec![-1; key_layers * g.experts], owner: vec![-1; nslots], stamp: vec![0; nslots], clock: 0,
                         hits: 0, swapped: 0, direct: 0, prefetched: 0, ahead: Vec::new(), lent: 0, kv_lent: 0, pend: vec![0; nslots], awaited: 0 })
        } else {
            log(format!("nemochonk: no expert cache ({} slots of {} MiB room)", nslots, want >> 20));
            None
        };
        let free = gpu.free_or_guess()? as usize;
        let fit = free.saturating_sub(reserve + fixed) / per_token;
        log(format!("nemochonk: {} layers of {}, {:.2} GiB of dense weights on {}, {:.1} GiB of experts in pinned host memory, arena {} MiB, \
                     {nslots} experts cached on the card ({:.2} GiB), room for {fit} tokens of cache ({} B a token) ({:.0} s)",
                    g.layers, ne, total as f64 / (1u64 << 30) as f64, gpu.name, host_bytes as f64 / (1u64 << 30) as f64, arena_bytes >> 20,
                    (nslots * slot_bytes) as f64 / (1u64 << 30) as f64, per_token, t0.elapsed().as_secs_f64()));
        let want = o.kv.0;
        if want != usize::MAX && want > fit {
            log(format!("nemochonk: the sessions asked for {want} tokens, the card holds {fit}"));
        }
        let g_embd = g.n_embd;
        let g_idx_top = g.idx_top;
        let split: Option<(f64, f64)> = std::env::var("NS_NC_SPLIT").ok().or_else(|| Some("250,120".into())).and_then(|v| {
            let (a, b) = v.split_once(',')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        });
        // the host's experts also uploaded for later passes, a layer: none with the drafts (their verify passes' split
        // uploads keep the cache fresh: 0 matched or beat 1 on the whole gate), else 2 (plain: 2 vs 1 m750 +5 %, chat1
        // -1.4 %; 4 slower - the uploads slow the card's own work)
        let cpu_upload = env_usize("NS_NC_CPU_UPLOAD").unwrap_or(if mtp.is_some() && split.is_some() { 0 } else { 2 });
        Ok(Nc { g, gpu, k, _slab: slab, embd, layers, head_read, out_norm, out, arena, arena_home, borrow_bytes, resident, arena_row: per_row, arena_fixed, chunk, work: Mutex::new(()), load_s: t0.elapsed().as_secs_f64(),
                load_bytes: (total + host_bytes) as u64, fit, cache: Mutex::new(cache), prof: Prof::new(), silo, io: Mutex::new(io), io_dev, io_half, io_meta,
                prompt_moe_rows: match std::env::var("NS_NC_PROMPT_MOE").ok().as_deref() { Some("0") => usize::MAX, Some(v) => v.trim().parse().unwrap_or(64), None => 64 },
                prefetch_rows: env_usize("NS_NC_PREFETCH_ROWS").unwrap_or(256),
                copy_batch: match nextcuda_core::api()?.symbol("ns_stream_copy_batch") {
                    p if p.is_null() || std::env::var("NS_NC_COPY_BATCH").is_ok_and(|v| v == "0") => None,
                    // SAFETY: ns.h's declaration of ns_stream_copy_batch is CopyBatch.
                    p => Some(unsafe { std::mem::transmute::<*mut std::ffi::c_void, CopyBatch>(p) }),
                },
                att_gemm: std::env::var("NS_NC_ATT_GEMM").map_or(true, |v| v != "0"),
                fuse: std::env::var("NS_NC_FUSE").map_or(true, |v| v != "0"),
                predict_k: env_usize("NS_NC_PREDICT").unwrap_or(0).min(32), pio: Mutex::new(pio), pio_dev,
                trace: std::env::var("NS_NC_TRACE").ok().and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new),
                cpu, cpu_upload, cio: Mutex::new(cio), cio_dev, cio_half,
                cpu_mid: Mutex::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())),
                vision: match f.paths.first().and_then(|p| vision::path_of(p)) {
                    // NS_NC_VISION: the projector (opt-in; the card names it)
                    Some(vp) => {
                        let v = vision::Vision::open(&vp, g_embd)?;
                        log(format!("nemochonk vision: {} ({} blocks of {}, rows of {}; the tower's weights read when a picture comes)", vp.display(),
                                    v.cfg.layers, v.cfg.dim, v.cfg.out));
                        Some(v)
                    }
                    None => None,
                },
                pred_last: Mutex::new((usize::MAX, Vec::new(), Vec::new(), [0; 4])), predict_up: env_usize("NS_NC_PREDICT_UP").unwrap_or(8),
                draft_stats: Mutex::new((0, 0, 0, [0; 8], [0; 8])), df, draft_mtp: std::env::var("NS_NC_DRAFT").is_ok_and(|v| v == "mtp"),
                mtp, mtp_stats: Mutex::new(Default::default()), mtp_measure: env_usize("NS_NC_MTP_MEASURE").unwrap_or(0),
                mtp_drafts: env_usize("NS_NC_MTP_DRAFTS").unwrap_or(1).min(7),
                mtp_vocab: env_usize("NS_NC_MTP_VOCAB").unwrap_or(65536).max(1024),
                mtp_tau: std::env::var("NS_NC_MTP_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
                split,
                cpu_wake: std::env::var("NS_NC_CPU_WAKE").map_or(true, |v| v != "0"),
                times: Times { on: std::env::var("NS_NC_TIMES").is_ok_and(|v| v != "0"), acc: Mutex::new((0.0, 0.0, 0.0, 0)), hits: 0.into(), miss: 0.into() },
                gaps,
                cpu_group: std::env::var("NS_NC_CPU_GROUP").is_ok_and(|v| v == "1"),
                router_f16: std::env::var("NS_NC_ROUTER").is_ok_and(|v| v == "f16"),
                router_h: Mutex::new(Vec::new()),
                route_trace: std::env::var("NS_NC_ROUTE_TRACE").ok().and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok())
                    .map(|f| RouteTrace { f: Mutex::new(std::io::BufWriter::new(f)), pass: Default::default(), pos: Default::default() }),
                kv_vram, kvm: Mutex::new(None), ring_dec: env_usize("NS_NC_KV_RING").unwrap_or(65536),
                ring_max: env_usize("NS_NC_KV_RING_MAX").unwrap_or(usize::MAX).max(512),
                sparse_at: env_usize("NS_NC_SPARSE_AT").unwrap_or(32768).max(g_idx_top),
                topk_big: env_usize("NS_NC_TOPK_BIG").unwrap_or(32768).max(g_idx_top),
            })
    }

    fn raw(&self) -> *mut std::ffi::c_void {
        self.gpu.raw()
    }

    /// y [t][w.rows] = x [t][w.cols] . W^T; x's forms kept in `xq` for the next product that reads it. Decode rows
    /// (up to 8): the Q8_1 products; more: the tile products where the type has them, else the matrix to half and
    /// cuBLAS
    fn mm(&self, w: &Mat, x: &DevBuf, xq: &mut XQ, t: usize, y: &DevBuf) -> Result<()> {
        let (k, a) = (self.k, &self.arena);
        let ty = w.ty.code() as c_int;
        let (n, kk) = (w.rows as i64, w.cols as i64);
        if t <= 8 {
            let found = xq.iter().find(|(l, _)| *l == -1).map(|(_, b)| b.view(0, b.len)).transpose()?;
            let qb = match found {
                Some(b) => b,
                None => {
                    // SAFETY: arithmetic only; then x [t][cols] -> its Q8_1 rows.
                    let qb = a.bytes(unsafe { (k.q8_1_bytes)(kk, t as i64) })?;
                    ffi::check(unsafe { (k.quantize)(self.raw(), x.fp(), t as i64, kk, qb.ptr()) }, "quantize")?;
                    xq.push((-1, qb.view(0, qb.len)?));
                    qb
                }
            };
            // SAFETY: the matrix's blocks, x's Q8_1 rows, y [t][rows]. (Several rows - a verify pass - with the k-split one
            // row takes: each row the same bits as in a one-token pass.)
            return ffi::check(unsafe { if t == 1 { (k.mmvq)(self.raw(), ty, w.buf.ptr(), qb.ptr(), y.fp(), kk, n, 1) } else {
                (k.mmvq_one)(self.raw(), ty, w.buf.ptr(), qb.ptr(), y.fp(), kk, n, t as i64) } }, "mmvq");
        }
        // (Q3_K by the half expansion: its int8 tiles move the scores - KL 0.053 on an A5000 - for no speed; NS_NC_Q3K_TILES=1)
        // SAFETY: arithmetic only.
        if (ty != cpu::Q3_K || q3k_tiles()) && unsafe { (k.mmq_supported)(ty) } != 0 && kk % 256 == 0 {
            // SAFETY: arithmetic only.
            let layout = unsafe { (k.mmq_layout)(ty) };
            let found = xq.iter().find(|(l, _)| *l == layout).map(|(_, b)| b.view(0, b.len)).transpose()?;
            let qb = match found {
                Some(b) => b,
                None => {
                    // SAFETY: arithmetic only; then x [t][cols] -> the tile products' layout for this type.
                    let qb = a.bytes(unsafe { (k.mmq_q8_bytes)(kk, t as i64) })?;
                    ffi::check(unsafe { (k.mmq_quantize)(self.raw(), ty, x.fp(), t as i64, kk, qb.ptr()) }, "mmq quantize")?;
                    xq.push((layout, qb.view(0, qb.len)?));
                    qb
                }
            };
            // SAFETY: the matrix's blocks, x quantized for it, y [t][rows].
            return ffi::check(unsafe { (k.mmq)(self.raw(), ty, w.buf.ptr(), n, kk, qb.ptr(), t as i64, y.fp()) }, "mmq");
        }
        let found = xq.iter().find(|(l, _)| *l == -2).map(|(_, b)| b.view(0, b.len)).transpose()?;
        let xh = match found {
            Some(b) => b,
            None => {
                let xh = a.bytes(t * kk as usize * 2)?;
                // SAFETY: t x cols floats into as many halves.
                ffi::check(unsafe { (k.to_half)(self.raw(), x.fp(), xh.ptr(), t as i64 * kk) }, "to half")?;
                xq.push((-2, xh.view(0, xh.len)?));
                xh
            }
        };
        let mark = a.mark();
        let wh = a.bytes(w.rows * w.cols * 2)?;
        // SAFETY: the matrix's rows x cols values into as many halves; then y [t][rows] = x . W^T.
        ffi::check(unsafe { (k.dequant_f16)(self.raw(), ty, w.buf.ptr(), n * kk, wh.ptr()) }, "dequant")?;
        ffi::check(unsafe { (k.gemm_f16)(self.raw(), wh.ptr(), xh.ptr(), y.fp(), t as i64, n, kk) }, "gemm")?;
        a.rewind(mark);
        Ok(())
    }

    /// The experts' int8 products (nc.h ns_llm_nemochonk_xmv): the silo's when it takes them, the same bits
    #[allow(clippy::too_many_arguments)]
    unsafe fn xmv(&self, ty: i32, w: *const std::ffi::c_void, tiles: *const i32, ntiles: usize, tile_max: i64, arow: *const i32, q: *const i8, d: *const f32,
                  y: *mut f32, rows: usize, cols: usize) -> Result<()> {
        // SAFETY: the caller's buffers as nc.h describes them.
        unsafe {
            if let Some(sl) = self.silo.filter(|sl| (sl.xmv_supported)(ty, cols as i64) != 0) {
                return ffi::check((sl.xmv)(self.raw(), ty, w, tiles, ntiles as i64, tile_max, arow, q, d, y, rows as i64, cols as i64), "expert product (silo)");
            }
            ffi::check((self.k.xmv)(self.raw(), ty, w, tiles, ntiles as i64, arow, q, d, y, rows as i64, cols as i64), "expert product")
        }
    }

    fn rms(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, c: usize) -> Result<()> {
        self.rms_eps(x, w, y, rows, c, self.g.eps)
    }

    fn rms_eps(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, c: usize, eps: f32) -> Result<()> {
        // SAFETY: x and y [rows][c], w c floats.
        ffi::check(unsafe { (self.k.rms_norm)(self.raw(), x.fp(), w.fp(), y.fp(), rows as i64, c as i64, eps) }, "rms norm")
    }

    fn hc_read(&self, x: &DevBuf, w: &[f32; 3], norm: &DevBuf, y: &DevBuf, t: usize) -> Result<()> {
        // SAFETY: x [t][C][3], y [t][C], norm C floats.
        ffi::check(unsafe { (self.k.hc_read)(self.raw(), x.fp(), w[0], w[1], w[2], norm.fp(), y.fp(), t as i64, self.g.n_embd as i64, self.g.eps) }, "hc read")
    }

    fn hc_write(&self, x: &DevBuf, h: &Hc, u: &DevBuf, t: usize) -> Result<()> {
        // SAFETY: x [t][C][3], u [t][C]; the mix 9 floats on the host.
        ffi::check(unsafe { (self.k.hc_write)(self.raw(), x.fp(), h.mix.as_ptr(), h.write[0], h.write[1], h.write[2], u.fp(), t as i64, self.g.n_embd as i64) },
                   "hc write")
    }

    /// Token rows [t][n_embd] in the arena
    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let pictures = tokens.iter().any(|&x| vision::is_image(x));
        // a picture's positions: their token rows first (its [IMG_END] the model's own), then written over
        let toks: Vec<u32> = if pictures { tokens.iter().map(|&x| self.token_of(x)).collect::<Result<_>>()? } else { tokens.to_vec() };
        if let Some(bad) = toks.iter().find(|x| **x as usize >= g.vocab) {
            return Err(e(format!("token {bad} past the vocabulary ({})", g.vocab)));
        }
        let t = tokens.len();
        let ids = a.bytes(t * 4)?;
        ids.write(0, &i32_bytes(&toks.iter().map(|x| *x as i32).collect::<Vec<_>>()))?;
        let x = a.f32(t * g.n_embd)?;
        let row_bytes = self.embd.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as i64;
        // SAFETY: the table [vocab][n_embd] in its blocks, t token ids on the GPU, x [t][n_embd].
        ffi::check(unsafe { (k.embed)(self.raw(), self.embd.ty.code() as c_int, self.embd.buf.ptr(), row_bytes, ids.ptr().cast(), t as i64, g.n_embd as i64, x.fp()) },
                   "token rows")?;
        if pictures {
            self.image_spans(tokens, &x)?;
        }
        Ok(x)
    }

    /// One forward pass of `tokens` at the session's position: the last `n_out` rows' logits
    fn pass(&self, s: &mut NSession, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        match self.pass_out(s, tokens, n_out, false, tap)? {
            NcOut::Logits(v) => Ok(v),
            NcOut::Ids(_) => unreachable!(),
        }
    }

    /// One forward pass of `tokens` at the session's position: either full logits or GPU argmax IDs when `greedy` is true
    fn pass_out(&self, s: &mut NSession, tokens: &[u32], n_out: usize, greedy: bool, tap: Tap) -> Result<NcOut> {
        let _w = self.work.lock().unwrap();
        // a picture's rows made before the pass takes the arena (the tower runs in it)
        if tokens.iter().any(|&x| vision::is_image(x)) {
            self.images_ready(tokens)?;
        }
        let t = tokens.len();
        if s.max_ctx > s.own && (s.long || s.pos + t > s.own) {
            // a long context: a prompt in passes the cache has room for beside the mirror
            self.go_long(s)?;
            let r = self.long_rows(s, t);
            if r < t {
                let mut out = if greedy { NcOut::Ids(Vec::new()) } else { NcOut::Logits(Vec::new()) };
                let mut at = 0;
                while at < t {
                    let c = r.min(t - at);
                    let last = at + c == t;
                    if last && n_out > c {
                        return Err(e(format!("a long context's pass of {t} rows in parts of {r}: {n_out} rows' logits asked for")));
                    }
                    out = self.pass_one(s, &tokens[at..at + c], if last { n_out } else { 1 }, greedy && last, tap)?;
                    at += c;
                }
                return Ok(out);
            }
        }
        self.pass_one(s, tokens, n_out, greedy, tap)
    }

    fn pass_one(&self, s: &mut NSession, tokens: &[u32], n_out: usize, greedy: bool, tap: Tap) -> Result<NcOut> {
        if s.long {
            if let Err(x) = self.long_ready(s, tokens.len()) {
                s.view = None;
                return Err(x);
            }
        }
        let big = tokens.len() > self.resident && self.borrow_bytes > 0;
        if big {
            // what this pass's rows take (the rest of the cache keeps its experts)
            self.borrow((tokens.len() * self.arena_row + self.arena_fixed).next_multiple_of(4096).min(self.borrow_bytes))?;
        }
        let r = self.pass_on(s, tokens, n_out, greedy, tap);
        if big {
            // (the pass's last read synced the stream: nothing uses the borrowed slots now)
            if r.is_err() {
                self.gpu.sync()?;
            }
            self.give_back()?;
        }
        if s.long {
            if r.is_ok() {
                self.long_done(s);
            } else {
                // (the ring may hold rows past the position now)
                s.view = None;
                self.drop_mirror(Some(s.id))?;
            }
        }
        r
    }

    /// The cache's last slots (the borrowed bytes) under the arena: their experts dropped
    fn borrow(&self, bytes: usize) -> Result<()> {
        // the host's copies still in flight end before the stream uses their slots as the arena
        self.await_pending()?;
        let mut guard = self.cache.lock().unwrap();
        let Some(c) = guard.as_mut() else { return Ok(()) };
        let total = (c.n - c.kv_lent) * c.slot_bytes;
        let start = (total - bytes) / c.slot_bytes * c.slot_bytes;
        let first = start / c.slot_bytes;
        // (every earlier copy into the cache is awaited by the pass that asked for it, and that pass synced)
        for j in first..c.n - c.kv_lent {
            if c.owner[j] >= 0 {
                c.map[c.owner[j] as usize] = -1;
                c.owner[j] = -1;
            }
            c.stamp[j] = u64::MAX;
        }
        c.lent = c.n - c.kv_lent - first;
        self.arena.set(c.slots.view(start, total - start)?);
        Ok(())
    }

    /// The arena back on its own buffer, the lent slots free
    fn give_back(&self) -> Result<()> {
        self.arena.set(self.arena_home.view(0, self.arena_home.len)?);
        let mut guard = self.cache.lock().unwrap();
        let Some(c) = guard.as_mut() else { return Ok(()) };
        for j in c.n - c.kv_lent - c.lent..c.n - c.kv_lent {
            c.stamp[j] = 0;
        }
        c.lent = 0;
        Ok(())
    }

    fn pass_on(&self, s: &mut NSession, tokens: &[u32], n_out: usize, greedy: bool, tap: Tap) -> Result<NcOut> {
        let t = tokens.len();
        if t == 0 {
            return Ok(if greedy { NcOut::Ids(Vec::new()) } else { NcOut::Logits(Vec::new()) });
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("the session's context is full ({} + {t} tokens of {})", s.pos, s.max_ctx)));
        }
        let n_out = n_out.clamp(1, t);
        let t_pass = Instant::now();
        if let Some(rt) = &self.route_trace {
            rt.pass.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            rt.pos.store(s.pos as u32, std::sync::atomic::Ordering::Relaxed);
        }
        if (2..=8).contains(&t) && s.snaps.as_ref().is_none_or(|v| v.len() < t - 1) {
            // a verify pass's snapshots: the delta layers' conv rows and states, for 7 rows
            let mut v = Vec::new();
            for _ in 0..7 {
                let mut row = Vec::new();
                for st in &s.st {
                    if let LState::Gdp { conv, s: state } = st {
                        row.push(DevBuf::new(&self.gpu, conv.len)?);
                        row.push(DevBuf::new(&self.gpu, state.len)?);
                    }
                }
                v.push(row);
            }
            s.snaps = Some(v);
        }
        self.arena.reset();
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let ne = g.n_embd;
        let gaps = self.gaps.as_ref().filter(|_| t <= 8);
        if let Some(gp) = gaps {
            gp.begin(&self.gpu)?;
        }
        let e0 = self.embed(tokens)?;
        let x = a.f32(t * ne * 3)?;
        // SAFETY: e0 [t][C] into the three streams x [t][C][3].
        ffi::check(unsafe { (k.hc_init)(self.raw(), e0.fp(), x.fp(), t as i64, ne as i64) }, "hc init")?;
        // with the drafter: fc's sums of its taps, a row a token
        let df_acc = if s.df.is_some() {
            let b = a.f32(t * ne)?;
            b.fill(0)?;
            Some(b)
        } else {
            None
        };
        let mark = a.mark();
        for (l, ly) in self.layers.iter().enumerate() {
            a.rewind(mark);
            let h = a.f32(t * ne)?;
            self.hc_read(&x, &ly.hc_attn.read, &ly.attn_norm, &h, t)?;
            tap(&format!("attn_norm-{l}"), &h)?;
            // the routed input is read before the mixer writes the streams
            self.prof.mark(&self.gpu, "start");
            let routed = match &ly.ffn {
                Ffn::Moe(m) => {
                    let r = a.f32(t * ne)?;
                    self.hc_read(&x, &m.moe_read, &m.pre_norm, &r, t)?;
                    Some(self.moe_route(l, m, &r, t, tap)?)
                }
                _ => None,
            };
            let u = a.f32(t * ne)?;
            self.prof.mark(&self.gpu, "reads");
            match &ly.mix {
                Mix::Gdp(d) => self.gdp(l, d, &ly.out, &h, s, t, &u)?,
                Mix::Mqa(m) => self.mqa(l, m, &ly.out, &h, s, t, &u)?,
            }
            tap(&format!("attn_output-{l}"), &u)?;
            self.prof.mark(&self.gpu, if matches!(ly.mix, Mix::Gdp(_)) { "gdp" } else { "mqa" });
            self.hc_write(&x, &ly.hc_attn, &u, t)?;
            if let Some(fnorm) = &ly.ffn_norm {
                let fx = a.f32(t * ne)?;
                self.hc_read(&x, &ly.hc_ffn.read, fnorm, &fx, t)?;
                let y = a.f32(t * ne)?;
                match &ly.ffn {
                    Ffn::Dense { up, down } => {
                        self.prof.mark(&self.gpu, "writes+reads");
                        let hh = a.f32(t * up.rows)?;
                        self.mm(up, &fx, &mut Vec::new(), t, &hh)?;
                        // SAFETY: t x n_ff floats in place.
                        ffi::check(unsafe { (k.act)(self.raw(), hh.fp(), (t * up.rows) as i64) }, "act")?;
                        self.mm(down, &hh, &mut Vec::new(), t, &y)?;
                    }
                    Ffn::Moe(m) => {
                        self.prof.mark(&self.gpu, "writes+reads");
                        self.shared(m, &fx, t, &y)?;
                        self.prof.mark(&self.gpu, "shared");
                        if t <= 8 && self.cpu.is_some() {
                            self.moe_experts_cpu(l, m, routed.as_ref().unwrap(), t, &y)?;
                            if let Some(gp) = gaps {
                                gp.begin(&self.gpu)?;
                            }
                        } else {
                            self.moe_experts(l, m, routed.as_ref().unwrap(), t, &y)?
                        }
                    }
                    Ffn::None => unreachable!(),
                }
                if !matches!(ly.ffn, Ffn::Moe(_)) {
                    self.prof.mark(&self.gpu, "dense ffn");
                }
                self.hc_write(&x, &ly.hc_ffn, &y, t)?;
            }
            tap(&format!("l_out-{l}"), &x)?;
            if let Some(acc) = &df_acc {
                self.df_tap(l, &x, t, acc)?;
            }
        }
        a.rewind(mark);
        s.pos += t;
        s.last_rows = t;
        if let Some(acc) = &df_acc {
            let p0 = s.pos - t;
            self.df_after(s, acc, t, p0)?;
        }
        self.prof.mark(&self.gpu, "writes");
        // the last n_out rows through the head read and the head, 64 rows a product (with the MTP block: every row's
        // head read, its rows' input)
        let hn = if s.mtp.is_some() {
            let all = a.f32(t * ne)?;
            self.hc_read(&x, &self.head_read, &self.out_norm, &all, t)?;
            let p0 = s.pos - t;
            self.mtp_after(s, tokens, &all, p0)?;
            all.view((t - n_out) * ne * 4, n_out * ne * 4)?
        } else {
            let xl = x.view((t - n_out) * ne * 3 * 4, n_out * ne * 3 * 4)?;
            let hn = a.f32(n_out * ne)?;
            self.hc_read(&xl, &self.head_read, &self.out_norm, &hn, n_out)?;
            hn
        };
        tap("result_norm", &hn)?;
        let mut out_logits = if greedy { Vec::new() } else { Vec::with_capacity(n_out) };
        let mut out_ids = if greedy { Vec::with_capacity(n_out) } else { Vec::new() };
        let mut r = 0;
        while r < n_out {
            let m = 64.min(n_out - r);
            let mk = a.mark();
            let logits = a.f32(m * g.vocab)?;
            self.mm(&self.out, &hn.view(r * ne * 4, m * ne * 4)?, &mut Vec::new(), m, &logits)?;
            if r + m == n_out {
                tap("result_output", &logits.view((m - 1) * g.vocab * 4, g.vocab * 4)?)?;
            }
            if greedy {
                let ids = a.bytes(m * 4)?;
                // SAFETY: logits [m][vocab] -> ids [m] int32 argmax (tie-breaking to lowest index).
                ffi::check(unsafe { (k.argmax)(self.raw(), logits.fp(), ids.ptr().cast(), m as i64, g.vocab as i64) }, "argmax")?;
                if let Some(gp) = gaps {
                    gp.end(&self.gpu)?;
                }
                let t_rb = Instant::now();
                let mut raw = vec![0u8; m * 4];
                ids.read(0, &mut raw)?;
                if let Some(gp) = gaps {
                    gp.pass_done(&self.gpu)?;
                }
                if t <= 8 {
                    self.times.add(1, t_rb.elapsed().as_secs_f64());
                }
                out_ids.extend(raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32));
            } else {
                if let Some(gp) = gaps {
                    gp.end(&self.gpu)?;
                }
                let t_rb = Instant::now();
                let all = logits.to_f32()?;
                if let Some(gp) = gaps {
                    gp.pass_done(&self.gpu)?;
                }
                if t <= 8 {
                    self.times.add(1, t_rb.elapsed().as_secs_f64());
                }
                out_logits.extend(all.chunks(g.vocab).map(|c| c.to_vec()));
            }
            a.rewind(mk);
            r += m;
        }
        self.prof.mark(&self.gpu, "head");
        self.prof.pass_done(&self.gpu, t);
        if t <= 8 {
            self.times.pass(t_pass.elapsed().as_secs_f64());
        }
        if let Some(rt) = &self.route_trace {
            use std::io::Write;
            let _ = rt.f.lock().unwrap().flush();
        }
        Ok(if greedy { NcOut::Ids(out_ids) } else { NcOut::Logits(out_logits) })
    }

    #[allow(clippy::too_many_arguments)]
    fn gdp(&self, l: usize, d: &Gdp, wo: &Mat, h: &DevBuf, s: &mut NSession, t: usize, u: &DevBuf) -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (hh, dk, dv) = (g.gh, g.gk, g.gv);
        let (cq, ck, cv) = (hh * dk, 3 * hh * dk, 3 * hh * dv);
        let LState::Gdp { conv, s: st } = &s.st[l] else { return Err(e("a session of another shape")) };
        let mut xq: XQ = Vec::new();
        let vx = a.f32(t * cv)?;
        let (q, kx, gate, al, be) = match (d.qk.as_ref(), d.gab.as_ref()) {
            (Some(f1), Some(f2)) if t == 1 && self.fuse => {
                // one row: two products for the five, their parts views of them
                let (y1, y2) = (a.f32(f1.rows)?, a.f32(f2.rows)?);
                self.mm(f1, h, &mut xq, t, &y1)?;
                self.mm(f2, h, &mut xq, t, &y2)?;
                (y1.view(0, cq * 4)?, y1.view(cq * 4, ck * 4)?, y2.view(0, hh * dv * 4)?, y2.view(hh * dv * 4, hh * 4)?, y2.view((hh * dv + hh) * 4, 3 * hh * 4)?)
            }
            _ => {
                let (q, kx) = (a.f32(t * cq)?, a.f32(t * ck)?);
                self.mm(&d.q, h, &mut xq, t, &q)?;
                self.mm(&d.k, h, &mut xq, t, &kx)?;
                let (al, be, gate) = (a.f32(t * hh)?, a.f32(t * 3 * hh)?, a.f32(t * hh * dv)?);
                self.mm(&d.alpha, h, &mut xq, t, &al)?;
                self.mm(&d.beta, h, &mut xq, t, &be)?;
                self.mm(&d.gate, h, &mut xq, t, &gate)?;
                (q, kx, gate, al, be)
            }
        };
        self.mm(&d.v, h, &mut xq, t, &vx)?;
        self.prof.mark(&self.gpu, "gdp in");
        let y = a.f32(t * (cq + ck + cv))?;
        // a verify pass (2..8 rows): single-launch conv_snap and gdp_scan_snap write each intermediate row's state
        // directly to the snapshot buffers (bit-identical to one-token passes, zero D2D copies)
        let verify = (2..=8).contains(&t);
        let mut conv_snaps = [std::ptr::null_mut::<f32>(); 7];
        let mut st_snaps = [std::ptr::null_mut::<f32>(); 7];
        if verify {
            let ord = self.gdp_ord(l);
            let sn = s.snaps.as_ref().ok_or_else(|| e("no snapshots"))?;
            for r in 0..t - 1 {
                conv_snaps[r] = sn[r][2 * ord].fp();
                st_snaps[r] = sn[r][2 * ord + 1].fp();
            }
            // SAFETY: three row sets [t][*], conv [3][C], weights [C][4], y [t][C], conv_snaps holds t - 1 valid device pointers.
            ffi::check(unsafe { (k.conv_snap)(self.raw(), q.fp(), kx.fp(), vx.fp(), conv.fp(), d.conv.fp(), y.fp(), t as i64, cq as i64, ck as i64, cv as i64,
                                              conv_snaps.as_ptr()) }, "conv snap")?;
        } else {
            // SAFETY: the three row sets, the conv's rows [3][channels], weights [channels][4], y [t][channels].
            ffi::check(unsafe { (k.conv)(self.raw(), q.fp(), kx.fp(), vx.fp(), conv.fp(), d.conv.fp(), y.fp(), t as i64, cq as i64, ck as i64, cv as i64) }, "conv")?;
        }
        let (qn, kn, vn, beta, gd) = (a.f32(t * cq)?, a.f32(t * ck)?, a.f32(t * cv)?, a.f32(t * 3 * hh)?, a.f32(t * hh)?);
        // SAFETY: y's rows into q, k (L2-normed), v, beta, the decays; all [t]-row buffers sized above.
        ffi::check(unsafe { (k.gdp_prep)(self.raw(), y.fp(), al.fp(), be.fp(), d.dt_b.fp(), d.a.fp(), qn.fp(), kn.fp(), vn.fp(), beta.fp(), gd.fp(), t as i64,
                                         hh as i64, 1e-6) }, "gdp prep")?;
        let o = a.f32(t * hh * dv)?;
        // SAFETY: the state [heads][64][128], o [t][heads][64].
        self.prof.mark(&self.gpu, "gdp prep");
        if verify {
            // SAFETY: qn/kn/vn/beta/gd [t][*], st [H][64][128], o [t][H][64], st_snaps holds t - 1 valid device pointers.
            ffi::check(unsafe { (k.gdp_scan_snap)(self.raw(), qn.fp(), kn.fp(), vn.fp(), beta.fp(), gd.fp(), st.fp(), o.fp(), t as i64, hh as i64,
                                                  st_snaps.as_ptr()) }, "gdp scan snap")?;
        } else {
            ffi::check(unsafe { (k.gdp_scan)(self.raw(), qn.fp(), kn.fp(), vn.fp(), beta.fp(), gd.fp(), st.fp(), o.fp(), t as i64, hh as i64) }, "gdp scan")?;
        }
        self.prof.mark(&self.gpu, "gdp scan");
        let z = a.f32(t * hh * dv)?;
        // SAFETY: o and the gate [t][heads][64], the norm [heads x 64].
        ffi::check(unsafe { (k.gdp_out)(self.raw(), o.fp(), gate.fp(), d.norm.fp(), z.fp(), t as i64, hh as i64, dv as i64, g.eps) }, "gdp out")?;
        self.mm(wo, &z, &mut Vec::new(), t, u)
    }

    #[allow(clippy::too_many_arguments)]
    fn mqa(&self, l: usize, m: &Mqa, wo: &Mat, h: &DevBuf, s: &mut NSession, t: usize, u: &DevBuf) -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (nh, hd) = (g.heads, g.head);
        let p0 = s.pos;
        let LState::Mqa { k: kc, v: vc, ik } = &s.st[l] else { return Err(e("a session of another shape")) };
        let mut xq: XQ = Vec::new();
        let vx = a.f32(t * hd)?;
        let q = a.f32(t * nh * hd)?;
        self.mm(&m.q, h, &mut xq, t, &q)?;
        let (kx, ikx) = match m.kik.as_ref().filter(|_| t == 1 && self.fuse) {
            Some(f) => {
                let all = a.f32(f.rows)?;
                self.mm(f, h, &mut xq, t, &all)?;
                (all.view(0, hd * 4)?, all.view(hd * 4, g.idx_dim * 4)?)
            }
            None => {
                let (kx, ikx) = (a.f32(t * hd)?, a.f32(t * g.idx_dim)?);
                self.mm(&m.k, h, &mut xq, t, &kx)?;
                self.mm(&m.idx_k, h, &mut xq, t, &ikx)?;
                (kx, ikx)
            }
        };
        self.mm(&m.v, h, &mut xq, t, &vx)?;
        // SAFETY: rows of idx_dim in place, the norm's weight and bias.
        ffi::check(unsafe { (k.layer_norm)(self.raw(), ikx.fp(), m.idx_k_norm.0.fp(), m.idx_k_norm.1.fp(), ikx.fp(), t as i64, g.idx_dim as i64, g.ln_eps) },
                   "indexer key norm")?;
        let n = p0 + t;
        // where the rows are: the session's own (rows at their places), or a long context's mirror (the indexer keys
        // at their places, the keys and values of row p in the ring at p % m when p >= split, else in the host's rows)
        let raw = |b: &DevBuf| b.ptr() as *const std::ffi::c_void;
        let (kp, vp, ip, mrows, irows, split, kh, vh) = match (s.long, s.view.as_ref(), s.host.as_ref()) {
            (true, Some(v), Some(hs)) => {
                let j = self.mqa_ord(l);
                // SAFETY: rows of the pass into the host's rows (mapped, cap rows), the mirror's indexer rows and its ring
                // (a run at a time up to its end)
                unsafe {
                    ffi::check((k.cache_put)(self.raw(), kx.fp(), hd as i64, hs.k[j].ptr(), hs.cap as i64, p0 as i64, t as i64, hd as i64), "key rows")?;
                    ffi::check((k.cache_put)(self.raw(), vx.fp(), hd as i64, hs.v[j].ptr(), hs.cap as i64, p0 as i64, t as i64, hd as i64), "value rows")?;
                    ffi::check((k.cache_put)(self.raw(), ikx.fp(), g.idx_dim as i64, hs.i[j].ptr(), hs.cap as i64, p0 as i64, t as i64, g.idx_dim as i64),
                               "indexer rows")?;
                    ffi::check((k.cache_put)(self.raw(), ikx.fp(), g.idx_dim as i64, v.ik[j].ptr(), v.icap as i64, p0 as i64, t as i64, g.idx_dim as i64),
                               "indexer mirror")?;
                    let mut r = t.saturating_sub(v.m);
                    while r < t {
                        let at = (p0 + r) % v.m;
                        let c = (v.m - at).min(t - r);
                        ffi::check((k.cache_put)(self.raw(), kx.fp().add(r * hd), hd as i64, v.rk[j].ptr(), v.m as i64, at as i64, c as i64, hd as i64), "key ring")?;
                        ffi::check((k.cache_put)(self.raw(), vx.fp().add(r * hd), hd as i64, v.rv[j].ptr(), v.m as i64, at as i64, c as i64, hd as i64), "value ring")?;
                        r += c;
                    }
                }
                (raw(&v.rk[j]), raw(&v.rv[j]), raw(&v.ik[j]), v.m, v.icap, n.saturating_sub(v.m), raw(&hs.k[j]), raw(&hs.v[j]))
            }
            (true, ..) => return Err(e("a long context's pass without its mirror")),
            _ => {
                // SAFETY: rows into the session's half caches at p0 (checked against the context by the pass).
                unsafe {
                    ffi::check((k.cache_put)(self.raw(), kx.fp(), hd as i64, kc.ptr(), s.own as i64, p0 as i64, t as i64, hd as i64), "key cache")?;
                    ffi::check((k.cache_put)(self.raw(), vx.fp(), hd as i64, vc.ptr(), s.own as i64, p0 as i64, t as i64, hd as i64), "value cache")?;
                    ffi::check((k.cache_put)(self.raw(), ikx.fp(), g.idx_dim as i64, ik.ptr(), s.own as i64, p0 as i64, t as i64, g.idx_dim as i64),
                               "indexer cache")?;
                }
                (raw(kc), raw(vc), raw(ik), s.own, s.own, 0, std::ptr::null(), std::ptr::null())
            }
        };
        let att = a.f32(t * nh * hd)?;
        let scale = 1.0 / (hd as f32).sqrt();
        let gemm = t > 8 && self.att_gemm;
        // every row of 0 .. n where it is (no row only on the host)
        let whole = split == 0;
        // a prompt pass's attention through products: up to sparse_at keys (n8 of them, a multiple of 8 within the rows;
        // the values turned to [256][n8]); past them the selected rows alone
        let dense = gemm && whole && n <= self.sparse_at;
        let n8 = n.next_multiple_of(8).min(mrows);
        let in8 = n.next_multiple_of(8).min(irows);
        let (qh, vt) = if dense {
            let (qh, vt) = (a.bytes(t * nh * hd * 2)?, a.bytes(hd * n8 * 2)?);
            // SAFETY: q as half; the value rows' first n turned.
            unsafe {
                ffi::check((k.to_half)(self.raw(), q.fp(), qh.ptr(), (t * nh * hd) as i64), "half")?;
                ffi::check((k.tr_h)(self.raw(), vp, vt.ptr(), n as i64, hd as i64, n8 as i64), "values turned")?;
            }
            (Some(qh), Some(vt))
        } else {
            (None, None)
        };
        // the attention through products, rows of tokens at a time (S at most 64M floats)
        let att_gemm = |sel: *const i32, kk: usize| -> Result<()> {
            let (qh, vt) = (qh.as_ref().unwrap(), vt.as_ref().unwrap());
            let rows = ((64_usize << 20) / (nh * n8)).clamp(1, t);
            let mk = a.mark();
            let (sm, pm) = (a.f32(rows * nh * n8)?, a.bytes(rows * nh * n8 * 2)?);
            let mut r = 0;
            while r < t {
                let c = rows.min(t - r);
                // SAFETY: rows r..r+c of qh [t][heads][256]; the key rows' first n8; S, P [c * heads][n8]; vt [256][n8];
                // att rows r..r+c; the selection lists' rows r..r+c (when given).
                unsafe {
                    ffi::check((k.gemm_f16)(self.raw(), kp, qh.ptr().cast::<u8>().add(r * nh * hd * 2).cast(), sm.fp(), (c * nh) as i64, n8 as i64, hd as i64),
                               "attention scores")?;
                    ffi::check((k.att_soft)(self.raw(), sm.fp(), pm.ptr(), (c * nh) as i64, nh as i64, n as i64, n8 as i64, (p0 + r) as i64,
                                            if sel.is_null() { sel } else { sel.add(r * kk) }, kk as i64, scale), "attention softmax")?;
                    ffi::check((k.gemm_f16)(self.raw(), vt.ptr(), pm.ptr(), att.fp().add(r * nh * hd), (c * nh) as i64, hd as i64, n8 as i64),
                               "attention values")?;
                }
                r += c;
            }
            a.rewind(mk);
            Ok(())
        };
        if n <= g.idx_top && !whole {
            return Err(e("a long context's pass of no more keys than the indexer picks"));
        }
        if n <= g.idx_top && dense {
            att_gemm(std::ptr::null(), 0)?;
        } else if n <= g.idx_top {
            // SAFETY: q [t][heads][256], the rows 0 .. p0 + t, att like q.
            ffi::check(unsafe { (k.attn)(self.raw(), q.fp(), kp, vp, std::ptr::null(), 0, att.fp(), t as i64, nh as i64, hd as i64, p0 as i64, scale) },
                       "attention")?;
        } else {
            let (ih, id) = (g.idx_heads, g.idx_dim);
            let qn = a.f32(t * g.n_embd)?;
            // SAFETY: rows of n_embd, the norm's weight and bias.
            ffi::check(unsafe { (k.layer_norm)(self.raw(), h.fp(), m.idx_q_norm.0.fp(), m.idx_q_norm.1.fp(), qn.fp(), t as i64, g.n_embd as i64, g.ln_eps) },
                       "indexer query norm")?;
            let (iq, iw) = (a.f32(t * ih * id)?, a.f32(t * ih)?);
            self.mm(&m.idx_q_b, &qn, &mut Vec::new(), t, &iq)?;
            self.mm(&m.idx_proj, h, &mut xq, t, &iw)?;
            let ws = 1.0 / ((id * ih) as f32).sqrt();
            // the scores a group of rows at a time (at most 16M floats)
            let rows = (16_usize << 20).div_ceil(n).clamp(1, t);
            let mk = a.mark();
            let sel = a.bytes(t * g.idx_top * 4)?;
            if gemm {
                // a prompt pass: the heads' products on the tensor cores, then their sum
                let iqh = a.bytes(t * ih * id * 2)?;
                // (past sparse_at keys: as many rows as the arena has room for, each product reading the keys once
                // for more rows)
                let floats = if n > self.sparse_at { ((a.len() - a.mark()).saturating_sub(32 << 20) / 4).max(32 << 20) } else { 32 << 20 };
                let rows = (floats / ((ih + usize::from(n > self.sparse_at)) * in8)).clamp(1, t);
                let (sm, score) = (a.f32(rows * ih * in8)?, a.f32(rows * in8)?);
                // SAFETY: iq as half.
                ffi::check(unsafe { (k.to_half)(self.raw(), iq.fp(), iqh.ptr(), (t * ih * id) as i64) }, "half")?;
                let mut r = 0;
                while r < t {
                    let c = rows.min(t - r);
                    // SAFETY: rows r..r+c of iqh [t][ih][id] and iw [t][ih]; the indexer keys' first in8 rows; S [c][ih][in8];
                    // score [c][in8]; the top idx_top places of each.
                    unsafe {
                        ffi::check((k.gemm_f16)(self.raw(), ip, iqh.ptr().cast::<u8>().add(r * ih * id * 2).cast(), sm.fp(), (c * ih) as i64, in8 as i64,
                                                id as i64), "indexer products")?;
                        ffi::check((k.idx_red)(self.raw(), sm.fp(), iw.fp().add(r * ih), ws, score.fp(), c as i64, ih as i64, n as i64, in8 as i64, (p0 + r) as i64),
                                   "indexer scores")?;
                        ffi::check((k.topk)(self.raw(), score.fp(), sel.ptr().cast::<i32>().add(r * g.idx_top), c as i64, n as i64, in8 as i64, g.idx_top as i64),
                                   "indexer top-k")?;
                    }
                    r += c;
                }
                if dense {
                    att_gemm(sel.ptr().cast(), g.idx_top)?;
                } else {
                    // SAFETY: q [t][heads][256], each row's idx_top places, the rows where they are, att like q.
                    ffi::check(unsafe { (k.attn_sparse)(self.raw(), q.fp(), sel.ptr().cast(), g.idx_top as i64, kp, vp, mrows as i64, split as i64, kh, vh,
                                                        att.fp(), t as i64, nh as i64, hd as i64, p0 as i64, scale) }, "sparse attention")?;
                }
                a.rewind(mk);
                return self.mm(wo, &att, &mut Vec::new(), t, u);
            }
            let score = a.f32(rows * n)?;
            let mut r = 0;
            while r < t {
                let c = rows.min(t - r);
                // SAFETY: rows r..r+c of iq [t][ih][id] and iw [t][ih]; the indexer keys' first n rows; score [c][n]; then the top idx_top places of each.
                unsafe {
                    if n > self.topk_big && ih == 4 && id == 128 {
                        // (long rows: the key rows read whole by the warps, another order of sums)
                        ffi::check((k.idx_score4)(self.raw(), iq.fp().add(r * ih * id), iw.fp().add(r * ih), ws, ip, score.fp(), c as i64, n as i64, n as i64,
                                                  (p0 + r) as i64), "indexer scores")?;
                    } else {
                        ffi::check((k.idx_score)(self.raw(), iq.fp().add(r * ih * id), iw.fp().add(r * ih), ws, ip, score.fp(), c as i64, ih as i64, id as i64,
                                                 n as i64, n as i64, (p0 + r) as i64), "indexer scores")?;
                    }
                    self.prof.mark(&self.gpu, "mqa_score");
                    if n > self.topk_big {
                        // (a few long rows: the same places, the row's work over many blocks)
                        let sc = a.bytes((k.topk_big_scratch)(c as i64) as usize)?;
                        ffi::check((k.topk_big)(self.raw(), score.fp(), sel.ptr().cast::<i32>().add(r * g.idx_top), c as i64, n as i64, n as i64, g.idx_top as i64,
                                                sc.ptr()), "indexer top-k")?;
                    } else {
                        ffi::check((k.topk)(self.raw(), score.fp(), sel.ptr().cast::<i32>().add(r * g.idx_top), c as i64, n as i64, n as i64, g.idx_top as i64),
                                   "indexer top-k")?;
                    }
                }
                self.prof.mark(&self.gpu, "mqa_topk");
                r += c;
            }
            if whole {
                // SAFETY: q [t][heads][256], the rows, each row's idx_top places, att like q.
                ffi::check(unsafe { (k.attn)(self.raw(), q.fp(), kp, vp, sel.ptr().cast(), g.idx_top as i64, att.fp(), t as i64, nh as i64, hd as i64,
                                             p0 as i64, scale) }, "attention")?;
            } else if t <= 8 {
                // a long context's step: the selected rows gathered (from the ring or the host), then the same kernel
                let (ks, vs) = (a.bytes(t * g.idx_top * hd * 2)?, a.bytes(t * g.idx_top * hd * 2)?);
                // SAFETY: each row's idx_top places, the rows where they are, the staging rows [t][idx_top][256]; then as above.
                unsafe {
                    ffi::check((k.kv_gather)(self.raw(), sel.ptr().cast(), g.idx_top as i64, t as i64, kp, vp, mrows as i64, split as i64, kh, vh, ks.ptr(),
                                             vs.ptr(), p0 as i64), "selected rows")?;
                    self.prof.mark(&self.gpu, "mqa_gather");
                    ffi::check((k.attn_staged)(self.raw(), q.fp(), ks.ptr(), vs.ptr(), sel.ptr().cast(), g.idx_top as i64, att.fp(), t as i64, nh as i64,
                                               hd as i64, p0 as i64, scale), "attention")?;
                }
            } else {
                // SAFETY: as the prompt pass's above.
                ffi::check(unsafe { (k.attn_sparse)(self.raw(), q.fp(), sel.ptr().cast(), g.idx_top as i64, kp, vp, mrows as i64, split as i64, kh, vh,
                                                    att.fp(), t as i64, nh as i64, hd as i64, p0 as i64, scale) }, "sparse attention")?;
            }
            a.rewind(mk);
        }
        self.mm(wo, &att, &mut Vec::new(), t, u)
    }

    /// The latent MoE's first half, queued before the layer's mixer (its input is read before the mixer writes the
    /// streams): the router, the latent rows and their int8 form, the picks - written into mapped host memory, so that
    /// the host reads them as soon as the stream is past them while the card goes on with the mixer
    fn moe_route(&self, l: usize, m: &Moe, r: &DevBuf, t: usize, tap: Tap) -> Result<Routed> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (ne, lat, kk) = (g.n_embd, g.latent, g.used);
        let logits = a.f32(t * g.experts)?;
        // SAFETY: the router [experts][n_embd] float32, r [t][n_embd], logits [t][experts].
        // NS_NC_ROUTER=f16: decode's router from a half copy of it (made on first use; not the float router's numbers)
        let half = if t <= 8 && self.router_f16 {
            let key = m.gate_inp.ptr() as usize;
            let mut hs = self.router_h.lock().unwrap();
            if !hs.iter().any(|(kk, _)| *kk == key) {
                let n = g.experts * ne;
                let b = DevBuf::new(&self.gpu, n * 2)?;
                // SAFETY: n floats into n halves.
                ffi::check(unsafe { (k.to_half)(self.raw(), m.gate_inp.fp(), b.ptr(), n as i64) }, "router halves")?;
                hs.push((key, b));
            }
            hs.iter().find(|(kk, _)| *kk == key).map(|(_, b)| b.ptr() as usize)
        } else {
            None
        };
        ffi::check(unsafe {
            if let Some(hp) = half {
                (ffi::dfk().map_err(|x| e(x.0))?.gemv_h)(self.raw(), hp as *const std::ffi::c_void, r.fp(), logits.fp(), t as i64, g.experts as i64, ne as i64)
            } else if t > 8 {
                (k.mm_f32)(self.raw(), m.gate_inp.fp(), r.fp(), logits.fp(), t as i64, g.experts as i64, ne as i64)
            } else {
                (k.gemv_f32)(self.raw(), m.gate_inp.fp(), r.fp(), logits.fp(), t as i64, g.experts as i64, ne as i64)
            }
        }, "router")?;
        let latent = a.f32(t * lat)?;
        self.mm(&m.latent_down, r, &mut Vec::new(), t, &latent)?;
        let wts = a.f32(t * kk)?;
        let side = (l & 1) * self.io_half;
        let ids_dev = (self.io_dev + side as u64) as *mut i32;
        let (lq, ld) = (a.bytes(t * lat)?, a.f32(t * lat / 256)?);
        // SAFETY: logits [t][experts], the bias, the picks into the mapped host buffer's half (t x used fit: the chunk's
        // rows at most), weights [t][used]; the latent rows as int8 blocks.
        unsafe {
            ffi::check((k.route)(self.raw(), logits.fp(), m.bias.fp(), ids_dev, wts.fp(), t as i64, g.experts as i64, kk as i64, g.w_scale), "route")?;
            ffi::check((k.q8k)(self.raw(), latent.fp(), lq.ptr().cast(), ld.fp(), t as i64, lat as i64), "q8k")?;
        }
        // decode with the host's experts: the latent rows' int8 form into mapped host memory as well
        if t <= 8 && self.cpu.is_some() {
            let base = (self.cio_dev + ((l & 1) * self.cio_half) as u64) as *mut u8;
            // SAFETY: t x latent int8 values then t x latent / 256 scales, inside the half (sized for 8 rows).
            unsafe {
                ffi::check((k.q8k)(self.raw(), latent.fp(), base.cast(), base.add(8 * lat).cast(), t as i64, lat as i64), "q8k")?;
            }
        }
        // decode: the next MoE layer's router on this layer's routed input, its top predict_k picks - their experts go up
        // to the card behind this layer's (NS_NC_PREDICT)
        let mut pred = None;
        if t <= 8 && self.predict_k > 0 {
            if let Some((l2, m2)) = self.layers.iter().enumerate().skip(l + 1).find_map(|(i, ly)| match &ly.ffn {
                Ffn::Moe(m2) => Some((i, m2)),
                _ => None,
            }) {
                let (pk, logits2, w2) = (self.predict_k, a.f32(t * g.experts)?, a.f32(t * self.predict_k)?);
                let pid = (self.pio_dev + ((l & 1) * 4096) as u64) as *mut i32;
                // SAFETY: the next router [experts][n_embd], r, logits2 [t][experts]; the picks (t x predict_k ints, at
                // most 8 x 32 = 1 KiB) into the mapped prediction buffer's half.
                unsafe {
                    ffi::check((k.gemv_f32)(self.raw(), m2.gate_inp.fp(), r.fp(), logits2.fp(), t as i64, g.experts as i64, ne as i64), "router")?;
                    ffi::check((k.route)(self.raw(), logits2.fp(), m2.bias.fp(), pid, w2.fp(), t as i64, g.experts as i64, pk as i64, g.w_scale), "route")?;
                }
                pred = Some((l2, t * pk));
            }
        }
        if let Some(gp) = self.gaps.as_ref().filter(|_| t <= 8) {
            gp.end(&self.gpu)?;
        }
        let ticket = self.gpu.ticket()?.unwrap_or(0);
        let idf = a.f32(t * kk)?;
        // SAFETY: the picks (device view of the mapped host memory) into floats for the tap.
        ffi::check(unsafe { (k.i2f)(self.raw(), ids_dev, idf.fp(), (t * kk) as i64) }, "i2f")?;
        tap(&format!("ffn_moe_topk-{l}"), &idf)?;
        tap(&format!("ffn_moe_weights_scaled-{l}"), &wts)?;
        Ok(Routed { latent, wts, lq, ld, ticket, side, pred })
    }

    /// The latent MoE's second half: the picks read on the host (waiting for the stream to pass the router only), the
    /// experts placed (cache slots, uploads), their products, the weighted sum, its norm and latent_up added into y
    /// (the shared expert's output)
    fn moe_experts(&self, l: usize, m: &Moe, rt: &Routed, t: usize, y: &DevBuf) -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (_ne, lat, kk, ef) = (g.n_embd, g.latent, g.used, g.n_ff_exp[l]);
        let t_rb = Instant::now();
        self.gpu.wait_ticket(rt.ticket)?;
        if t <= 8 {
            self.times.add(1, t_rb.elapsed().as_secs_f64());
        }
        self.prof.mark(&self.gpu, "route wait");
        let io = self.io.lock().unwrap();
        let hb = &io.as_slice()[rt.side..rt.side + self.io_half];
        let idv: Vec<i32> = hb[..t * kk * 4].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        self.trace_route(l, t, &idv);
        if let Some(tr) = &self.trace {
            use std::io::Write;
            let mut f = tr.lock().unwrap();
            let _ = writeln!(f, "{l} {t} {}", idv.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        }
        // the entries by expert (then token): tiles of up to 8 sharing an expert
        let mut order: Vec<usize> = (0..t * kk).collect();
        order.sort_by_key(|&i| (idv[i], i));
        let ne_ = order.len();
        let mut at = vec![0i32; ne_];
        let mut arow = vec![0i32; ne_];
        let mut wup = vec![0u64; ne_];
        let mut wdn = vec![0u64; ne_];
        // each distinct expert's address: its slot on the card (uploaded into the least recently used one when not
        // there), else (more experts than slots) its pinned host blocks read in place
        let mut place: std::collections::HashMap<usize, (u64, u64)> = std::collections::HashMap::new();
        let mut tickets = Vec::new();
        let mut jobs = Copies::default();
        let mut ahead_jobs = Copies::default();
        {
            let mut guard = self.cache.lock().unwrap();
            if let Some(c) = guard.as_mut() {
                c.clock += 1;
                tickets.append(&mut c.ahead);
                let base = c.slots.ptr() as u64;
                for &i in &order {
                    let ex = idv[i] as usize;
                    if ex >= g.experts || place.contains_key(&ex) {
                        continue;
                    }
                    let key = l * g.experts + ex;
                    let slot = if c.map[key] >= 0 {
                        c.hits += 1;
                        c.map[key] as usize
                    } else {
                        let Some(v) = c.victim() else {
                            c.direct += 1;
                            place.insert(ex, (m.up_dev + (ex * m.up_bytes) as u64, m.down_dev + (ex * m.down_bytes) as u64));
                            continue;
                        };
                        // (the stream is past every earlier product: the host waited for this layer's router)
                        c.upload(v, key, m, ex, &mut jobs);
                        c.swapped += 1;
                        v
                    };
                    c.stamp[slot] = c.clock;
                    let at = base + (slot * c.slot_bytes) as u64;
                    place.insert(ex, (at, at + c.down_at as u64));
                }
                // a prompt pass uses nearly every expert of a layer: the next MoE layer's go up now, behind this layer's
                // work (marked as this layer's, so that nothing evicts them before they are used)
                if t >= self.prefetch_rows {
                    if let Some((l2, m2)) = self.layers.iter().enumerate().skip(l + 1).find_map(|(i, ly)| match &ly.ffn {
                        Ffn::Moe(m2) => Some((i, m2)),
                        _ => None,
                    }) {
                        // the victims: a prompt pass goes through every layer in turn, so that the least recently
                        // used slots would be the next ones needed. The first MoE layers that fit in what the cache
                        // holds beyond two layers keep their experts (from pass to pass); the others stream through the
                        // rest, least recently used first (the earlier layers' products are done)
                        let per_layer = g.experts;
                        let keep = (c.n - c.lent - c.kv_lent).saturating_sub(2 * per_layer + per_layer / 4) / per_layer;
                        let kept: Vec<usize> = self.layers.iter().enumerate().filter(|(_, ly)| matches!(ly.ffn, Ffn::Moe(_))).map(|(i, _)| i).take(keep).collect();
                        let mut cand: Vec<usize> = (0..c.stamp.len())
                            .filter(|&j| c.stamp[j] != c.clock && c.stamp[j] != u64::MAX && (c.owner[j] < 0 || !kept.contains(&(c.owner[j] as usize / per_layer))))
                            .collect();
                        cand.sort_by_key(|&j| c.stamp[j]);
                        let mut cand = cand.into_iter();
                        for ex in 0..g.experts {
                            let key = l2 * g.experts + ex;
                            if c.map[key] >= 0 {
                                c.stamp[c.map[key] as usize] = c.clock;
                                continue;
                            }
                            let v = match cand.find(|&j| c.stamp[j] != c.clock) {
                                Some(v) => v,
                                None => break,
                            };
                            c.upload(v, key, m2, ex, &mut ahead_jobs);
                            c.stamp[v] = c.clock;
                            c.prefetched += 1;
                        }
                    }
                }
            }
        }
        if let Some((l2, np)) = rt.pred {
            let pids: Vec<usize> = {
                let pio = self.pio.lock().unwrap();
                pio.as_slice()[(l & 1) * 4096..(l & 1) * 4096 + np * 4].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect()
            };
            if let (Some(c), Ffn::Moe(m2)) = (self.cache.lock().unwrap().as_mut(), &self.layers[l2].ffn) {
                for ex in pids {
                    if ex >= g.experts {
                        continue;
                    }
                    let key = l2 * g.experts + ex;
                    if c.map[key] >= 0 {
                        continue;
                    }
                    let Some(v) = c.victim() else { break };
                    c.upload(v, key, m2, ex, &mut ahead_jobs);
                    c.stamp[v] = c.clock;
                    c.prefetched += 1;
                }
            }
        }
        tickets.extend(self.send(jobs)?);
        if let Some(t) = self.send(ahead_jobs)? {
            if let Some(c) = self.cache.lock().unwrap().as_mut() {
                c.ahead = vec![t];
            }
        }
        let mut tiles: Vec<i32> = Vec::new();
        for (p, &i) in order.iter().enumerate() {
            let ex = idv[i] as usize;
            if ex >= g.experts {
                return Err(e(format!("layer {l}: expert {ex} routed")));
            }
            at[i] = p as i32;
            arow[p] = (i / kk) as i32;
            let (pu, pd) = place.get(&ex).copied().unwrap_or((m.up_dev + (ex * m.up_bytes) as u64, m.down_dev + (ex * m.down_bytes) as u64));
            wup[p] = pu;
            wdn[p] = pd;
            let start = tiles.len() >= 2 && {
                let (f0, c0) = (tiles[tiles.len() - 2] as usize, tiles[tiles.len() - 1]);
                idv[order[f0]] as usize == ex && c0 < 8
            };
            if start {
                *tiles.last_mut().unwrap() += 1;
            } else {
                tiles.extend([p as i32, 1]);
            }
        }
        drop(io);
        let ntiles = tiles.len() / 2;
        let tile_max = tiles.chunks(2).map(|c| c[1]).max().unwrap_or(1) as i64;
        // the tables into the mapped host buffer's other part (read in place by the kernels: the host writes them only
        // after the stream passed this layer's router, so the last layer's products are done with them)
        let mut io = self.io.lock().unwrap();
        let mo = rt.side + self.io_meta;
        let mb = &mut io.as_mut_slice()[mo..rt.side + self.io_half];
        let need = ne_ * 24 + tiles.len() * 4;
        if need > mb.len() {
            return Err(e(format!("{need} bytes of expert tables (room for {})", mb.len())));
        }
        let mut w = 0;
        for v in wup.iter().chain(&wdn) {
            mb[w..w + 8].copy_from_slice(&v.to_le_bytes());
            w += 8;
        }
        for v in at.iter().chain(&arow).chain(&tiles) {
            mb[w..w + 4].copy_from_slice(&v.to_le_bytes());
            w += 4;
        }
        drop(io);
        let base = (self.io_dev + mo as u64) as *const u8;
        // SAFETY: offsets inside the tables as written above.
        let (p_up, p_dn, p_at, p_arow, p_tiles) = unsafe {
            (base, base.add(ne_ * 8), base.add(ne_ * 16).cast::<i32>(), base.add(ne_ * 20).cast::<i32>(), base.add(ne_ * 24).cast::<i32>())
        };
        self.prof.mark(&self.gpu, "plan+upload issue");
        // (the copy lane runs in order: waiting for the last copy waits for every earlier one)
        if let Some(&last) = tickets.iter().max() {
            self.gpu.await_ticket(last)?;
            if let Some(c) = self.cache.lock().unwrap().as_mut() {
                c.awaited = c.awaited.max(last);
            }
        }
        // the host's copies still in flight to slots this pass reads
        self.await_pending()?;
        self.prof.mark(&self.gpu, "upload wait");
        let yd = a.f32(ne_ * lat)?;
        // a prompt pass with every expert on the card: the silo's grouped products on the tensor cores (half
        // activations), NS_NC_PROMPT_MOE=0 keeps the int8 products
        let all_slots = place.len() == tiles_experts(&order, &idv) && place.values().all(|&(u, _)| self.cache_owns(u));
        if t >= self.prompt_moe_rows && all_slots {
            if let Some(sl) = self.silo {
                let mut ups = Vec::new();
                let mut dns = Vec::new();
                let mut bounds = vec![0i32];
                let mut last = -1i32;
                for (p, &i) in order.iter().enumerate() {
                    if idv[i] != last {
                        if last >= 0 {
                            bounds.push(p as i32);
                        }
                        last = idv[i];
                        let (u, d) = place[&(idv[i] as usize)];
                        ups.push(u);
                        dns.push(d);
                    }
                }
                bounds.push(ne_ as i32);
                let n = ups.len();
                let mk = a.mark();
                let room = a.len().saturating_sub(mk + (64 << 20));
                // SAFETY: arithmetic only.
                let per = unsafe { (sl.moe_scratch)(t as i64, ne_ as i64, n as i64, lat as i64, ef as i64, 2) - (sl.moe_scratch)(t as i64, ne_ as i64, n as i64, lat as i64, ef as i64, 1) };
                let fixed = unsafe { (sl.moe_scratch)(t as i64, ne_ as i64, n as i64, lat as i64, ef as i64, 0) } - per;
                let batch = (room.saturating_sub(fixed) / per.max(1)).min(64);
                if batch >= 4 {
                    let bytes = fixed + batch * per;
                    let sc = a.bytes(bytes)?;
                    // SAFETY: the host tables (n experts, n + 1 bounds), the entries' tokens (mapped host memory), the
                    // latent rows [t][lat], the scratch, yd [entries][lat].
                    let rc = unsafe {
                        (sl.moe)(self.raw(), m.up_ty, m.down_ty, ups.as_ptr(), dns.as_ptr(), bounds.as_ptr(), n as i64, p_arow, rt.latent.fp(), t as i64, lat as i64,
                                 ef as i64, sc.ptr(), bytes, yd.fp())
                    };
                    if rc < 0 {
                        return Err(e(format!("prompt experts (silo): {}", nextcuda_core::api().map(|x| x.error()).unwrap_or_default())));
                    }
                    if rc == 0 {
                        // SAFETY: the weighted sum of the entries' rows into the latent rows.
                        ffi::check(unsafe { (k.combine)(self.raw(), yd.fp(), p_at, rt.wts.fp(), rt.latent.fp(), t as i64, kk as i64, lat as i64) }, "combine")?;
                        a.rewind(mk);
                        return self.moe_tail(m, rt, t, y);
                    }
                    a.rewind(mk);
                }
            }
        }
        // the up products, the middle, as int8, the down products
        let (yu, uq, ud) = (a.f32(ne_ * ef)?, a.bytes(ne_ * ef)?, a.f32(ne_ * ef / 256)?);
        // SAFETY: each buffer sized above for its rows; the expert addresses are cache slots or pinned host memory.
        unsafe {
            self.xmv(m.up_ty, p_up.cast(), p_tiles, ntiles, tile_max, p_arow, rt.lq.ptr().cast(), rt.ld.fp(), yu.fp(), ef, lat)?;
            ffi::check((k.act)(self.raw(), yu.fp(), (ne_ * ef) as i64), "act")?;
            ffi::check((k.q8k)(self.raw(), yu.fp(), uq.ptr().cast(), ud.fp(), ne_ as i64, ef as i64), "q8k")?;
            self.xmv(m.down_ty, p_dn.cast(), p_tiles, ntiles, tile_max, std::ptr::null(), uq.ptr().cast(), ud.fp(), yd.fp(), lat, ef)?;
            ffi::check((k.combine)(self.raw(), yd.fp(), p_at, rt.wts.fp(), rt.latent.fp(), t as i64, kk as i64, lat as i64), "combine")?;
        }
        self.moe_tail(m, rt, t, y)
    }

    /// The stream after the copies not yet waited for into the slots it reads now (`slots`; None: every slot)
    fn await_pending_of(&self, slots: Option<&[usize]>) -> Result<()> {
        let last = {
            let mut guard = self.cache.lock().unwrap();
            let Some(c) = guard.as_mut() else { return Ok(()) };
            let m = match slots {
                Some(v) => v.iter().map(|&j| c.pend[j]).max().unwrap_or(0),
                None => c.pend.iter().copied().max().unwrap_or(0),
            };
            if m <= c.awaited {
                return Ok(());
            }
            c.awaited = m;
            m
        };
        self.gpu.await_ticket(last)
    }

    fn await_pending(&self) -> Result<()> {
        self.await_pending_of(None)
    }

    /// NS_NC_ROUTE_TRACE: a record a row, little-endian: u32 the pass's number, u32 the row's position, u8 the layer, u8
    /// flags (bit 0: a decode pass, 8 rows or fewer; bit 1: the first row of its pass), u16 a mask of which of the picks
    /// were on the card before the layer placed them (bit i: pick i), u16 x 10 the picks (the router's order)
    fn trace_route(&self, l: usize, t: usize, idv: &[i32]) {
        let Some(rt) = &self.route_trace else { return };
        let kk = self.g.used;
        let (pass, pos) = (rt.pass.load(std::sync::atomic::Ordering::Relaxed), rt.pos.load(std::sync::atomic::Ordering::Relaxed));
        let mut buf = Vec::with_capacity(t * (12 + 2 * kk));
        {
            let guard = self.cache.lock().unwrap();
            for r in 0..t {
                let ids = &idv[r * kk..(r + 1) * kk];
                let mut mask = 0u16;
                if let Some(c) = guard.as_ref() {
                    for (i, &x) in ids.iter().enumerate() {
                        if x >= 0 && (x as usize) < self.g.experts && c.map[l * self.g.experts + x as usize] >= 0 {
                            mask |= 1 << i;
                        }
                    }
                }
                buf.extend(pass.to_le_bytes());
                buf.extend((pos + r as u32).to_le_bytes());
                buf.push(l as u8);
                buf.push(u8::from(t <= 8) | (u8::from(r == 0) << 1));
                buf.extend(mask.to_le_bytes());
                for &x in ids {
                    buf.extend((x as u16).to_le_bytes());
                }
            }
        }
        use std::io::Write;
        let _ = rt.f.lock().unwrap().write_all(&buf);
    }

    /// The latent MoE's second half in decode with the host's experts: the experts on the card multiplied there, the others
    /// by the host's threads meanwhile (the same bits: cpu.rs), their rows put into the card's after; a few of those
    /// uploaded for later (not waited for)
    fn moe_experts_cpu(&self, l: usize, m: &Moe, rt: &Routed, t: usize, y: &DevBuf) -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (lat, kk, ef) = (g.latent, g.used, g.n_ff_exp[l]);
        // (the host's threads woken now, so that they spin, not sleep, when the picks land)
        if self.cpu_wake {
            if let Some(p) = &self.cpu {
                p.wake();
            }
        }
        let t_rb = Instant::now();
        self.gpu.wait_ticket(rt.ticket)?;
        if let Some(gp) = self.gaps.as_ref() {
            *gp.woke.lock().unwrap() = Some(Instant::now());
        }
        self.times.add(1, t_rb.elapsed().as_secs_f64());
        self.prof.mark(&self.gpu, "route wait");
        let idv: Vec<i32> = {
            let io = self.io.lock().unwrap();
            io.as_slice()[rt.side..rt.side + t * kk * 4].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        self.trace_route(l, t, &idv);
        if let Some(tr) = &self.trace {
            use std::io::Write;
            let _ = writeln!(tr.lock().unwrap(), "{l} {t} {}", idv.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        }
        if self.predict_k > 0 {
            let mut pl = self.pred_last.lock().unwrap();
            if pl.0 == l {
                let (hit, used) = (idv.iter().filter(|&&x| pl.1.contains(&(x as usize))).count(), pl.2.iter().filter(|&&x| idv.contains(&(x as i32))).count());
                pl.3[0] += idv.len() as u64;
                pl.3[1] += hit as u64;
                pl.3[2] += pl.2.len() as u64;
                pl.3[3] += used as u64;
                if self.times.on && pl.3[0] >= 64 * 28 * 10 {
                    eprintln!("[nc predict: {:.1} % of the picks predicted a layer ahead; {} uploads ahead, {:.1} % used]", 100.0 * pl.3[1] as f64 / pl.3[0] as f64,
                              pl.3[2], 100.0 * pl.3[3] as f64 / pl.3[2].max(1) as f64);
                    pl.3 = [0; 4];
                }
            }
            pl.0 = usize::MAX;
        }
        let mut order: Vec<usize> = (0..t * kk).collect();
        order.sort_by_key(|&i| (idv[i], i));
        let ne_ = order.len();
        let mut at = vec![0i32; ne_];
        let mut arow = vec![0i32; ne_];
        let mut wup = vec![0u64; ne_];
        let mut wdn = vec![0u64; ne_];
        // each distinct expert: its slot when on the card, else the host's (None)
        let mut place: std::collections::HashMap<usize, Option<(u64, u64)>> = std::collections::HashMap::new();
        let mut jobs = Copies::default();
        let mut up_slots = Vec::new();
        let mut read_slots = Vec::new();
        let (mut misses, mut jobs_now, mut now_slots) = (Vec::new(), Copies::default(), Vec::new());
        {
            let mut guard = self.cache.lock().unwrap();
            let c = guard.as_mut().ok_or_else(|| e("the host's experts need the expert cache"))?;
            c.clock += 1;
            let base = c.slots.ptr() as u64;
            for &i in &order {
                let ex = idv[i] as usize;
                if ex >= g.experts {
                    return Err(e(format!("layer {l}: expert {ex} routed")));
                }
                if place.contains_key(&ex) {
                    continue;
                }
                let key = l * g.experts + ex;
                if c.map[key] >= 0 {
                    c.hits += 1;
                    self.times.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let slot = c.map[key] as usize;
                    c.stamp[slot] = c.clock;
                    read_slots.push(slot);
                    let at = base + (slot * c.slot_bytes) as u64;
                    place.insert(ex, Some((at, at + c.down_at as u64)));
                } else {
                    c.direct += 1;
                    self.times.miss.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    place.insert(ex, None);
                    misses.push(ex);
                }
            }
            // NS_NC_SPLIT: some of the misses uploaded and multiplied on the card in this pass while the host does the
            // rest, as many as end soonest by the copy's and the host's costs an expert
            let now = match self.split.filter(|_| t >= 2) {
                Some((tp, th)) => (0..=misses.len()).min_by_key(|&u| ((u as f64 * tp).max((misses.len() - u) as f64 * th) * 1e3) as u64).unwrap_or(0),
                None => 0,
            };
            for (j, &ex) in misses.iter().enumerate() {
                let key = l * g.experts + ex;
                if j < now {
                    if let Some(v) = c.victim() {
                        c.upload(v, key, m, ex, &mut jobs_now);
                        c.stamp[v] = c.clock;
                        c.swapped += 1;
                        now_slots.push(v);
                        let at = base + (v * c.slot_bytes) as u64;
                        place.insert(ex, Some((at, at + c.down_at as u64)));
                    }
                } else if up_slots.len() < self.cpu_upload.saturating_sub(now) {
                    if let Some(v) = c.victim() {
                        // (mapped now, read by a later pass after its copy: await_pending)
                        c.upload(v, key, m, ex, &mut jobs);
                        c.stamp[v] = c.clock;
                        c.swapped += 1;
                        up_slots.push(v);
                    }
                }
            }
        }
        if let Some(tk) = self.send(jobs_now)? {
            if let Some(c) = self.cache.lock().unwrap().as_mut() {
                for &v in &now_slots {
                    c.pend[v] = tk;
                }
            }
        }
        read_slots.extend(now_slots);
        // NS_NC_PREDICT: the next MoE layer's predicted picks not on the card go up now (not waited for: that layer's
        // products wait for their copies)
        if let Some((l2, np)) = rt.pred {
            let pids: Vec<usize> = {
                let pio = self.pio.lock().unwrap();
                pio.as_slice()[(l & 1) * 4096..(l & 1) * 4096 + np * 4].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect()
            };
            let mut ups = Vec::new();
            if let (Some(c), Ffn::Moe(m2)) = (self.cache.lock().unwrap().as_mut(), &self.layers[l2].ffn) {
                for &ex in &pids {
                    if ex >= g.experts || ups.len() >= self.predict_up {
                        continue;
                    }
                    let key = l2 * g.experts + ex;
                    if c.map[key] >= 0 {
                        continue;
                    }
                    let Some(v) = c.victim() else { break };
                    c.upload(v, key, m2, ex, &mut jobs);
                    c.stamp[v] = c.clock;
                    c.prefetched += 1;
                    up_slots.push(v);
                    ups.push(ex);
                }
            }
            let mut pl = self.pred_last.lock().unwrap();
            pl.0 = l2;
            pl.1 = pids;
            pl.2 = ups;
        }
        if let Some(tk) = self.send(jobs)? {
            if let Some(c) = self.cache.lock().unwrap().as_mut() {
                for v in up_slots {
                    c.pend[v] = tk;
                }
            }
        }
        // the card's tiles (its experts' entries); the host's entries (entry, expert, place)
        let mut tiles: Vec<i32> = Vec::new();
        let mut host: Vec<(usize, usize, usize)> = Vec::new();
        for (p, &i) in order.iter().enumerate() {
            let ex = idv[i] as usize;
            at[i] = p as i32;
            arow[p] = (i / kk) as i32;
            match place[&ex] {
                Some((pu, pd)) => {
                    wup[p] = pu;
                    wdn[p] = pd;
                    let cont = tiles.len() >= 2 && {
                        let (f0, c0) = (tiles[tiles.len() - 2] as usize, tiles[tiles.len() - 1]);
                        idv[order[f0]] as usize == ex && c0 < 8
                    };
                    if cont {
                        *tiles.last_mut().unwrap() += 1;
                    } else {
                        tiles.extend([p as i32, 1]);
                    }
                }
                None => host.push((i, ex, p)),
            }
        }
        let ntiles = tiles.len() / 2;
        let tile_max = tiles.chunks(2).map(|c| c[1]).max().unwrap_or(1) as i64;
        let mut io = self.io.lock().unwrap();
        let mo = rt.side + self.io_meta;
        let mb = &mut io.as_mut_slice()[mo..rt.side + self.io_half];
        let mut w = 0;
        for v in wup.iter().chain(&wdn) {
            mb[w..w + 8].copy_from_slice(&v.to_le_bytes());
            w += 8;
        }
        for v in at.iter().chain(&arow).chain(&tiles) {
            mb[w..w + 4].copy_from_slice(&v.to_le_bytes());
            w += 4;
        }
        drop(io);
        let base = (self.io_dev + mo as u64) as *const u8;
        // SAFETY: offsets inside the tables as written above.
        let (p_up, p_dn, p_at, p_arow, p_tiles) = unsafe {
            (base, base.add(ne_ * 8), base.add(ne_ * 16).cast::<i32>(), base.add(ne_ * 20).cast::<i32>(), base.add(ne_ * 24).cast::<i32>())
        };
        self.await_pending_of(Some(&read_slots))?;
        if let Some(gp) = self.gaps.as_ref() {
            gp.upl(&self.gpu)?;
        }
        self.prof.mark(&self.gpu, "plan+upload issue");
        let (yu, uq, ud) = (a.f32(ne_ * ef)?, a.bytes(ne_ * ef)?, a.f32(ne_ * ef / 256)?);
        let yd = a.f32(ne_ * lat)?;
        if ntiles > 0 {
            // SAFETY: as moe_experts: the card's tiles only (the host's rows come after).
            unsafe {
                self.xmv(m.up_ty, p_up.cast(), p_tiles, ntiles, tile_max, p_arow, rt.lq.ptr().cast(), rt.ld.fp(), yu.fp(), ef, lat)?;
                ffi::check((k.act)(self.raw(), yu.fp(), (ne_ * ef) as i64), "act")?;
                ffi::check((k.q8k)(self.raw(), yu.fp(), uq.ptr().cast(), ud.fp(), ne_ as i64, ef as i64), "q8k")?;
                self.xmv(m.down_ty, p_dn.cast(), p_tiles, ntiles, tile_max, std::ptr::null(), uq.ptr().cast(), ud.fp(), yd.fp(), lat, ef)?;
            }
        }
        if !host.is_empty() {
            let t_he = Instant::now();
            self.host_experts(l, m, rt, &host)?;
            self.times.add(2, t_he.elapsed().as_secs_f64());
            if let Some(gp) = self.gaps.as_ref() {
                gp.tail(&self.gpu)?;
            }
            self.prof.mark(&self.gpu, "host experts");
            let cb = (self.cio_dev + rt_cio(rt, self.cio_half) as u64) as *const u8;
            // SAFETY: the host's rows [n][latent] then their places, in the mapped half written by host_experts.
            unsafe {
                let rows = cb.add(8 * lat + 8 * lat / 256 * 4);
                let pos = rows.add(8 * kk * lat * 4);
                ffi::check((k.rows_put)(self.raw(), rows.cast(), pos.cast(), host.len() as i64, lat as i64, yd.fp()), "host rows")?;
            }
            self.prof.mark(&self.gpu, "rows put");
        }
        // SAFETY: the weighted sum of the entries' rows into the latent rows.
        ffi::check(unsafe { (k.combine)(self.raw(), yd.fp(), p_at, rt.wts.fp(), rt.latent.fp(), t as i64, kk as i64, lat as i64) }, "combine")?;
        self.moe_tail(m, rt, t, y)
    }

    /// The host's experts (entry, expert, place): up, the middle, down on the pool from the latent rows' int8 form in
    /// mapped memory, the rows and their places written into the mapped half after it
    fn host_experts(&self, l: usize, m: &Moe, rt: &Routed, host: &[(usize, usize, usize)]) -> Result<()> {
        if let Some(q) = &m.iq2 {
            return self.host_experts_iq2(l, q, rt, host);
        }
        let g = &self.g;
        let (lat, kk, ef) = (g.latent, g.used, g.n_ff_exp[l]);
        let pool = self.cpu.as_ref().unwrap();
        let off = rt_cio(rt, self.cio_half);
        let mut cio = self.cio.lock().unwrap();
        let cb = &mut cio.as_mut_slice()[off..off + self.cio_half];
        let (lq_all, rest) = cb.split_at_mut(8 * lat);
        let (ld_b, rest) = rest.split_at_mut(8 * lat / 256 * 4);
        let (rows_b, rest) = rest.split_at_mut(8 * kk * lat * 4);
        let pos_b = &mut rest[..host.len() * 4];
        // SAFETY: int8 bytes as i8; the scales (4-aligned in the page-aligned buffer) as floats.
        let lq: &[i8] = unsafe { std::slice::from_raw_parts(lq_all.as_ptr().cast(), lq_all.len()) };
        let ld: &[f32] = unsafe { std::slice::from_raw_parts(ld_b.as_ptr().cast(), ld_b.len() / 4) };
        let n = host.len();
        let tokens = rt_tokens(host, kk);
        // the latent rows' group sums
        let mut s16 = vec![0i32; 8 * lat / 16];
        for &r in &tokens {
            cpu::sums16(&lq[r * lat..(r + 1) * lat], &mut s16[r * lat / 16..(r + 1) * lat / 16]);
        }
        let mut mid = self.cpu_mid.lock().unwrap();
        let (mu, mq, md, ms) = &mut *mid;
        mu.resize(n * ef, 0.0);
        mq.resize(n * ef, 0);
        md.resize(n * ef / 256, 0.0);
        ms.resize(n * ef / 16, 0);
        let (up, down) = (m.up.as_slice(), m.down.as_slice());
        let (ub, db) = (m.up_bytes, m.down_bytes);
        // up: 256 rows a part (a block of the middle row: its act, int8 form and sums done by the same part - each is
        // a 256-value block's own, so no step waits for the whole row)
        // (entries sharing an expert - adjacent, the list is by expert - in one part each: the part's weights read from
        // memory once, the later rows' from the cache; each row's numbers as alone)
        let mut groups: Vec<(usize, usize)> = Vec::new();
        for (j, h) in host.iter().enumerate() {
            match groups.last_mut() {
                Some(gr) if self.cpu_group && host[gr.0].1 == h.1 => gr.1 = j + 1,
                _ => groups.push((j, j + 1)),
            }
        }
        let ng = groups.len();
        let upp = ef.div_ceil(256);
        let (mu_p, mq_p, md_p, ms_p) = (mu.as_mut_ptr() as usize, mq.as_mut_ptr() as usize, md.as_mut_ptr() as usize, ms.as_mut_ptr() as usize);
        pool.run(ng * upp, &|part| {
            let (gi, c) = (part / upp, part % upp);
            for j in groups[gi].0..groups[gi].1 {
            let (i, ex, _) = host[j];
            let r = i / kk;
            let (r0, r1) = (c * 256, ((c + 1) * 256).min(ef));
            // SAFETY: part (j, c) writes block c of entry j's middle row only (rows r0..r1, its scale, its sums).
            let (y, q, d, sm) = unsafe {
                (std::slice::from_raw_parts_mut((mu_p as *mut f32).add(j * ef + r0), r1 - r0),
                 std::slice::from_raw_parts_mut((mq_p as *mut i8).add(j * ef + r0), r1 - r0),
                 std::slice::from_raw_parts_mut((md_p as *mut f32).add((j * ef + r0) / 256), (r1 - r0) / 256),
                 std::slice::from_raw_parts_mut((ms_p as *mut i32).add((j * ef + r0) / 16), (r1 - r0) / 16))
            };
            cpu::rows_fast(m.up_ty, &up[ex * ub..(ex + 1) * ub], lat, &lq[r * lat..(r + 1) * lat], &ld[r * lat / 256..(r + 1) * lat / 256],
                           &s16[r * lat / 16..(r + 1) * lat / 16], r0, r1, y);
            for v in y.iter_mut() {
                *v = cpu::act(*v);
            }
            cpu::q8k(y, q, d);
            cpu::sums16(q, sm);
            }
        });
        // down: 32 rows a part (more parts than threads when a layer has one or two of the host's experts), into the
        // mapped rows
        let dnp = lat.div_ceil(32);
        let rows_p = rows_b.as_mut_ptr() as usize;
        let (mq, md, ms) = (&*mq, &*md, &*ms);
        pool.run(ng * dnp, &|part| {
            let (gi, c) = (part / dnp, part % dnp);
            for j in groups[gi].0..groups[gi].1 {
            let ex = host[j].1;
            let (r0, r1) = (c * 32, ((c + 1) * 32).min(lat));
            // SAFETY: part (j, c) writes rows r0..r1 of host row j only (the mapped buffer is 4-aligned).
            let y = unsafe { std::slice::from_raw_parts_mut((rows_p as *mut f32).add(j * lat + r0), r1 - r0) };
            cpu::rows_fast(m.down_ty, &down[ex * db..(ex + 1) * db], ef, &mq[j * ef..(j + 1) * ef], &md[j * ef / 256..(j + 1) * ef / 256],
                           &ms[j * ef / 16..(j + 1) * ef / 16], r0, r1, y);
            }
        });
        for (j, h) in host.iter().enumerate() {
            pos_b[j * 4..j * 4 + 4].copy_from_slice(&(h.2 as i32).to_le_bytes());
        }
        Ok(())
    }

    /// host_experts from the IQ2 copies: the latent rows (the card's int8 form, as floats) and the middle rows as the IQ2
    /// product's activations, up a 256 rows a part, down 32
    fn host_experts_iq2(&self, l: usize, q: &Iq2Exp, rt: &Routed, host: &[(usize, usize, usize)]) -> Result<()> {
        let g = &self.g;
        let (lat, kk, ef) = (g.latent, g.used, g.n_ff_exp[l]);
        let pool = self.cpu.as_ref().unwrap();
        let off = rt_cio(rt, self.cio_half);
        let mut cio = self.cio.lock().unwrap();
        let cb = &mut cio.as_mut_slice()[off..off + self.cio_half];
        let (lq_all, rest) = cb.split_at_mut(8 * lat);
        let (ld_b, rest) = rest.split_at_mut(8 * lat / 256 * 4);
        let (rows_b, rest) = rest.split_at_mut(8 * kk * lat * 4);
        let pos_b = &mut rest[..host.len() * 4];
        // SAFETY: int8 bytes as i8; the scales (4-aligned in the page-aligned buffer) as floats.
        let lq: &[i8] = unsafe { std::slice::from_raw_parts(lq_all.as_ptr().cast(), lq_all.len()) };
        let ld: &[f32] = unsafe { std::slice::from_raw_parts(ld_b.as_ptr().cast(), ld_b.len() / 4) };
        let n = host.len();
        let tokens = rt_tokens(host, kk);
        let mut acts: Vec<Option<iq2::Act>> = (0..8).map(|_| None).collect();
        for &r in &tokens {
            let x: Vec<f32> = (0..lat).map(|i| lq[r * lat + i] as f32 * ld[r * lat / 256 + i / 256]).collect();
            acts[r] = Some(iq2::Act::new(q.up_ty, &x, iq2::LOSS));
        }
        let mut mu = vec![0f32; n * ef];
        let (urb, drb) = (iq2::blocks::row_bytes(q.up_ty, lat), iq2::blocks::row_bytes(q.down_ty, ef));
        let (up, down) = (q.up.as_slice(), q.down.as_slice());
        let upp = ef.div_ceil(256);
        let mu_p = mu.as_mut_ptr() as usize;
        pool.run(n * upp, &|part| {
            let (j, c) = (part / upp, part % upp);
            let (i, ex, _) = host[j];
            let (r0, r1) = (c * 256, ((c + 1) * 256).min(ef));
            let a = acts[i / kk].as_ref().unwrap();
            // SAFETY: rows r0..r1 of expert ex's up matrix; part (j, c) writes those rows of entry j's middle row only.
            unsafe {
                let w = up.as_ptr().add(ex * q.up_bytes + r0 * urb);
                let o = (mu_p as *mut f32).add(j * ef + r0);
                iq2::rows(q.up_ty, w, r1 - r0, lat, &[a], &[o]);
                for v in std::slice::from_raw_parts_mut(o, r1 - r0) {
                    *v = cpu::act(*v);
                }
            }
        });
        let mut macts: Vec<Option<iq2::Act>> = (0..n).map(|_| None).collect();
        let ma_p = macts.as_mut_ptr() as usize;
        let mu_r = &mu;
        pool.run(n, &|j| {
            // SAFETY: part j writes entry j's activation only.
            unsafe { *(ma_p as *mut Option<iq2::Act>).add(j) = Some(iq2::Act::new(q.down_ty, &mu_r[j * ef..(j + 1) * ef], iq2::LOSS_MIDDLE)) };
        });
        let dnp = lat.div_ceil(32);
        let rows_p = rows_b.as_mut_ptr() as usize;
        let macts = &macts;
        pool.run(n * dnp, &|part| {
            let (j, c) = (part / dnp, part % dnp);
            let ex = host[j].1;
            let (r0, r1) = (c * 32, ((c + 1) * 32).min(lat));
            // SAFETY: rows r0..r1 of expert ex's down matrix into rows r0..r1 of host row j (the mapped buffer, 4-aligned).
            unsafe {
                let w = down.as_ptr().add(ex * q.down_bytes + r0 * drb);
                iq2::rows(q.down_ty, w, r1 - r0, ef, &[macts[j].as_ref().unwrap()], &[(rows_p as *mut f32).add(j * lat + r0)]);
            }
        });
        for (j, h) in host.iter().enumerate() {
            pos_b[j * 4..j * 4 + 4].copy_from_slice(&(h.2 as i32).to_le_bytes());
        }
        Ok(())
    }

    /// The experts' weighted sum (in rt.latent): its norm, latent_up, added into y
    fn moe_tail(&self, m: &Moe, rt: &Routed, t: usize, y: &DevBuf) -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (ne, lat) = (g.n_embd, g.latent);
        self.prof.mark(&self.gpu, "experts");
        let ln = a.f32(t * lat)?;
        self.rms(&rt.latent, &m.routed_norm, &ln, t, lat)?;
        let lu = a.f32(t * ne)?;
        self.mm(&m.latent_up, &ln, &mut Vec::new(), t, &lu)?;
        // SAFETY: y (the shared expert's output) = y + lu, t x n_embd floats.
        ffi::check(unsafe { (k.add2)(self.raw(), y.fp(), lu.fp(), y.fp(), (t * ne) as i64) }, "add")?;
        self.prof.mark(&self.gpu, "latent up");
        Ok(())
    }

    /// Whether a device address is in the expert cache's slots
    fn cache_owns(&self, at: u64) -> bool {
        self.cache.lock().unwrap().as_ref().is_some_and(|c| {
            let b = c.slots.ptr() as u64;
            at >= b && at < b + c.slots.len as u64
        })
    }

    /// The shared expert: y = down(act(up(fx)))
    fn shared(&self, m: &Moe, fx: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        let a = &self.arena;
        let su = a.f32(t * m.up_sh.rows)?;
        self.mm(&m.up_sh, fx, &mut Vec::new(), t, &su)?;
        // SAFETY: t x n_ff_exp floats in place.
        ffi::check(unsafe { (self.k.act)(self.raw(), su.fp(), (t * m.up_sh.rows) as i64) }, "act")?;
        self.mm(&m.down_sh, &su, &mut Vec::new(), t, y)
    }

    fn feed_until(&self, s: &mut NSession, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let mut read = 0;
        let mut last = Vec::new();
        for c in tokens.chunks(self.chunk) {
            if read > 0 && stop(read) {
                break;
            }
            last = self.pass(s, c, 1, tap)?.pop().unwrap_or_default();
            read += c.len();
        }
        Ok((read, last))
    }

    fn new_session(&self, max_ctx: usize) -> Result<NSession> {
        let g = &self.g;
        let own = max_ctx.min(self.kv_vram);
        let mut st = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            if g.attn[l] {
                let (kc, vc, ik) = (DevBuf::new(&self.gpu, own * g.head * 2)?, DevBuf::new(&self.gpu, own * g.head * 2)?,
                                    DevBuf::new(&self.gpu, own * g.idx_dim * 2)?);
                st.push(LState::Mqa { k: kc, v: vc, ik });
            } else {
                let ch = g.gh * (g.gk + 3 * g.gk + 3 * g.gv);
                let (conv, s) = (DevBuf::new(&self.gpu, 3 * ch * 4)?, DevBuf::new(&self.gpu, g.gh * g.gv * g.gk * 4)?);
                conv.fill(0)?;
                s.fill(0)?;
                st.push(LState::Gdp { conv, s });
            }
        }
        let mtp = match &self.mtp {
            Some(_) => Some(Box::new(self.mtp_session(own)?)),
            None => None,
        };
        let df = match &self.df {
            Some(_) => Some(Box::new(self.df_session(own)?)),
            None => None,
        };
        Ok(NSession { pos: 0, max_ctx, st, last_rows: 0, own, long: false, host: None, view: None, mtp, snaps: None, df,
                      id: SESSION_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed), gen: 0 })
    }

    /// keeps the first `keep` rows of the last (verify) pass
    fn roll_back(&self, s: &mut NSession, keep: usize) -> Result<()> {
        if keep == s.last_rows {
            return Ok(());
        }
        if keep == 0 || keep > s.last_rows || s.last_rows > 8 || s.snaps.is_none() {
            return Err(e(format!("keeping {keep} of a pass of {} rows", s.last_rows)));
        }
        // the delta layers' states after row keep - 1; the attention rows past it are written over by the next pass
        let sn = s.snaps.as_ref().unwrap();
        let mut j = 0;
        for st in &s.st {
            if let LState::Gdp { conv, s: state } = st {
                conv.copy_within(0, &sn[keep - 1][2 * j], 0, conv.len)?;
                state.copy_within(0, &sn[keep - 1][2 * j + 1], 0, state.len)?;
                j += 1;
            }
        }
        let gone = s.last_rows - keep;
        s.pos -= gone;
        s.last_rows = keep;
        if let Some(m) = s.mtp.as_mut() {
            m.pending.copy_within(0, &m.last_hn, (keep - 1) * self.g.n_embd * 4, self.g.n_embd * 4)?;
            m.preds.clear();
            let n = m.lag.len().saturating_sub(gone);
            m.lag.truncate(n);
        }
        if let Some(d) = s.df.as_mut() {
            d.lag = d.lag.saturating_sub(gone);
        }
        Ok(())
    }

    /// The bytes of layer state i a checkpoint keeps: the states whole, the caches' first pos rows
    fn state_bufs(&self, s: &NSession, pos: usize) -> Vec<(usize, usize)> {
        // (buffer index within the layer, bytes)
        let g = &self.g;
        let mut v = Vec::new();
        for st in &s.st {
            match st {
                LState::Gdp { conv, s } => v.extend([(0, conv.len), (1, s.len)]),
                LState::Mqa { .. } => v.extend([(0, pos * g.head * 2), (1, pos * g.head * 2), (2, pos * g.idx_dim * 2)]),
            }
        }
        v
    }
}

fn layer_buf(st: &LState, i: usize) -> &DevBuf {
    match (st, i) {
        (LState::Gdp { conv, .. }, 0) => conv,
        (LState::Gdp { s, .. }, _) => s,
        (LState::Mqa { k, .. }, 0) => k,
        (LState::Mqa { v, .. }, 1) => v,
        (LState::Mqa { ik, .. }, _) => ik,
    }
}

fn layer_bufs(st: &LState) -> Vec<&DevBuf> {
    match st {
        LState::Gdp { conv, s } => vec![conv, s],
        LState::Mqa { k, v, ik } => vec![k, v, ik],
    }
}

impl Engine for Nc {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn load_bytes(&self) -> u64 {
        self.load_bytes
    }
    fn has_draft(&self) -> bool {
        self.mtp.is_some() || self.df.is_some()
    }
    fn prefill_chunk(&self) -> usize {
        self.chunk
    }
    fn max_verify(&self) -> usize {
        // (a verify pass of up to 8 rows rolls back: the delta layers' states after each row are kept)
        8
    }
    fn max_ctx(&self) -> Option<usize> {
        // (past the card's own rows a context's rows go to host memory: the model's own context)
        Some(if self.cache.lock().unwrap().is_some() { self.g.ctx } else { self.fit.min(self.g.ctx) })
    }
    fn cache_fingerprint(&self) -> String {
        "nemochonk f16-kv f32-state nsnemoc-1".into()
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(self.new_session(max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let s = sess_mut(s)?;
        for st in &s.st {
            if let LState::Gdp { conv, s } = st {
                conv.fill(0)?;
                s.fill(0)?;
            }
        }
        s.pos = 0;
        s.last_rows = 0;
        s.long = false;
        s.gen += 1;
        if let Some(m) = s.mtp.as_mut() {
            m.s.pos = 0;
            m.pending.fill(0)?;
            m.preds.clear();
            m.lag.clear();
            m.skip = 0;
        }
        if let Some(d) = s.df.as_mut() {
            d.lag = 0;
            d.done = 0;
        }
        self.drop_mirror(Some(s.id))?;
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        let dst = sess_mut(dst)?;
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        dst.gen += 1;
        dst.long = false;
        dst.pos = 0;
        if src.pos > dst.own {
            self.go_long(dst)?;
        }
        let sizes = self.state_bufs(src, src.pos);
        let mut it = sizes.iter();
        let mut j = 0;
        for (ds, ss) in dst.st.iter().zip(&src.st) {
            for (i, sb) in layer_bufs(ss).into_iter().enumerate() {
                let &(_, n) = it.next().unwrap();
                let from = if src.long && matches!(ss, LState::Mqa { .. }) { src.host.as_ref().unwrap().side(j, i) } else { sb };
                let to = if dst.long && matches!(ds, LState::Mqa { .. }) { dst.host.as_ref().unwrap().side(j, i) } else { layer_buf(ds, i) };
                to.copy_within(0, from, 0, n)?;
            }
            if matches!(ss, LState::Mqa { .. }) {
                j += 1;
            }
        }
        self.gpu.sync()?;
        dst.pos = src.pos;
        dst.last_rows = 0;
        // (the MTP block's rows are not copied: its drafts only get worse until it has seen the context again)
        if let Some(m) = dst.mtp.as_mut() {
            m.preds.clear();
            m.lag.clear();
            m.skip = 0;
        }
        Ok(())
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(Nc::feed_until(self, sess_mut(s)?, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        Nc::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.pass(sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let s = sess_mut(s)?;
        let mut out = Vec::new();
        let n_out = n_out.min(tokens.len());
        let first_out = tokens.len() - n_out;
        let mut r = 0;
        for c in tokens.chunks(self.chunk) {
            let end = r + c.len();
            let want = end.saturating_sub(first_out.max(r));
            out.extend(self.pass(s, c, want.max(1), tap)?.into_iter().skip(if want == 0 { 1 } else { 0 }));
            r = end;
        }
        Ok(out)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        self.roll_back(sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(sess_mut(s)?, &[*t], 1, tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }
    fn decoder(&self, logits: Vec<f32>, _draft: bool) -> Decoder {
        Decoder::new(NDecoder { logits: Some(logits), next: None, draft: _draft && (self.mtp_drafts > 0 && self.mtp.is_some() || self.df.is_some()), made: 0, took: 0 })
    }
    fn decoder_after(&self, next: u32, _draft: bool) -> Decoder {
        Decoder::new(NDecoder { logits: None, next: Some(next), draft: _draft && (self.mtp_drafts > 0 && self.mtp.is_some() || self.df.is_some()), made: 0, took: 0 })
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<NDecoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let greedy = smp.greedy();
        let y = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => smp.sample(&l),
            (None, Some(x)) if d.draft => {
                // the MTP block's drafts after x, one verify pass of x and them, the picks while they match (each pick
                // from its own row's logits: the same tokens a pass at a time gives); the pass rolled back to the rows kept
                let s = sess_mut(s)?;
                let drafts = if self.df.is_some() && !(self.draft_mtp && self.mtp.is_some()) {
                    // the drafter's picks while their running product of probabilities stays above NS_NC_DF_TAU
                    let (toks, probs) = self.df_draft(s, x)?;
                    let tau = self.df.as_ref().unwrap().tau;
                    let mut cum = 1.0f32;
                    let mut k = 0;
                    for p in &probs {
                        cum *= p;
                        if cum < tau {
                            break;
                        }
                        k += 1;
                    }
                    toks[..k].to_vec()
                } else {
                    self.mtp_draft(s, x, self.mtp_drafts)?
                };
                let toks = [&[x][..], &drafts[..]].concat();
                let out = match self.pass_out(s, &toks, toks.len(), greedy, tap)? {
                    NcOut::Ids(ids) => {
                        let mut out = Vec::with_capacity(ids.len());
                        for (i, &z) in ids.iter().enumerate() {
                            smp.record(&[], z);
                            out.push(z);
                            if i >= drafts.len() || z != drafts[i] {
                                break;
                            }
                        }
                        out
                    }
                    NcOut::Logits(rows) => {
                        let mut out = Vec::with_capacity(rows.len());
                        for (i, l) in rows.iter().enumerate() {
                            let z = smp.sample(l);
                            out.push(z);
                            if i >= drafts.len() || z != drafts[i] {
                                break;
                            }
                        }
                        out
                    }
                };
                d.made += drafts.len() as u64;
                d.took += (out.len() - 1) as u64;
                self.draft_stat(drafts.len(), out.len() - 1);
                self.roll_back(s, out.len())?;
                d.next = out.last().copied();
                return Ok(out);
            }
            (None, Some(x)) => match self.pass_out(sess_mut(s)?, &[x], 1, greedy, tap)? {
                NcOut::Ids(ids) => {
                    smp.record(&[], ids[0]);
                    ids[0]
                }
                NcOut::Logits(mut v) => smp.sample(&v.pop().unwrap_or_default()),
            },
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        d.next = Some(y);
        Ok(vec![y])
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let s = sess(s)?;
        let sizes = self.state_bufs(s, s.pos);
        let mut it = sizes.iter();
        let mut bufs = Vec::with_capacity(sizes.len());
        let mut j = 0;
        for st in &s.st {
            for (i, b) in layer_bufs(st).into_iter().enumerate() {
                let &(_, n) = it.next().unwrap();
                let mut v = vec![0u8; n];
                if s.long && matches!(st, LState::Mqa { .. }) {
                    s.host.as_ref().unwrap().read(j, i, &mut v)?;
                } else {
                    b.read(0, &mut v)?;
                }
                bufs.push(v);
            }
            if matches!(st, LState::Mqa { .. }) {
                j += 1;
            }
        }
        let bytes = bufs.iter().map(|b| b.len()).sum();
        Ok(Checkpoint::new(NCheckpoint { pos: s.pos, bufs, bytes }))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<NCheckpoint>().ok_or_else(|| e("a checkpoint of another engine"))?;
        let s = sess_mut(s)?;
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        let sizes = self.state_bufs(s, ck.pos);
        if sizes.len() != ck.bufs.len() || sizes.iter().zip(&ck.bufs).any(|(z, b)| z.1 != b.len()) {
            return Err(e("a checkpoint of another shape"));
        }
        s.gen += 1;
        s.long = false;
        s.pos = 0;
        if ck.pos > s.own {
            self.go_long(s)?;
        }
        let mut it = ck.bufs.iter();
        let mut j = 0;
        let long = s.long;
        let NSession { st: sts, host, .. } = s;
        for st in sts.iter() {
            for (i, b) in layer_bufs(st).into_iter().enumerate() {
                let v = it.next().unwrap();
                if long && matches!(st, LState::Mqa { .. }) {
                    host.as_mut().unwrap().write(j, i, v)?;
                } else {
                    b.write(0, v)?;
                }
            }
            if matches!(st, LState::Mqa { .. }) {
                j += 1;
            }
        }
        s.pos = ck.pos;
        s.last_rows = 0;
        // (the MTP block's rows are not in a checkpoint: its drafts only get worse until it has seen the context again)
        if let Some(m) = s.mtp.as_mut() {
            m.preds.clear();
            m.lag.clear();
            m.skip = 0;
        }
        Ok(())
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(read_checkpoint(r)?))
    }
    fn expert_stats(&self) -> nextcuda_llm::ExpertStats {
        let c = self.cache.lock().unwrap();
        match c.as_ref() {
            Some(c) => nextcuda_llm::ExpertStats { vram_hits: c.hits, swapped_in: c.swapped, from_host: c.swapped, read_direct: c.direct, prefetched: c.prefetched, prefetch_used: 0 },
            None => nextcuda_llm::ExpertStats::default(),
        }
    }
    fn sees(&self) -> bool {
        self.vision.is_some()
    }
    /// A picture's span: (positions, 1), its ids `key | i` for i in the span (crate::vision)
    fn add_picture(&self, key: u32, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize)> {
        let v = self.vision.as_ref().ok_or_else(|| e("this model takes no pictures (NS_NC_VISION: the projector)"))?;
        Ok((v.add(key, rgb, w, h)?, 1))
    }
    fn picture_marker(&self) -> Option<&'static str> {
        self.vision.as_ref().map(|_| vision::MARKER)
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        vec![GpuInfo { index: self.gpu.index, name: self.gpu.name.clone(), pci: self.gpu.pci.clone(), total, free, layers: (0, self.g.layers as u64),
                       expert_slots: self.cache.lock().unwrap().as_ref().map_or(0, |c| c.n), host_slots: self.g.experts * self.g.n_ff_exp.iter().filter(|x| **x > 0).count() }]
    }
}
