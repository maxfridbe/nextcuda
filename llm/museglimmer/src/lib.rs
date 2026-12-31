//! Muse Glimmer 30B (`muse-glimmer`, Meta's dense agentic model; llama.cpp's src/models/muse-glimmer.cpp): the token rows
//! RMS-normed, then 52 layers - an RMS norm, gated attention (32 query / 2 key heads of 128, per-head q / k norms, a
//! sigmoid gate from its own projection of the normed rows before the output projection), its own RMS norm (eps 1e-8)
//! before the residual add, an RMS norm, a SwiGLU, its own RMS norm before the add. 39 layers attend over a sliding
//! window of 2,048 with rotary positions (llama.cpp's NORM: adjacent pairs); every fourth over everything without
//! positions. The last norm, the head, the logits x 0.196 then soft-capped at 20. One card, the weights resident.
//!
//! The kernels: this engine's own (`kernels/llm/museglimmer/mg.cu`: the per-head norms with the rotation, the gate, the
//! post norms, the soft cap, the attention over a ring or the whole context, whose rows may see the pass's own keys
//! through a mask - a tree of drafts' hook); the products from the stored blocks are the shared ones (qwen35's tile
//! products on the int8 tensor cores; without the drafter, decode rows take nemotronh's `ns_nh_mmvq_one`: either way a
//! row's sums are the same bits however many rows share the pass), the windowed caches' ring store ergo's. The DFlash2 drafter (`draft.rs`,
//! Meta's `dflash-*.gguf` beside the model) proposes a block a step; one verify pass checks it (a verify row is its
//! one-row pass bit for bit). `kind()` is the registry entry.

mod draft;
mod ffi;
mod long;
mod odds;
mod prof;
mod tree;

use std::any::Any;
use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{Arena, DevBuf, Error, Gpu};
use nextcuda_gguf::{GType, Gguf, Tensor};
use nextcuda_llm::{sampling, At, EngineOption};
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState,
                   Tap};

pub const ARCH: &str = "muse-glimmer";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "tile-opts", env: "NS_MG_TILE_OPTS", value: "0-127", help: "the tile products' scheduling, the same bits either way (default 119: 1 the last wave's rows over every slot, 2 IQ2_S's codebook in shared memory, 4 one input row on a warp-a-row kernel, 16 verify passes on fragment-decoding tiles, 32 those with fewer instructions, 64 IQ2_S's verify passes on them too)", at: At::Load },
    EngineOption { name: "chunk", env: "NS_MG_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default 512)", at: At::Load },
    EngineOption { name: "draft", env: "NS_MG_DRAFT", value: "FILE", help: "the DFlash2 drafter's GGUF (default: a dflash-*.gguf beside the model; none: no drafter)",
                   at: At::Load },
    EngineOption { name: "drafts", env: "NS_MG_DRAFTS", value: "N", help: "tokens drafted a step (default 15, 7 for a chain (NS_MG_TREE=0); at most the drafter's block less one; 0: none)", at: At::Load },
    EngineOption { name: "reserve-mib", env: "NS_MG_RESERVE_MIB", value: "MIB", help: "VRAM left free when planning the largest context (default 300)", at: At::Load },
    EngineOption { name: "tiles-from", env: "NS_MG_TILES_FROM", value: "ROWS", help: "rows from which a product takes the tile kernels (default 1 with the drafter: verify rows cheap, \
                   a decode row 25% slower, drafted text the same as undrafted; 17 without)", at: At::Load },
    EngineOption { name: "tree", env: "NS_MG_TREE", value: "NODES", help: "drafts verified as a tree of at most this many nodes past the committed token (default 31, the most; \
                   0: the drafter's chain of `drafts`)", at: At::Load },
    EngineOption { name: "echo", env: "NS_MG_ECHO", value: "0|1", help: "the context's own continuations offered in the tree (default 1)", at: At::Load },
    EngineOption { name: "plan", env: "NS_MG_PLAN", value: "net|soft", help: "who prices the tree's children: Sneo's fitted planner (net, default) or the lattice's softmax", at: At::Load },
    EngineOption { name: "tree-grow", env: "NS_MG_TREE_GROW", value: "A,B,C", help: "the tree grows past 8, 16, 24 rows only for a next node more likely than these (default 0.01,0.03,0.05)",
                   at: At::Load },
    EngineOption { name: "embed-host", env: "NS_MG_EMBED_HOST", value: "0|1", help: "the token table in mapped host memory (default 1: 0.76 GB more VRAM for context)", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "Muse Glimmer (dense gated attention over sliding windows and full layers, post norms, a soft-capped head; the DFlash2 drafter)",
                 load, info, kernels: None, chat: muse_chat, options: OPTIONS, prepare: None }
}

/// The loaded file carries Meta's 1.5 template (its numeric reasoning strength, the commentary channel): set at load
static V15: AtomicBool = AtomicBool::new(true);

fn muse_chat(messages: &[nextcuda_tok::Message], effort: nextcuda_tok::Effort, tools: &[String]) -> String {
    if V15.load(Ordering::Relaxed) {
        nextcuda_tok::muse15_chat(messages, effort, tools)
    } else {
        nextcuda_tok::muse_chat(messages, effort, tools)
    }
}

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

fn env_usize(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok())
}

/// The model's shape from the file's metadata
#[derive(Clone, Debug)]
pub struct Geometry {
    pub layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub heads: usize,
    pub heads_kv: usize,
    pub head: usize,
    pub theta: f32,
    pub eps: f32,
    pub window: usize,
    /// per layer: over the window with rotary positions
    pub swa: Vec<bool>,
    pub logit_scale: f32,
    pub softcap: f32,
    pub vocab: usize,
    pub ctx: usize,
}

/// The post norms' epsilon (llama.cpp's muse-glimmer.cpp)
const POST_EPS: f32 = 1e-8;
/// The layers whose input rows the drafter reads, at most
const MAX_TAPS: usize = 8;

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).map(|v| v as f32);
        let need = |k: &str| u(k).ok_or_else(|| format!("{ARCH}.{k} missing"));
        let layers = need("block_count")?;
        let swa: Vec<bool> = match f.arch_meta("attention.sliding_window_pattern").and_then(|v| v.as_array()) {
            Some(a) => a.iter().map(|x| x.as_u64().unwrap_or(0) != 0).collect(),
            None => (0..layers).map(|l| l % 4 != 3).collect(),
        };
        if swa.len() != layers {
            return Err(format!("a window pattern of {} for {layers} layers", swa.len()));
        }
        let g = Geometry {
            layers,
            n_embd: need("embedding_length")?,
            n_ff: need("feed_forward_length")?,
            heads: need("attention.head_count")?,
            heads_kv: need("attention.head_count_kv")?,
            head: u("attention.key_length").unwrap_or(128),
            theta: fl("rope.freq_base").unwrap_or(500000.0),
            eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            window: need("attention.sliding_window")?,
            swa,
            logit_scale: fl("logit_scale").unwrap_or(1.0),
            softcap: fl("final_logit_softcapping").unwrap_or(0.0),
            vocab: f.tensor("token_embd.weight").map(|t| t.shape[0] as usize).ok_or("token_embd.weight missing")?,
            ctx: u("context_length").unwrap_or(131072),
        };
        if g.head != 128 || u("attention.value_length").is_some_and(|v| v != 128) {
            return Err(format!("heads of {} (this engine's attention takes heads of 128)", g.head));
        }
        if g.heads % g.heads_kv != 0 || g.heads / g.heads_kv > 16 {
            return Err(format!("{} query heads over {} key heads (at most 16 a key head here)", g.heads, g.heads_kv));
        }
        if f.tensor("blk.0.attn_gate.weight").is_none() || f.tensor("blk.0.post_attention_norm.weight").is_none() {
            return Err("no attention gate or post norms (not Muse Glimmer's layout)".into());
        }
        Ok(g)
    }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = Geometry::read(f)?;
    let windowed = g.swa.iter().filter(|s| **s).count();
    Ok(format!("{ARCH}: {} layers of {} ({windowed} over a window of {} with rotary positions at {}, {} full without), {} / {} heads of {}, \
                a dense SwiGLU of {}, logits x {} capped at {}, vocabulary {}, context {}", g.layers, g.n_embd, g.window, g.theta, g.layers - windowed,
               g.heads, g.heads_kv, g.head, g.n_ff, g.logit_scale, g.softcap, g.vocab, g.ctx))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(Muse::load(f, gpus, o, log)?))
}

/// A matrix in its stored blocks: [rows][cols]
pub(crate) struct Mat {
    pub buf: DevBuf,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
}

struct Layer {
    attn_norm: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    gate: Mat,
    o: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    post_attn: DevBuf,
    ffn_norm: DevBuf,
    ffn_gate: Mat,
    up: Mat,
    down: Mat,
    post_ffn: DevBuf,
}

pub struct Muse {
    /// NS_MG_LONG: the full layers' caches grow, layers' matrices stream from host memory past the card (long.rs)
    long: Option<Mutex<long::Long>>,
    /// the most tokens a session may grow to in the long mode
    long_max: usize,
    /// the layers' matrices when the long mode is off (else long.rs holds them)
    _layer_bufs: Vec<DevBuf>,
    g: Geometry,
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    _slab: DevBuf,
    /// the token table (in mapped host memory by default: a pass reads a few rows of it)
    _embd_host: Option<nextcuda_core::HostBuf>,
    embd: Mat,
    layers: Vec<Layer>,
    out_norm: DevBuf,
    out: Mat,
    arena: Arena,
    chunk: usize,
    /// rows from which a product takes the tile kernels (NS_MG_TILES_FROM)
    tiles_from: usize,
    work: Mutex<()>,
    load_s: f64,
    load_bytes: u64,
    fit: usize,
    df: Option<draft::Draft>,
    drafts: usize,
    /// the layers the drafter reads (their input rows), in order
    taps: Vec<usize>,
    /// verify steps, drafts made, kept (NS_MG_STATS: printed every 64 steps)
    stats: Mutex<(u64, u64, u64)>,
    /// a tree of drafts: its nodes besides the root (NS_MG_TREE; 0: the drafter's chain)
    tree: usize,
    /// the context's echoes offered in the tree (NS_MG_ECHO)
    echo: bool,
    /// Sneo's fitted planner prices the tree's children (NS_MG_PLAN=net; soft: the lattice's softmax)
    plan_net: bool,
    /// the tree's floors past 8, 16, 24 rows (NS_MG_TREE_GROW)
    floors: [f32; 3],
    /// NS_MG_PROF: where a step's time goes
    prof: prof::Prof,
    /// NS_MG_FUSE: the small kernels joined (the same bits; 0: one launch each)
    fuse: bool,
    /// NS_MG_DF_TC: the drafter's attention on the tensor cores (the drafts only)
    pub(crate) df_tc: bool,
    /// NS_MG_DTOP: the drafter's top candidates by ns_mg_dtop (the same result as ns_q35_dsp_topk)
    pub(crate) dtop: bool,
    /// NS_MG_PQ: a post norm's launch also quantizes the next products' input for the tile products (with NS_MG_FUSE)
    pq: bool,
    /// NS_MG_QKV: a verify pass's q, k, v and gate products in one launch where the kernels take them (the same bits; 0:
    /// a launch each)
    qkv_one: bool,
    /// NS_MG_TOP_DEV: a sampled tree's rows' likeliest logits picked on the card (0: each visited row read whole)
    top_dev: bool,
    /// NS_MG_Q5_TILES: Q5_K's tile products in prompt passes (0: the row products, 8 rows a launch)
    q5_tiles: bool,
    /// NS_MG_GREEDY_DOUBT: greedy steps track the target's entropy for the planner too (else its doubt stays 0.3)
    greedy_doubt: bool,
    /// NS_MG_FAST1: one-row products on decode's kernels even from `tiles_from` 1 (other rounding than a verify
    /// pass's: undrafted text then differs from drafted)
    fast1: bool,
    /// NS_MG_DEBUG / NS_MG_STATS cached at load to avoid per-step getenv calls
    debug: bool,
    stats_on: bool,
}

/// A conversation: per layer its keys and values [kv heads][cap][128] half (cap the window and a pass for the windowed
/// layers, the context for the full ones), the drafter's rows
pub struct MSession {
    pub pos: usize,
    max_ctx: usize,
    kv: Vec<(DevBuf, DevBuf, usize)>,
    last_rows: usize,
    df: Option<draft::DfSess>,
    /// the tokens of the cache (where the context repeats: tree drafts' echoes)
    echo: tree::Echo,
    /// the target's recent entropy (nats; a running mean over the rows drawn from, sampled requests): the planner's
    doubt: f32,
}

impl SessionState for MSession {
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

struct MDecoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    draft: bool,
    made: u64,
    took: u64,
}

impl DecoderState for MDecoder {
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

/// A conversation's caches in host memory: per layer its keys then values, [kv heads][kept positions][128] half (the
/// windowed layers keep their window's last positions)
struct MCheckpoint {
    pos: usize,
    bufs: Vec<Vec<u8>>,
    bytes: usize,
}

const MAGIC: &[u8; 8] = b"NSMUSE01";

impl CheckpointState for MCheckpoint {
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

fn read_checkpoint(r: &mut dyn std::io::Read) -> std::io::Result<MCheckpoint> {
    let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b) as usize)
    };
    let mut m = [0u8; 8];
    r.read_exact(&mut m)?;
    if &m != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a museglimmer checkpoint"));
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
    Ok(MCheckpoint { pos, bufs, bytes })
}

/// x's quantized forms for the products that read it: (layout, buffer); layout -1 the decode products' Q8_1 rows
pub(crate) type XQ = Vec<(c_int, DevBuf)>;

fn sess(s: &Session) -> Result<&MSession> {
    s.get::<MSession>().ok_or_else(|| e("a session of another engine"))
}
fn sess_mut(s: &mut Session) -> Result<&mut MSession> {
    s.get_mut::<MSession>().ok_or_else(|| e("a session of another engine"))
}

/// A tree pass's rows (the later phase's hook): each row's position and the pass rows it sees (bit j: row j)
pub(crate) struct TreeRows<'a> {
    pub pos: &'a [i32],
    pub mask: &'a [u32],
}

/// The entropy (nats) of softmax(logits / heat)
fn entropy(l: &[f32], heat: f32) -> f32 {
    let top = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut z, mut zx) = (0f64, 0f64);
    for &x in l {
        let y = ((x - top) / heat) as f64;
        let e = y.exp();
        z += e;
        zx += e * y;
    }
    (z.ln() - zx / z) as f32
}

/// What a pass gives back for its last rows
enum Out {
    Logits(Vec<Vec<f32>>),
    /// the argmaxes, and each row's entropy when asked for
    Ids(Vec<u32>, Vec<f32>),
    /// [rows][vocab] on the GPU (the arena's: read before the next pass)
    Dev(DevBuf),
}

impl Muse {
    pub fn load(f: &Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Muse> {
        let t0 = Instant::now();
        let v15 = f.meta("tokenizer.chat_template").and_then(|v| v.as_str()).is_none_or(|t| t.contains("commentary"));
        V15.store(v15, Ordering::Relaxed);
        let g = Geometry::read(f).map_err(e)?;
        let k = ffi::api()?;
        let gpu = gpus.last().ok_or_else(|| e("no GPU"))?.clone();
        if gpus.len() > 1 {
            log(format!("museglimmer: one card - {} (the others unused)", gpu.name));
        }
        let get = |name: &str| f.tensor(name).ok_or_else(|| e(format!("{name} missing")));
        let embed_host = env_usize("NS_MG_EMBED_HOST").is_none_or(|v| v != 0);
        let mut names: Vec<String> = vec!["output_norm.weight".into(), "output.weight".into()];
        if !embed_host {
            names.push("token_embd.weight".into());
        }
        for l in 0..g.layers {
            for p in ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm",
                      "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm"] {
                names.push(format!("blk.{l}.{p}.weight"));
            }
        }
        // each layer's matrices in a buffer of its own, which can leave the card (long.rs); the norms and the head in the
        // one that stays. NS_MG_LONG=0: one slab, the caches fixed (the program before 2026-12-26)
        let long_env = std::env::var("NS_MG_LONG").ok();
        let long_on = long_env.as_deref() != Some("0");
        const MATS: [&str; 8] = ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
        // per name: (its buffer, its offset); buffer 0 the slab, 1 + l layer l's matrices (long)
        let mut at: Vec<(usize, usize)> = Vec::with_capacity(names.len());
        let mut sizes = vec![0usize; if long_on { 1 + g.layers } else { 1 }];
        let mut places: Vec<long::Place> = (0..if long_on { g.layers } else { 0 }).map(|_| long::Place { off: [0; 8], bytes: 0 }).collect();
        for n in &names {
            let t = get(n)?;
            let b = if long_on {
                let mut it = n.strip_prefix("blk.").map(|r| r.splitn(2, '.'));
                match (it.as_mut().and_then(|i| i.next()).and_then(|x| x.parse::<usize>().ok()), it.as_mut().and_then(|i| i.next())) {
                    (Some(l), Some(rest)) => match MATS.iter().position(|m| rest == format!("{m}.weight")) {
                        Some(j) => {
                            let off = sizes[1 + l].next_multiple_of(256);
                            places[l].off[j] = off;
                            1 + l
                        }
                        None => 0,
                    },
                    _ => 0,
                }
            } else {
                0
            };
            sizes[b] = sizes[b].next_multiple_of(256);
            at.push((b, sizes[b]));
            sizes[b] += t.bytes as usize;
        }
        let total: usize = sizes.iter().sum();
        let mut bufs: Vec<DevBuf> = Vec::with_capacity(sizes.len());
        for &n in &sizes {
            bufs.push(DevBuf::new(&gpu, n.max(256))?);
        }
        for (l, p) in places.iter_mut().enumerate() {
            p.bytes = sizes[1 + l];
        }
        let mut buf = Vec::new();
        for (n, (b, off)) in names.iter().zip(&at) {
            let t = get(n)?;
            buf.resize(t.bytes as usize, 0);
            f.read_into(t, 0, &mut buf).map_err(|x| e(x.0))?;
            bufs[*b].write(*off, &buf)?;
        }
        drop(buf);
        let view = |name: &str| -> Result<DevBuf> {
            let i = names.iter().position(|n| n == name).ok_or_else(|| e(format!("{name} not loaded")))?;
            bufs[at[i].0].view(at[i].1, get(name)?.bytes as usize)
        };
        let mat = |name: &str| -> Result<Mat> {
            let t: &Tensor = get(name)?;
            if t.shape.len() != 2 {
                return Err(e(format!("{name}: not a matrix")));
            }
            // SAFETY: arithmetic only.
            if unsafe { (k.mmvq_supported)(t.ty.code() as c_int) } == 0 {
                return Err(e(format!("{name}: {} (no product for it)", t.ty.name())));
            }
            Ok(Mat { buf: view(name)?, ty: t.ty, rows: t.shape[0] as usize, cols: t.shape[1] as usize })
        };
        let norm = |name: &str| -> Result<DevBuf> {
            let t = get(name)?;
            if t.ty != GType::F32 {
                return Err(e(format!("{name}: {} (a float32 norm expected)", t.ty.name())));
            }
            view(name)
        };
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let n = |p: &str| format!("blk.{l}.{p}.weight");
            layers.push(Layer {
                attn_norm: norm(&n("attn_norm"))?,
                q: mat(&n("attn_q"))?,
                k: mat(&n("attn_k"))?,
                v: mat(&n("attn_v"))?,
                gate: mat(&n("attn_gate"))?,
                o: mat(&n("attn_output"))?,
                q_norm: norm(&n("attn_q_norm"))?,
                k_norm: norm(&n("attn_k_norm"))?,
                post_attn: norm(&n("post_attention_norm"))?,
                ffn_norm: norm(&n("ffn_norm"))?,
                ffn_gate: mat(&n("ffn_gate"))?,
                up: mat(&n("ffn_up"))?,
                down: mat(&n("ffn_down"))?,
                post_ffn: norm(&n("post_ffw_norm"))?,
            });
        }
        let embd_t = get("token_embd.weight")?;
        let (embd_buf, embd_host) = if embed_host {
            let mut hb = nextcuda_core::HostBuf::new(&gpu, embd_t.bytes as usize)?;
            f.read_into(embd_t, 0, hb.as_mut_slice()).map_err(|x| e(x.0))?;
            (hb.device_view(0, embd_t.bytes as usize)?, Some(hb))
        } else {
            (view("token_embd.weight")?, None)
        };
        let embd = Mat { buf: embd_buf, ty: embd_t.ty, rows: g.vocab, cols: g.n_embd };
        let out = mat("output.weight")?;
        let out_norm = norm("output_norm.weight")?;
        // SAFETY: the GPU's handle.
        ffi::check(unsafe { (k.mmq_reserve)(gpu.raw()) }, "the prompt products' room")?;
        // the tile products' options for this process, all the same bits (NS_MG_TILE_OPTS, default 119): 1 the last wave's
        // rows over every slot (FFN gate and up: 156 tiles on 96 slots), 2 IQ2_S's codebook in shared memory, 4 one input
        // row of the wide IQ3_S / IQ3_XXS / IQ2_S / Q4_K matrices on a warp-a-row kernel with the tiles' arithmetic, 16
        // verify-size passes (2..32 rows) of Q4_K, IQ3_XXS and the split IQ3_S matrices with the weights decoded straight
        // into the mma fragments (mr_k), or for long split rows in half-tile blocks, 32 mr_k with fewer instructions (each
        // lane's copies from pointers set once a tile, IQ3_S's index bits, scales and signs from words read once a chunk),
        // 64 IQ2_S's verify passes on mr_k too (two k16 products a piece, a scale each)
        let tile_opts = env_usize("NS_MG_TILE_OPTS").unwrap_or(119) as c_int;
        // SAFETY: a process-wide setting read by the launches.
        unsafe { (k.tiles_options)(tile_opts) };
        let chunk = env_usize("NS_MG_CHUNK").unwrap_or(512).clamp(32, g.window);
        // the drafter
        let mut df = None;
        let mut taps = Vec::new();
        // a tree follows the drafter's chain to 15 deep where the text is predictable; a chain of drafts (NS_MG_TREE=0)
        // verifies all of its own, 7 measured best for it
        let drafts_want = env_usize("NS_MG_DRAFTS").unwrap_or(if env_usize("NS_MG_TREE") == Some(0) { 7 } else { 15 });
        if o.draft && drafts_want > 0 {
            match draft::find(f) {
                Some(p) => {
                    let d = draft::Draft::load(&p, &gpu, k, &g, log)?;
                    taps = d.taps.clone();
                    df = Some(d);
                }
                None => log("museglimmer: no DFlash drafter beside the model (NS_MG_DRAFT names one)".into()),
            }
        }
        let drafts = df.as_ref().map_or(0, |d| drafts_want.min(d.block - 1));
        // the arena: a pass's rows (x, the norm, q k v gate, the attention's output, the SwiGLU's two, the products' x),
        // the drafter's taps and its block, a few rows' logits, the attention's splits
        let (c, ne, nf, nq) = (chunk, g.n_embd, g.n_ff, g.heads * g.head);
        // SAFETY: arithmetic only.
        let xq = unsafe { (k.mmq_q8_bytes)(nf as i64, c as i64) }.max(unsafe { (k.q8_1_bytes)(nf as i64, c as i64) });
        let scratch = unsafe { (k.attn_scratch)(32, g.heads as i64, g.ctx.min(1 << 20) as i64) } as usize * 4;
        let tap_bytes = if df.is_some() { 4 * c * ne * (taps.len() + 2) } else { 0 };
        let draft_bytes = df.as_ref().map_or(0, |d| d.arena_bytes(&g));
        let arena_bytes = 4 * c * (3 * ne + 4 * nq + 2 * nf) + 3 * xq + 4 * 32 * g.vocab + scratch.min(256 << 20) + tap_bytes + draft_bytes + (64 << 20);
        let arena = Arena::new(&gpu, arena_bytes)?;
        let reserve = env_usize("NS_MG_RESERVE_MIB").unwrap_or(300) << 20;
        let free = gpu.free_or_guess()? as usize;
        let full = g.swa.iter().filter(|s| !**s).count();
        let per_token = 2 * full * g.heads_kv * g.head * 2 + df.as_ref().map_or(0, |_| 0);
        let fixed = session_fixed(&g, chunk, df.as_ref());
        let fit = free.saturating_sub(reserve + fixed) / per_token;
        let load_bytes = total as u64 + df.as_ref().map_or(0, |d| d.bytes as u64);
        log(format!("museglimmer: {} layers of {}, {:.2} GiB of weights on {}{}, arena {} MiB, room for {fit} tokens of context ({} KiB a token past {} MiB a session)",
                    g.layers, g.n_embd, total as f64 / (1u64 << 30) as f64, gpu.name,
                    df.as_ref().map_or(String::new(), |d| format!(" + the drafter's {:.2} GiB ({drafts} drafts a step)", d.bytes as f64 / (1u64 << 30) as f64)),
                    arena_bytes >> 20, per_token >> 10, fixed >> 20));
        let want = o.kv.0;
        // the long mode: the layers' buffers handed to long.rs (their views in `layers` stay valid while they are on the card)
        let slab = bufs.remove(0);
        // the long mode when the sessions asked for more than the card holds beside the weights (`--ctx max` included),
        // or NS_MG_LONG=1; else the layers' buffers just stay
        let long_mode = match long_env.as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => want > fit,
        };
        let mut layer_bufs = Vec::new();
        let (long, long_max) = if long_mode {
            let cap0 = env_usize("NS_MG_KV_START").unwrap_or(16384).max(long::ALIGN).next_multiple_of(long::ALIGN);
            // what a pass keeps free when the caches grow (the plan's reserve less what the first passes take: their
            // kernels' modules, the products' scratch)
            let rt_reserve = env_usize("NS_MG_LONG_RESERVE_MIB").unwrap_or(128) << 20;
            let mut lg = long::Long::new(&gpu, std::mem::take(&mut bufs), places, cap0, rt_reserve);
            // what a session can grow to with every layer's matrices streamed (the slots' room taken out)
            let room = (free + lg.evictable()).saturating_sub(2 * lg.slot_bytes() + reserve + fixed);
            let cap = env_usize("NS_MG_LONG_CTX").unwrap_or(g.ctx).min(g.ctx);
            let max = (room / per_token).min(cap);
            // NS_MG_LONG_STREAM=n: n layers streamed from the start (a check of the streaming path)
            for _ in 0..env_usize("NS_MG_LONG_STREAM").unwrap_or(0) {
                lg.evict_one(&layers)?;
            }
            log(format!("museglimmer: long contexts (NS_MG_LONG): sessions grow to {max} tokens; {} layers' matrices ({:.2} GiB) may stream from host memory, {} streamed now",
                        g.layers, lg.evictable() as f64 / (1u64 << 30) as f64, lg.streamed.len()));
            (Some(Mutex::new(lg)), max)
        } else {
            if want != usize::MAX && want > fit {
                log(format!("museglimmer: the sessions asked for {want} tokens, the card holds {fit}"));
            }
            layer_bufs = std::mem::take(&mut bufs);
            (None, 0)
        };
        // with the drafter every product takes the tile kernels (a verify row is its one-row pass bit for bit, and 16
        // rows cost ~1.25 one row's); without it, decode's products (a row 25% faster)
        let tiles_from = env_usize("NS_MG_TILES_FROM").unwrap_or(if drafts > 0 { 1 } else { 17 }).max(1);
        // a tree of drafts (its nodes besides the root) and the context's echoes in it
        let tree = if drafts > 0 { env_usize("NS_MG_TREE").unwrap_or(TREE).min(MAX_VERIFY - 1) } else { 0 };
        let echo = std::env::var("NS_MG_ECHO").map_or(true, |v| v != "0");
        let plan_net = std::env::var("NS_MG_PLAN").map_or(PLAN_NET, |v| v == "net");
        let fuse = std::env::var("NS_MG_FUSE").map_or(true, |v| v != "0");
        let df_tc = std::env::var("NS_MG_DF_TC").map_or(true, |v| v != "0");
        let dtop = std::env::var("NS_MG_DTOP").map_or(true, |v| v != "0");
        let pq = std::env::var("NS_MG_PQ").map_or(true, |v| v != "0");
        let qkv_one = std::env::var("NS_MG_QKV").map_or(true, |v| v != "0");
        let top_dev = std::env::var("NS_MG_TOP_DEV").map_or(true, |v| v != "0");
        let q5_tiles = std::env::var("NS_MG_Q5_TILES").map_or(true, |v| v != "0");
        let greedy_doubt = std::env::var("NS_MG_GREEDY_DOUBT").is_ok_and(|v| v == "1");
        let fast1 = std::env::var("NS_MG_FAST1").is_ok_and(|v| v == "1");
        let debug = std::env::var("NS_MG_DEBUG").is_ok();
        let stats_on = std::env::var("NS_MG_STATS").is_ok_and(|v| v == "1");
        let floors = std::env::var("NS_MG_TREE_GROW").ok().and_then(|v| {
            let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (f.len() == 3).then(|| [f[0], f[1], f[2]])
        }).unwrap_or(FLOORS);
        Ok(Muse { long, long_max, _layer_bufs: layer_bufs, g, gpu, k, _slab: slab, _embd_host: embd_host, embd, layers, out_norm, out, arena, chunk, tiles_from, work: Mutex::new(()), load_s: t0.elapsed().as_secs_f64(), load_bytes, fit,
                  df, drafts, taps, stats: Mutex::new((0, 0, 0)), tree, echo, plan_net, floors, prof: prof::Prof::new(), fuse, df_tc, dtop, pq, qkv_one, top_dev, q5_tiles, greedy_doubt, fast1, debug, stats_on })
    }

    pub(crate) fn raw(&self) -> *mut std::ffi::c_void {
        self.gpu.raw()
    }

    /// NS_MG_PROF with NS_PROFILE=gpu: the calls queued from here are `what`'s
    pub(crate) fn pm(&self, what: &'static str) {
        self.prof.mark(self.raw(), what);
    }

    /// y [t][w.rows] = x [t][w.cols] . W^T. From `tiles_from` rows: the tile products (a row's sums the same bits
    /// whatever rows share the pass); fewer, or a type they lack (Q5_K): up to 16 rows the one-column products eight
    /// rows a call (also the same bits however many rows share the call), more the decode products. Either way a
    /// verify row is its one-row pass. x's quantized forms kept in `xq` for the next product that reads it
    /// Q5_K (four layers' attention) has its tile products in prompt passes only: decode and verify keep the row
    /// products' bits. (q5, tiles): whether `matmul` takes Q5_K's tile products, any tile products
    fn tiles_for(&self, w: &Mat, t: usize) -> (bool, bool) {
        let kk = w.cols;
        let q5 = self.q5_tiles && w.ty == GType::Q5K && t > MAX_VERIFY && kk % 256 == 0;
        // SAFETY: arithmetic only.
        let tiles = q5 || (t >= self.tiles_from && !(self.fast1 && t == 1) && unsafe { (self.k.mmq_supported)(w.ty.code() as c_int) } != 0 && kk % 256 == 0);
        (q5, tiles)
    }

    /// Whether any of `ws` reads its input in the tile products' layout 2 at t rows (the layout a post norm can quantize
    /// into: NS_MG_PQ)
    fn reads_l2(&self, ws: &[&Mat], t: usize) -> bool {
        self.fuse && self.pq && ws.iter().any(|w| {
            let (q5, tiles) = self.tiles_for(w, t);
            let qty = if q5 { GType::Q4K.code() as c_int } else { w.ty.code() as c_int };
            // SAFETY: arithmetic only.
            tiles && unsafe { (self.k.mmq_layout)(qty) } == 2
        })
    }

    /// The input of `w`'s product made by the SwiGLU (op 0: a gate, b up) or the attention gate (op 1: a times the
    /// sigmoid of b, a overwritten with it) in the launch that quantizes it, when `matmul` would quantize it for the
    /// tile products in layout 2 (the 256-value block types; NS_MG_FUSE): the same bytes as the two launches. None:
    /// not done (the caller runs the op alone)
    fn fused_input(&self, w: &Mat, op: c_int, a: &DevBuf, b: &DevBuf, t: usize) -> Result<Option<XQ>> {
        let (q5, tiles) = self.tiles_for(w, t);
        if !self.fuse || !tiles {
            return Ok(None);
        }
        let k = self.k;
        let qty = if q5 { GType::Q4K.code() as c_int } else { w.ty.code() as c_int };
        // SAFETY: arithmetic only.
        if unsafe { (k.mmq_layout)(qty) } != 2 {
            return Ok(None);
        }
        let kk = w.cols as i64;
        // SAFETY: arithmetic only; then a and b [t][cols] -> the op's rows quantized (and for the gate, a overwritten).
        let qb = self.arena.bytes(unsafe { (k.mmq_q8_bytes)(kk, t as i64) })?;
        let out = if op == 1 { a.fp() } else { std::ptr::null_mut() };
        ffi::check(unsafe { (k.quant_fused)(self.raw(), op, a.fp(), b.fp(), out, t as i64, kk, f32::INFINITY, qb.ptr()) }, "fused quantize")?;
        Ok(Some(vec![(2, qb.view(0, qb.len)?)]))
    }

    /// ys[i] = x . ws[i]^T for 2..4 matrices of x's width in one launch where the kernels take them (tile option bit 4,
    /// 2..32 rows, Q4_K then IQ3_XXS / IQ3_S: an attention's q, k, v and gate), with the bits of `matmul` a matrix.
    /// false: nothing done (the caller runs `matmul` on each)
    pub(crate) fn matmul_many(&self, ws: &[&Mat], x: &DevBuf, xq: &mut XQ, t: usize, ys: &[&DevBuf]) -> Result<bool> {
        if !self.qkv_one || t < 2 || t > 32 || ws.len() < 2 || ws.len() > 4 || ws.len() != ys.len() {
            return Ok(false);
        }
        let kk = ws[0].cols;
        for w in ws {
            let (q5, tiles) = self.tiles_for(w, t);
            if q5 || !tiles || w.cols != kk {
                return Ok(false);
            }
        }
        let k = self.k;
        let qty = ws[0].ty.code() as c_int;
        // SAFETY: arithmetic only.
        let layout = unsafe { (k.mmq_layout)(qty) };
        if ws.iter().any(|w| unsafe { (k.mmq_layout)(w.ty.code() as c_int) } != layout) {
            return Ok(false);
        }
        let found = xq.iter().find(|(l, _)| *l == layout).map(|(_, b)| b.view(0, b.len)).transpose()?;
        let qb = match found {
            Some(b) => b,
            None => {
                // SAFETY: arithmetic only; then x [t][cols] -> the tile products' layout for this type.
                let qb = self.arena.bytes(unsafe { (k.mmq_q8_bytes)(kk as i64, t as i64) })?;
                self.pm("quant");
                ffi::check(unsafe { (k.mmq_quantize)(self.raw(), qty, x.fp(), t as i64, kk as i64, qb.ptr()) }, "mmq quantize")?;
                self.prof.resume(self.raw());
                xq.push((layout, qb.view(0, qb.len)?));
                qb
            }
        };
        let types: Vec<c_int> = ws.iter().map(|w| w.ty.code() as c_int).collect();
        let wp: Vec<*const std::ffi::c_void> = ws.iter().map(|w| w.buf.ptr() as *const std::ffi::c_void).collect();
        let rows: Vec<i64> = ws.iter().map(|w| w.rows as i64).collect();
        let yp: Vec<*mut f32> = ys.iter().map(|y| y.fp()).collect();
        let mut done: c_int = 0;
        // SAFETY: the matrices' blocks, x quantized for them, each y [t][its rows]; the arrays ws.len() long.
        ffi::check(unsafe { (k.mmq4)(self.raw(), ws.len() as c_int, types.as_ptr(), wp.as_ptr(), rows.as_ptr(), kk as i64, qb.ptr(), t as i64, yp.as_ptr(), &mut done) },
                   "mmq4")?;
        Ok(done != 0)
    }

    pub(crate) fn matmul(&self, w: &Mat, x: &DevBuf, xq: &mut XQ, t: usize, y: &DevBuf) -> Result<()> {
        let k = self.k;
        let ty = w.ty.code() as c_int;
        let (n, kk) = (w.rows as i64, w.cols as i64);
        let (q5, tiles) = self.tiles_for(w, t);
        if !tiles {
            let found = xq.iter().find(|(l, _)| *l == -1).map(|(_, b)| b.view(0, b.len)).transpose()?;
            let qb = match found {
                Some(b) => b,
                None => {
                    // SAFETY: arithmetic only; then x [t][cols] -> its Q8_1 rows.
                    let qb = self.arena.bytes(unsafe { (k.q8_1_bytes)(kk, t as i64) })?;
                    self.pm("quant");
                    ffi::check(unsafe { (k.quantize)(self.raw(), x.fp(), t as i64, kk, qb.ptr()) }, "quantize")?;
                    self.prof.resume(self.raw());
                    xq.push((-1, qb.view(0, qb.len)?));
                    qb
                }
            };
            // SAFETY: arithmetic only.
            let row = unsafe { (k.q8_1_bytes)(kk, 1) };
            let mut r = 0;
            while r < t {
                let m = 8.min(t - r);
                // SAFETY: rows r..r+m of x's Q8_1 rows (row bytes apart) and of y [t][rows].
                let src = unsafe { qb.ptr().cast::<u8>().add(r * row).cast() };
                let dst = unsafe { y.fp().add(r * n as usize) };
                if t <= MAX_VERIFY {
                    ffi::check(unsafe { (k.mmvq_one)(self.raw(), ty, w.buf.ptr(), src, dst, kk, n, m as i64) }, "mmvq")?;
                } else {
                    ffi::check(unsafe { (k.mmvq)(self.raw(), ty, w.buf.ptr(), src, dst, kk, n, m as i64) }, "mmvq")?;
                }
                r += m;
            }
            return Ok(());
        }
        // (x in Q4_K's layout for Q5_K: the same for every 256-value block type)
        let qty = if q5 { GType::Q4K.code() as c_int } else { ty };
        // SAFETY: arithmetic only.
        let layout = unsafe { (k.mmq_layout)(qty) };
        let found = xq.iter().find(|(l, _)| *l == layout).map(|(_, b)| b.view(0, b.len)).transpose()?;
        let qb = match found {
            Some(b) => b,
            None => {
                // SAFETY: arithmetic only; then x [t][cols] -> the tile products' layout for this type.
                let qb = self.arena.bytes(unsafe { (k.mmq_q8_bytes)(kk, t as i64) })?;
                self.pm("quant");
                ffi::check(unsafe { (k.mmq_quantize)(self.raw(), qty, x.fp(), t as i64, kk, qb.ptr()) }, "mmq quantize")?;
                self.prof.resume(self.raw());
                xq.push((layout, qb.view(0, qb.len)?));
                qb
            }
        };
        // SAFETY: the matrix's blocks, x quantized for it, y [t][rows].
        if q5 {
            return ffi::check(unsafe { (k.mmq_q5k)(self.raw(), w.buf.ptr(), n, kk, qb.ptr(), t as i64, y.fp()) }, "mmq q5k");
        }
        ffi::check(unsafe { (k.mmq)(self.raw(), ty, w.buf.ptr(), n, kk, qb.ptr(), t as i64, y.fp()) }, "mmq")
    }

    pub(crate) fn rms(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, n: usize, eps: f32) -> Result<()> {
        // SAFETY: x and y [rows][n], w n floats.
        ffi::check(unsafe { (self.k.rms_norm)(self.raw(), x.fp(), w.fp(), y.fp(), rows as i64, n as i64, eps) }, "rms norm")
    }

    pub(crate) fn add(&self, y: &DevBuf, x: &DevBuf, n: usize) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.add)(self.raw(), y.fp(), x.fp(), n as i64) }, "add")
    }

    /// Token rows [t][n_embd] in the arena, from the table (not normed)
    pub(crate) fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        if let Some(bad) = tokens.iter().find(|x| **x as usize >= g.vocab) {
            return Err(e(format!("token {bad} past the vocabulary ({})", g.vocab)));
        }
        let t = tokens.len();
        let ids = a.bytes(t * 4)?;
        let raw: Vec<u8> = tokens.iter().flat_map(|x| (*x as i32).to_le_bytes()).collect();
        ids.write(0, &raw)?;
        let x = a.f32(t * g.n_embd)?;
        let row_bytes = self.embd.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as i64;
        // SAFETY: the table [vocab][n_embd] in its blocks, t token ids on the GPU, x [t][n_embd].
        ffi::check(unsafe { (k.embed)(self.raw(), self.embd.ty.code() as c_int, self.embd.buf.ptr(), row_bytes, ids.ptr().cast(), t as i64, g.n_embd as i64, x.fp()) },
                   "token rows")?;
        Ok(x)
    }

    /// One forward pass of `tokens` at the session's position: the last `n_out` rows' logits (scaled and capped), or
    /// with `greedy` their argmaxes picked on the GPU. `tree`: the rows' positions and masks (a tree of drafts)
    fn pass(&self, s: &mut MSession, tokens: &[u32], n_out: usize, greedy: bool, tree: Option<&TreeRows>, tap: Tap) -> Result<Out> {
        let out = self.pass_on(s, tokens, n_out, greedy, tree, false, false, tap)?;
        if tree.is_none() {
            s.echo.push(tokens);
        }
        Ok(out)
    }

    /// `pass`; `keep_dev`: sampled rows' logits left on the GPU (Out::Dev, valid until the next pass); the context's
    /// tokens not noted
    #[allow(clippy::too_many_arguments)]
    fn pass_on(&self, s: &mut MSession, tokens: &[u32], n_out: usize, greedy: bool, tree: Option<&TreeRows>, keep_dev: bool, ent: bool, tap: Tap)
               -> Result<Out> {
        let _w = self.work.lock().unwrap();
        let t = tokens.len();
        if t == 0 {
            return Ok(Out::Logits(Vec::new()));
        }
        let n_out = n_out.clamp(1, t);
        self.arena.reset();
        self.prof.begin("target", t);
        self.pm("embed");
        let x = self.embed(tokens)?;
        self.pm("norm");
        // SAFETY: x [t][n_embd], normed in place.
        ffi::check(unsafe { (self.k.rms_plain)(self.raw(), x.fp(), x.fp(), t as i64, self.g.n_embd as i64, self.g.eps) }, "embedding norm")?;
        tap("embd_norm", &x)?;
        let h = self.layers_pass(s, x, t, n_out, tree, tap)?;
        tap("result_norm", &h)?;
        let (v, a) = (self.g.vocab, &self.arena);
        let logits = a.f32(n_out * v)?;
        self.pm("p.head");
        self.matmul(&self.out, &h, &mut Vec::new(), n_out, &logits)?;
        if greedy {
            // the multiplier and the cap change no argmax
            let best = a.bytes(n_out * 8)?;
            self.pm("argmax");
            // SAFETY: logits [n_out][vocab] -> n_out int32.
            ffi::check(unsafe { (self.k.argmax)(self.raw(), logits.fp(), best.ptr().cast(), n_out as i64, v as i64) }, "argmax")?;
            if ent {
                // the rows' entropies (the planner's doubt), of the capped logits: n_out floats after the ids
                self.pm("entropy");
                // SAFETY: n_out x vocab floats capped in place (the argmaxes taken); then n_out floats into best's second half.
                unsafe {
                    ffi::check((self.k.softcap)(self.raw(), logits.fp(), (n_out * v) as i64, self.g.logit_scale, self.g.softcap), "soft cap")?;
                    ffi::check((self.k.entropy)(self.raw(), logits.fp(), n_out as i64, v as i64, 1.0, best.ptr().cast::<f32>().add(n_out)), "entropy")?;
                }
            }
            self.prof.end(self.raw());
            let mut b = vec![0u8; n_out * if ent { 8 } else { 4 }];
            best.read(0, &mut b)?;
            let w = |i: usize| [b[i], b[i + 1], b[i + 2], b[i + 3]];
            let ids = (0..n_out).map(|i| u32::from_le_bytes(w(4 * i))).collect();
            let ents = if ent { (0..n_out).map(|i| f32::from_le_bytes(w(4 * (n_out + i)))).collect() } else { Vec::new() };
            return Ok(Out::Ids(ids, ents));
        }
        self.pm("softcap");
        // SAFETY: n_out x vocab floats.
        ffi::check(unsafe { (self.k.softcap)(self.raw(), logits.fp(), (n_out * v) as i64, self.g.logit_scale, self.g.softcap) }, "soft cap")?;
        self.prof.end(self.raw());
        tap("result_output", &logits)?;
        if keep_dev {
            return Ok(Out::Dev(logits));
        }
        let all = logits.to_f32()?;
        Ok(Out::Logits(all.chunks(v).map(|r| r.to_vec()).collect()))
    }

    /// The layers over the rows x [t][n_embd] (normed token rows, in the arena) at the session's position; the session
    /// moves on by t. The last `n_out` rows after the last norm [n_out][n_embd], in the arena. With the drafter: the
    /// tapped layers' input rows through fc into its pending rows
    fn layers_pass(&self, s: &mut MSession, x: DevBuf, t: usize, n_out: usize, tree: Option<&TreeRows>, tap: Tap) -> Result<DevBuf> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        if t > self.chunk.max(64) {
            return Err(e(format!("a pass of {t} rows (at most {})", self.chunk.max(64))));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("the session's context is full ({} + {t} tokens of {})", s.pos, s.max_ctx)));
        }
        let (ne, nf, nq, nkv, hd) = (g.n_embd, g.n_ff, g.heads * g.head, g.heads_kv * g.head, g.head);
        let p0 = s.pos;
        // the long mode: the full caches grown to the pass's end, the streamed layers' first copies queued
        let lg_guard = match &self.long {
            Some(m) => {
                let mut lg = m.lock().unwrap();
                self.ensure_cap(&mut lg, s, p0 + t, true)?;
                lg.begin_pass()?;
                Some(lg)
            }
            None => None,
        };
        let lg: Option<&long::Long> = lg_guard.as_deref();
        // the drafter's taps [t][taps x n_embd]
        let tapped = if self.df.is_some() && !self.taps.is_empty() { Some(a.f32(t * ne * self.taps.len())?) } else { None };
        let (rpos, mask) = match tree {
            Some(tr) => {
                let pb = a.bytes(t * 4)?;
                pb.write(0, &tr.pos.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                let mb = a.bytes(t * 4)?;
                mb.write(0, &tr.mask.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                (Some(pb), Some(mb))
            }
            None => (None, None),
        };
        self.pm("rows");
        let rp: *const i32 = rpos.as_ref().map_or(std::ptr::null(), |b| b.ptr().cast());
        let mp: *const u32 = mask.as_ref().map_or(std::ptr::null(), |b| b.ptr().cast());
        // the normed rows a layer's products read (kept across layers: a post norm's launch also writes the next norm)
        let h = a.f32(t * ne)?;
        // h quantized by the last layer's post norm for this layer's products (NS_MG_PQ), kept across layers
        // SAFETY: arithmetic only.
        let hq = if self.fuse && self.pq { Some(a.bytes(unsafe { (k.mmq_q8_bytes)(ne as i64, t as i64) })?) } else { None };
        let mut hq_ready = false;
        let mark = a.mark();
        for (l, ly0) in self.layers.iter().enumerate() {
            a.rewind(mark);
            let ly = match lg {
                Some(lg) => lg.enter(l, ly0)?,
                None => ly0,
            };
            if let (Some(tb), Some(j)) = (&tapped, self.taps.iter().position(|&x| x == l)) {
                self.pm("taps");
                // rows of x into the taps' column block j
                tb.copy_2d(j * ne * 4, self.taps.len() * ne * 4, &x, 0, ne * 4, ne * 4, t)?;
            }
            let mut xq: XQ = Vec::new();
            if let (true, Some(b)) = (hq_ready, &hq) {
                xq.push((2, b.view(0, b.len)?));
            }
            hq_ready = false;
            if l == 0 || !self.fuse {
                self.pm("norm");
                self.rms(&x, &ly.attn_norm, &h, t, ne, g.eps)?;
            }
            tap(&format!("attn_norm-{l}"), &h)?;
            let (q, kk, vv, gt) = (a.f32(t * nq)?, a.f32(t * nkv)?, a.f32(t * nkv)?, a.f32(t * nq)?);
            self.pm("p.qkvg");
            if !self.matmul_many(&[&ly.q, &ly.k, &ly.v, &ly.gate], &h, &mut xq, t, &[&q, &kk, &vv, &gt])? {
                self.matmul(&ly.q, &h, &mut xq, t, &q)?;
                self.matmul(&ly.k, &h, &mut xq, t, &kk)?;
                self.matmul(&ly.v, &h, &mut xq, t, &vv)?;
                self.matmul(&ly.gate, &h, &mut xq, t, &gt)?;
            }
            let swa = g.swa[l];
            let (kc, vc, cap) = &s.kv[l];
            self.pm("qknorm");
            if self.fuse {
                // SAFETY: q [t][heads x 128], k [t][kv heads x 128], normed (and turned) in place; then the keys and
                // values into the cache at p0.. (one launch).
                unsafe {
                    ffi::check((k.qkv_prep)(self.raw(), q.fp(), nq as i64, g.heads as i64, ly.q_norm.fp(), kk.fp(), nkv as i64, vv.fp(), nkv as i64,
                                            g.heads_kv as i64, ly.k_norm.fp(), t as i64, g.eps, swa as c_int, g.theta, p0 as i64, rp, *cap as i64, kc.ptr(),
                                            vc.ptr()), "q k norms and store")?;
                }
                tap(&format!("{}-{l}", if swa { "Qcur_rope" } else { "Qcur_normed" }), &q)?;
                tap(&format!("{}-{l}", if swa { "Kcur_rope" } else { "Kcur_normed" }), &kk)?;
            } else {
                // SAFETY: as above, a launch each.
                unsafe {
                    ffi::check((k.qk_norm_rope)(self.raw(), q.fp(), nq as i64, t as i64, g.heads as i64, ly.q_norm.fp(), g.eps, swa as c_int, g.theta, p0 as i64,
                                                rp), "q norm")?;
                    ffi::check((k.qk_norm_rope)(self.raw(), kk.fp(), nkv as i64, t as i64, g.heads_kv as i64, ly.k_norm.fp(), g.eps, swa as c_int, g.theta,
                                                p0 as i64, rp), "k norm")?;
                }
                tap(&format!("{}-{l}", if swa { "Qcur_rope" } else { "Qcur_normed" }), &q)?;
                tap(&format!("{}-{l}", if swa { "Kcur_rope" } else { "Kcur_normed" }), &kk)?;
                self.pm("kvstore");
                // SAFETY: as above.
                ffi::check(unsafe { (k.kv_store)(self.raw(), kk.fp(), nkv as i64, vv.fp(), nkv as i64, t as i64, g.heads_kv as i64, hd as i64, *cap as i64,
                                                 p0 as i64, kc.ptr(), vc.ptr()) }, "kv store")?;
            }
            let att = a.f32(t * nq)?;
            let window = if swa { g.window as i64 } else { 0 };
            // SAFETY: arithmetic only; then the rows' attention, the scratch sized for it.
            let sn = unsafe { (k.attn_scratch)(t as i64, g.heads as i64, (p0 + t) as i64) } as usize;
            let sc = a.f32(sn.max(1))?;
            self.pm("attn");
            ffi::check(unsafe { (k.attn)(self.raw(), q.fp(), nq as i64, kc.ptr(), vc.ptr(), t as i64, g.heads as i64, g.heads_kv as i64, *cap as i64, p0 as i64,
                                         window, rp, mp, att.fp(), sc.fp()) }, "attention")?;
            tap(&format!("attn_out-{l}"), &att)?;
            self.pm("gate");
            let mut xqo = match self.fused_input(&ly.o, 1, &att, &gt, t)? {
                Some(v) => v,
                None => {
                    // SAFETY: t x heads x 128 floats each.
                    ffi::check(unsafe { (k.gate)(self.raw(), att.fp(), gt.fp(), (t * nq) as i64) }, "gate")?;
                    Vec::new()
                }
            };
            tap(&format!("attn_gated-{l}"), &att)?;
            let o = a.f32(t * ne)?;
            self.pm("p.o");
            self.matmul(&ly.o, &att, &mut xqo, t, &o)?;
            tap(&format!("attn_o_proj-{l}"), &o)?;
            let mut xq3: XQ = Vec::new();
            self.pm("post");
            if self.reads_l2(&[&ly.ffn_gate, &ly.up], t) {
                // SAFETY: arithmetic only; then x, o and h [t][n_embd]: the post norm into the residual, the MLP's norm,
                // and h quantized for the gate and up products.
                let qb = a.bytes(unsafe { (k.mmq_q8_bytes)(ne as i64, t as i64) })?;
                ffi::check(unsafe { (k.post_rms_q)(self.raw(), x.fp(), o.fp(), ly.post_attn.fp(), ly.ffn_norm.fp(), h.fp(), t as i64, ne as i64, POST_EPS, g.eps,
                                                   qb.ptr()) }, "post norm")?;
                xq3.push((2, qb.view(0, qb.len)?));
                tap(&format!("ffn_inp-{l}"), &x)?;
            } else if self.fuse {
                // SAFETY: x, o and h [t][n_embd]: the post norm into the residual, then the MLP's norm.
                ffi::check(unsafe { (k.post_rms)(self.raw(), x.fp(), o.fp(), ly.post_attn.fp(), ly.ffn_norm.fp(), h.fp(), t as i64, ne as i64, POST_EPS, g.eps) },
                           "post norm")?;
                tap(&format!("ffn_inp-{l}"), &x)?;
            } else {
                // SAFETY: x and o [t][n_embd].
                ffi::check(unsafe { (k.post_add)(self.raw(), x.fp(), o.fp(), ly.post_attn.fp(), t as i64, ne as i64, POST_EPS) }, "post norm")?;
                tap(&format!("ffn_inp-{l}"), &x)?;
                self.pm("norm");
                self.rms(&x, &ly.ffn_norm, &h, t, ne, g.eps)?;
            }
            let (fg, up) = (a.f32(t * nf)?, a.f32(t * nf)?);
            self.pm("p.gateup");
            self.matmul(&ly.ffn_gate, &h, &mut xq3, t, &fg)?;
            self.matmul(&ly.up, &h, &mut xq3, t, &up)?;
            self.pm("swiglu");
            let mut xqd = match self.fused_input(&ly.down, 0, &fg, &up, t)? {
                Some(v) => v,
                None => {
                    // SAFETY: t x n_ff floats each; the result over the gate.
                    ffi::check(unsafe { (k.swiglu)(self.raw(), fg.fp(), up.fp(), fg.fp(), (t * nf) as i64, f32::INFINITY) }, "swiglu")?;
                    Vec::new()
                }
            };
            self.pm("p.down");
            self.matmul(&ly.down, &fg, &mut xqd, t, &o)?;
            tap(&format!("ffn_out-{l}"), &o)?;
            self.pm("post");
            match self.layers.get(l + 1).filter(|_| self.fuse) {
                // SAFETY: x, o and h [t][n_embd]: the post norm into the residual, the next layer's norm, and h quantized
                // for its q, k, v and gate products (kept in hq).
                Some(next) if hq.is_some() && self.reads_l2(&[&next.q, &next.k, &next.v, &next.gate], t) => {
                    let b = hq.as_ref().unwrap();
                    ffi::check(unsafe { (k.post_rms_q)(self.raw(), x.fp(), o.fp(), ly.post_ffn.fp(), next.attn_norm.fp(), h.fp(), t as i64, ne as i64, POST_EPS,
                                                       g.eps, b.ptr()) }, "post norm")?;
                    hq_ready = true;
                }
                // SAFETY: x, o and h [t][n_embd]: the post norm into the residual, then the next layer's norm.
                Some(next) => ffi::check(unsafe { (k.post_rms)(self.raw(), x.fp(), o.fp(), ly.post_ffn.fp(), next.attn_norm.fp(), h.fp(), t as i64, ne as i64, POST_EPS,
                                                               g.eps) }, "post norm")?,
                // SAFETY: x and o [t][n_embd].
                None => ffi::check(unsafe { (k.post_add)(self.raw(), x.fp(), o.fp(), ly.post_ffn.fp(), t as i64, ne as i64, POST_EPS) }, "post norm")?,
            }
            if let Some(lg) = lg {
                lg.leave(l)?;
            }
            tap(&format!("l_out-{l}"), &x)?;
        }
        drop(lg_guard);
        a.rewind(mark);
        // the drafter's rows of this pass (fc of the taps), kept with the session until they are known to stay
        if let (Some(tb), Some(df)) = (&tapped, &self.df) {
            let acc = a.f32(t * ne)?;
            self.pm("df.fc");
            self.matmul(&df.fc, tb, &mut Vec::new(), t, &acc)?;
            self.pm("df.inject");
            self.df_after(s, &acc, t, p0)?;
        }
        let h = a.f32(n_out * ne)?;
        let last = x.view((t - n_out) * ne * 4, n_out * ne * 4)?;
        self.pm("norm");
        self.rms(&last, &self.out_norm, &h, n_out, ne, g.eps)?;
        s.pos += t;
        s.last_rows = t;
        Ok(h)
    }

    fn feed_until(&self, s: &mut MSession, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let mut read = 0;
        let mut last = Vec::new();
        for c in tokens.chunks(self.chunk) {
            if read > 0 && stop(read) {
                break;
            }
            // a short chunk (the attention's splits path) past ~240K positions in passes the scratch holds
            let r = if c.len() <= MAX_VERIFY { rows_fit(&self.g, s.pos) } else { c.len() };
            for p in c.chunks(r) {
                last = match self.pass(s, p, 1, false, None, &mut *tap)? {
                    Out::Logits(mut v) => v.pop().unwrap_or_default(),
                    Out::Ids(..) | Out::Dev(_) => unreachable!(),
                };
            }
            read += c.len();
        }
        Ok((read, last))
    }

    fn logits_rows(&self, s: &mut MSession, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let r = rows_fit(&self.g, s.pos);
        if tokens.len() > MAX_VERIFY || tokens.len() <= r {
            return match self.pass(s, tokens, n_out, false, None, tap)? {
                Out::Logits(v) => Ok(v),
                Out::Ids(..) | Out::Dev(_) => unreachable!(),
            };
        }
        // past ~240K positions: in passes the attention's scratch holds, the last n_out rows gathered
        let from = tokens.len() - n_out.min(tokens.len());
        let mut rows = Vec::new();
        for (i, p) in tokens.chunks(r).enumerate() {
            let a = i * r;
            let want = (a + p.len()).saturating_sub(from.max(a));
            match self.pass(s, p, want.max(1), false, None, &mut *tap)? {
                Out::Logits(mut v) => {
                    if want > 0 {
                        rows.extend(v.drain(v.len() - want..));
                    }
                }
                Out::Ids(..) | Out::Dev(_) => unreachable!(),
            }
        }
        Ok(rows)
    }

    /// The long mode: the session's full-layer caches hold `need` positions. They grow to the next multiple of
    /// long::STEP, or less when that much would push a layer off the card and less would not: a step streams at most
    /// about one layer more than the context needs
    fn ensure_cap(&self, lg: &mut long::Long, s: &mut MSession, need: usize, keep: bool) -> Result<()> {
        let g = &self.g;
        let Some(first) = g.swa.iter().position(|w| !*w) else { return Ok(()) };
        let cur = s.kv[first].2;
        if need <= cur {
            return Ok(());
        }
        let full = g.swa.iter().filter(|w| !**w).count();
        let per = 2 * full * g.heads_kv * g.head * 2;
        let free = (self.gpu.free_or_guess()? as usize).saturating_sub(lg.reserve);
        let fit_now = cur + free / per;
        let mut target = need.next_multiple_of(long::STEP);
        if target > fit_now && fit_now >= need {
            target = fit_now;
        }
        self.resize_full(lg, s, target.min(s.max_ctx).max(need), keep)
    }

    /// The long mode: the full layers' caches made `cap` positions (bigger or smaller; positions [0, pos) copied when
    /// `keep`), room made by streaming layers first
    fn resize_full(&self, lg: &mut long::Long, s: &mut MSession, cap: usize, keep: bool) -> Result<()> {
        let g = &self.g;
        let row = g.head * 2;
        let full = g.swa.iter().filter(|w| !**w).count();
        let Some(first) = g.swa.iter().position(|w| !*w) else { return Ok(()) };
        let cur = s.kv[first].2;
        if cap == cur {
            return Ok(());
        }
        let one = g.heads_kv * cap * row;
        if cap > cur {
            // the growth, and one new buffer beside its old one for a moment (half the reserve may take that: a session
            // the card holds whole grows without streaming a layer)
            lg.make_room(2 * full * g.heads_kv * (cap - cur) * row + one.saturating_sub(lg.reserve / 2), &self.layers)?;
        }
        let n = if keep { s.pos.min(cap) } else { 0 };
        for l in 0..g.layers {
            if g.swa[l] {
                continue;
            }
            for j in 0..2 {
                let nb = loop {
                    match DevBuf::new(&self.gpu, one) {
                        Ok(b) => break b,
                        Err(x) => {
                            if !lg.evict_one(&self.layers)? {
                                return Err(x);
                            }
                        }
                    }
                };
                let old_cap = s.kv[l].2;
                {
                    let old = if j == 0 { &s.kv[l].0 } else { &s.kv[l].1 };
                    nb.copy_2d(0, cap * row, old, 0, old_cap * row, n * row, g.heads_kv)?;
                }
                if j == 0 {
                    s.kv[l].0 = nb;
                } else {
                    s.kv[l].1 = nb;
                }
            }
            s.kv[l].2 = cap;
        }
        Ok(())
    }

    fn new_session(&self, max_ctx: usize) -> Result<MSession> {
        let g = &self.g;
        let mut kv = Vec::with_capacity(g.layers);
        // the long mode: the full layers' caches start at NS_MG_KV_START and grow (room made for them first)
        let mut lg = self.long.as_ref().map(|m| m.lock().unwrap());
        let start = lg.as_ref().map(|lg| lg.cap0.min(max_ctx));
        if let (Some(lg), Some(c0)) = (lg.as_mut(), start) {
            let full = g.swa.iter().filter(|w| !**w).count();
            lg.make_room(2 * full * g.heads_kv * g.head * 2 * c0, &self.layers)?;
        }
        drop(lg);
        for l in 0..g.layers {
            let cap = match start {
                Some(c0) if !g.swa[l] => c0,
                _ => slots(g, l, max_ctx, self.chunk),
            };
            let bytes = g.heads_kv * cap * g.head * 2;
            kv.push((DevBuf::new(&self.gpu, bytes)?, DevBuf::new(&self.gpu, bytes)?, cap));
        }
        let df = match &self.df {
            Some(d) => Some(d.session(&self.gpu, max_ctx, self.chunk, g.n_embd)?),
            None => None,
        };
        Ok(MSession { pos: 0, max_ctx, kv, last_rows: 0, df, echo: tree::Echo::default(), doubt: 0.3 })
    }

    fn roll_back(&self, s: &mut MSession, keep: usize) -> Result<()> {
        if keep > s.last_rows {
            return Err(e(format!("keeping {keep} of a pass of {} rows", s.last_rows)));
        }
        let gone = s.last_rows - keep;
        s.pos -= gone;
        s.last_rows = keep;
        s.echo.truncate(s.pos);
        if let Some(d) = s.df.as_mut() {
            d.lag = d.lag.saturating_sub(gone);
        }
        Ok(())
    }

    /// A step through a tree of drafts after the committed token x: the drafter's lattice and the context's echoes
    /// grown into a tree, one pass of its nodes, plain decoding walked down it (tree.rs), the kept path's keys,
    /// values and drafter rows made a line
    fn tree_step(&self, s: &mut MSession, d: &mut MDecoder, x: u32, smp: &mut dyn Sampler, greedy: bool, tap: Tap) -> Result<Vec<u32>> {
        let budget = self.tree.min(s.max_ctx.saturating_sub(s.pos + 1)).min(rows_fit(&self.g, s.pos) - 1);
        let ts = Instant::now();
        let rows = self.df_lattice(s, x)?;
        let t_draft = ts.elapsed().as_secs_f64();
        let lat = rows.as_ref().map(|r| self.lattice(r));
        let heat = if greedy { 1.0 } else { smp.device().map_or(1.0, |d| d.temperature.max(0.05)) };
        let plan = tree::Plan { net: self.plan_net, heat, doubt: s.doubt, floors: self.floors };
        let tr = tree::build(x, lat.as_ref(), &s.echo, budget, self.echo, MAX_VERIFY - 1, &plan);
        let n = tr.tok.len();
        let p0 = s.pos;
        let (pos, mask) = tr.rows(p0);
        let t_plan = ts.elapsed().as_secs_f64() - t_draft;
        let out = self.pass_on(s, &tr.tok, n, greedy, Some(&TreeRows { pos: &pos, mask: &mask }), !greedy, greedy && self.plan_net && self.greedy_doubt, tap)?;
        if self.prof.on {
            self.gpu.sync()?;
        }
        let t_pass = ts.elapsed().as_secs_f64() - t_draft - t_plan;
        let _w = self.work.lock().unwrap();
        let v = self.g.vocab;
        let mut row = vec![0u8; v * 4];
        let mut doubt = s.doubt;
        // sampled by the contract's sampler (`Sampler::device`): each row's likeliest 256 and its entropy picked on the
        // card, the draws made on the host from them (`sampling::dist_top`, the sampler's uniforms: its own tokens)
        let ds = if greedy || !self.top_dev { None } else { smp.device() };
        let picked = match (&out, ds) {
            (Out::Dev(b), Some(_)) => Some(self.top_rows(b, n, heat)?),
            _ => None,
        };
        let (keep, toks) = tr.accept(&mut |node| {
            Ok(match &out {
                Out::Ids(ids, ents) => {
                    if let Some(h) = ents.get(node) {
                        doubt += (h - doubt) / 8.0;
                    }
                    smp.record(&[], ids[node]);
                    ids[node]
                }
                Out::Dev(_) if picked.is_some() => {
                    let (Some((top, ent)), Some(dv)) = (&picked, ds) else { unreachable!() };
                    let kk = top.len() / n;
                    let mut t = top[node * kk..(node + 1) * kk].to_vec();
                    t.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    if self.plan_net {
                        doubt += (ent[node] - doubt) / 8.0;
                    }
                    let y = sampling::draw(&sampling::dist_top(&t, dv.temperature, dv.top_p), smp.uniform());
                    smp.record(&[], y);
                    y
                }
                Out::Dev(b) => {
                    b.read(node * v * 4, &mut row)?;
                    let l: Vec<f32> = row.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    if self.plan_net {
                        doubt += (entropy(&l, heat) - doubt) / 8.0;
                    }
                    smp.sample(&l)
                }
                Out::Logits(r) => smp.sample(&r[node]),
            })
        })?;
        s.doubt = doubt;
        let t_accept = ts.elapsed().as_secs_f64() - t_draft - t_plan - t_pass;
        let kept = keep.len();
        if keep.iter().enumerate().any(|(i, &j)| i != j) {
            let src = self.arena.bytes(kept * 4)?;
            src.write(0, &keep.iter().flat_map(|&j| (j as i32).to_le_bytes()).collect::<Vec<u8>>())?;
            for (kc, vc, cap) in &s.kv {
                // SAFETY: the layer's caches [kv heads][cap][128] half; kept slots p0 + keep[i] (ascending) to p0 + i.
                ffi::check(unsafe { (self.k.kv_keep)(self.raw(), kc.ptr(), vc.ptr(), self.g.heads_kv as i64, *cap as i64, p0 as i64, src.ptr().cast(), kept as i64) },
                           "kv keep")?;
            }
        }
        self.df_keep(s, &keep, n)?;
        s.pos = p0 + kept;
        s.last_rows = kept;
        s.echo.push(&keep.iter().map(|&j| tr.tok[j]).collect::<Vec<u32>>());
        if self.prof.on {
            self.gpu.sync()?;
            let all = ts.elapsed().as_secs_f64();
            self.prof.host("step", all);
            self.prof.host("draft", t_draft);
            self.prof.host("plan", t_plan);
            self.prof.host("pass", t_pass);
            self.prof.host("accept", t_accept);
            self.prof.host("keep", all - t_draft - t_plan - t_pass - t_accept);
            self.prof.host(match n { 1..=8 => "rows 1-8", 9..=16 => "rows 9-16", 17..=24 => "rows 17-24", _ => "rows 25-32" }, 0.0);
        }
        if self.debug {
            eprintln!("[tree x={x} nodes={n} kept={kept} out={toks:?}]");
        }
        d.made += (n - 1) as u64;
        d.took += (kept - 1) as u64;
        self.draft_stat(n - 1, kept - 1);
        d.next = toks.last().copied();
        Ok(toks)
    }

    /// Each of a pass's n rows of logits b: its likeliest `sampling::TOP` (token, logit) in token order, and its
    /// entropy at heat
    fn top_rows(&self, b: &DevBuf, n: usize, heat: f32) -> Result<(Vec<(u32, f32)>, Vec<f32>)> {
        let v = self.g.vocab;
        let kk = sampling::TOP.min(v);
        let k = self.k;
        // SAFETY: arithmetic only.
        let sn = unsafe { (k.top_scratch)(n as i64) } as usize;
        let (out, sc) = (self.arena.bytes(n * kk * 8 + n * 4)?, self.arena.bytes(sn)?);
        let base: *mut u8 = out.ptr().cast();
        // SAFETY: b [n][v] floats; out holds idx [n][kk] int32, val [n][kk] float, ent [n] float; sc as asked.
        ffi::check(unsafe { (k.top)(self.raw(), b.fp(), n as i64, v as i64, kk as i64, heat, base.cast(), base.add(n * kk * 4).cast(), base.add(n * kk * 8).cast(),
                                    sc.ptr()) }, "top")?;
        let mut raw = vec![0u8; n * kk * 8 + n * 4];
        out.read(0, &mut raw)?;
        let w = |i: usize| [raw[i], raw[i + 1], raw[i + 2], raw[i + 3]];
        let top = (0..n * kk).map(|i| (u32::from_le_bytes(w(4 * i)), f32::from_le_bytes(w(n * kk * 4 + 4 * i)))).collect();
        let ent = (0..n).map(|i| f32::from_le_bytes(w(n * kk * 8 + 4 * i))).collect();
        Ok((top, ent))
    }

    fn draft_stat(&self, made: usize, kept: usize) {
        if !self.stats_on {
            return;
        }
        let mut st = self.stats.lock().unwrap();
        st.0 += 1;
        st.1 += made as u64;
        st.2 += kept as u64;
        if st.0 % 64 == 0 {
            eprintln!("[museglimmer drafts: {} steps, {} drafted, {} kept ({:.2} tokens a step)]", st.0, st.1, st.2, 1.0 + st.2 as f64 / st.0 as f64);
        }
    }
}

/// Positions [lo, hi) as runs (start, length) that wrap in neither of two rings of `a` and `b` slots
fn runs(lo: usize, hi: usize, a: usize, b: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut p = lo;
    while p < hi {
        let n = (a - p % a).min(b - p % b).min(hi - p);
        v.push((p, n));
        p += n;
    }
    v
}

/// The attention's scratch a verify pass may take (the arena's share), and so the rows a pass at `pos` can verify:
/// every row keeps a partial result per split of 512 keys (2 + 128 floats a query head)
const SCRATCH: usize = 240 << 20;
fn rows_fit(g: &Geometry, pos: usize) -> usize {
    let splits = (pos + MAX_VERIFY) / 512 + 2;
    (SCRATCH / (splits * g.heads * (2 + g.head) * 4)).max(1)
}

/// A layer's cache slots: the window and a pass's rows (windowed), or the context
fn slots(g: &Geometry, l: usize, max_ctx: usize, chunk: usize) -> usize {
    if g.swa[l] { max_ctx.min(g.window + chunk.max(MAX_VERIFY)) } else { max_ctx }
}

/// Rows a verify pass takes at most (a block of 16)
const MAX_VERIFY: usize = 32;
/// a tree's nodes besides its root, by default
const TREE: usize = 31;
/// the tree's planner and floors, by default
const PLAN_NET: bool = true;
/// (Sneo's for a card off its slabs: a pass's cost here rises ~10% each 8 rows)
const FLOORS: [f32; 3] = [0.01, 0.03, 0.05];

/// A session's bytes that do not grow with its context (the windowed layers' rings, the drafter's)
fn session_fixed(g: &Geometry, chunk: usize, df: Option<&draft::Draft>) -> usize {
    let ring = (g.window + chunk.max(MAX_VERIFY)) * g.heads_kv * g.head * 2 * 2;
    g.swa.iter().filter(|s| **s).count() * ring + df.map_or(0, |d| d.session_bytes(chunk, g.n_embd))
}

impl Engine for Muse {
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
        self.drafts > 0
    }
    fn prefill_chunk(&self) -> usize {
        self.chunk
    }
    fn report(&self, _tokens: usize) -> Vec<String> {
        let mut v = self.prof.report();
        if let Some(m) = &self.long {
            let lg = m.lock().unwrap();
            v.push(format!("museglimmer long: {} of {} layers' matrices streamed ({:.2} GiB of pinned host memory, {:.2} GiB copied a pass); {} moves out, {} back",
                           lg.streamed.len(), self.g.layers, lg.streamed_bytes() as f64 / (1u64 << 30) as f64, lg.streamed_bytes() as f64 / (1u64 << 30) as f64,
                           lg.evicted.get(), lg.promoted.get()));
        }
        v
    }
    fn max_verify(&self) -> usize {
        (self.drafts.max(self.tree) + 1).max(1)
    }
    fn max_ctx(&self) -> Option<usize> {
        Some(if self.long.is_some() { self.long_max } else { self.fit.min(self.g.ctx) })
    }
    /// (nsmuse-2: a checkpoint keeps the drafter's window too; a process of the other form drops the other's files)
    fn cache_fingerprint(&self) -> String {
        format!("museglimmer f16-kv nsmuse-2 chunk={}{}", self.chunk, if self.drafts > 0 { " dflash" } else { "" })
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(self.new_session(max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let s = sess_mut(s)?;
        s.pos = 0;
        s.last_rows = 0;
        // the long mode: the caches back to their start, streamed layers back to the card while there is room
        if let Some(m) = &self.long {
            let mut lg = m.lock().unwrap();
            let c0 = lg.cap0.min(s.max_ctx);
            self.resize_full(&mut lg, s, c0, false)?;
            lg.promote(&self.layers)?;
        }
        s.echo.clear();
        if let Some(d) = s.df.as_mut() {
            d.reset();
        }
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        let dst = sess_mut(dst)?;
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        let row = self.g.head * 2;
        if let Some(m) = &self.long {
            let mut lg = m.lock().unwrap();
            let need = src.pos.max(lg.cap0.min(dst.max_ctx));
            self.resize_full(&mut lg, dst, need.next_multiple_of(long::ALIGN).min(dst.max_ctx).max(src.pos), false)?;
        }
        for ((dk, dv, dcap), (sk, sv, scap)) in dst.kv.iter().zip(&src.kv) {
            if dcap == scap {
                dk.copy_within(0, sk, 0, sk.len)?;
                dv.copy_within(0, sv, 0, sv.len)?;
            } else {
                // positions [lo, pos) in runs that wrap in neither ring
                let lo = src.pos.saturating_sub((*scap).min(*dcap));
                for (p, n) in runs(lo, src.pos, *dcap, *scap) {
                    for h in 0..self.g.heads_kv {
                        dk.copy_within((h * dcap + p % dcap) * row, sk, (h * scap + p % scap) * row, n * row)?;
                        dv.copy_within((h * dcap + p % dcap) * row, sv, (h * scap + p % scap) * row, n * row)?;
                    }
                }
            }
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
        dst.echo.clear();
        dst.echo.push(&src.echo.toks);
        if let Some(d) = dst.df.as_mut() {
            let kept = match src.df.as_ref() {
                Some(sd) => self.df_copy(d, sd, src.pos),
                None => Ok(false),
            };
            if !matches!(kept, Ok(true)) {
                // (the drafter's rows not copied: its drafts only worse until the window fills again)
                d.skip_to(src.pos);
            }
            kept?;
        }
        Ok(())
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(Muse::feed_until(self, sess_mut(s)?, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        Muse::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.logits_rows(sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        self.logits_rows(sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        self.roll_back(sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], _tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.logits_rows(sess_mut(s)?, &[*t], 1, &mut |_, _| Ok(()))?.pop().unwrap_or_default());
        }
        Ok(out)
    }
    fn batches(&self) -> bool {
        false
    }
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(MDecoder { logits: Some(logits), next: None, draft: draft && self.drafts > 0, made: 0, took: 0 })
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(MDecoder { logits: None, next: Some(next), draft: draft && self.drafts > 0, made: 0, took: 0 })
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<MDecoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let greedy = smp.greedy();
        let y = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => smp.sample(&l),
            (None, Some(x)) if d.draft && self.tree > 0 => {
                let s = sess_mut(s)?;
                return self.tree_step(s, d, x, smp, greedy, tap);
            }
            (None, Some(x)) if d.draft => {
                // the drafter's block after x, one verify pass of x and its drafts, the picks while they match (each
                // pick from its own row: the tokens a pass at a time gives); the pass rolled back to the rows kept
                let s = sess_mut(s)?;
                let mut drafts = self.df_draft(s, x)?;
                drafts.truncate(self.drafts.min(rows_fit(&self.g, s.pos) - 1));
                let toks = [&[x][..], &drafts[..]].concat();
                let out = match self.pass(s, &toks, toks.len(), greedy, None, tap)? {
                    Out::Ids(ids, _) => {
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
                    Out::Dev(_) => unreachable!(),
                    Out::Logits(rows) => {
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
                if self.debug {
                    eprintln!("[draft x={x} drafts={drafts:?} out={out:?}]");
                }
                d.made += drafts.len() as u64;
                d.took += (out.len() - 1) as u64;
                self.draft_stat(drafts.len(), out.len() - 1);
                self.roll_back(s, out.len())?;
                d.next = out.last().copied();
                return Ok(out);
            }
            (None, Some(x)) => {
                let s = sess_mut(s)?;
                match self.pass(s, &[x], 1, greedy, None, tap)? {
                    Out::Ids(ids, _) => {
                        smp.record(&[], ids[0]);
                        ids[0]
                    }
                    Out::Logits(mut v) => smp.sample(&v.pop().unwrap_or_default()),
                    Out::Dev(_) => unreachable!(),
                }
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        d.next = Some(y);
        Ok(vec![y])
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let s = sess(s)?;
        let row = self.g.head * 2;
        let mut bufs = Vec::with_capacity(2 * s.kv.len());
        for (kc, vc, cap) in &s.kv {
            let lo = s.pos.saturating_sub(*cap);
            let n = s.pos - lo;
            for c in [kc, vc] {
                let mut b = vec![0u8; self.g.heads_kv * n * row];
                for h in 0..self.g.heads_kv {
                    for (p, m) in runs(lo, s.pos, *cap, usize::MAX) {
                        let at = (h * n + p - lo) * row;
                        c.read((h * cap + p % cap) * row, &mut b[at..at + m * row])?;
                    }
                }
                bufs.push(b);
            }
        }
        // then the cache's tokens (the echoes' index after a restore), when the session knows them all (else none, or
        // an empty one before the drafter's)
        let dfb = match s.df.as_ref() {
            Some(d) => self.df_save(d, s.pos)?,
            None => None,
        };
        if s.echo.toks.len() == s.pos {
            bufs.push(s.echo.toks.iter().flat_map(|t| t.to_le_bytes()).collect());
        } else if dfb.is_some() {
            bufs.push(Vec::new());
        }
        // then the drafter's rows (its window), so a restored conversation drafts as the one saved did
        if let Some(b) = dfb {
            bufs.push(b);
        }
        let bytes = bufs.iter().map(|b| b.len()).sum();
        Ok(Checkpoint::new(MCheckpoint { pos: s.pos, bufs, bytes }))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<MCheckpoint>().ok_or_else(|| e("a checkpoint of another engine"))?;
        let s = sess_mut(s)?;
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        if !(2 * s.kv.len()..=2 * s.kv.len() + 2).contains(&ck.bufs.len()) {
            return Err(e("a checkpoint of another shape"));
        }
        let row = self.g.head * 2;
        // the long mode: the caches sized for the checkpoint (bigger or smaller), streamed layers back while there is room
        if let Some(m) = &self.long {
            let mut lg = m.lock().unwrap();
            let need = ck.pos.max(lg.cap0.min(s.max_ctx)).next_multiple_of(long::ALIGN).min(s.max_ctx).max(ck.pos);
            self.resize_full(&mut lg, s, need, false)?;
            lg.promote(&self.layers)?;
        }
        for (i, (kc, vc, cap)) in s.kv.iter().enumerate() {
            for (j, c) in [kc, vc].into_iter().enumerate() {
                let b = &ck.bufs[2 * i + j];
                let n = b.len() / (self.g.heads_kv * row);
                if n > *cap || n > ck.pos {
                    return Err(e("a checkpoint of another shape"));
                }
                let lo = ck.pos - n;
                for h in 0..self.g.heads_kv {
                    for (p, m) in runs(lo, ck.pos, *cap, usize::MAX) {
                        let at = (h * n + p - lo) * row;
                        c.write((h * cap + p % cap) * row, &b[at..at + m * row])?;
                    }
                }
            }
        }
        s.pos = ck.pos;
        s.last_rows = 0;
        s.echo.clear();
        if let Some(t) = ck.bufs.get(2 * s.kv.len()).filter(|t| t.len() == 4 * ck.pos) {
            s.echo.push(&t.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>());
        }
        if let Some(mut d) = s.df.take() {
            let kept = match ck.bufs.get(2 * s.kv.len() + 1) {
                Some(b) => self.df_restore(&mut d, b, ck.pos),
                None => Ok(false),
            };
            if !matches!(kept, Ok(true)) {
                // (no drafter rows kept: its drafts only worse until the window fills again)
                d.skip_to(ck.pos);
            }
            s.df = Some(d);
            kept?;
        }
        Ok(())
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(read_checkpoint(r)?))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        vec![GpuInfo { index: self.gpu.index, name: self.gpu.name.clone(), pci: self.gpu.pci.clone(), total, free, layers: (0, self.g.layers as u64),
                       expert_slots: 0, host_slots: 0 }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_cover_the_span_and_wrap_in_neither_ring() {
        for &(lo, hi, a, b) in &[(0, 100, 64, 48), (5, 9000, 2080, 8192), (700, 700, 16, 16), (3, 4099, 4096, usize::MAX), (0, 30000, 16384, 24576)] {
            let v = runs(lo, hi, a, b);
            let mut p = lo;
            for &(s, n) in &v {
                assert_eq!(s, p);
                assert!(n > 0);
                assert!(s % a + n <= a, "wraps ring a: {s} {n} {a}");
                assert!(b == usize::MAX || s % b + n <= b, "wraps ring b: {s} {n} {b}");
                p += n;
            }
            assert_eq!(p, hi.max(lo));
        }
    }

    #[test]
    fn rows_fit_keeps_the_scratch_and_leaves_short_contexts_alone() {
        let g = Geometry { layers: 52, n_embd: 6656, n_ff: 19968, heads: 32, heads_kv: 2, head: 128, theta: 1e4, eps: 1e-6, window: 2048,
                           swa: (0..52).map(|l| l % 4 != 3).collect(), logit_scale: 1.0, softcap: 30.0, vocab: 202048, ctx: 1 << 20 };
        assert!(rows_fit(&g, 64 * 1024) >= MAX_VERIFY);
        assert!(rows_fit(&g, 200_000) >= MAX_VERIFY);
        for pos in [300_000usize, 716_800, 1 << 20] {
            let r = rows_fit(&g, pos);
            assert!(r >= 1 && r < MAX_VERIFY);
            // the kernels' own scratch for r rows at the pass's end fits the share
            let s = ((pos + r - 1) / 512 + 1) * r * g.heads * (2 + g.head) * 4;
            assert!(s <= SCRATCH, "{pos}: {r} rows take {s}");
        }
    }
}
