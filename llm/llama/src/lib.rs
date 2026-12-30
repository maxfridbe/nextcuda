//! Dense LLaMA-style decoders as llama.cpp's `llama` architecture stores them - Janus-Pro-7B's language model (DeepSeek's
//! unified multimodal model; mradermacher's GGUF of its LM part), DeepSeek-LLM 7B and their kin: token rows, then per
//! layer an RMS norm, rotary multi-head (or grouped) attention over a half cache, an RMS norm and a SwiGLU, each with a
//! residual add; the last norm and the head. One card, the weights resident in one allocation.
//!
//! The kernels: the rotary positions are this engine's own (`kernels/llm/llama/llama.cu`: llama.cpp's NORM rope, adjacent
//! pairs - its converter permutes the query and key rows for it); the products from the stored blocks are the shared
//! ones (decode rows: nemotronh's `ns_nh_mmvq` on Q8_1 rows; prompt rows: qwen35's tile products `ns_q35_mmq` on the int8
//! tensor cores), the attention qwen35's split kernel for heads of 128 (`ns_q35_dsp_attn`: runs of 64 keys merged, at
//! most 32 queries a key head a call - a prompt goes through in groups of rows), the rest nemotronh's and qwen35's.
//! `kind()` is the registry entry. Image understanding and generation (Janus's SigLIP encoder and aligner, its VQ
//! tokenizer, generation head and aligner) are not in the GGUF and not here: text in, text out.


/// Heads of 64 (SmolLM2): a prompt's rows a call through the decode attention (its scratch grows with them)
const PROMPT_ROWS_64: usize = 16;
mod ffi;

use std::any::Any;
use std::ffi::c_int;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{Arena, DevBuf, Error, Gpu};
use nextcuda_gguf::{GType, Gguf, Tensor};
use nextcuda_llm::{At, EngineOption};
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState,
                   Tap};

pub const ARCH: &str = "llama";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "chunk", env: "NS_LLAMA_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default 512)", at: At::Load },
    EngineOption { name: "reserve-mib", env: "NS_LLAMA_RESERVE_MIB", value: "MIB", help: "VRAM left free when planning the largest context (default 600)", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "LLaMA-style dense decoder (RMS norm, rotary attention, SwiGLU: Janus-Pro-7B's language model, DeepSeek-LLM 7B ...)",
                 load, info, kernels: None, chat: llama_chat, options: OPTIONS, prepare: None }
}

/// The loaded file's chat template is ChatML (SmolLM2's): set at load - a chat server serves one model
static CHATML: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A conversation as the loaded model was trained on it: SmolLM2's ChatML, else Janus-Pro's DeepSeek format
fn llama_chat(messages: &[nextcuda_tok::Message], effort: nextcuda_tok::Effort, tools: &[String]) -> String {
    if CHATML.load(std::sync::atomic::Ordering::Relaxed) {
        nextcuda_tok::smollm_chat(messages, effort, tools)
    } else {
        nextcuda_tok::janus_chat(messages, effort, tools)
    }
}

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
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
    pub n_rot: usize,
    pub theta: f32,
    pub eps: f32,
    pub vocab: usize,
    pub ctx: usize,
}

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).map(|v| v as f32);
        let need = |k: &str| u(k).ok_or_else(|| format!("{ARCH}.{k} missing"));
        let layers = need("block_count")?;
        let n_embd = need("embedding_length")?;
        let heads = need("attention.head_count")?;
        let heads_kv = u("attention.head_count_kv").unwrap_or(heads);
        let head = u("attention.key_length").unwrap_or(n_embd / heads);
        let g = Geometry {
            layers,
            n_embd,
            n_ff: need("feed_forward_length")?,
            heads,
            heads_kv,
            head,
            n_rot: u("rope.dimension_count").unwrap_or(head),
            theta: fl("rope.freq_base").unwrap_or(10000.0),
            eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            vocab: f.tensor("token_embd.weight").map(|t| t.shape[0] as usize).ok_or("token_embd.weight missing")?,
            ctx: u("context_length").unwrap_or(4096),
        };
        // heads of 128 (Janus-Pro, DeepSeek-LLM) or 64 (SmolLM2: its prompt goes through the decode attention too)
        if !matches!(g.head, 128 | 64) || u("attention.value_length").is_some_and(|v| v != g.head) {
            return Err(format!("heads of {} (this engine's attention takes heads of 128 or 64)", g.head));
        }
        if heads % heads_kv != 0 || heads / heads_kv > 32 {
            return Err(format!("{heads} query heads over {heads_kv} key heads"));
        }
        if f.arch_meta("rope.scaling.type").is_some_and(|v| v.as_str().is_some_and(|s| s != "none")) {
            return Err("rotary scaling (not done here)".into());
        }
        if f.tensor("blk.0.attn_q.bias").is_some() || f.tensor("blk.0.ffn_gate_inp.weight").is_some() {
            return Err("attention biases or experts (not a plain LLaMA decoder)".into());
        }
        Ok(g)
    }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = Geometry::read(f)?;
    Ok(format!("{ARCH}: {} layers of {}, {} / {} heads of {} (rotary {} at {}), a SwiGLU of {}, vocabulary {}, context {}", g.layers, g.n_embd, g.heads,
               g.heads_kv, g.head, g.n_rot, g.theta, g.n_ff, g.vocab, g.ctx))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(Llama::load(f, gpus, o, log)?))
}

/// A matrix in its stored blocks: [rows][cols]
struct Mat {
    buf: DevBuf,
    ty: GType,
    rows: usize,
    cols: usize,
}

struct Layer {
    attn_norm: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    ffn_norm: DevBuf,
    gate: Mat,
    up: Mat,
    down: Mat,
}

pub struct Llama {
    g: Geometry,
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    /// every weight (the tensors are views of it)
    _slab: DevBuf,
    embd: Mat,
    layers: Vec<Layer>,
    out_norm: DevBuf,
    out: Mat,
    arena: Arena,
    chunk: usize,
    /// the passes one at a time (the arena is theirs)
    work: Mutex<()>,
    load_s: f64,
    load_bytes: u64,
    /// the largest single session the load left room for
    fit: usize,
}

/// A conversation: per layer its keys and values, [kv heads][max_ctx][head] half
pub struct LSession {
    pub pos: usize,
    max_ctx: usize,
    kv: Vec<(DevBuf, DevBuf)>,
    /// rows of the last forward pass (a rollback keeps some of them)
    last_rows: usize,
}

impl SessionState for LSession {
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

/// Generation from a fed prompt: the logits to draw the next token from, or the committed token not fed yet
struct LDecoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
}

impl DecoderState for LDecoder {
    fn drafts(&self) -> (u64, u64) {
        (0, 0)
    }
    fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A conversation's caches in host memory: per layer its keys then values, [kv heads][pos][head] half
struct LCheckpoint {
    pos: usize,
    bufs: Vec<Vec<u8>>,
    bytes: usize,
}

const MAGIC: &[u8; 8] = b"NSLLAMA1";

impl CheckpointState for LCheckpoint {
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

fn read_checkpoint(r: &mut dyn std::io::Read) -> std::io::Result<LCheckpoint> {
    let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b) as usize)
    };
    let mut m = [0u8; 8];
    r.read_exact(&mut m)?;
    if &m != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a llama checkpoint"));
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
    Ok(LCheckpoint { pos, bufs, bytes })
}

/// x's quantized forms for the products that read it: (layout, buffer); layout -1 the decode products' Q8_1 rows
type XQ = Vec<(c_int, DevBuf)>;

fn sess(s: &Session) -> Result<&LSession> {
    s.get::<LSession>().ok_or_else(|| e("a session of another engine"))
}
fn sess_mut(s: &mut Session) -> Result<&mut LSession> {
    s.get_mut::<LSession>().ok_or_else(|| e("a session of another engine"))
}

fn env_usize(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok())
}

impl Llama {
    pub fn load(f: &Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Llama> {
        let t0 = Instant::now();
        let chatml = f.meta("tokenizer.chat_template").and_then(|v| v.as_str()).is_some_and(|t| t.contains("<|im_start|>"));
        CHATML.store(chatml, std::sync::atomic::Ordering::Relaxed);
        let g = Geometry::read(f).map_err(e)?;
        let k = ffi::api()?;
        let gpu = gpus.last().ok_or_else(|| e("no GPU"))?.clone();
        if gpus.len() > 1 {
            log(format!("llama: one card - {} (the others unused)", gpu.name));
        }
        // the tensors, each at a 256-byte boundary of one allocation
        let get = |name: &str| f.tensor(name).ok_or_else(|| e(format!("{name} missing")));
        let mut names: Vec<String> = vec!["token_embd.weight".into(), "output_norm.weight".into()];
        let head_name = if f.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        if head_name == "output.weight" {
            names.push(head_name.into());
        }
        for l in 0..g.layers {
            for p in ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"] {
                names.push(format!("blk.{l}.{p}.weight"));
            }
        }
        let mut at = Vec::with_capacity(names.len());
        let mut total = 0usize;
        for n in &names {
            let t = get(n)?;
            total = total.next_multiple_of(256);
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
                o: mat(&n("attn_output"))?,
                ffn_norm: norm(&n("ffn_norm"))?,
                gate: mat(&n("ffn_gate"))?,
                up: mat(&n("ffn_up"))?,
                down: mat(&n("ffn_down"))?,
            });
        }
        let embd_t = get("token_embd.weight")?;
        let embd = Mat { buf: view("token_embd.weight")?, ty: embd_t.ty, rows: g.vocab, cols: g.n_embd };
        let out = mat(head_name)?;
        let out_norm = norm("output_norm.weight")?;
        // SAFETY: the GPU's handle.
        ffi::check(unsafe { (k.mmq_reserve)(gpu.raw()) }, "the prompt products' room")?;
        let chunk = env_usize("NS_LLAMA_CHUNK").unwrap_or(512).clamp(32, 4096);
        // the arena: a pass's rows (x, the norm, q k v, the attention's output, the SwiGLU's two, the products' x), the
        // logits of a chunk's rows, the attention's runs (at the model's context)
        let (c, ne, nf, nq) = (chunk, g.n_embd, g.n_ff, g.heads * g.head);
        // SAFETY: arithmetic only.
        let xq = unsafe { (k.mmq_q8_bytes)(nf as i64, c as i64) }.max(unsafe { (k.q8_1_bytes)(nf as i64, c as i64) });
        let group = (32 / (g.heads / g.heads_kv)).max(1);
        // SAFETY: arithmetic only.
        let scratch = if g.head == 128 {
            unsafe { (k.attn_scratch)(group as i64, g.heads as i64, g.heads_kv as i64, g.ctx as i64) as usize * 4 }
        } else {
            // heads of 64: a prompt's attention a few rows a call through the decode kernel
            unsafe { (k.attn_dec_scratch)(PROMPT_ROWS_64 as i64, g.heads as i64, g.ctx as i64, g.head as i64) as usize * 4 }
        };
        let arena_bytes = 4 * c * (3 * ne + 3 * nq + 2 * nf) + 3 * xq + 4 * 64 * g.vocab + scratch + (64 << 20);
        let arena = Arena::new(&gpu, arena_bytes)?;
        let reserve = env_usize("NS_LLAMA_RESERVE_MIB").unwrap_or(600) << 20;
        let free = gpu.free_or_guess()? as usize;
        let per_token = 2 * g.layers * g.heads_kv * g.head * 2;
        let fit = free.saturating_sub(reserve) / per_token;
        log(format!("llama: {} layers of {}, {:.2} GiB of weights on {}, arena {} MiB, room for {fit} tokens of cache ({} KiB a token)", g.layers, g.n_embd,
                    total as f64 / (1u64 << 30) as f64, gpu.name, arena_bytes >> 20, per_token >> 10));
        let want = o.kv.0;
        if want != usize::MAX && want > fit {
            log(format!("llama: the sessions asked for {want} tokens, the card holds {fit}"));
        }
        Ok(Llama { g, gpu, k, _slab: slab, embd, layers, out_norm, out, arena, chunk, work: Mutex::new(()), load_s: t0.elapsed().as_secs_f64(),
                   load_bytes: total as u64, fit })
    }

    fn raw(&self) -> *mut std::ffi::c_void {
        self.gpu.raw()
    }

    /// y [t][w.rows] = x [t][w.cols] . W^T; x's quantized forms kept in `xq` for the next product that reads it
    fn matmul(&self, w: &Mat, x: &DevBuf, xq: &mut XQ, t: usize, y: &DevBuf) -> Result<()> {
        let k = self.k;
        let ty = w.ty.code() as c_int;
        let (n, kk) = (w.rows as i64, w.cols as i64);
        // the prompt's tile products take whole chunks of K (256: SmolLM2's 576 is not); else the decode product, eight
        // rows a call
        // SAFETY: arithmetic only.
        let tiles = unsafe { (k.mmq_supported)(ty) } != 0 && kk % 256 == 0;
        if t > 8 && !tiles {
            // SAFETY: arithmetic only; then x [t][cols] -> its Q8_1 rows, all of them once.
            let qb = self.arena.bytes(unsafe { (k.q8_1_bytes)(kk, t as i64) })?;
            ffi::check(unsafe { (k.quantize)(self.raw(), x.fp(), t as i64, kk, qb.ptr()) }, "quantize")?;
            let row = unsafe { (k.q8_1_bytes)(kk, 1) };
            let mut r = 0;
            while r < t {
                let m = 8.min(t - r);
                // SAFETY: rows r..r+m of x's Q8_1 rows (row bytes apart) and of y [t][rows].
                ffi::check(unsafe { (k.mmvq)(self.raw(), ty, w.buf.ptr(), qb.ptr().cast::<u8>().add(r * row).cast(), y.fp().add(r * n as usize), kk, n, m as i64) }, "mmvq")?;
                r += m;
            }
            return Ok(());
        }
        if t <= 8 || !tiles {
            let found = xq.iter().find(|(l, _)| *l == -1).map(|(_, b)| b.view(0, b.len)).transpose()?;
            let qb = match found {
                Some(b) => b,
                None => {
                    // SAFETY: arithmetic only; then x [t][cols] -> its Q8_1 rows.
                    let qb = self.arena.bytes(unsafe { (k.q8_1_bytes)(kk, t as i64) })?;
                    ffi::check(unsafe { (k.quantize)(self.raw(), x.fp(), t as i64, kk, qb.ptr()) }, "quantize")?;
                    xq.push((-1, qb.view(0, qb.len)?));
                    qb
                }
            };
            // SAFETY: the matrix's blocks, x's Q8_1 rows, y [t][rows].
            return ffi::check(unsafe { (k.mmvq)(self.raw(), ty, w.buf.ptr(), qb.ptr(), y.fp(), kk, n, t as i64) }, "mmvq");
        }
        // SAFETY: arithmetic only.
        let layout = unsafe { (k.mmq_layout)(ty) };
        let found = xq.iter().find(|(l, _)| *l == layout).map(|(_, b)| b.view(0, b.len)).transpose()?;
        let qb = match found {
            Some(b) => b,
            None => {
                // SAFETY: arithmetic only; then x [t][cols] -> the tile products' layout for this type.
                let qb = self.arena.bytes(unsafe { (k.mmq_q8_bytes)(kk, t as i64) })?;
                ffi::check(unsafe { (k.mmq_quantize)(self.raw(), ty, x.fp(), t as i64, kk, qb.ptr()) }, "mmq quantize")?;
                xq.push((layout, qb.view(0, qb.len)?));
                qb
            }
        };
        // SAFETY: the matrix's blocks, x quantized for it, y [t][rows].
        ffi::check(unsafe { (k.mmq)(self.raw(), ty, w.buf.ptr(), n, kk, qb.ptr(), t as i64, y.fp()) }, "mmq")
    }

    fn rms(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize) -> Result<()> {
        // SAFETY: x and y [rows][n_embd], w n_embd floats.
        ffi::check(unsafe { (self.k.rms_norm)(self.raw(), x.fp(), w.fp(), y.fp(), rows as i64, self.g.n_embd as i64, self.g.eps) }, "rms norm")
    }

    fn add(&self, y: &DevBuf, x: &DevBuf, n: usize) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.add)(self.raw(), y.fp(), x.fp(), n as i64) }, "add")
    }

    /// One forward pass of `tokens` at the session's position: the last `n_out` rows' logits
    fn pass(&self, s: &mut LSession, tokens: &[u32], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        let t = tokens.len();
        if t == 0 {
            return Ok(Vec::new());
        }
        let n_out = n_out.clamp(1, t);
        self.arena.reset();
        let x = self.embed(tokens)?;
        let h = self.layers_pass(&mut [s], &[t], x, &[n_out])?;
        let logits = self.arena.f32(n_out * self.g.vocab)?;
        self.matmul(&self.out, &h, &mut Vec::new(), n_out, &logits)?;
        let all = logits.to_f32()?;
        Ok(all.chunks(self.g.vocab).map(|r| r.to_vec()).collect())
    }

    /// Token rows [t][n_embd] in the arena
    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        if let Some(bad) = tokens.iter().find(|x| **x as usize >= g.vocab) {
            return Err(e(format!("token {bad} past the vocabulary ({})", g.vocab)));
        }
        let t = tokens.len();
        let ids = a.bytes(t * 4)?;
        let raw: Vec<u8> = tokens.iter().flat_map(|x| (*x as i32).to_le_bytes()).collect();
        ids.write_async(0, &raw)?;
        let x = a.f32(t * g.n_embd)?;
        let row_bytes = self.embd.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as i64;
        // SAFETY: the table [vocab][n_embd] in its blocks, t token ids on the GPU, x [t][n_embd].
        ffi::check(unsafe { (k.embed)(self.raw(), self.embd.ty.code() as c_int, self.embd.buf.ptr(), row_bytes, ids.ptr().cast(), t as i64, g.n_embd as i64, x.fp()) },
                   "token rows")?;
        Ok(x)
    }

    /// The layers over the rows `x` [sum rows][n_embd] (in the arena): session i's `rows[i]` rows at its position, one
    /// pass for all (the products read the weights once for every session's rows; rotary positions, the cache and the
    /// attention per session). Each session moves on by its rows. The last `outs[i]` rows of each after the last norm
    /// [sum outs][n_embd], in the arena
    fn layers_pass(&self, ss: &mut [&mut LSession], rows: &[usize], x: DevBuf, outs: &[usize]) -> Result<DevBuf> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let t: usize = rows.iter().sum();
        if t > self.chunk.max(64) {
            return Err(e(format!("a pass of {t} rows (at most {})", self.chunk.max(64))));
        }
        for (s, r) in ss.iter().zip(rows) {
            if s.pos + r > s.max_ctx {
                return Err(e(format!("the session's context is full ({} + {r} tokens of {})", s.pos, s.max_ctx)));
            }
        }
        let (ne, nf, nq, nkv, hd) = (g.n_embd, g.n_ff, g.heads * g.head, g.heads_kv * g.head, g.head);
        let mark = a.mark();
        let group = (32 / (g.heads / g.heads_kv)).max(1);
        for (l, ly) in self.layers.iter().enumerate() {
            a.rewind(mark);
            let h = a.f32(t * ne)?;
            let mut xq: XQ = Vec::new();
            self.rms(&x, &ly.attn_norm, &h, t)?;
            let (q, kk, vv) = (a.f32(t * nq)?, a.f32(t * nkv)?, a.f32(t * nkv)?);
            self.matmul(&ly.q, &h, &mut xq, t, &q)?;
            self.matmul(&ly.k, &h, &mut xq, t, &kk)?;
            self.matmul(&ly.v, &h, &mut xq, t, &vv)?;
            let att = a.f32(t * nq)?;
            let mut r0 = 0;
            for (s, &n) in ss.iter().zip(rows) {
                if n == 0 {
                    continue;
                }
                let (kc, vc) = &s.kv[l];
                let p0 = s.pos;
                // SAFETY: rows r0..r0+n: q [n][heads x head], k [n][kv heads x head], turned in place.
                ffi::check(unsafe { (k.rope)(self.raw(), q.fp().add(r0 * nq), nq as i64, g.heads as i64, kk.fp().add(r0 * nkv), nkv as i64, g.heads_kv as i64,
                                             n as i64, hd as i64, g.n_rot as i64, g.theta, p0 as i64) }, "rope")?;
                // SAFETY: those rows' keys and values into the session's cache [kv heads][max_ctx][head] at p0.
                ffi::check(unsafe { (k.kv_store)(self.raw(), kk.fp().add(r0 * nkv), nkv as i64, vv.fp().add(r0 * nkv), nkv as i64, n as i64, g.heads_kv as i64,
                                                 hd as i64, s.max_ctx as i64, p0 as i64, kc.ptr(), vc.ptr()) }, "kv store")?;
                if n <= 8 || hd != 128 {
                    // the decode kernel: few rows, or (heads of 64) a prompt a few rows a call
                    let step = if n <= 8 { n } else { PROMPT_ROWS_64 };
                    // SAFETY: arithmetic only; then the rows' attention over the cache, the scratch sized for it.
                    let sc = a.f32(unsafe { (k.attn_dec_scratch)(step as i64, g.heads as i64, (p0 + n) as i64, hd as i64) } as usize)?;
                    let mut c = 0;
                    while c < n {
                        let m = step.min(n - c);
                        // SAFETY: rows c..c+m of the session's q and att, the cache's keys [0, p0 + c + m), the scratch sized for the most rows.
                        ffi::check(unsafe { (k.attn_dec)(self.raw(), q.fp().add((r0 + c) * nq), nq as i64, kc.ptr(), vc.ptr(), m as i64, g.heads as i64,
                                                         g.heads_kv as i64, s.max_ctx as i64, (p0 + c) as i64, hd as i64, att.fp().add((r0 + c) * nq), sc.fp()) },
                                   "attention")?;
                        c += m;
                    }
                } else {
                    // SAFETY: arithmetic only.
                    let sc = a.f32(unsafe { (k.attn_scratch)(group.min(n) as i64, g.heads as i64, g.heads_kv as i64, (p0 + n) as i64) } as usize)?;
                    let mut c = 0;
                    while c < n {
                        let m = group.min(n - c);
                        // SAFETY: rows c..c+m of the session's q and att, the cache's keys [0, p0 + c + m), the scratch sized for the largest group.
                        ffi::check(unsafe { (k.attn)(self.raw(), q.fp().add((r0 + c) * nq), nq as i64, kc.ptr(), vc.ptr(), m as i64, g.heads as i64,
                                                     g.heads_kv as i64, hd as i64, s.max_ctx as i64, (p0 + c) as i64, att.fp().add((r0 + c) * nq), sc.fp()) },
                                   "attention")?;
                        c += m;
                    }
                }
                r0 += n;
            }
            let o = a.f32(t * ne)?;
            self.matmul(&ly.o, &att, &mut Vec::new(), t, &o)?;
            self.add(&x, &o, t * ne)?;
            let mut xq3: XQ = Vec::new();
            self.rms(&x, &ly.ffn_norm, &h, t)?;
            let (gt, up) = (a.f32(t * nf)?, a.f32(t * nf)?);
            self.matmul(&ly.gate, &h, &mut xq3, t, &gt)?;
            self.matmul(&ly.up, &h, &mut xq3, t, &up)?;
            // SAFETY: t x n_ff floats each; the result over the gate.
            ffi::check(unsafe { (k.swiglu)(self.raw(), gt.fp(), up.fp(), gt.fp(), (t * nf) as i64, f32::INFINITY) }, "swiglu")?;
            self.matmul(&ly.down, &gt, &mut Vec::new(), t, &o)?;
            self.add(&x, &o, t * ne)?;
        }
        a.rewind(mark);
        let n_out: usize = outs.iter().sum();
        let h = a.f32(n_out * ne)?;
        let (mut r0, mut o0) = (0, 0);
        for (i, s) in ss.iter_mut().enumerate() {
            let (n, m) = (rows[i], outs[i].min(rows[i]));
            if m > 0 {
                let last = x.view((r0 + n - m) * ne * 4, m * ne * 4)?;
                let dst = h.view(o0 * ne * 4, m * ne * 4)?;
                self.rms(&last, &self.out_norm, &dst, m)?;
            }
            s.pos += n;
            s.last_rows = n;
            r0 += n;
            o0 += m;
        }
        Ok(h)
    }

    /// The vocabulary's logits of normed rows h [n][n_embd] (as `hidden_from_*` gives them), float32 [n][vocab]
    pub fn logits_of(&self, h: &DevBuf, n: usize) -> Result<Vec<f32>> {
        let logits = self.arena.f32(n * self.g.vocab)?;
        self.matmul(&self.out, h, &mut Vec::new(), n, &logits)?;
        logits.to_f32()
    }

    /// Single-token greedy decode pass: runs layers + head + GPU argmax and reads back 4 bytes instead of full logits.
    fn pass_greedy(&self, s: &mut LSession, token: u32) -> Result<u32> {
        let _w = self.work.lock().unwrap();
        self.arena.reset();
        let x = self.embed(&[token])?;
        let h = self.layers_pass(&mut [s], &[1], x, &[1])?;
        let logits = self.arena.f32(self.g.vocab)?;
        self.matmul(&self.out, &h, &mut Vec::new(), 1, &logits)?;
        let best = self.arena.bytes(4)?;
        // SAFETY: logits [1][vocab] float32 -> 1 int32 token id in best.
        ffi::check(unsafe { (self.k.argmax)(self.raw(), logits.fp(), 1, self.g.vocab as i64, best.ptr().cast()) }, "argmax")?;
        let mut b = [0u8; 4];
        best.read(0, &mut b)?;
        Ok(i32::from_le_bytes(b) as u32)
    }

    /// The GPU it runs on
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    pub fn geometry(&self) -> &Geometry {
        &self.g
    }

    /// For a caller that feeds its own rows (Janus's picture tokens): `f` runs with the engine to itself and a fresh
    /// arena; inside it `hidden_from_tokens` / `hidden_from_rows` and `logits_of`
    pub fn with_work<T>(&self, f: impl FnOnce(&Llama) -> Result<T>) -> Result<T> {
        let _w = self.work.lock().unwrap();
        self.arena.reset();
        f(self)
    }

    /// Inside `with_work`: each session's tokens read (session i its `tokens[i]`), the last row of each after the last
    /// norm, [sessions][n_embd] on the GPU (valid until the next call)
    pub fn hidden_from_tokens(&self, ss: &mut [&mut LSession], tokens: &[&[u32]]) -> Result<DevBuf> {
        self.arena.reset();
        let all: Vec<u32> = tokens.iter().flat_map(|t| t.iter().copied()).collect();
        let x = self.embed(&all)?;
        let rows: Vec<usize> = tokens.iter().map(|t| t.len()).collect();
        let outs: Vec<usize> = rows.iter().map(|r| (*r).min(1)).collect();
        self.layers_pass(ss, &rows, x, &outs)
    }

    /// Inside `with_work`: one input row a session given as its values (`rows` [sessions][n_embd] on the GPU, copied
    /// first), the hidden rows after the last norm [sessions][n_embd]
    pub fn hidden_from_rows(&self, ss: &mut [&mut LSession], rows: &DevBuf) -> Result<DevBuf> {
        self.arena.reset();
        let n = ss.len();
        let x = self.arena.f32(n * self.g.n_embd)?;
        x.copy_within(0, rows, 0, n * self.g.n_embd * 4)?;
        self.layers_pass(ss, &vec![1; n], x, &vec![1; n])
    }

    /// A session of `max_ctx` tokens (its cache allocated now)
    pub fn new_lsession(&self, max_ctx: usize) -> Result<LSession> {
        self.new_session(max_ctx)
    }

    fn feed_until(&self, s: &mut LSession, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync)) -> Result<(usize, Vec<f32>)> {
        let mut read = 0;
        let mut last = Vec::new();
        for c in tokens.chunks(self.chunk) {
            if read > 0 && stop(read) {
                break;
            }
            last = self.pass(s, c, 1)?.pop().unwrap_or_default();
            read += c.len();
        }
        Ok((read, last))
    }

    fn new_session(&self, max_ctx: usize) -> Result<LSession> {
        let g = &self.g;
        let bytes = g.heads_kv * max_ctx * g.head * 2;
        let mut kv = Vec::with_capacity(g.layers);
        for _ in 0..g.layers {
            kv.push((DevBuf::new(&self.gpu, bytes)?, DevBuf::new(&self.gpu, bytes)?));
        }
        Ok(LSession { pos: 0, max_ctx, kv, last_rows: 0 })
    }
}

impl Engine for Llama {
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
        false
    }
    fn prefill_chunk(&self) -> usize {
        self.chunk
    }
    fn max_verify(&self) -> usize {
        8
    }
    fn max_ctx(&self) -> Option<usize> {
        Some(self.fit.min(self.g.ctx))
    }
    fn cache_fingerprint(&self) -> String {
        "llama f16-kv nsllama-1".into()
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(self.new_session(max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let s = sess_mut(s)?;
        s.pos = 0;
        s.last_rows = 0;
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        let dst = sess_mut(dst)?;
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        let row = self.g.head * 2;
        for ((dk, dv), (sk, sv)) in dst.kv.iter().zip(&src.kv) {
            for h in 0..self.g.heads_kv {
                dk.copy_within(h * dst.max_ctx * row, sk, h * src.max_ctx * row, src.pos * row)?;
                dv.copy_within(h * dst.max_ctx * row, sv, h * src.max_ctx * row, src.pos * row)?;
            }
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
        Ok(())
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], _tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(sess_mut(s)?, tokens, &|_| false)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), _tap: Tap) -> Result<(usize, Vec<f32>)> {
        Llama::feed_until(self, sess_mut(s)?, tokens, stop)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], _tap: Tap) -> Result<Vec<f32>> {
        Ok(self.pass(sess_mut(s)?, tokens, 1)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, _tap: Tap) -> Result<Vec<Vec<f32>>> {
        self.pass(sess_mut(s)?, tokens, n_out)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let s = sess_mut(s)?;
        if keep > s.last_rows {
            return Err(e(format!("keeping {keep} of a pass of {} rows", s.last_rows)));
        }
        s.pos -= s.last_rows - keep;
        s.last_rows = keep;
        Ok(())
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], _tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(sess_mut(s)?, &[*t], 1)?.pop().unwrap_or_default());
        }
        Ok(out)
    }
    fn decoder(&self, logits: Vec<f32>, _draft: bool) -> Decoder {
        Decoder::new(LDecoder { logits: Some(logits), next: None })
    }
    fn decoder_after(&self, next: u32, _draft: bool) -> Decoder {
        Decoder::new(LDecoder { logits: None, next: Some(next) })
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, _tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<LDecoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let y = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => smp.sample(&l),
            (None, Some(x)) => {
                if smp.greedy() {
                    self.pass_greedy(sess_mut(s)?, x)?
                } else {
                    let l = self.pass(sess_mut(s)?, &[x], 1)?.pop().unwrap_or_default();
                    smp.sample(&l)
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
        let n = s.pos * row;
        let mut bufs = Vec::with_capacity(2 * s.kv.len());
        for (kc, vc) in &s.kv {
            for c in [kc, vc] {
                let mut b = vec![0u8; self.g.heads_kv * n];
                for h in 0..self.g.heads_kv {
                    c.read(h * s.max_ctx * row, &mut b[h * n..(h + 1) * n])?;
                }
                bufs.push(b);
            }
        }
        let bytes = bufs.iter().map(|b| b.len()).sum();
        Ok(Checkpoint::new(LCheckpoint { pos: s.pos, bufs, bytes }))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<LCheckpoint>().ok_or_else(|| e("a checkpoint of another engine"))?;
        let s = sess_mut(s)?;
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        if ck.bufs.len() != 2 * s.kv.len() {
            return Err(e("a checkpoint of another shape"));
        }
        let row = self.g.head * 2;
        let n = ck.pos * row;
        for (i, (kc, vc)) in s.kv.iter().enumerate() {
            for (j, c) in [kc, vc].into_iter().enumerate() {
                let b = &ck.bufs[2 * i + j];
                if b.len() != self.g.heads_kv * n {
                    return Err(e("a checkpoint of another shape"));
                }
                for h in 0..self.g.heads_kv {
                    c.write(h * s.max_ctx * row, &b[h * n..(h + 1) * n])?;
                }
            }
        }
        s.pos = ck.pos;
        s.last_rows = 0;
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
