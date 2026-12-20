//! Amazon Ergo (`ergo`, llama.cpp's src/models/ergo.cpp; docs/ports/ergo.md has the exact graph): 64 layers of grouped-query
//! attention (every fourth over the whole context and without positions, the others over a sliding window with rotary ones)
//! and squared-ReLU feed-forwards: layer 0 dense, the others a sigmoid router's top 8 experts, each expert's output
//! normalized on its own before its weight, plus a shared expert.
//!
//! ```text
//!   h = embed(token)
//!   per layer:  f = post_attention_norm(attn(attn_norm(h))) + attn_resid_scale * h
//!               h = post_ffw_norm(ffn(ffn_norm(f))) + ffn_resid_scale * f
//!   logits = output(output_norm(h))
//! ```
//!
//! The experts' weights stay as the file has them. The dense matrices go to VRAM as far as they fit, the rest to pinned host
//! memory, which the kernels read in place.

mod dense;
pub mod cpu;
pub mod dspark;
pub mod engine;
pub mod ffi;
pub mod store;

use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{Arena, DevBuf, Error, Gpu, HostBuf, Result};
use nextcuda_gguf::{GType, Gguf, Tensor};

/// Rows attention and the dense matrices take at once; a pass may have more (`Options::group`): each layer then goes over
/// all of them, a chunk at a time, before the next one starts, so that an expert is brought once for all the pass's rows
pub const CHUNK: usize = 512;
/// How many layers ahead the routers are asked for a guess, at most
const LEADS: usize = 3;
/// Experts a row's guess names, best first, and how many neighbours in that order are trusted alike. (Simulated on the big
/// file's routing: 6 gain 9 to 11 % a token, 8 one point more, and beyond that only the reading grows, which heats the drive)
const WIDE: usize = 6;
const RANKS: usize = 2;
/// Rows a sliding layer's cache keeps beyond its window and a pass: what a rollback may step back
const BACK: usize = 64;

pub(crate) fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

pub(crate) fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// The model's shape, from the file's metadata (and, for what a layer may have its own of, its tensors)
#[derive(Clone, Debug)]
pub struct Geometry {
    pub layers: usize,
    pub n_embd: usize,
    pub vocab: usize,
    pub eps: f32,
    pub heads: usize,
    pub heads_kv: usize,
    pub head: usize,
    pub theta: f64,
    /// the sliding window's tokens, the current one among them
    pub window: usize,
    /// the layers that slide (and have rotary positions)
    pub sliding: Vec<bool>,
    pub dense_layers: usize,
    pub n_ff: usize,
    pub n_ff_exp: usize,
    pub n_ff_shared: usize,
    /// each layer's experts (0: a dense layer). A pruned file may keep another count in each
    pub experts: Vec<usize>,
    pub used: usize,
    pub w_scale: f32,
    pub w_norm: bool,
}

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        let arch = f.architecture();
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| format!("no {arch}.{k}"));
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).ok_or_else(|| format!("no {arch}.{k}"));
        let layers = u("block_count")?;
        let dense_layers = u("leading_dense_block_count")?;
        let sliding: Vec<bool> = match f.arch_meta("attention.sliding_window_pattern") {
            Some(v) => match v.as_array() {
                Some(a) => a.iter().map(|x| x.as_u64() == Some(1)).collect(),
                // one number n: every n-th layer is global
                None => {
                    let n = v.as_u64().unwrap_or(4).max(1) as usize;
                    (0..layers).map(|l| !(l + 1).is_multiple_of(n)).collect()
                }
            },
            None => (0..layers).map(|l| !(l + 1).is_multiple_of(4)).collect(),
        };
        let experts = (0..layers).map(|l| f.tensor(&format!("blk.{l}.ffn_up_exps.weight")).and_then(|t| t.shape.first()).map_or(0, |n| *n as usize)).collect();
        let gating = u("expert_gating_func").unwrap_or(2);
        let g = Geometry {
            layers,
            n_embd: u("embedding_length")?,
            vocab: f.tensor("token_embd.weight").map(|t| t.shape[0] as usize).ok_or("no token_embd.weight")?,
            eps: fl("attention.layer_norm_rms_epsilon")? as f32,
            heads: u("attention.head_count")?,
            heads_kv: u("attention.head_count_kv")?,
            head: u("attention.key_length")?,
            theta: fl("rope.freq_base")?,
            window: u("attention.sliding_window")?,
            sliding,
            dense_layers,
            n_ff: u("feed_forward_length")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            n_ff_shared: u("expert_shared_feed_forward_length")?,
            experts,
            used: u("expert_used_count")?,
            w_scale: fl("expert_weights_scale")? as f32,
            w_norm: f.arch_meta("expert_weights_norm").and_then(|v| v.as_u64()) == Some(1),
        };
        if gating != 2 {
            return Err(format!("{arch}: expert gating {gating}, not the sigmoid (2)"));
        }
        if g.sliding.len() != layers || g.head == 0 || !g.head.is_multiple_of(2) || !g.heads.is_multiple_of(g.heads_kv.max(1)) {
            return Err(format!("{arch}: {} / {} heads of {}, {} sliding flags for {layers} layers", g.heads, g.heads_kv, g.head, g.sliding.len()));
        }
        for (l, n) in g.experts.iter().enumerate() {
            if (l < dense_layers) != (*n == 0) || (*n > 0 && *n < g.used) {
                return Err(format!("{arch}: layer {l} has {n} experts ({} a token, {dense_layers} dense layers)", g.used));
            }
        }
        Ok(g)
    }

    pub fn expert_count(&self) -> usize {
        self.experts.iter().sum()
    }
}

/// A matrix [rows (outputs), cols (inputs)]: its stored blocks, or float32
pub struct Mat {
    pub buf: DevBuf,
    /// the memory behind `buf` when it is pinned host memory, read in place over PCIe
    _host: Option<HostBuf>,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
}

/// A layer's stacked up or down matrices in the file
#[derive(Clone, Debug)]
pub struct Experts {
    pub tensor: String,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
    /// bytes of one expert's matrix
    pub stride: usize,
}

struct Moe {
    router: Mat,
    /// the selection bias (exp_probs_b)
    bias: Vec<f32>,
    up: Experts,
    down: Experts,
    /// each expert's output norm [experts][n_embd], in host memory (half a GiB over the layers): the card gets the rows of
    /// the experts it computes
    exp_norm: Vec<f32>,
    sh_up: Mat,
    sh_down: Mat,
    sh_norm: DevBuf,
}

enum Ffn {
    Dense { up: Mat, down: Mat },
    Moe(Box<Moe>),
}

struct Layer {
    attn_norm: DevBuf,
    qkv: Mat,
    out: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    attn_post: DevBuf,
    attn_resid: DevBuf,
    ffn_norm: DevBuf,
    ffn_post: DevBuf,
    ffn_resid: DevBuf,
    ffn: Ffn,
}

/// A layer's key / value cache, [kv heads][cap] rows of its form's bytes: position p in row p % cap
struct Kv {
    k: DevBuf,
    v: DevBuf,
    cap: usize,
    form: KvForm,
}

/// The forms of a cache's keys and values (ergo.h's ns_llm_ergo_kv_store_q, `NS_ERGO_KV`): 0 half, 1 q8_0, 2 turbo4, 3 turbo3,
/// 4 turbo5, 5 turbo6.
/// The global layers' caches and the drafter's take it; a sliding layer's ring stays half (a few MiB a layer, whatever the context)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvForm {
    pub k: i32,
    pub v: i32,
}

impl KvForm {
    pub const HALF: KvForm = KvForm { k: 0, v: 0 };
    pub const NAMES: &'static str = "f16|q8|turbo6|turbo5|turbo4|turbo3|kXvY (X, Y bits of the keys and values: 16, 8 (q8), 6, 5, 4, 3 (turbo))";

    /// A form by its bits: 16 half, 8 q8_0, 6 / 5 / 4 / 3 turbo
    fn of_bits(b: &str) -> Option<i32> {
        Some(match b {
            "16" => 0,
            "8" => 1,
            "4" => 2,
            "3" => 3,
            "5" => 4,
            "6" => 5,
            _ => return None,
        })
    }

    fn bits(t: i32) -> &'static str {
        ["16", "8", "4", "3", "5", "6"][t as usize]
    }

    pub fn parse(s: &str) -> std::result::Result<KvForm, String> {
        let both = |t| Ok(KvForm { k: t, v: t });
        match s {
            "f16" | "half" => both(0),
            "q8" | "q8_0" => both(1),
            "turbo4" => both(2),
            "turbo3" => both(3),
            "turbo5" => both(4),
            "turbo6" => both(5),
            _ => s.strip_prefix('k').and_then(|r| r.split_once('v')).and_then(|(a, b)| Some(KvForm { k: Self::of_bits(a)?, v: Self::of_bits(b)? }))
                .ok_or_else(|| format!("NS_ERGO_KV={s}: one of {}", Self::NAMES)),
        }
    }

    pub fn name(&self) -> String {
        match (self.k, self.v) {
            (0, 0) => "f16".into(),
            (1, 1) => "q8".into(),
            (2, 2) => "turbo4".into(),
            (3, 3) => "turbo3".into(),
            (4, 4) => "turbo5".into(),
            (5, 5) => "turbo6".into(),
            (k, v) => format!("k{}v{}", Self::bits(k), Self::bits(v)),
        }
    }

    /// Bytes of one head's row of `head` values in form t
    pub fn row(t: i32, head: usize) -> usize {
        match t {
            0 => head * 2,
            1 => head + head / 32 * 2,
            2 => head / 2 + 4,
            3 => head / 4 + head / 8 + 4,
            4 => head / 2 + head / 8 + 4,
            _ => head / 2 + head / 4 + 4,
        }
    }

    /// (key, value) bytes of a head's row
    pub fn rows(&self, head: usize) -> (usize, usize) {
        (Self::row(self.k, head), Self::row(self.v, head))
    }

    /// Bytes after a key cache's rows for the mean its keys are stored less (ns_llm_ergo_kv_mean, set by a conversation's first
    /// pass): [kv heads][head] floats, for the quantized key forms
    pub fn mu_bytes(&self, heads_kv: usize, head: usize) -> usize {
        if self.k == 0 { 0 } else { heads_kv * head * 4 }
    }
}

/// A key cache's rows of `cap` slots, then its mean (`KvForm::mu_bytes`): the mean's address, null for none.
/// Layer `rows` of t keys at pos into the cache: at pos 0 (a conversation's first pass) the mean is made from them first
///
/// # Safety
/// k [t][heads_kv][head] rows `ks` floats apart, on the device; the buffer as `session` / `draft_state` made it
pub(crate) unsafe fn kv_mu(k: &ffi::Api, raw: *mut std::ffi::c_void, form: KvForm, buf: &DevBuf, cap: usize, g: &Geometry, keys: *const f32, ks: i64, t: usize, pos: usize) -> Result<*const f32> {
    if form.k == 0 {
        return Ok(std::ptr::null());
    }
    let mu = buf.ptr().cast::<u8>().wrapping_add(g.heads_kv * cap * KvForm::row(form.k, g.head)).cast::<f32>();
    if pos == 0 {
        // SAFETY: the caller's rows; the mean's room after the cache's rows.
        ffi::check(unsafe { (k.kv_mean)(raw, keys, ks, t as i64, g.heads_kv as i64, g.head as i64, mu) }, "the keys' mean")?;
    }
    Ok(mu)
}

/// A conversation
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    /// the positions written so far, rolled back ones among them: what the sliding layers' rows hold ends here
    high: usize,
    /// rows of the last pass (what a rollback counts from)
    last: usize,
    kv: Vec<Kv>,
    /// the drafter's caches (None: made without a drafter)
    draft: Option<dspark::DraftState>,
}

/// Where the time of the passes went (seconds)
#[derive(Default, Clone, Debug)]
pub struct Times {
    pub passes: usize,
    pub rows: usize,
    pub total: f64,
    /// waiting for the router's scores (the GPU's attention and norms are in it)
    pub route: f64,
    pub experts: f64,
    pub head: f64,
    /// of `experts`, in short passes: planning and queueing the card's part, the cores multiplying, waiting for the drive,
    /// waiting for the card after the cores were done
    pub plan: f64,
    pub cores: f64,
    pub reads: f64,
    pub card: f64,
    /// experts in RAM that short passes sent over PCIe
    pub crossed: u64,
    /// the routers' guesses 1, 2, 3 layers ahead, by their order (first 2, next 2 ...): experts guessed, and those then
    /// routed to
    pub guessed: [[u64; WIDE / RANKS]; LEADS],
    pub right: [[u64; WIDE / RANKS]; LEADS],
}

pub struct Options {
    pub gpu: usize,
    /// the longest conversation (its caches are planned for)
    pub ctx: usize,
    pub sessions: usize,
    /// MiB of VRAM kept free beside everything else
    pub reserve_mib: u64,
    /// the dense matrices' types on the card, "file" as the file has them (`dense::Spec`)
    pub dense: String,
    /// the importance matrix their errors are weighted by (None: the one beside the model)
    pub imatrix: Option<std::path::PathBuf>,
    /// the experts in the store's RAM and VRAM, the CPU multiplying the RAM's in short passes; false: each copied to the GPU
    /// from the mapped file (slow; what the store and the CPU are checked against)
    pub store: bool,
    /// GiB of RAM for experts (None: what the machine has available, the store's `keep_free` left)
    pub ram_gib: Option<f64>,
    /// page-lock that RAM: the card then takes a part of a short pass's experts over PCIe while the CPU multiplies the rest
    pub pinned: bool,
    /// that sharing between the card and the CPU; false: the CPU multiplies every expert in RAM (to measure what it gives)
    pub split: bool,
    /// experts that cross take the places of colder ones in VRAM; false: what the profile put there stays
    pub keep: bool,
    /// the CPU's threads for experts (0: the physical cores)
    pub threads: usize,
    /// the routing counts of earlier runs, which the store fills by; written when the engine goes
    pub profile: Option<std::path::PathBuf>,
    /// the routing written as it happens (`store::Plan::trace`)
    pub trace: Option<std::path::PathBuf>,
    /// rows of a pass at most (a prompt's layers each go over this many before the next layer)
    pub group: usize,
    /// layers ahead whose routers guess, so that the experts only the file has are read early (0: none)
    pub ahead: usize,
    /// the shared expert's work waited for before the CPU starts on the routed ones: to measure what doing both at once gives
    pub serial: bool,
    /// the global layers' (and the drafter's) cache form
    pub kv: KvForm,
    /// a dense matrix with no room in VRAM is still made as the dense spec says, in pinned memory (false: kept as the file has it,
    /// Q8_0, twice the bytes over PCIe each token)
    pub host_small: bool,
    /// the drafter's own (None: `kv`); it changes how many drafts are taken, never the text
    pub kv_draft: Option<KvForm>,
    /// a long pass's routed experts summed in fixed point, so that it repeats bit for bit whatever order the store hands them
    /// over in (for measurements: two runs differ only by what they change)
    pub fixed_sum: bool,
}

/// Where the experts' bytes come from
enum Source {
    /// the model's files, mapped
    Map(Vec<memmap2::Mmap>),
    /// `cost`: which experts in RAM go to the card while the CPU multiplies the others (page-locked RAM only)
    Store { store: store::Store, pool: cpu::Pool, profile: Option<std::path::PathBuf>, cost: Option<Mutex<cpu::split::Cost>> },
}

/// Rows of a pass whose experts in RAM the CPU multiplies; longer ones are the GPU's, every expert copied up once
const SMALL: usize = 8;

/// Copies out of the store under way: whatever ends the function (an error too), they are waited for before the store's guard,
/// declared before this, lets go of their sources and places
struct Landing<'a>(Option<&'a Gpu>);

impl Drop for Landing<'_> {
    fn drop(&mut self) {
        if let Some(g) = self.0 {
            // (an error here: the card is lost, and nothing reads the memory any more)
            let _ = g.sync();
        }
    }
}

/// The physical cores that are online (a second thread of a core adds nothing to products bound by memory)
fn cores() -> usize {
    let mut seen = std::collections::HashSet::new();
    for d in std::fs::read_dir("/sys/devices/system/cpu").into_iter().flatten().flatten() {
        if let Ok(s) = std::fs::read_to_string(d.path().join("topology/thread_siblings_list")) {
            seen.insert(s);
        }
    }
    if seen.is_empty() { std::thread::available_parallelism().map_or(4, |n| n.get()) } else { seen.len() }
}

pub struct Ergo {
    pub g: Geometry,
    /// the global layers' cache form, and the drafter's
    pub kv_form: KvForm,
    pub kv_draft: KvForm,
    fixed_sum: bool,
    /// rows of a pass at most
    pub group: usize,
    ahead: usize,
    /// the card takes a part of a short pass's experts in RAM
    sharing: bool,
    /// experts that cross stay in VRAM while they are wanted
    keeping: bool,
    serial: bool,
    /// the latest guesses for each layer, by lead (what they are scored on)
    guesses: Mutex<Vec<[[Vec<usize>; WIDE / RANKS]; LEADS]>>,
    file: Arc<Gguf>,
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    layers: Vec<Layer>,
    embd: Tensor,
    output_norm: DevBuf,
    output: Mat,
    /// the rotary (cos, sin) pairs [positions][head / 2][2]
    rope: DevBuf,
    arena: Arena,
    /// an expert batch's VRAM: matrices copied here before the GPU multiplies them
    stage: DevBuf,
    source: Source,
    /// a short pass's rows and scores on their way to the CPU, and the CPU's sums on their way back
    swap: Mutex<HostBuf>,
    /// small uploads, queued without a wait; a wrap waits for the GPU once
    ring: Mutex<(HostBuf, usize)>,
    pub times: Mutex<Times>,
    pub load_s: f64,
}

/// The hook reference dumps are compared through: a tensor's name (llama.cpp's: `l_out-3`) and its float32 values
pub type Tap<'a> = &'a mut dyn FnMut(&str, &DevBuf) -> Result<()>;

/// The layers whose rows a drafter wants, and what takes them
type Feats<'a> = (&'a [usize], &'a mut dyn FnMut(usize, &DevBuf) -> Result<()>);

/// What goes where, from the free memory the device reports: each dense matrix in VRAM until `room` is used up
struct Placer {
    dense: dense::Maker,
    room: u64,
    vram: u64,
    host: u64,
    /// a matrix the dense spec makes smaller that finds no room in VRAM is made so all the same and kept in pinned memory
    /// (`Options::host_small`)
    host_small: bool,
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers (i32, f32, u64) read as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

impl Ergo {
    pub fn load(path: &std::path::Path, o: &Options, log: &mut dyn FnMut(String)) -> Result<Ergo> {
        let t0 = Instant::now();
        nextcuda_core::use_kind("llm");
        let k = ffi::api()?;
        let f = Arc::new(Gguf::open(path).map_err(|x| e(x.0))?);
        let g = Geometry::read(&f).map_err(e)?;
        let gpu = Gpu::open(o.gpu)?;
        let free = gpu.free_or_guess()?;
        let dense: u64 = f.tensors.iter().filter(|t| !t.name.contains("_exps.") && t.name != "token_embd.weight").map(|t| t.bytes).sum();
        let exps: u64 = f.tensors.iter().filter(|t| t.name.contains("_exps.")).map(|t| t.bytes).sum();
        let ctx = o.ctx;
        if o.kv != KvForm::HALF || o.kv_draft.is_some_and(|f| f != KvForm::HALF) {
            for t in [o.kv.k, o.kv.v, o.kv_draft.unwrap_or(o.kv).k, o.kv_draft.unwrap_or(o.kv).v] {
                // SAFETY: arithmetic only.
                let b = unsafe { (k.kv_row_bytes)(t, g.head as i64) };
                if b != KvForm::row(t, g.head) as i64 {
                    return Err(e(format!("ergo: the cache form {} takes heads of 128 (these are {}), or the kernel library is another's", o.kv.name(), g.head)));
                }
            }
        }
        let kv = Self::kv_bytes(&g, ctx, o.kv) * o.sessions.max(1) as u64;
        let max_stride = |s: &str| f.tensors.iter().filter(|t| t.name.ends_with(s)).map(|t| t.bytes / t.shape[0].max(1)).max().unwrap_or(0);
        let stage_need = g.used as u64 * (max_stride(".ffn_up_exps.weight") + max_stride(".ffn_down_exps.weight"));
        let group = o.group.max(1);
        let arena_need = Self::arena_bytes(&g, group) + if o.fixed_sum { (group * g.n_embd * 8) as u64 } else { 0 };
        let rope_need = (ctx * g.head * 4) as u64;
        // what is not a matrix of blocks stays in VRAM whatever the room: the kernels read it word by word
        let small: u64 = f.tensors.iter().filter(|t| !t.name.contains("_exps.") && t.name != "token_embd.weight" && !t.name.ends_with("ffn_post_exp_norm.weight") && plain(t.ty)).map(|t| t.bytes).sum();
        let taken = kv + stage_need + arena_need + rope_need + (o.reserve_mib << 20);
        if free < taken + small {
            return Err(e(format!("ergo: {:.1} GiB free on {}; a context of {ctx} needs {:.1} beside the weights", gib(free), gpu.name, gib(taken + small))));
        }
        let maker = dense::Maker::open(dense::Spec::parse(&o.dense).map_err(e)?, path, o.imatrix.clone(), log)?;
        let mut pl = Placer { dense: maker, room: free - taken - small, vram: 0, host: 0, host_small: o.host_small };
        log(format!("ergo: {} layers, {} experts ({} a token) of {:.1} GiB, {:.1} GiB dense; {:.1} GiB free on {}: {:.1} for caches and buffers ({:.2} the {} cache of {ctx}), {:.1} for matrices",
                    g.layers, g.expert_count(), g.used, gib(exps), gib(dense), gib(free), gpu.name, gib(taken), gib(kv), o.kv.name(), gib(pl.room)));
        // the head first (read once a token, all of it), then the layers in order
        let vec = |name: &str| -> Result<DevBuf> { Ok(vector(&f, &gpu, k, name)?.0) };
        let output_norm = vec("output_norm.weight")?;
        let output = mat(&f, &gpu, k, "output.weight", &mut pl)?;
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let w = |s: &str| format!("blk.{l}.{s}.weight");
            let ffn = if g.experts[l] == 0 {
                Ffn::Dense { up: mat(&f, &gpu, k, &w("ffn_up"), &mut pl)?, down: mat(&f, &gpu, k, &w("ffn_down"), &mut pl)? }
            } else {
                let bias = f.tensor(&format!("blk.{l}.exp_probs_b.bias")).ok_or_else(|| e(format!("layer {l}: no exp_probs_b.bias")))?;
                let bias: Vec<f32> = f.read(bias).map_err(|x| e(x.0))?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let m = Moe {
                    router: mat(&f, &gpu, k, &w("ffn_gate_inp"), &mut pl)?,
                    bias,
                    up: experts(&f, &w("ffn_up_exps"))?,
                    down: experts(&f, &w("ffn_down_exps"))?,
                    exp_norm: plain_floats(&f, &w("ffn_post_exp_norm"))?,
                    sh_up: mat(&f, &gpu, k, &w("ffn_up_shexp"), &mut pl)?,
                    sh_down: mat(&f, &gpu, k, &w("ffn_down_shexp"), &mut pl)?,
                    sh_norm: vec(&w("ffn_post_shexp_norm"))?,
                };
                let n = g.experts[l];
                if m.router.ty != GType::F32 || m.router.rows != n || m.bias.len() != n || m.exp_norm.len() != n * g.n_embd || (m.up.rows, m.up.cols) != (g.n_ff_exp, g.n_embd)
                    || (m.down.rows, m.down.cols) != (g.n_embd, g.n_ff_exp) {
                    return Err(e(format!("layer {l}: the experts' shapes are not the metadata's ({n} experts, a router of {}, {} biases)", m.router.rows, m.bias.len())));
                }
                for x in [&m.up, &m.down] {
                    // SAFETY: arithmetic only.
                    if unsafe { (k.mmvq_supported)(x.ty.code() as i32) } == 0 {
                        return Err(e(format!("layer {l}: experts in {}, which the products do not take", x.ty.name())));
                    }
                }
                Ffn::Moe(Box::new(m))
            };
            let ly = Layer {
                attn_norm: vec(&w("attn_norm"))?,
                qkv: mat(&f, &gpu, k, &w("attn_qkv"), &mut pl)?,
                out: mat(&f, &gpu, k, &w("attn_output"), &mut pl)?,
                q_norm: vec(&w("attn_q_norm"))?,
                k_norm: vec(&w("attn_k_norm"))?,
                attn_post: vec(&w("post_attention_norm"))?,
                attn_resid: vec(&w("attn_resid_scale"))?,
                ffn_norm: vec(&w("ffn_norm"))?,
                ffn_post: vec(&w("post_ffw_norm"))?,
                ffn_resid: vec(&w("ffn_resid_scale"))?,
                ffn,
            };
            if ly.qkv.rows != (g.heads + 2 * g.heads_kv) * g.head || ly.out.cols != g.heads * g.head {
                return Err(e(format!("layer {l}: attn_qkv of {} rows, attn_output of {} inputs", ly.qkv.rows, ly.out.cols)));
            }
            layers.push(ly);
            if l % 16 == 15 {
                log(format!("ergo: layer {} of {}: {:.1} GiB of matrices in VRAM, {:.1} in pinned memory, {:.0} s", l + 1, g.layers, gib(pl.vram), gib(pl.host), t0.elapsed().as_secs_f64()));
            }
        }
        let embd = f.tensor("token_embd.weight").ok_or_else(|| e("no token_embd.weight"))?.clone();
        // the rotary angles in float64 (a float32 angle loses its phase far into a long context)
        let mut cs = Vec::with_capacity(ctx * g.head);
        for p in 0..ctx {
            for i in 0..g.head / 2 {
                let a = p as f64 * g.theta.powf(-2.0 * i as f64 / g.head as f64);
                cs.extend([a.cos() as f32, a.sin() as f32]);
            }
        }
        let rope = DevBuf::from_f32(&gpu, &cs)?;
        let stage = DevBuf::new(&gpu, stage_need as usize)?;
        let arena = Arena::new(&gpu, arena_need as usize)?;
        let ring = Mutex::new((HostBuf::new(&gpu, 8 << 20)?, 0));
        let swap = Mutex::new(HostBuf::new(&gpu, SMALL * (2 * g.n_embd + (1 + LEADS) * g.experts.iter().max().unwrap_or(&0)) * 4)?);
        gpu.sync()?;
        let source = if o.store {
            let (ups, downs) = (layers.iter().filter_map(|l: &Layer| if let Ffn::Moe(m) = &l.ffn { Some((m.up.ty, m.down.ty)) } else { None }), "experts in a type the CPU does not multiply");
            for (u, d) in ups {
                if !cpu::supports(u.code() as i32) || !cpu::supports(d.code() as i32) {
                    return Err(e(format!("{downs}: {} / {}", u.name(), d.name())));
                }
            }
            let plan = store::Plan { ram_bytes: o.ram_gib.map_or(u64::MAX, |v| (v * (1u64 << 30) as f64) as u64), vram_bytes: pl.room, profile: o.profile.clone(), pinned: o.pinned, trace: o.trace.clone(), ..Default::default() };
            let store = store::Store::open(&f, &gpu, plan, log)?;
            let pool = cpu::Pool::new(if o.threads == 0 { cores() } else { o.threads });
            log(format!("ergo: {} threads for experts in RAM ({})", pool.threads(), cpu::path()));
            Source::Store { store, pool, profile: o.profile.clone(), cost: None }
        } else {
            // SAFETY: the model's files, which nothing writes while a model is served from them.
            Source::Map(f.paths.iter().map(|p| std::fs::File::open(p).and_then(|h| unsafe { memmap2::Mmap::map(&h) })).collect::<std::io::Result<Vec<_>>>().map_err(e)?)
        };
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("ergo: loaded in {load_s:.0} s"));
        let guesses = Mutex::new(vec![Default::default(); g.layers]);
        let mut m = Ergo { kv_form: o.kv, kv_draft: o.kv_draft.unwrap_or(o.kv), fixed_sum: o.fixed_sum, g, group, ahead: o.ahead.min(LEADS), serial: o.serial, sharing: o.split, keeping: o.keep, guesses, file: f, gpu, k, layers, embd, output_norm, output, rope, arena, stage, source, swap, ring, times: Default::default(), load_s };
        if matches!(&m.source, Source::Store { store, .. } if store.gpu_readable()) {
            // (the fill's reads and their decryption would be timed with them: none starts meanwhile, those under way end)
            let hold = |on: bool| if let Source::Store { store, .. } = &m.source { store.hold_fill(on) };
            hold(true);
            std::thread::sleep(std::time::Duration::from_millis(150));
            let c = m.timed_split();
            hold(false);
            let c = c?;
            log(format!("ergo: an expert in RAM takes the CPU {:.2} ms at 1 row, {:.2} at 8; over PCIe {:.2} and {:.2}", c.cpu[0], c.cpu[7], c.copy + c.gpu[0], c.copy + c.gpu[7]));
            if let Source::Store { cost, .. } = &mut m.source {
                *cost = Some(Mutex::new(c));
            }
        }
        Ok(m)
    }

    /// The rows a layer's cache holds for a conversation of `ctx`
    fn kv_cap(g: &Geometry, l: usize, ctx: usize) -> usize {
        if g.sliding[l] { ctx.min(g.window + BACK + CHUNK) } else { ctx }
    }

    /// Layer l's cache form: the sliding layers' rings stay half
    fn kv_form_of(g: &Geometry, l: usize, form: KvForm) -> KvForm {
        if g.sliding[l] { KvForm::HALF } else { form }
    }

    pub fn kv_bytes(g: &Geometry, ctx: usize, form: KvForm) -> u64 {
        (0..g.layers).map(|l| {
            let f = Self::kv_form_of(g, l, form);
            let (kr, vr) = f.rows(g.head);
            (g.heads_kv * Self::kv_cap(g, l, ctx) * (kr + vr) + f.mu_bytes(g.heads_kv, g.head)) as u64
        }).sum()
    }

    /// A pass's buffers: the rows of the whole pass (the stream, its norm in floats and in blocks, the experts' sum, the
    /// routing), a chunk's attention and shared expert, and one batch of expert products
    fn arena_bytes(g: &Geometry, group: usize) -> u64 {
        let whole = 4 * 3 * g.n_embd + g.n_embd * 5 / 4 + 4 * g.experts.iter().max().unwrap_or(&0) + 64 * g.used;
        let part = 4 * (g.n_embd + 4 * g.heads * g.head + 2 * g.n_ff_shared.max(g.n_embd) + g.n_embd);
        let dense0 = 8 * g.n_ff / 4; // layer 0's wide rows, a quarter of a chunk at a time
        (64u64 << 20) + (group * whole + CHUNK.min(group) * (part + dense0)) as u64 + (BATCH.max(group) * 4 * (g.n_ff_exp * 3 + g.n_embd * 4) + 4 * g.used * g.n_embd) as u64
    }

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.g;
        if max_ctx * g.head * 4 > self.rope.len {
            return Err(e(format!("a context of {max_ctx}: the engine was loaded for {}", self.rope.len / (g.head * 4))));
        }
        let kv = (0..g.layers).map(|l| {
            let cap = Self::kv_cap(g, l, max_ctx);
            let form = Self::kv_form_of(g, l, self.kv_form);
            let (kr, vr) = form.rows(g.head);
            Ok(Kv { k: DevBuf::new(&self.gpu, g.heads_kv * cap * kr + form.mu_bytes(g.heads_kv, g.head))?, v: DevBuf::new(&self.gpu, g.heads_kv * cap * vr)?, cap, form })
        }).collect::<Result<_>>()?;
        Ok(Session { pos: 0, max_ctx, high: 0, last: 0, kv, draft: None })
    }

    fn raw(&self) -> *mut c_void {
        self.gpu.raw()
    }

    /// `src` as a device buffer of the arena, queued from the pinned ring
    fn up<T: Copy>(&self, src: &[T]) -> Result<DevBuf> {
        let src = bytes_of(src);
        let dst = self.arena.bytes(src.len().max(4))?;
        let mut r = self.ring.lock().unwrap();
        if src.len() > r.0.len / 4 {
            dst.write(0, src)?;
            return Ok(dst);
        }
        if r.1 + src.len() > r.0.len {
            // everything queued from the ring so far done before it is written again
            self.gpu.sync()?;
            r.1 = 0;
        }
        let off = r.1;
        r.1 = (off + src.len()).next_multiple_of(256);
        r.0.as_mut_slice()[off..off + src.len()].copy_from_slice(src);
        // SAFETY: src.len() pinned bytes of the ring, not written again before a sync, into dst (as long).
        ffi::check(unsafe { (nextcuda_core::api()?.copy_to)(self.raw(), dst.ptr(), r.0.as_slice()[off..].as_ptr().cast(), src.len()) }, "an upload")?;
        Ok(dst)
    }

    fn rms(&self, x: *const f32, w: &DevBuf, y: &DevBuf, rows: usize, c: usize) -> Result<()> {
        // SAFETY: rows of c floats (the callers' buffers).
        ffi::check(unsafe { (self.k.rms_norm)(self.raw(), x, w.fp(), y.fp(), rows as i64, c as i64, self.g.eps) }, "rms norm")
    }

    fn relu2(&self, x: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.relu2)(self.raw(), x, n as i64) }, "relu2")
    }

    /// rows x [t][cols] as Q8_1 blocks
    fn quantize(&self, x: *const f32, cols: usize, t: usize) -> Result<DevBuf> {
        // SAFETY: arithmetic only.
        let q = self.arena.bytes(unsafe { (self.k.q8_1_bytes)(cols as i64, t as i64) })?;
        // SAFETY: t rows of cols floats, q sized for their blocks.
        ffi::check(unsafe { (self.k.quantize)(self.raw(), x, t as i64, cols as i64, q.ptr()) }, "quantizing rows")?;
        Ok(q)
    }

    /// rows x [t][cols] in two 8-bit parts, the second what the first leaves: the last layers' rows have single values 57 to 79
    /// times their RMS, beside which one scale a block loses the others
    fn parts(&self, x: *const f32, cols: usize, t: usize) -> Result<[DevBuf; 2]> {
        // SAFETY: arithmetic only.
        let size = unsafe { (self.k.q8_1_bytes)(cols as i64, t as i64) };
        let (a, b) = (self.arena.bytes(size)?, self.arena.bytes(size)?);
        // SAFETY: t rows of cols floats, a and b sized for their blocks.
        ffi::check(unsafe { (self.k.parts)(self.raw(), x, t as i64, cols as i64, a.ptr(), b.ptr()) }, "quantizing rows in two parts")?;
        Ok([a, b])
    }

    /// y [t][rows] = x [t][cols] . w^T, x given as its Q8_1 blocks
    fn mul(&self, w: &Mat, xq: &DevBuf, t: usize) -> Result<DevBuf> {
        let y = self.arena.f32(t * w.rows)?;
        // a matrix in host memory is read over PCIe, again for every few rows: a longer pass copies it up once (the GPU's
        // queue runs in order: whatever used the staging buffer before is done with it)
        let at = if w._host.is_some() && t > SMALL && w.buf.len <= self.stage.len {
            self.stage.copy_within(0, &w.buf, 0, w.buf.len)?;
            self.stage.ptr()
        } else {
            w.buf.ptr()
        };
        // SAFETY: w's blocks, xq's t rows of w.cols, y as made.
        ffi::check(unsafe { (self.k.mmvq)(self.raw(), w.ty.code() as i32, at, xq.ptr(), y.fp(), w.cols as i64, w.rows as i64, t as i64) }, "a product")?;
        Ok(y)
    }

    /// The tokens' embeddings [t][n_embd]: their rows read from the file, expanded on the GPU
    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let g = &self.g;
        let row = self.embd.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as usize;
        let mut raw = vec![0u8; tokens.len() * row];
        for (t, dst) in tokens.iter().zip(raw.chunks_exact_mut(row)) {
            if *t as usize >= g.vocab {
                return Err(e(format!("token {t} past the vocabulary ({})", g.vocab)));
            }
            self.file.read_into(&self.embd, *t as u64 * row as u64, dst).map_err(|x| e(x.0))?;
        }
        let src = self.up(&raw)?;
        let x = self.arena.f32(tokens.len() * g.n_embd)?;
        // SAFETY: the rows' blocks -> float32.
        ffi::check(unsafe { (self.k.dequant_f32)(self.raw(), self.embd.ty.code() as i32, src.ptr(), (tokens.len() * g.n_embd) as i64, x.fp()) }, "the embeddings")?;
        Ok(x)
    }

    /// Attention on the normed rows h [t][n_embd] at `pos`
    fn attention(&self, l: usize, kv: &Kv, h: &DevBuf, t: usize, pos: usize) -> Result<DevBuf> {
        let (g, k, ly) = (&self.g, self.k, &self.layers[l]);
        let (nq, nk) = (g.heads * g.head, g.heads_kv * g.head);
        let width = nq + 2 * nk;
        let qkv = self.mul(&ly.qkv, &self.quantize(h.fp(), g.n_embd, t)?, t)?;
        // the rows' query and key parts on their own, each head normed
        let (q0, k0) = (self.arena.f32(t * nq)?, self.arena.f32(t * nk)?);
        q0.copy_2d(0, nq * 4, &qkv, 0, width * 4, nq * 4, t)?;
        k0.copy_2d(0, nk * 4, &qkv, nq * 4, width * 4, nk * 4, t)?;
        let (q, kr) = (self.arena.f32(t * nq)?, self.arena.f32(t * nk)?);
        self.rms(q0.fp(), &ly.q_norm, &q, t * g.heads, g.head)?;
        self.rms(k0.fp(), &ly.k_norm, &kr, t * g.heads_kv, g.head)?;
        let (ti, hq, hk, d, at) = (t as i64, g.heads as i64, g.heads_kv as i64, g.head as i64, pos as i64);
        if pos == 0 && !g.sliding[l] && std::env::var("NS_ERGO_KSTATS").is_ok() {
            self.kstats(l, &q, &kr, &qkv, t)?;
        }
        let att = self.arena.f32(t * nq)?;
        // SAFETY: the rows and caches as ergo.h and nh.h name them; the value rows inside qkv, `width` floats apart.
        unsafe {
            if g.sliding[l] {
                ffi::check((k.rope)(self.raw(), q.fp(), ti, hq, d, self.rope.fp(), pos as i64), "rotating the queries")?;
                ffi::check((k.rope)(self.raw(), kr.fp(), ti, hk, d, self.rope.fp(), pos as i64), "rotating the keys")?;
            }
            let window = if g.sliding[l] { g.window as i64 } else { 0 };
            if kv.form == KvForm::HALF {
                ffi::check((k.kv_store)(self.raw(), kr.fp(), hk * d, qkv.fp().add(nq + nk), width as i64, ti, hk, d, kv.cap as i64, at, kv.k.ptr(), kv.v.ptr()), "storing keys and values")?;
                ffi::check((k.attn)(self.raw(), q.fp(), kv.k.ptr(), kv.v.ptr(), ti, hq, hk, d, kv.cap as i64, at, window, att.fp()), "attention")?;
            } else {
                let (kt, vt) = (kv.form.k, kv.form.v);
                let mu = kv_mu(k, self.raw(), kv.form, &kv.k, kv.cap, g, kr.fp(), hk * d, t, pos)?;
                ffi::check((k.kv_store_q)(self.raw(), kt, vt, kr.fp(), hk * d, qkv.fp().add(nq + nk), width as i64, ti, hk, d, kv.cap as i64, at, kv.k.ptr(), kv.v.ptr(), mu), "storing keys and values")?;
                ffi::check((k.attn_q)(self.raw(), kt, vt, q.fp(), kv.k.ptr(), kv.v.ptr(), ti, hq, hk, d, kv.cap as i64, at, window, att.fp()), "attention")?;
            }
        }
        self.mul(&ly.out, &self.quantize(att.fp(), nq, t)?, t)
    }

    /// (NS_ERGO_KSTATS, a first pass) a global layer's keys and values a head: their mean square, the square of their mean over the
    /// rows and what is left about the mean - how much a cache that keeps keys about a mean of the conversation would gain
    fn kstats(&self, l: usize, q: &DevBuf, kr: &DevBuf, qkv: &DevBuf, t: usize) -> Result<()> {
        let g = &self.g;
        let (nq, nk, d) = (g.heads * g.head, g.heads_kv * g.head, g.head);
        let (k, all) = (kr.to_f32()?, qkv.to_f32()?);
        let width = nq + 2 * nk;
        let mut line = format!("kstats layer {l} rows {t}:");
        for (name, at, stride) in [("k", 0usize, nk), ("v", nq + nk, width)] {
            let src: &[f32] = if name == "k" { &k } else { &all };
            let (mut sq, mut left) = (0f64, 0f64);
            let mut mean_sq = 0f64;
            for h in 0..g.heads_kv {
                let mut mu = vec![0f64; d];
                for r in 0..t {
                    for c in 0..d {
                        mu[c] += src[r * stride + at + h * d + c] as f64 / t as f64;
                    }
                }
                for r in 0..t {
                    for c in 0..d {
                        let x = src[r * stride + at + h * d + c] as f64;
                        sq += x * x;
                        left += (x - mu[c]) * (x - mu[c]);
                    }
                }
                mean_sq += mu.iter().map(|x| x * x).sum::<f64>() * t as f64;
            }
            line += &format!(" {name}: mean square {:.3}, of the mean {:.3}, about it {:.3} ({:.1} %);", sq / (t * g.heads_kv) as f64, mean_sq / (t * g.heads_kv) as f64,
                             left / (t * g.heads_kv) as f64, 100.0 * left / sq);
        }
        // the last row's logits against every key: their largest less their mean, and the softmax's largest weight, mean over heads
        let qs = q.to_f32()?;
        let (mut spread, mut top) = (0f64, 0f64);
        for hq in 0..g.heads {
            let h = hq / (g.heads / g.heads_kv);
            let qr = &qs[(t - 1) * nq + hq * d..][..d];
            let lg: Vec<f64> = (0..t).map(|j| (0..d).map(|c| qr[c] as f64 * k[j * nk + h * d + c] as f64).sum::<f64>() / (d as f64).sqrt()).collect();
            let mx = lg.iter().cloned().fold(f64::MIN, f64::max);
            let z: f64 = lg.iter().map(|x| (x - mx).exp()).sum();
            spread += mx - lg.iter().sum::<f64>() / t as f64;
            top += 1.0 / z;
        }
        line += &format!(" last row's logits: largest - mean {:.2}, top weight {:.3}", spread / g.heads as f64, top / g.heads as f64);
        eprintln!("{line}");
        // NS_ERGO_KSTATS=DIR: the pass's queries, keys and values as they reach the cache, f32, to DIR/l{l}.{q,k,v}
        if let Ok(dir) = std::env::var("NS_ERGO_KSTATS").map(std::path::PathBuf::from) {
            if dir.is_dir() {
                let v: Vec<f32> = (0..t).flat_map(|r| all[r * width + nq + nk..][..nk].to_vec()).collect();
                for (x, b) in [("q", &qs), ("k", &k), ("v", &v)] {
                    std::fs::write(dir.join(format!("l{l}.{x}")), bytes_of(&b[..])).map_err(|x| e(x.to_string()))?;
                }
            }
        }
        Ok(())
    }

    /// down . relu^2(up . x), x given as its Q8_1 blocks
    fn mlp(&self, up: &Mat, down: &Mat, xq: &DevBuf, t: usize) -> Result<DevBuf> {
        let u = self.mul(up, xq, t)?;
        self.relu2(u.fp(), t * up.rows)?;
        self.mul(down, &self.quantize(u.fp(), up.rows, t)?, t)
    }

    /// Each row's experts by the router's scores [t][experts]: the `n` highest by probability plus bias, highest first (the
    /// lower index on a tie), with their probabilities
    fn ranked(&self, m: &Moe, scores: &[f32], n: usize) -> Vec<Vec<(usize, f32)>> {
        let experts = m.bias.len();
        scores.chunks_exact(experts).map(|row| {
            let p: Vec<f32> = row.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            let by = |a: &usize, b: &usize| (p[*b] + m.bias[*b]).total_cmp(&(p[*a] + m.bias[*a])).then(a.cmp(b));
            let mut idx: Vec<usize> = (0..experts).collect();
            if n < experts {
                idx.select_nth_unstable_by(n, by);
                idx.truncate(n);
            }
            idx.sort_unstable_by(by);
            idx.into_iter().map(|i| (i, p[i])).collect()
        }).collect()
    }

    /// Each row's chosen experts and their weights: from the probabilities alone, the bias only chooses
    fn route(&self, m: &Moe, scores: &[f32]) -> Vec<Entry> {
        let g = &self.g;
        self.ranked(m, scores, g.used).into_iter().enumerate().flat_map(|(r, top)| {
            let s: f32 = if g.w_norm { top.iter().map(|x| x.1).sum::<f32>().max(6.103_515_6e-5) } else { 1.0 };
            top.into_iter().map(move |(i, p)| (r, i, p / s * g.w_scale))
        }).collect()
    }

    /// The routed experts' products on the GPU for rows hq (Q8_1 blocks, both parts): weight * norm(expert(h)) added to out [t][n_embd].
    /// `next` hands over the experts of `ent` one by one, (id, its matrices, whether they are in VRAM already)
    fn routed(&self, m: &Moe, hq: &[DevBuf; 2], ent: &mut [Entry], t: usize, out: &DevBuf, next: &mut dyn FnMut() -> Result<Option<(usize, store::Place)>>) -> Result<()> {
        let (g, k) = (&self.g, self.k);
        // by expert, so that a matrix is copied up once for all its rows; batches of as many experts as the staging buffer
        // holds and as many entries as the arena has rows for
        ent.sort_by_key(|x| (x.1, x.0));
        let pair = m.up.stride.next_multiple_of(256) + m.down.stride.next_multiple_of(256);
        let per = (self.stage.len / pair).max(1);
        let uses = |x: usize| {
            let a = ent.partition_point(|v| v.1 < x);
            a..a + ent[a..].iter().take_while(|v| v.1 == x).count()
        };
        // (NS_ERGO_FIXED_SUM: the batches' sums in integers, added to out at the end)
        let acc = if self.fixed_sum {
            let a = self.arena.bytes(t * g.n_embd * 8)?;
            a.fill(0)?;
            Some(a)
        } else {
            None
        };
        let mut held = next()?;
        while held.is_some() {
            let (mut xs, mut bt): (Vec<(usize, u64, u64)>, Vec<Entry>) = (Vec::new(), Vec::new());
            let mark = self.arena.mark();
            while let Some((x, place)) = held {
                let r = uses(x);
                if xs.len() == per || (!bt.is_empty() && bt.len() + r.len() > BATCH) {
                    break;
                }
                bt.extend_from_slice(&ent[r]);
                xs.push(match place {
                    store::Place::Vram { up, down } => (x, up as u64, down as u64),
                    store::Place::Ram { up, down } => {
                        let at = self.stage.ptr().cast::<u8>().wrapping_add(xs.len() * pair);
                        let dn = at.wrapping_add(m.up.stride.next_multiple_of(256));
                        for (to, src, n) in [(at, up, m.up.stride), (dn, down, m.down.stride)] {
                            // SAFETY: a pageable source, staged by the driver before the call returns, into its slot of the
                            // staging buffer, on the GPU's stream (after the batch before has read it).
                            ffi::check(unsafe { (nextcuda_core::api()?.copy_to)(self.raw(), to.cast(), src.cast(), n) }, "copying an expert")?;
                        }
                        (x, at as u64, dn as u64)
                    }
                });
                held = next()?;
            }
            let n = bt.len();
            // (bt has each expert's entries together, in the order of xs)
            let ups: Vec<u64> = xs.iter().map(|x| x.1).collect();
            let downs: Vec<u64> = xs.iter().map(|x| x.2).collect();
            let mut first = vec![0i32];
            for r in bt.chunk_by(|a, b| a.1 == b.1) {
                first.push(first[first.len() - 1] + r.len() as i32);
            }
            let rows: Vec<i32> = bt.iter().map(|x| x.0 as i32).collect();
            // (the entries' experts by their place in xs, whose norm rows go up with them)
            let exps: Vec<i32> = bt.chunk_by(|a, b| a.1 == b.1).enumerate().flat_map(|(i, r)| std::iter::repeat_n(i as i32, r.len())).collect();
            let norms: Vec<f32> = xs.iter().flat_map(|x| &m.exp_norm[x.0 * g.n_embd..][..g.n_embd]).copied().collect();
            let ws: Vec<f32> = bt.iter().map(|x| x.2).collect();
            // each row's entries of this batch
            let mut tp = vec![0i32; t + 1];
            bt.iter().for_each(|x| tp[x.0 + 1] += 1);
            (0..t).for_each(|r| tp[r + 1] += tp[r]);
            let mut ids: Vec<i32> = (0..n as i32).collect();
            ids.sort_by_key(|j| bt[*j as usize].0);
            let pr = self.up(&rows)?;
            let en = self.up(&norms)?;
            let (px, pw, pt, pi) = (self.up(&exps)?, self.up(&ws)?, self.up(&tp)?, self.up(&ids)?);
            let (u, dn) = (self.arena.f32(n * g.n_ff_exp)?, self.arena.f32(n * g.n_embd)?);
            // (the products of the rows' second parts: the middle's, then the outputs')
            let (rest, level) = (self.arena.f32(n * g.n_ff_exp.max(g.n_embd))?, self.arena.f32(n)?);
            // SAFETY: n entries: the matrices staged above, the rows of hq, u [n][n_ff_exp], dn [n][n_embd], out [t][n_embd].
            unsafe {
                for (hq, u) in hq.iter().zip([&u, &rest]) {
                    ffi::check((k.experts_many)(self.raw(), m.up.ty.code() as i32, ups.as_ptr(), first.as_ptr(), pr.ptr().cast(), hq.ptr(), u.fp(), g.n_embd as i64, g.n_ff_exp as i64, xs.len() as i64), "experts up")?;
                }
                ffi::check((k.middle)(self.raw(), u.fp(), rest.fp(), level.fp(), n as i64, g.n_ff_exp as i64), "the experts' middle")?;
                for (uq, dn) in self.parts(u.fp(), g.n_ff_exp, n)?.iter().zip([&dn, &rest]) {
                    ffi::check((k.experts_many)(self.raw(), m.down.ty.code() as i32, downs.as_ptr(), first.as_ptr(), std::ptr::null(), uq.ptr(), dn.fp(), g.n_ff_exp as i64, g.n_embd as i64, xs.len() as i64), "experts down")?;
                }
                ffi::check((k.unlevel)(self.raw(), dn.fp(), rest.fp(), level.fp(), n as i64, g.n_embd as i64), "the experts' outputs")?;
                match &acc {
                    Some(a) => ffi::check((k.moe_combine_fixed)(self.raw(), a.ptr(), dn.fp(), pt.ptr().cast(), pi.ptr().cast(), px.ptr().cast(), pw.fp(), en.fp(), t as i64, g.n_embd as i64, g.eps),
                                          "combining the experts")?,
                    None => ffi::check((k.moe_combine)(self.raw(), out.fp(), dn.fp(), pt.ptr().cast(), pi.ptr().cast(), px.ptr().cast(), pw.fp(), en.fp(), t as i64, g.n_embd as i64, g.eps, 1),
                                       "combining the experts")?,
                }
            }
            self.arena.rewind(mark);
        }
        if let Some(a) = &acc {
            // SAFETY: out [t][n_embd] and the sums of the same size.
            ffi::check(unsafe { (k.fixed_add)(self.raw(), out.fp(), a.ptr(), (t * g.n_embd) as i64) }, "the experts' fixed-point sums")?;
        }
        Ok(())
    }

    /// What an expert in RAM costs the CPU and the card here, timed on the first MoE layer's first experts
    fn timed_split(&self) -> Result<cpu::split::Cost> {
        let g = &self.g;
        let Source::Store { store, pool, .. } = &self.source else { return Err(e("no store")) };
        let (l, m) = self.layers.iter().enumerate().find_map(|(l, y)| if let Ffn::Moe(m) = &y.ffn { Some((l, m)) } else { None }).ok_or_else(|| e("no experts"))?;
        let ids: Vec<usize> = (0..g.experts[l]).filter(|x| store.tier(l, *x) != store::Tier::Vram).take(g.used).collect();
        let guard = store.ensure(l, &ids)?;
        let at = ids.iter().map(|x| guard.place(*x)).collect::<Result<Vec<_>>>()?;
        let x: Vec<f32> = (0..SMALL * g.n_embd).map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0).collect();
        let hq_of = |t: usize| self.parts(self.up(&x[..t * g.n_embd])?.fp(), g.n_embd, t);
        let bad = std::cell::RefCell::new(None);
        let mut sum = vec![0f32; x.len()];
        let c = cpu::split::Cost::timed(
            ids.len(),
            |t| {
                let jobs: Vec<cpu::Job> = ids.iter().zip(&at).flat_map(|(id, p)| {
                    let (up, down) = match *p { store::Place::Ram { up, down } | store::Place::Vram { up, down } => (up, down) };
                    (0..t).map(move |row| cpu::Job { up, down, norm: m.exp_norm[id * g.n_embd..].as_ptr(), w: 1.0, row })
                }).collect();
                // SAFETY: whole matrices in RAM (none of `ids` is in VRAM), held by the guard; a norm row each.
                unsafe { cpu::experts(pool, &jobs, m.up.ty.code() as i32, m.down.ty.code() as i32, g.n_ff_exp, g.n_embd, &x[..t * g.n_embd], g.eps, &mut sum[..t * g.n_embd]) };
            },
            |t| {
                let run = || -> Result<()> {
                    self.arena.reset();
                    let hq = hq_of(t)?;
                    let out = self.arena.f32(t * g.n_embd)?;
                    let mut ent: Vec<Entry> = ids.iter().flat_map(|x| (0..t).map(move |r| (r, *x, 1.0))).collect();
                    let mut it = ids.iter().copied().zip(at.iter().copied());
                    self.routed(m, &hq, &mut ent, t, &out, &mut || Ok(it.next()))?;
                    self.gpu.sync()
                };
                if let Err(x) = run() {
                    *bad.borrow_mut() = Some(x);
                }
            },
        );
        match bad.into_inner() {
            Some(x) => Err(x),
            None => Ok(c),
        }
    }

    /// A short pass's experts: those in RAM by the CPU on the rows x [t][n_embd], into sum; those in VRAM by the GPU meanwhile
    #[allow(clippy::too_many_arguments)]
    fn split(&self, l: usize, m: &Moe, (store, pool, cost): (&store::Store, &cpu::Pool, Option<&Mutex<cpu::split::Cost>>), hq: &[DevBuf; 2], x: &[f32], ent: &mut [Entry], t: usize, out: &DevBuf, sum: &mut [f32]) -> Result<bool> {
        let g = &self.g;
        let mut ids: Vec<usize> = ent.iter().map(|x| x.1).collect();
        ids.sort_unstable();
        ids.dedup();
        let t0 = Instant::now();
        let mut guard = store.ensure(l, &ids)?;
        let (mut hot, mut left): (Vec<_>, Vec<usize>) = (Vec::new(), Vec::new());
        for x in ids {
            if store.tier(l, x) == store::Tier::Vram { hot.push((x, guard.place(x)?)) } else { left.push(x) }
        }
        // of those in RAM by now, the ones the card takes over PCIe while the CPU multiplies the others
        let mut crossing = None;
        let mut flying = Landing(None);
        let mut plan = None;
        if let Some(cost) = cost.filter(|_| self.sharing) {
            let here: Vec<usize> = left.iter().copied().filter(|x| guard.ready(*x)).collect();
            // (of those with as many rows, the one most worth a place in VRAM crosses first)
            let here = if self.keeping { guard.hottest(&here)? } else { here };
            let rows: Vec<usize> = here.iter().map(|x| ent.iter().filter(|v| v.1 == *x).count()).collect();
            let s = cost.lock().unwrap().split(&rows, 0.0, 0.0, g.used);
            for i in &s.card {
                hot.push((here[*i], guard.place(here[*i])?));
            }
            left.retain(|x| !s.card.iter().any(|i| here[*i] == *x));
            self.times.lock().unwrap().crossed += s.card.len() as u64;
            plan = Some((cost, s));
        }
        if !hot.is_empty() {
            let mut gpu: Vec<Entry> = ent.iter().filter(|v| hot.iter().any(|h| h.0 == v.1)).copied().collect();
            flying.0 = plan.is_some().then_some(&*self.gpu);
            // the first that crosses stays in VRAM when it is wanted more than what is there: the next rows find it
            if let Some((i, (x, store::Place::Ram { up, down }))) = hot.iter().copied().enumerate().find(|h| matches!(h.1.1, store::Place::Ram { .. })).filter(|_| self.keeping && plan.is_some()) {
                if let Some((u, d)) = guard.keep(x)? {
                    for (to, src, n) in [(u, up, m.up.stride), (d, down, m.down.stride)] {
                        // SAFETY: the expert's matrices in RAM, held by the guard until the copy is done (`flying`); its place
                        // in VRAM, which no later work on the GPU's queue reads as another expert's.
                        ffi::check(unsafe { (nextcuda_core::api()?.copy_to)(self.raw(), to.cast(), src.cast(), n) }, "keeping an expert")?;
                    }
                    guard.kept(x)?;
                    hot[i].1 = store::Place::Vram { up: u, down: d };
                }
            }
            let mut it = hot.iter().copied();
            self.routed(m, hq, &mut gpu, t, out, &mut || Ok(it.next()))?;
            if plan.is_some() {
                crossing = self.gpu.ticket()?;
            }
        }
        // (before the guard lets go of what is being copied)
        let landed = |crossing: Option<i64>, mut flying: Landing| -> Result<()> {
            let t = Instant::now();
            if let Some(tk) = crossing {
                self.gpu.wait_ticket(tk)?;
                flying.0 = None;
            }
            self.times.lock().unwrap().card += t.elapsed().as_secs_f64();
            Ok(())
        };
        self.times.lock().unwrap().plan += t0.elapsed().as_secs_f64();
        if left.is_empty() {
            landed(crossing, flying)?;
            return Ok(false);
        }
        let tc = Instant::now();
        let all_here = left.iter().all(|x| guard.ready(*x));
        sum.fill(0.0);
        while !left.is_empty() {
            // all that is in memory by now; when nothing is, the first that comes
            let mut jobs = Vec::new();
            let mut take = |x: usize, p: store::Place| {
                if let store::Place::Ram { up, down } = p {
                    let norm = m.exp_norm[x * g.n_embd..][..g.n_embd].as_ptr();
                    jobs.extend(ent.iter().filter(|v| v.1 == x).map(|v| cpu::Job { up, down, norm, w: v.2, row: v.0 }));
                }
            };
            let (now, later): (Vec<usize>, Vec<usize>) = left.iter().partition(|x| guard.ready(**x));
            for x in &now {
                take(*x, guard.place(*x)?);
            }
            left = later;
            let tr = Instant::now();
            if now.is_empty() {
                while let Some((x, p)) = guard.next()? {
                    if let Some(i) = left.iter().position(|y| *y == x) {
                        take(x, p);
                        left.swap_remove(i);
                        break;
                    }
                }
            }
            let tp = Instant::now();
            // SAFETY: whole matrices of the layer's types, held by the guard; a norm row each.
            unsafe { cpu::experts(pool, &jobs, m.up.ty.code() as i32, m.down.ty.code() as i32, g.n_ff_exp, g.n_embd, x, g.eps, sum) };
            let mut tm = self.times.lock().unwrap();
            tm.reads += (tp - tr).as_secs_f64();
            tm.cores += tp.elapsed().as_secs_f64();
        }
        if let Some((cost, s)) = plan.filter(|_| all_here) {
            cost.lock().unwrap().took(&s, Some(tc.elapsed().as_secs_f64() * 1e3), None);
        }
        landed(crossing, flying)?;
        Ok(true)
    }

    /// The shared expert on the normed rows h, normed
    fn shared(&self, m: &Moe, h: &DevBuf, t: usize) -> Result<DevBuf> {
        let n = self.g.n_embd;
        let y = self.arena.f32(t * n)?;
        let mark = self.arena.mark();
        let x = self.mlp(&m.sh_up, &m.sh_down, &self.quantize(h.fp(), n, t)?, t)?;
        self.rms(x.fp(), &m.sh_norm, &y, t, n)?;
        // (the GPU's queue runs in order: what takes this room next runs after the norm has read it)
        self.arena.rewind(mark);
        Ok(y)
    }

    /// The guesses for layer l scored against its routing, and the next layers' experts the routers ahead name read early
    fn look(&self, l: usize, ent: &[Entry], ahead: &[(usize, &Moe, DevBuf)], scores: &[u8], store: &store::Store) -> Result<()> {
        if self.ahead == 0 {
            return Ok(());
        }
        let mut all = self.guesses.lock().unwrap();
        // a guess is worth as much as guesses this far ahead and this far down the order have been right (before there are
        // any: half, then less)
        let worth: Vec<[f64; WIDE / RANKS]> = {
            let mut tm = self.times.lock().unwrap();
            for (k, lead) in all[l].iter_mut().enumerate() {
                for (r, ids) in lead.iter_mut().enumerate() {
                    tm.guessed[k][r] += ids.len() as u64;
                    tm.right[k][r] += ids.iter().filter(|x| ent.iter().any(|v| v.1 == **x)).count() as u64;
                    ids.clear();
                }
            }
            (0..LEADS).map(|k| std::array::from_fn(|r| (tm.right[k][r] as f64 + 8.0 / (1 + r) as f64) / (tm.guessed[k][r] + 16) as f64)).collect()
        };
        let mut at = 0;
        for (n, m, s) in ahead {
            let rows = self.ranked(m, floats(&scores[at..at + s.len]), WIDE.min(m.bias.len()));
            at += s.len;
            let mut seen = std::collections::HashSet::new();
            for r in 0..WIDE / RANKS {
                // (every row's first ones before any row's later ones)
                let ids: Vec<usize> = (r * RANKS..(r + 1) * RANKS).flat_map(|i| rows.iter().filter_map(move |x| x.get(i).map(|v| v.0))).filter(|x| seen.insert(*x)).collect();
                store.prefetch(*n, &ids, worth[n - l - 1][r])?;
                all[*n][n - l - 1][r] = ids;
            }
        }
        Ok(())
    }

    fn moe(&self, l: usize, m: &Moe, stream: &DevBuf, h: &DevBuf, t: usize, tap: &mut Option<Tap>) -> Result<DevBuf> {
        let (g, k) = (&self.g, self.k);
        let t0 = Instant::now();
        let scores = self.arena.f32(t * g.experts[l])?;
        // SAFETY: the router float32 [experts][n_embd], h [t][n_embd].
        ffi::check(unsafe { (k.gemv_f32)(self.raw(), m.router.buf.fp(), h.fp(), scores.fp(), t as i64, g.experts[l] as i64, g.n_embd as i64) }, "the router")?;
        let small = t <= SMALL && matches!(self.source, Source::Store { .. });
        // the routers of the next layers on this layer's rows, each after its own norm
        let ahead: Vec<(usize, &Moe, DevBuf)> = if small {
            (l + 1..(l + 1 + self.ahead).min(g.layers)).filter_map(|n| if let Ffn::Moe(m) = &self.layers[n].ffn { Some((n, m)) } else { None }).map(|(n, next)| {
                let x = self.arena.f32(t * g.n_embd)?;
                let s = self.arena.f32(t * g.experts[n])?;
                self.rms(stream.fp(), &self.layers[n].ffn_norm, &x, t, g.n_embd)?;
                // SAFETY: the router float32 [experts][n_embd], x [t][n_embd].
                ffi::check(unsafe { (k.gemv_f32)(self.raw(), next.router.buf.fp(), x.fp(), s.fp(), t as i64, g.experts[n] as i64, g.n_embd as i64) }, "a router ahead")?;
                Ok((n, &**next, s))
            }).collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let mut swap = self.swap.lock().unwrap();
        let (xb, sb) = (t * g.n_embd * 4, t * g.experts[l] * 4);
        let ready = if small {
            // the scores and the rows on their way to the CPU before the shared expert's work is queued
            let to = swap.as_mut_slice().as_mut_ptr();
            let api = nextcuda_core::api()?;
            // SAFETY: pinned room for both (SMALL rows), read after the ticket below.
            unsafe {
                ffi::check((api.copy_from)(self.raw(), to.cast(), h.ptr(), xb), "the rows to the host")?;
                ffi::check((api.copy_from)(self.raw(), to.add(xb).cast(), scores.ptr(), sb), "the scores to the host")?;
                let mut at = xb + sb;
                for (_, _, s) in &ahead {
                    ffi::check((api.copy_from)(self.raw(), to.add(at).cast(), s.ptr(), s.len), "the guesses to the host")?;
                    at += s.len;
                }
            }
            self.gpu.ticket()?
        } else {
            None
        };
        let hq = self.parts(h.fp(), g.n_embd, t)?;
        let out = self.arena.f32(t * g.n_embd)?;
        out.fill(0)?;
        let sh = if small || tap.is_some() { Some(self.shared(m, h, t)?) } else { None };
        if self.serial {
            self.gpu.sync()?;
        }
        let gb: usize = ahead.iter().map(|x| x.2.len).sum();
        let (a, b) = swap.as_mut_slice().split_at_mut(if small { xb + sb + gb } else { 0 });
        let mut ent = if small {
            if let Some(tk) = ready {
                self.gpu.wait_ticket(tk)?;
            }
            self.route(m, floats(&a[xb..xb + sb]))
        } else {
            self.route(m, &scores.to_f32()?)
        };
        if let Some(tap) = tap {
            // (ids as floats: the tap's one type)
            tap(&format!("ffn_moe_topk-{l}"), &self.up(&ent.iter().map(|x| x.1 as f32).collect::<Vec<_>>())?)?;
            tap(&format!("ffn_moe_weights_scaled-{l}"), &self.up(&ent.iter().map(|x| x.2).collect::<Vec<_>>())?)?;
        }
        let t1 = Instant::now();
        match &self.source {
            Source::Map(maps) => {
                let mut ids: Vec<usize> = ent.iter().map(|x| x.1).collect();
                ids.sort_unstable();
                ids.dedup();
                let at = |ex: &Experts, x: usize| {
                    let t = self.file.tensor(&ex.tensor).unwrap();
                    maps[t.shard][t.offset as usize + x * ex.stride..][..ex.stride].as_ptr()
                };
                let mut it = ids.into_iter().map(|x| (x, store::Place::Ram { up: at(&m.up, x), down: at(&m.down, x) }));
                self.routed(m, &hq, &mut ent, t, &out, &mut || Ok(it.next()))?;
            }
            Source::Store { store, pool, cost, .. } => {
                for r in ent.chunk_by(|a, b| a.0 == b.0) {
                    store.count(l, &r.iter().map(|x| x.1).collect::<Vec<_>>())?;
                }
                if small {
                    self.look(l, &ent, &ahead, &a[xb + sb..], store)?;
                    let sum = &mut floats_mut(b)[..t * g.n_embd];
                    if self.split(l, m, (store, pool, cost.as_ref()), &hq, floats(&a[..xb]), &mut ent, t, &out, sum)? {
                        let s = self.arena.f32(t * g.n_embd)?;
                        // SAFETY: pinned rows, not written again before the next layer's ticket, which is after this copy.
                        unsafe {
                            ffi::check((nextcuda_core::api()?.copy_to)(self.raw(), s.ptr(), sum.as_ptr().cast(), xb), "the CPU's experts to the GPU")?;
                            ffi::check((k.add)(self.raw(), out.fp(), s.fp(), (t * g.n_embd) as i64), "adding the CPU's experts")?;
                        }
                    }
                } else {
                    let mut ids: Vec<usize> = ent.iter().map(|x| x.1).collect();
                    ids.sort_unstable();
                    ids.dedup();
                    let mut guard = store.ensure(l, &ids)?;
                    let mut flying = Landing(Some(&*self.gpu));
                    self.routed(m, &hq, &mut ent, t, &out, &mut || guard.next())?;
                    // (copies from page-locked RAM return before they are done: the guard holds the experts until then)
                    if let Some(tk) = self.gpu.ticket()? {
                        self.gpu.wait_ticket(tk)?;
                        flying.0 = None;
                    }
                }
            }
        }
        {
            let mut tm = self.times.lock().unwrap();
            tm.route += (t1 - t0).as_secs_f64();
            tm.experts += t1.elapsed().as_secs_f64();
        }
        if let Some(tap) = tap {
            tap(&format!("ffn_moe_out-{l}"), &out)?;
            tap(&format!("ffn_shexp_out-{l}"), sh.as_ref().unwrap())?;
        }
        for r in (0..t).step_by(CHUNK) {
            let c = (t - r).min(CHUNK);
            let (at, n) = (r * g.n_embd * 4, c * g.n_embd * 4);
            let mark = self.arena.mark();
            let part = match &sh {
                Some(s) => s.view(at, n)?,
                None => self.shared(m, &h.view(at, n)?, c)?,
            };
            // SAFETY: c * n_embd floats each.
            ffi::check(unsafe { (k.add)(self.raw(), out.view(at, n)?.fp(), part.fp(), (c * g.n_embd) as i64) }, "adding the shared expert")?;
            self.arena.rewind(mark);
        }
        Ok(out)
    }

    /// A pass that also hands over the rows leaving each of `layers`, for a drafter that reads them
    pub fn pass_feats(&self, s: &mut Session, tokens: &[u32], n_out: usize, layers: &[usize], take: &mut dyn FnMut(usize, &DevBuf) -> Result<()>) -> Result<Vec<Vec<f32>>> {
        self.run(s, tokens, n_out, None, Some((layers, take)))
    }

    /// One pass of at most CHUNK rows: the last `n_out` rows' logits
    pub fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Option<Tap>) -> Result<Vec<Vec<f32>>> {
        self.run(s, tokens, n_out, tap, None)
    }

    fn run(&self, s: &mut Session, tokens: &[u32], n_out: usize, mut tap: Option<Tap>, mut feats: Option<Feats>) -> Result<Vec<Vec<f32>>> {
        let (g, t, pos) = (&self.g, tokens.len(), s.pos);
        if t == 0 || t > self.group {
            return Err(e(format!("a pass of {t} rows; it takes 1 to {}", self.group)));
        }
        if pos + t > s.max_ctx {
            return Err(e(format!("the context is full ({} of {})", pos + t, s.max_ctx)));
        }
        let t0 = Instant::now();
        self.arena.reset();
        let h = self.embed(tokens)?;
        let n = self.arena.f32(t * g.n_embd)?;
        let resid = |a: &DevBuf, w: &DevBuf, sc: &DevBuf, h: &DevBuf| {
            // SAFETY: rows [h's][n_embd]; h = norm(a) * w + sc * h in place.
            ffi::check(unsafe { (self.k.resid)(self.raw(), a.fp(), w.fp(), h.fp(), sc.fp(), h.fp(), (h.floats() / g.n_embd) as i64, g.n_embd as i64, g.eps) }, "a residual")
        };
        for (l, ly) in self.layers.iter().enumerate() {
            let mark = self.arena.mark();
            self.rms(h.fp(), &ly.attn_norm, &n, t, g.n_embd)?;
            if let Some(tap) = &mut tap {
                tap(&format!("attn_norm-{l}"), &n)?;
            }
            for r in (0..t).step_by(CHUNK) {
                let c = (t - r).min(CHUNK);
                let (at, len) = (r * g.n_embd * 4, c * g.n_embd * 4);
                let a = self.attention(l, &s.kv[l], &n.view(at, len)?, c, pos + r)?;
                resid(&a, &ly.attn_post, &ly.attn_resid, &h.view(at, len)?)?;
                self.arena.rewind(mark);
            }
            if let Some(tap) = &mut tap {
                tap(&format!("ffn_inp-{l}"), &h)?;
            }
            self.rms(h.fp(), &ly.ffn_norm, &n, t, g.n_embd)?;
            let m = match &ly.ffn {
                Ffn::Dense { up, down } => {
                    let o = self.arena.f32(t * g.n_embd)?;
                    // (its rows are wide: a part of the pass at a time)
                    for r in (0..t).step_by(CHUNK / 4) {
                        let c = (t - r).min(CHUNK / 4);
                        let inner = self.arena.mark();
                        let x = n.view(r * g.n_embd * 4, c * g.n_embd * 4)?;
                        let y = self.mlp(up, down, &self.quantize(x.fp(), g.n_embd, c)?, c)?;
                        o.copy_within(r * g.n_embd * 4, &y, 0, c * g.n_embd * 4)?;
                        self.arena.rewind(inner);
                    }
                    o
                }
                Ffn::Moe(m) => self.moe(l, m, &h, &n, t, &mut tap)?,
            };
            if let Some(tap) = &mut tap {
                tap(&format!("ffn_out-{l}"), &m)?;
            }
            resid(&m, &ly.ffn_post, &ly.ffn_resid, &h)?;
            self.arena.rewind(mark);
            if let Some(tap) = &mut tap {
                tap(&format!("l_out-{l}"), &h)?;
            }
            if let Some((layers, take)) = &mut feats {
                if layers.contains(&l) {
                    take(l, &h)?;
                }
            }
        }
        s.pos += t;
        s.high = s.high.max(s.pos);
        s.last = t;
        let th = Instant::now();
        let no = n_out.min(t);
        let mut logits = Vec::new();
        // (the head's rows a few at a time: a row of logits is a megabyte)
        for r in (t - no..t).step_by(16) {
            let c = (t - r).min(16);
            let mark = self.arena.mark();
            let x = h.view(r * g.n_embd * 4, c * g.n_embd * 4)?;
            let hn = self.arena.f32(c * g.n_embd)?;
            self.rms(x.fp(), &self.output_norm, &hn, c, g.n_embd)?;
            if let (Some(tap), true) = (&mut tap, r + c == t) {
                tap("result_norm", &hn)?;
            }
            let lg = self.mul(&self.output, &self.quantize(hn.fp(), g.n_embd, c)?, c)?;
            logits.extend(lg.to_f32()?.chunks_exact(g.vocab).map(|c| c.to_vec()));
            self.arena.rewind(mark);
        }
        let mut tm = self.times.lock().unwrap();
        tm.head += th.elapsed().as_secs_f64();
        tm.passes += 1;
        tm.rows += t;
        tm.total += t0.elapsed().as_secs_f64();
        Ok(logits)
    }

    /// Rows of any length in passes, `stop(read)` asked between them: (tokens read, the last pass's last `n_out` logits)
    pub fn feed(&self, s: &mut Session, tokens: &[u32], n_out: usize, stop: &dyn Fn(usize) -> bool) -> Result<(usize, Vec<Vec<f32>>)> {
        let (mut out, mut done) = (Vec::new(), 0);
        for c in tokens.chunks(self.group) {
            if done > 0 && stop(done) {
                break;
            }
            out = self.pass(s, c, n_out, None)?;
            done += c.len();
        }
        Ok((done, out))
    }

    /// The session back at `pos` (its last pass's rows after it dropped)
    pub fn rollback_to(&self, s: &mut Session, pos: usize) -> Result<()> {
        // the window behind `pos` is still in a ring of `cap` rows written up to `high`
        let short = |kv: &Kv| s.high > kv.cap && pos + kv.cap < s.high + self.g.window - 1;
        if pos > s.pos || s.kv.iter().zip(&self.g.sliding).any(|(kv, sl)| *sl && short(kv)) {
            return Err(e(format!("rolling back from {} to {pos}: past what the sliding layers keep", s.pos)));
        }
        s.pos = pos;
        Ok(())
    }

    pub fn tokenizer(&self) -> std::result::Result<nextcuda_tok::Tokenizer, String> {
        nextcuda_tok::Tokenizer::from_gguf(&self.file)
    }

    /// Reads of the background fill still to come
    pub fn filling(&self) -> usize {
        match &self.source {
            Source::Store { store, .. } => store.filling(),
            Source::Map(_) => 0,
        }
    }

    /// Experts the RAM has room for by now, and is to have when the machine's memory allows
    pub fn room(&self) -> (usize, usize) {
        match &self.source {
            Source::Store { store, .. } => store.slots(),
            Source::Map(_) => (0, 0),
        }
    }

    /// The ways to make a short pass, to compare them along one answer: the split, layers of look-ahead, the shared expert first
    pub fn set_ways(&mut self, split: bool, ahead: usize, serial: bool, keep: bool) {
        (self.sharing, self.ahead, self.serial, self.keeping) = (split, ahead.min(LEADS), serial, keep);
    }

    /// The expert store's counters (None: the experts come from the mapped file)
    pub fn store_stats(&self) -> Option<store::Stats> {
        match &self.source {
            Source::Store { store, .. } => Some(store.stats()),
            Source::Map(_) => None,
        }
    }

    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }
}

impl Drop for Ergo {
    fn drop(&mut self) {
        if let Source::Store { store, profile: Some(p), .. } = &self.source {
            // (a profile only makes the next start faster: without one it starts cold)
            let _ = store.save_profile(p);
        }
    }
}

/// A row, its expert and the expert's weight
type Entry = (usize, usize, f32);

fn floats(b: &[u8]) -> &[f32] {
    assert!(b.as_ptr().cast::<f32>().is_aligned() && b.len().is_multiple_of(4));
    // SAFETY: aligned (checked), any bits are a float.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), b.len() / 4) }
}

fn floats_mut(b: &mut [u8]) -> &mut [f32] {
    assert!(b.as_ptr().cast::<f32>().is_aligned() && b.len().is_multiple_of(4));
    // SAFETY: aligned (checked), any bits are a float.
    unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast(), b.len() / 4) }
}

/// Expert products a batch makes at once (entries: a row and an expert; more when one expert has more)
const BATCH: usize = 2048;

fn plain(ty: GType) -> bool {
    matches!(ty, GType::F32 | GType::F16 | GType::BF16)
}

/// A tensor of plain numbers as float32 in host memory
fn plain_floats(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| e(format!("no {name}")))?;
    let raw = f.read(t).map_err(|x| e(x.0))?;
    match t.ty {
        GType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        GType::BF16 => Ok(raw.chunks_exact(2).map(|c| nextcuda_gguf::quant::bf16_val(u16::from_le_bytes([c[0], c[1]]))).collect()),
        GType::F16 => Ok(raw.chunks_exact(2).map(|c| nextcuda_gguf::quant::f16_val(u16::from_le_bytes([c[0], c[1]]))).collect()),
        _ => Err(e(format!("{name}: {}, not plain numbers", t.ty.name()))),
    }
}

/// A tensor of plain numbers as float32 in VRAM: the buffer, its rows and columns
fn vector(f: &Gguf, gpu: &Arc<Gpu>, k: &ffi::Api, name: &str) -> Result<(DevBuf, usize, usize)> {
    let t = f.tensor(name).ok_or_else(|| e(format!("no {name}")))?;
    if !plain(t.ty) {
        return Err(e(format!("{name}: {}, not plain numbers", t.ty.name())));
    }
    let n = t.elements() as usize;
    let rows = if t.shape.len() > 1 { t.shape[0] as usize } else { 1 };
    let raw = f.read(t).map_err(|x| e(x.0))?;
    let src = DevBuf::new(gpu, raw.len())?;
    src.write(0, &raw)?;
    if t.ty == GType::F32 {
        return Ok((src, rows, n / rows));
    }
    let out = DevBuf::f32(gpu, n)?;
    // SAFETY: src holds the tensor, out its elements as float32.
    ffi::check(unsafe { (k.dequant_f32)(gpu.raw(), t.ty.code() as i32, src.ptr(), n as i64, out.fp()) }, name)?;
    gpu.sync()?;
    Ok((out, rows, n / rows))
}

/// A matrix in its blocks, in VRAM while there is room, else in pinned host memory; plain numbers as float32 in VRAM
fn mat(f: &Gguf, gpu: &Arc<Gpu>, k: &ffi::Api, name: &str, pl: &mut Placer) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("no {name}")))?;
    if plain(t.ty) {
        let (buf, rows, cols) = vector(f, gpu, k, name)?;
        return Ok(Mat { buf, _host: None, ty: GType::F32, rows, cols });
    }
    let [rows, cols] = t.shape[..] else { return Err(e(format!("{name}: {:?}, not a matrix", t.shape))) };
    // SAFETY: arithmetic only.
    if unsafe { (k.mmvq_supported)(t.ty.code() as i32) } == 0 {
        return Err(e(format!("{name}: {} is not a type the products take", t.ty.name())));
    }
    let raw = f.read(t).map_err(|x| e(x.0))?;
    if let (Some(ty), n) = (pl.dense.spec.of(t), pl.dense.spec.bytes(t)) {
        if n <= pl.room {
            pl.room -= n;
            pl.vram += n;
            return Ok(Mat { buf: pl.dense.make(gpu, k, f, t, &raw, ty)?, _host: None, ty, rows: rows as usize, cols: cols as usize });
        }
        if pl.host_small {
            // (made on the card, which has room for it and the file's copy while loading: the caches come later)
            let made = pl.dense.make(gpu, k, f, t, &raw, ty)?;
            let mut h = HostBuf::new(gpu, n as usize)?;
            made.read(0, h.as_mut_slice())?;
            pl.host += n;
            return Ok(Mat { buf: h.device_view(0, n as usize)?, _host: Some(h), ty, rows: rows as usize, cols: cols as usize });
        }
    }
    let n = raw.len() as u64;
    let (buf, host) = if n <= pl.room {
        pl.room -= n;
        pl.vram += n;
        let buf = DevBuf::new(gpu, raw.len())?;
        buf.write(0, &raw)?;
        (buf, None)
    } else {
        pl.host += n;
        let mut h = HostBuf::new(gpu, raw.len())?;
        h.as_mut_slice().copy_from_slice(&raw);
        (h.device_view(0, raw.len())?, Some(h))
    };
    Ok(Mat { buf, _host: host, ty: t.ty, rows: rows as usize, cols: cols as usize })
}

/// A layer's stacked experts [experts, rows, cols], as the file holds them
fn experts(f: &Gguf, name: &str) -> Result<Experts> {
    let t = f.tensor(name).ok_or_else(|| e(format!("no {name}")))?;
    let [n, rows, cols] = t.shape[..] else { return Err(e(format!("{name}: [experts, rows, cols], not {:?}", t.shape))) };
    let stride = t.ty.bytes(rows * cols).filter(|s| s * n == t.bytes).ok_or_else(|| e(format!("{name}: {} bytes for {n} experts of {rows} x {cols}", t.bytes)))?;
    Ok(Experts { tensor: name.into(), ty: t.ty, rows: rows as usize, cols: cols as usize, stride: stride as usize })
}
