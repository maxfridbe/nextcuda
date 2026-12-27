//! The forward pass (docs/ports/deepseek41.md, section 1) on this engine's kernels: the dense weights on the card as the
//! file has them, the experts from the store, the Engram's rows from the file. A pass takes up to CHUNK rows; longer
//! prompts go in chunks. Every row of a pass gets its own causal window, visible compressed rows, top-k and candidate
//! blocks, as llama.cpp's prompt pass does.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex};

use nextcuda_core::{Arena, DevBuf, Gpu, HostBuf, Result};
use nextcuda_gguf::{GType, Gguf};

use crate::engram::{self, Table};
use crate::ffi::{self, Api};
use crate::model::{Hp, Layer, Rope};
use crate::cpu;
use crate::store::{Store, Where};
use crate::{e, ModelResult};

pub mod draft;
mod vision;
use draft::{Drafter, DRING};

/// Rows a pass takes at most, by default (NS_DS41_CHUNK)
pub const CHUNK: usize = 1024;

/// A pass of this many rows takes most of a layer's experts: the store's reads past a full cache do not evict (`Store::place`)
const SCAN_ROWS: usize = 32;

/// The host's share of the routed experts (`ffn`)
#[derive(Clone, Copy, Debug)]
pub struct HostExperts {
    /// threads of the host's products (the drafter's too)
    pub threads: usize,
    /// whether experts not in VRAM are multiplied where they lie in RAM
    pub on: bool,
    /// an expert taken by more rows of a pass than this goes to the card
    pub rows: usize,
    /// the share of the others copied to the card all the same, so that VRAM follows what is used
    pub upload: f32,
    /// a decode step reads the experts it guesses the next layer takes while this one computes
    pub prefetch: bool,
    /// the card's expert products the host's int8 ones, bit for bit (else float32): where an expert is multiplied does not
    /// change the result
    pub q8: bool,
}

/// A matrix on the card, in the file's type
pub struct Mat {
    pub buf: DevBuf,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
    pub rb: usize,
}

fn mat(f: &Gguf, g: &Arc<Gpu>, name: &str, stage: &mut Vec<u8>) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name} is missing")))?;
    if t.shape.len() != 2 {
        return Err(e(format!("{name}: {} dimensions, want 2", t.shape.len())));
    }
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let rb = t.ty.bytes(cols as u64).ok_or_else(|| e(format!("{name}: rows of {cols} are not whole blocks")))? as usize;
    stage.resize(t.bytes as usize, 0);
    f.read_into(t, 0, stage).map_err(|x| e(x.0))?;
    let buf = DevBuf::new(g, stage.len())?;
    buf.write(0, stage)?;
    Ok(Mat { buf, ty: t.ty, rows, cols, rb })
}

fn host_f32(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name} is missing")))?;
    if t.ty != GType::F32 {
        return Err(e(format!("{name}: {}, want F32", t.ty.name())));
    }
    let b = f.read(t).map_err(|x| e(x.0))?;
    Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn vecf(f: &Gguf, g: &Arc<Gpu>, name: &str) -> Result<DevBuf> {
    DevBuf::from_f32(g, &host_f32(f, name)?)
}

/// Layer `il`'s weights on the card: attention, mixes, router, shared expert, and as `parts` says (compressor, its ratio,
/// indexer, Engram) those. (The drafter's stages have the same names, none of the parts.)
fn layer_w(f: &Gguf, g: &Arc<Gpu>, il: usize, parts: (bool, usize, bool, bool), stage: &mut Vec<u8>) -> Result<Lw> {
    let (compressor, ratio, indexer, engram) = parts;
    let b = |n: &str| format!("blk.{il}.{n}.weight");
    let mut m = |n: &str| mat(f, g, &b(n), stage);
    let q_a = m("attn_q_a")?;
    let q_b = m("attn_q_b")?;
    let kv = m("attn_kv")?;
    let o_a = m("attn_output_a")?;
    let o_b = m("attn_output_b")?;
    let gate_inp = m("ffn_gate_inp")?;
    let sh_gate = m("ffn_gate_shexp")?;
    let sh_up = m("ffn_up_shexp")?;
    let sh_down = m("ffn_down_shexp")?;
    let comp = if compressor {
        Some(Comp { kv: m("attn_compressor_kv")?, gate: if ratio > 1 { Some(m("attn_compressor_gate")?) } else { None },
                    norm: vecf(f, g, &b("attn_compressor_norm"))?, ik: m("indexer.attn_k")?, ik_norm: vecf(f, g, &b("indexer.k_norm"))? })
    } else {
        None
    };
    let idx = if indexer { Some(Idx { q_b: m("indexer.attn_q_b")?, proj: m("indexer.proj")? }) } else { None };
    let eng = if engram { Some(Eng { kv: m("engram_kv")?, gate: vecf(f, g, &b("engram_gate"))? }) } else { None };
    let hc = |p: &str| -> Result<Hc> { Ok(Hc { func: vecf(f, g, &b(&format!("hc_{p}_fn")))?, scale: vecf(f, g, &b(&format!("hc_{p}_scale")))?, base: vecf(f, g, &b(&format!("hc_{p}_base")))? }) };
    Ok(Lw {
        attn_norm: vecf(f, g, &b("attn_norm"))?,
        q_a_norm: vecf(f, g, &b("attn_q_a_norm"))?,
        kv_norm: vecf(f, g, &b("attn_kv_a_norm"))?,
        sinks: vecf(f, g, &b("attn_sinks"))?,
        ffn_norm: vecf(f, g, &b("ffn_norm"))?,
        bias: host_f32(f, &format!("blk.{il}.exp_probs_b.bias"))?,
        hc_attn: hc("attn")?,
        hc_ffn: hc("ffn")?,
        q_a, q_b, kv, o_a, o_b, gate_inp, sh_gate, sh_up, sh_down, comp, idx, eng,
    })
}

struct Hc {
    func: DevBuf,
    scale: DevBuf,
    base: DevBuf,
}

struct Comp {
    kv: Mat,
    gate: Option<Mat>,
    norm: DevBuf,
    ik: Mat,
    ik_norm: DevBuf,
}

struct Idx {
    q_b: Mat,
    proj: Mat,
}

struct Eng {
    kv: Mat,
    gate: DevBuf,
}

struct Lw {
    attn_norm: DevBuf,
    q_a: Mat,
    q_a_norm: DevBuf,
    q_b: Mat,
    kv: Mat,
    kv_norm: DevBuf,
    sinks: DevBuf,
    o_a: Mat,
    o_b: Mat,
    ffn_norm: DevBuf,
    gate_inp: Mat,
    bias: Vec<f32>,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    hc_attn: Hc,
    hc_ffn: Hc,
    comp: Option<Comp>,
    idx: Option<Idx>,
    eng: Option<Eng>,
}

/// A conversation's state on the card: every layer's raw window, the source layers' compressed rows and their
/// compressor's unfinished block; the tokens so far (the Engram reads the last three)
pub struct Sess {
    pub pos: usize,
    pub max_ctx: usize,
    pub toks: Vec<u32>,
    ring: Vec<DevBuf>,
    comp: HashMap<usize, DevBuf>,
    pend: HashMap<usize, (DevBuf, DevBuf)>,
    /// the last chunk's rows of each compressor of more than one row a block, behind its unfinished block then: what a
    /// rollback into that chunk takes its unfinished block from
    hist: HashMap<usize, (DevBuf, DevBuf)>,
    /// the last chunk's first position
    last: Option<usize>,
    /// whether the last pass was of one row (a rollback of it: compress1's layers have nothing to restore)
    last_one: bool,
    /// the drafter's stages' windows [DRING][head_dim]: keys of the target's features, and a draft block's
    dring: Vec<DevBuf>,
}

pub struct Model<'g> {
    pub f: &'g Gguf,
    pub hp: Hp,
    pub layers: Vec<Layer>,
    pub g: Arc<Gpu>,
    k: &'static Api,
    w: Vec<Lw>,
    embed: Vec<u8>,
    embed_rb: usize,
    embed_ty: GType,
    out_norm: DevBuf,
    output: Mat,
    table: Option<Table<'g>>,
    /// the silo's prompt products (passes of at least `silo_rows` rows), when it is there
    silo: Option<&'static ffi::Silo>,
    silo_rows: usize,
    pub store: Mutex<Store>,
    arena: Arena,
    ropes: [Rope; 2],
    pub dense_bytes: u64,
    pub times: Mutex<Times>,
    pub draft: Option<Drafter>,
    /// the vision projector (NS_DS41_VISION), set after the load
    pub vision: Option<crate::vision::Vision>,
    pool: Arc<cpu::Pool>,
    hx: HostExperts,
    /// NS_DS41_SMALL_PINNED: pinned buffers for the FFN's small arrays, each with the ticket of its last copy, in turn
    small: Mutex<(usize, Vec<(HostBuf, Option<i64>)>)>,
    /// NS_DS41_GPU_TIMES: stamps not yet read, (which of gpu_s, from, to)
    gstamps: Mutex<Vec<(usize, i64, i64)>>,
    /// NS_DS41_DECODE_TIMES: stamps not yet read (bucket, which, from, to); the last one-row call's bucket
    dstamps: Mutex<Vec<(usize, usize, i64, i64)>>,
    dlast: Mutex<Option<usize>>,
    /// NS_DS41_D2H_PINNED: a one-row pass's router readback's pinned buffer, made when first wanted
    rb_pin: Mutex<Option<HostBuf>>,
    /// NS_DS41_D2H_HYBRID: each layer's readback wait so far (an average, s)
    rb_ema: Mutex<Vec<f64>>,
    /// NS_DS41_GPU_TIMES: a sampled one-row pass's marks not yet read (`GMarks`), and what they added up to (`gdec_at`)
    gm: Mutex<GMarks>,
    pub gdec: Mutex<Vec<[f64; 6]>>,
    /// NS_DS41_GROUP_CHUNKS: the lasting buffers of a group's chunks after the first (kept, made when first wanted)
    gbufs: Mutex<Vec<DevBuf>>,
    /// rows a pass takes at most
    pub chunk: usize,
    /// NS_DS41_GROUP_CHUNKS as this model can use it (`group_k`): 1 for none
    group_k: usize,
    /// NS_DS41_GROUP_LEND: the group's buffers are the store's VRAM tail (gbufs its one view), lent to the experts
    /// between groups
    lend: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub tokens: u64,
    pub passes: u64,
    pub experts_s: f64,
    /// of experts_s: the host's products, while the card does its share
    pub host_s: f64,
    /// waiting for the card before the router's read (attention and what came before), in the store's `place` (the
    /// file's reads, the copies' queueing), for the card's experts after the host's
    pub card_s: f64,
    pub place_s: f64,
    pub tail_s: f64,
    /// of experts_s, in turn after place_s (wall time, none overlapping): the tiles and the small arrays built, their
    /// copy to the card (`write_async`: it waits for the card's queue), the card's products queued (the ticket's wait,
    /// q8 experts, the shared expert)
    pub ex_s: [f64; 3],
    /// NS_DS41_GPU_TIMES=1 with NS_PROFILE=gpu, prompt passes only: the card's stream waiting for the store's uploads
    /// (from the small arrays' copy to the ticket's wait passed), the card's expert products, the shared expert
    pub gpu_s: [f64; 3],
    pub engram_s: f64,
    /// NS_DS41_DECODE_TIMES=1 with NS_PROFILE=gpu, one-row calls by bucket (host experts 0 / 1-2 / 3-4 / 5+ x uploads
    /// 0 / 1 / 2+, `dec_bucket`): calls, the CPU's wait at the next layer's router readback (the card's work after the
    /// experts were queued, this layer's attention of the next: same token only), the host experts' wall time, and on
    /// the card's stream: the wait for the uploads, the routed products, the shared expert
    pub dec: [[f64; 6]; 12],
    /// NS_DS41_ENGRAM_TIMES=1, for one-row calls [0] and prompt passes [1]: calls, rows read, distinct rows in a call
    /// (summed), seconds reading, rows slower than 30 us (the page cache missed), their seconds, the rest of engram_s
    pub engram_x: [[f64; 7]; 2],
    /// the layers' wall time: in all, in the FFN (route, experts, combine)
    pub layers_s: f64,
    pub ffn_s: f64,
    /// NS_DS41_STAGE_TIMES=1 only (the card waited for after each): the layers' stages: hyper-connection mixes,
    /// attention's projections, its compressor and indexer, its core, its output, the FFN
    pub stage_s: [f64; 6],
    pub draft_s: f64,
    pub draft_experts_s: f64,
    pub drafts: u64,
    pub total_s: f64,
    /// the silo's one-row decode paths taken (n == 1 products alone, batched launches, the few-row attention)
    pub mv1: u64,
    pub mv1_many: u64,
    /// NS_DS41_ROWS_SILO: the silo's few-row product launches
    pub mvn: u64,
    pub attend1: u64,
    /// a one-row pass's router readbacks: how many, their wall time, the main thread's CPU time in them
    /// (CLOCK_THREAD_CPUTIME_ID): near the wall time, the thread spun while it waited; near 0, it slept
    pub rb: [f64; 3],
    /// passes of more than one token (prompts, draft checks): how many, their chunks, those of one row, the last's size
    pub multi_passes: u64,
    pub multi_chunks: u64,
    pub one_row_chunks: u64,
    pub last_chunk: u64,
    /// FNV-1a over the tokens of passes of more than one token (the prompts as read), and over every token fed
    pub prompt_hash: u64,
    pub fed_hash: u64,
    /// passes of 1 to 8 rows by their rows (a decode step, a draft's check): passes, seconds, and of them the layers', the
    /// FFN's, the experts', the store's `place`, the host's products, the card waited for, ex_s; the store's uploads,
    /// host products and demand reads in them; NS_DS41_STAGE_TIMES' six stages
    pub by_rows: [[f64; 18]; 9],
}

/// NS_DS41_ROWS_SILO=1: the products of a pass of 2 to 8 rows (a draft's check) on the silo's few-row kernel
/// (ns_ds41s_mvn_many: the same bits as one row at a time, the weights decoded once for the rows; a layer's q_a and kv,
/// its o_a groups, its shared expert's gate and up and its two routers each in one launch). ROWS_FORCE: a bench's
/// setting for the passes from now on (0: the environment's, 1 off, 2 on; NS_DS41_ROWS_SEQ)
pub static ROWS_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub fn rows_silo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match ROWS_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *ON.get_or_init(|| std::env::var("NS_DS41_ROWS_SILO").as_deref() == Ok("1")),
    }
}

/// NS_DS41_ROWS_GROUP=1: a pass of 2 to 8 rows (a draft's check) takes the card's experts in groups as a prompt pass
/// does (NS_DS41_GROUP): those on the card already first, with no wait for the layer's uploads, then the copied ones
/// after their copies' ticket (the same products, the same bits). GROUP_FORCE: a bench's setting for the passes from now
/// on (0: the environment's, 1 off, 2 on; NS_DS41_ROWS_GROUP_SEQ)
pub static GROUP_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
fn rows_group() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match GROUP_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *ON.get_or_init(|| std::env::var("NS_DS41_ROWS_GROUP").as_deref() == Ok("1")),
    }
}

/// NS_DS41_ROWS_HG4: with NS_DS41_ROWS_SILO and NS_DS41_ATT_ROPE, the fewest rows of a pass whose attention takes four
/// heads a block (default 3; the same bits). 0 or past 15: never
fn rows_hg4() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("NS_DS41_ROWS_HG4").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => 3,
    })
}

/// NS_DS41_AHEAD_ROWS: the fewest rows of a prompt pass whose layers read the next layer's uncached experts ahead
/// (default 128: a pass of fewer routes to a minority of a layer's experts, and reading all the others ahead cost a
/// 35-token prompt 6.4 s)
fn ahead_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_DS41_AHEAD_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(128))
}

/// NS_DS41_SMALL_PINNED: how the FFN's small arrays reach the card. 0 (default): a pageable copy, which waits for the
/// copy engine to get through the store's uploads, the host with it. 1: copied from a pinned ring on the stream, the host
/// on at once (the stream still waits behind the uploads). 2: read by the card where they are, in the pinned ring
fn small_mode() -> u8 {
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_DS41_SMALL_PINNED").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The pinned ring's buffers (NS_DS41_SMALL_PINNED)
const RING: usize = 4;

/// NS_DS41_DECODE_TIMES=1 (with NS_PROFILE=gpu): one-row calls' times by bucket, into Times::dec
pub fn decode_times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_DECODE_TIMES").as_deref() == Ok("1") && std::env::var("NS_PROFILE").as_deref() == Ok("gpu"))
}

/// NS_DS41_GPU_TIMES's pieces of a sampled one-row pass's layer, each a mark (a stamp on the card's stream and the CPU's
/// time) queued after it: the Engram add, the attention's hyper-connection mix, its projections (q, kv, norms, rope),
/// the compressor and indexer's selection, the attention, its output projection, the FFN's mix, the routers (both, and
/// the norms), the router logits' readback (the CPU's wait: no stamp), the card's experts (with the small arrays' copy),
/// the shared expert, the host's experts' output on the card, the experts' sum and the shared expert's add
/// (comp-index is split where a layer has them: its compressor, the indexer's projections, its scores, then comp-index
/// is the rest - the top-k and the candidate blocks)
pub const GPIECES: [&str; 16] = ["engram", "hc-attn", "attn-proj", "comp-index", "attend", "out-proj", "hc-ffn", "routers", "readback", "card-experts", "shared",
                                 "host-ready", "moe-reduce", "compress", "idx-proj", "idx-score"];
/// layer classes: no compression (ratio 0), compressed without an indexer, with one; contexts: under 4096 rows, past
pub const GCLASSES: [&str; 3] = ["window", "comp", "index"];
pub const GDEC: usize = GPIECES.len() * 3 * 2;
/// Model::gdec's entry: [samples, the card's seconds since the mark before, the CPU's (its submits), seconds of that
/// interval inside a readback's wait (exposed), the card's lag behind the CPU at the mark (summed), marks the card met
/// within 30 us of the CPU's queueing them (starved)]
pub fn gdec_at(piece: usize, class: usize, long: usize) -> usize {
    (piece * 3 + class) * 2 + long
}

fn gclass(l: &Layer) -> usize {
    if l.ratio == 0 { 0 } else if l.indexer { 2 } else { 1 }
}

/// A sampled pass's marks: (piece, class, ticket, the CPU's seconds since `base`), the last one read (the card done, the
/// CPU queued: seconds since base)
#[derive(Default)]
struct GMarks {
    passes: u64,
    on: bool,
    long: usize,
    base: Option<std::time::Instant>,
    marks: Vec<(usize, usize, i64, f64)>,
    prev: Option<(f64, f64)>,
}

/// Times::dec's bucket of a one-row call: its host experts (0, 1-2, 3-4, 5+) x its uploads (0, 1, 2+)
pub fn dec_bucket(host: usize, uploads: usize) -> usize {
    let h = match host { 0 => 0, 1..=2 => 1, 3..=4 => 2, _ => 3 };
    h * 3 + uploads.min(2)
}

/// NS_DS41_GPU_TIMES=1 (with NS_PROFILE=gpu): the card's stream stamped around the experts' products, into Times::gpu_s;
/// and every 16th one-row pass's layers in pieces (`GPIECES`), into Model::gdec
pub fn gpu_times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_GPU_TIMES").as_deref() == Ok("1") && std::env::var("NS_PROFILE").as_deref() == Ok("gpu"))
}

/// NS_DS41_QKV_SILO=1: a few-row pass's attention norms, ropes and window copy in two silo launches in place of five
/// (ns_ds41s_qkv_norm, ns_ds41s_qkv_rope: the same bits)
fn qkv_silo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_QKV_SILO").as_deref() == Ok("1"))
}

/// NS_DS41_ATT_ROPE=1: a few-row pass's attention output with its inverse rope in the same silo launch
/// (ns_ds41s_attend_rope: the same bits; its output tapped as attn_raw_roped / attn_comp_roped, not attn_raw / attn_comp)
fn att_rope() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_ATT_ROPE").as_deref() == Ok("1"))
}

/// NS_DS41_COMP1=1: a one-row pass's compressor products made in place in its pending rows (compress1)
fn comp1() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_COMP1").as_deref() == Ok("1"))
}

/// NS_DS41_ATT_PAIR=1: a few-row pass's attention on the silo two heads a block (ns_ds41s_attend_cfg 2: the same bits)
fn att_pair() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_ATT_PAIR").as_deref() == Ok("1"))
}

/// NS_DS41_IDX_SILO=1: a few-row pass's indexer scores on the silo's (ns_ds41s_idx_score: the same bits)
fn idx_silo() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_IDX_SILO").as_deref() == Ok("1"))
}

/// NS_DS41_GROUP=N: a prompt pass's card experts in groups of N copied ones, each group's products after its own copies
/// (0, the default: all after the last copy)
fn group_size() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_DS41_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// NS_DS41_GROUP_CHUNKS=K: a prompt's full chunks K at a time, layer by layer (1, the default: one at a time)
fn group_chunks() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_DS41_GROUP_CHUNKS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1))
}

/// A group's lasting buffers of one chunk of `t` rows (NS_DS41_GROUP_CHUNKS): the hidden streams (two), the
/// hyper-connection mixes, each indexer's selections and the candidates
fn group_sizes(hp: &Hp, layers: &[Layer], t: usize) -> Vec<usize> {
    let c = hp.n_embd;
    let mut v = vec![t * 4 * c * 4, t * 4 * c * 4, t * 4 * 4, t * 4 * 4, t * 16 * 4, t * 4 * 4, t * 4 * 4, t * 16 * 4];
    for l in layers {
        if l.indexer {
            v.push(t * hp.idx_top_k * 4);
        }
        if l.cand_source {
            v.push(t * hp.cand_blocks * 4);
        }
    }
    v
}

/// The VRAM NS_DS41_GROUP_CHUNKS=K takes beside the arena: K - 1 chunks' lasting buffers (each its own allocation, a
/// 2 MiB margin for the driver's rounding); the load adds it to the reserve, the experts' VRAM less by it
pub fn group_bytes(hp: &Hp, layers: &[Layer], chunk: usize, k: usize) -> u64 {
    let per: usize = group_sizes(hp, layers, chunk).iter().map(|n| n.next_multiple_of(256)).sum();
    k.saturating_sub(1) as u64 * (per as u64 + (2 << 20))
}

/// The chunks a group takes as a model of `ctx` rows can use them (NS_DS41_GROUP_CHUNKS asks for `k`): 1 (no groups)
/// with a drafter, whose passes are not grouped; else no more full chunks than a pass within `ctx` holds before its last
/// row, and 1 when that is fewer than 2
pub fn group_k(k: usize, ctx: usize, chunk: usize, drafter: bool) -> usize {
    if drafter || chunk == 0 {
        return 1;
    }
    let k = k.min(ctx.saturating_sub(1) / chunk);
    if k >= 2 { k } else { 1 }
}

/// NS_DS41_GROUP_CHUNKS for a model of `ctx` rows (`group_k`)
pub fn group_k_env(ctx: usize, chunk: usize, drafter: bool) -> usize {
    group_k(group_chunks(), ctx, chunk, drafter)
}

/// The experts' VRAM: what the card has free less the sessions' share and the reserve; an amount asked for (`want`)
/// no more than that
pub fn expert_room(want: Option<u64>, free: u64, sess: u64, reserve: u64) -> u64 {
    let room = free.saturating_sub(sess + reserve);
    want.map_or(room, |w| w.min(room))
}

/// NS_DS41_GROUP_LEND=1: NS_DS41_GROUP_CHUNKS' buffers lent to the experts' VRAM cache between groups
fn group_lend() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_GROUP_LEND").as_deref() == Ok("1"))
}

/// NS_DS41_TEST_FAULT=WHAT:N[,WHAT:N]: tests only. The Nth time (from 1, one count a point) the point WHAT is reached, it
/// fails as an error there would: `group`, `take`, `lend`, `copy-group`, `copy-decode`, `copy-other`, `drain`, `spawn`
/// (docs/environment.md)
pub fn test_fault(what: &str) -> bool {
    static PLAN: std::sync::OnceLock<FaultPlan> = std::sync::OnceLock::new();
    PLAN.get_or_init(|| FaultPlan::new(&std::env::var("NS_DS41_TEST_FAULT").unwrap_or_default())).hit(what)
}

/// NS_DS41_TEST_FAULT's plan: one arrival counter per point, the arrivals (from 1) that fail
struct FaultPlan(Vec<(String, Vec<usize>, std::sync::atomic::AtomicUsize)>);

impl FaultPlan {
    fn new(spec: &str) -> FaultPlan {
        let mut v: Vec<(String, Vec<usize>, std::sync::atomic::AtomicUsize)> = Vec::new();
        for (w, n) in spec.split(',').filter_map(|x| x.split_once(':')) {
            let (w, Ok(n)) = (w.trim(), n.trim().parse()) else { continue };
            match v.iter_mut().find(|p| p.0 == w) {
                Some(p) => p.1.push(n),
                None => v.push((w.to_string(), vec![n], Default::default())),
            }
        }
        FaultPlan(v)
    }

    fn hit(&self, what: &str) -> bool {
        self.0.iter().find(|p| p.0 == what).is_some_and(|p| p.1.contains(&(p.2.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1)))
    }
}

#[cfg(test)]
mod fault_tests {
    use super::FaultPlan;

    #[test]
    fn one_counter_a_point() {
        let p = FaultPlan::new("drain:1,drain:2,copy-decode:2");
        assert_eq!([p.hit("drain"), p.hit("drain"), p.hit("drain")], [true, true, false]);
        assert_eq!([p.hit("copy-decode"), p.hit("copy-decode"), p.hit("copy-decode")], [false, true, false]);
        assert!(!p.hit("group"));
        assert!(!FaultPlan::new("").hit("drain"));
    }
}

/// NS_DS41_ENGRAM_TIMES=1: the Engram table's reads counted and timed (Times::engram_x)
fn engram_times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_ENGRAM_TIMES").as_deref() == Ok("1"))
}

/// NS_DS41_SHARED_FIRST=1: the shared expert queued before the card's experts wait for their copies
fn shared_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_SHARED_FIRST").as_deref() == Ok("1"))
}

/// NS_DS41_SILO_DECODE=0: the silo's one-row products and few-row attention off (its prompt products stay)
fn silo_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_SILO_DECODE").as_deref() != Ok("0"))
}

/// NS_DS41_PLACE_TRACE=FILE: every expert `place` is asked for, 14 bytes each (little-endian): u32 the pass (Times::passes
/// before it ends: its index from 0), u16 its rows, u8 the layer, u8 store::Kind, u8 whether a scan, u8 whether the host
/// may take it, u16 the expert, u16 the rows that take it. A request's start: a record with layer 255 (engine.rs)
pub(crate) fn place_trace() -> Option<&'static Mutex<std::io::BufWriter<std::fs::File>>> {
    static T: std::sync::OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let p = std::env::var("NS_DS41_PLACE_TRACE").ok().filter(|p| !p.is_empty())?;
        std::fs::File::create(p).ok().map(|f| Mutex::new(std::io::BufWriter::with_capacity(1 << 20, f)))
    }).as_ref()
}

fn fnv(mut h: u64, toks: &[u32]) -> u64 {
    if h == 0 {
        h = 0xcbf2_9ce4_8422_2325;
    }
    for t in toks {
        for b in t.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// A session's state in host memory (`Model::save`): its tokens (the Engram reads them) and `parts`' bytes
pub struct Saved {
    pub pos: usize,
    pub toks: Vec<u32>,
    pub bufs: Vec<Vec<u8>>,
}

const MAGIC: &[u8; 6] = b"NSDS41";

impl Saved {
    pub fn bytes(&self) -> usize {
        self.bufs.iter().map(Vec::len).sum::<usize>() + self.toks.len() * 4
    }

    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        for x in [self.pos, self.toks.len(), self.bufs.len()] {
            w.write_all(&(x as u64).to_le_bytes())?;
        }
        for t in &self.toks {
            w.write_all(&t.to_le_bytes())?;
        }
        for b in &self.bufs {
            w.write_all(&(b.len() as u64).to_le_bytes())?;
            w.write_all(b)?;
        }
        Ok(())
    }

    pub fn read_from(r: &mut dyn std::io::Read) -> std::io::Result<Saved> {
        let bad = |s: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, s.to_string());
        let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let mut magic = [0u8; 6];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(bad("not a deepseek41 checkpoint"));
        }
        let (pos, nt, nb) = (u(r)?, u(r)?, u(r)?);
        if nt > 1 << 24 || nb > 4096 {
            return Err(bad("a deepseek41 checkpoint of too many parts"));
        }
        let mut t = vec![0u8; nt * 4];
        r.read_exact(&mut t)?;
        let toks = t.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let mut bufs = Vec::with_capacity(nb);
        for _ in 0..nb {
            let n = u(r)?;
            if n > 1 << 34 {
                return Err(bad("a deepseek41 checkpoint's buffer is too large"));
            }
            let mut v = vec![0u8; n];
            r.read_exact(&mut v)?;
            bufs.push(v);
        }
        Ok(Saved { pos, toks, bufs })
    }
}

/// The ring of a raw window: the window and a pass's rows
pub fn ring_rows(chunk: usize) -> usize {
    128 + chunk
}

impl<'g> Model<'g> {
    #[allow(clippy::too_many_arguments)]
    pub fn load(f: &'g Gguf, g: &Arc<Gpu>, expert_vram: Option<u64>, pin_bytes: u64, reserve: u64, ctx: usize, chunk: usize, drafter: Option<&std::path::Path>,
                hx: HostExperts, log: &mut dyn FnMut(String)) -> Result<Model<'g>> {
        let t0 = std::time::Instant::now();
        let hp = Hp::of(f)?;
        let layers = hp.layers(f)?;
        let k = ffi::api()?;
        let mut stage = Vec::new();
        let mut w = Vec::with_capacity(hp.n_layer);
        let mut dense_bytes = 0u64;
        for l in &layers {
            let il = l.il;
            let lw = layer_w(f, g, il, (l.compressor, l.ratio, l.indexer, l.engram.is_some()), &mut stage)?;
            w.push(lw);
            if il % 8 == 7 {
                log(format!("dense weights: {} of {} layers on the card", il + 1, hp.n_layer));
            }
        }
        for t in &f.tensors {
            if crate::model::class(t) == crate::model::Class::Dense {
                dense_bytes += t.bytes;
            }
        }
        let output = mat(f, g, "output.weight", &mut stage)?;
        let out_norm = vecf(f, g, "output_norm.weight")?;
        drop(stage);
        let te = f.tensor("token_embd.weight").ok_or_else(|| e("token_embd.weight is missing"))?;
        let embed = f.read(te).map_err(|x| e(x.0))?;
        let embed_rb = te.ty.bytes(hp.n_embd as u64).unwrap_or(0) as usize;
        let table = match &hp.engram {
            Some(gm) => Some(Table::open(f, gm)?),
            None => None,
        };
        let chunk = chunk.clamp(16, 2048);
        let silo = ffi::silo_on(g.index)?;
        if let Some(s) = silo {
            log(format!("silo: {}", s.path.display()));
        }
        let silo_rows = std::env::var("NS_DS41_SILO_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize).max(16);
        let arena = Arena::new(g, work_bytes(&hp, chunk, ctx))?;
        // the drafter before the experts: they take what VRAM it leaves
        let pool = Arc::new(cpu::Pool::new(hx.threads.max(1)));
        let draft = match drafter {
            Some(p) => Some(Drafter::load(p, g, &hp, pool.clone(), log)?),
            None => None,
        };
        let ropes = [hp.rope(0), hp.rope(1)];
        // the experts: what VRAM is left, less the sessions' share (`ctx`) and the reserve
        let sess = session_bytes(&hp, &layers, chunk, ctx) as u64;
        let free = g.memory()?.1.ok_or_else(|| e("the card's free memory is not known"))?;
        // (NS_DS41_GROUP_CHUNKS: its extra chunks' buffers in the reserve, also under an amount asked for)
        let gk = group_k_env(ctx, chunk, draft.is_some());
        let gbytes = group_bytes(&hp, &layers, chunk, gk);
        let reserve = reserve + gbytes;
        let vram = expert_room(expert_vram, free, sess, reserve);
        // NS_DS41_GROUP_LEND: the group's buffers the store's tail, its whole slots the experts' between groups
        let lend = gk >= 2 && group_lend();
        if expert_vram.is_some_and(|v| v > vram) {
            log(format!("experts' VRAM: {:.2} GiB asked for, {:.2} GiB left beside the sessions and the reserve", expert_vram.unwrap_or(0) as f64 / (1u64 << 30) as f64,
                        vram as f64 / (1u64 << 30) as f64));
        }
        let store = Store::open(f, g, hp.n_layer, vram, pin_bytes, if lend { gbytes } else { 0 }, lend)?;
        // (a tail under one slot: not made, the group's buffers its own as without lending)
        let lend = lend && store.lends();
        let gbufs: Vec<DevBuf> = if lend { store.tail_buf()?.into_iter().collect() } else { Vec::new() };
        let (nv, _) = store.slots();
        log(format!("loaded in {:.1} s: dense {:.2} GiB on the card, {nv} expert slots in VRAM, RAM slots up to {:.1} GiB as wanted; experts not in VRAM: {}",
                    t0.elapsed().as_secs_f64(), dense_bytes as f64 / (1u64 << 30) as f64, pin_bytes as f64 / (1u64 << 30) as f64,
                    if hx.on { format!("the host's ({} threads, {}; to the card past {} rows, and {:.0}% of the others)", hx.threads, cpu::path(), hx.rows, hx.upload * 100.0) }
                    else { "copied to the card".into() }));
        Ok(Model { f, hp, layers, g: g.clone(), k, w, embed, embed_rb, embed_ty: te.ty, out_norm, output, table, silo, silo_rows, store: Mutex::new(store), arena, ropes,
                   dense_bytes, times: Mutex::new(Times::default()), draft, vision: None, pool, hx, small: Mutex::new((0, Vec::new())), gstamps: Mutex::new(Vec::new()), dstamps: Mutex::new(Vec::new()), dlast: Mutex::new(None), rb_pin: Mutex::new(None), rb_ema: Mutex::new(Vec::new()), gm: Mutex::new(GMarks::default()), gdec: Mutex::new(vec![[0.0; 6]; GDEC]), gbufs: Mutex::new(gbufs), chunk, group_k: gk, lend })
    }

    pub fn session(&self, max_ctx: usize) -> Result<Sess> {
        let d = self.hp.head_dim;
        let ring = (0..self.hp.n_layer).map(|_| DevBuf::f32(&self.g, ring_rows(self.chunk) * d)).collect::<Result<_>>()?;
        let mut comp = HashMap::new();
        let mut pend = HashMap::new();
        let mut hist = HashMap::new();
        for l in self.layers.iter().filter(|l| l.compressor) {
            comp.insert(l.il, DevBuf::f32(&self.g, (max_ctx / l.ratio + 1) * (d + self.hp.idx_dim))?);
            pend.insert(l.il, (DevBuf::f32(&self.g, l.ratio * d)?, DevBuf::f32(&self.g, l.ratio * d)?));
            if l.ratio > 1 {
                hist.insert(l.il, (DevBuf::f32(&self.g, (l.ratio + self.chunk) * d)?, DevBuf::f32(&self.g, (l.ratio + self.chunk) * d)?));
            }
        }
        let dring = match &self.draft {
            Some(dr) => (0..dr.stages()).map(|_| DevBuf::f32(&self.g, DRING * d)).collect::<Result<_>>()?,
            None => Vec::new(),
        };
        Ok(Sess { pos: 0, max_ctx, toks: Vec::new(), ring, comp, pend, hist, last: None, last_one: false, dring })
    }

    pub fn reset(&self, s: &mut Sess) {
        s.pos = 0;
        s.toks.clear();
        s.last = None;
    }

    /// The buffers that make up a session's state at `pos`, and the bytes of each that count: every layer's window, each
    /// compressor's finished rows and unfinished block, the drafter's windows. (The rollback history is not state: a
    /// restored or copied session has no last pass to roll back into.)
    fn parts<'a>(&self, s: &'a Sess, pos: usize) -> Vec<(&'a DevBuf, usize)> {
        let rowsz = (self.hp.head_dim + self.hp.idx_dim) * 4;
        let mut v: Vec<(&DevBuf, usize)> = s.ring.iter().map(|b| (b, b.len)).collect();
        for l in self.layers.iter().filter(|l| l.compressor) {
            if let (Some(c), Some((pk, ps))) = (s.comp.get(&l.il), s.pend.get(&l.il)) {
                v.extend([(c, (pos / l.ratio * rowsz).min(c.len)), (pk, pk.len), (ps, ps.len)]);
            }
        }
        v.extend(s.dring.iter().map(|b| (b, b.len)));
        v
    }

    /// The session's state in host memory
    pub fn save(&self, s: &Sess) -> Result<Saved> {
        let bufs = self.parts(s, s.pos).into_iter().map(|(b, n)| {
            let mut v = vec![0u8; n];
            if n > 0 {
                b.read(0, &mut v)?;
            }
            Ok(v)
        }).collect::<Result<Vec<_>>>()?;
        Ok(Saved { pos: s.pos, toks: s.toks.clone(), bufs })
    }

    pub fn restore(&self, s: &mut Sess, k: &Saved) -> Result<()> {
        if k.pos > s.max_ctx || k.toks.len() != k.pos {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", k.pos, s.max_ctx)));
        }
        let p = self.parts(s, k.pos);
        if p.len() != k.bufs.len() || p.iter().zip(&k.bufs).any(|(p, b)| p.1 != b.len()) {
            return Err(e("a checkpoint of another shape (another context, or with the drafter where this has none)"));
        }
        for ((d, n), b) in p.iter().zip(&k.bufs) {
            if *n > 0 {
                d.write(0, b)?;
            }
        }
        (s.pos, s.last) = (k.pos, None);
        s.toks.clone_from(&k.toks);
        Ok(())
    }

    /// dst = src (dst at least as long)
    pub fn copy_session(&self, d: &mut Sess, src: &Sess) -> Result<()> {
        if src.pos > d.max_ctx || d.dring.len() != src.dring.len() {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, d.max_ctx)));
        }
        for ((to, n), (from, _)) in self.parts(d, src.pos).into_iter().zip(self.parts(src, src.pos)) {
            if n > 0 {
                to.copy_within(0, from, 0, n)?;
            }
        }
        (d.pos, d.last) = (src.pos, None);
        d.toks.clone_from(&src.toks);
        Ok(())
    }

    /// The first `keep` rows of the last pass kept (`Engine::rollback`; a verify pass is one chunk)
    pub fn rollback_rows(&self, s: &mut Sess, keep: usize) -> Result<()> {
        let p0 = s.last.ok_or_else(|| e("no pass to keep rows of"))?;
        self.rollback(s, p0 + keep)
    }

    /// Back to the first `keep` positions, inside the last chunk: the windows and the compressed rows past it are not
    /// seen again before they are written; a compressor's unfinished block comes back from the chunk's rows
    pub fn rollback(&self, s: &mut Sess, keep: usize) -> Result<()> {
        if keep == s.pos {
            return Ok(());
        }
        let pos0 = s.last.ok_or_else(|| e("a rollback with no pass to undo"))?;
        if keep > s.pos || keep < pos0 {
            return Err(e(format!("a rollback to {keep}: only inside the last chunk ({pos0}..{})", s.pos)));
        }
        let d = self.hp.head_dim;
        for l in self.layers.iter().filter(|l| l.compressor && l.ratio > 1) {
            // (a one-row pass on compress1 left the rows before its own untouched: nothing to restore - the pass's own
            // width, not the rows left after an earlier rollback of a wider pass)
            if s.last_one && self.comp1_on(l) {
                continue;
            }
            let (r, np) = (l.ratio, pos0 % l.ratio);
            let rem = keep % r;
            if rem > 0 {
                let (hk, hs) = &s.hist[&l.il];
                let (pk, ps) = &s.pend[&l.il];
                // rows keep - rem .. keep, at np + (p - pos0) in the chunk's rows
                let at = (np + keep - rem - pos0) * d * 4;
                pk.copy_within(0, hk, at, rem * d * 4)?;
                ps.copy_within(0, hs, at, rem * d * 4)?;
            }
        }
        s.toks.truncate(keep);
        s.pos = keep;
        Ok(())
    }

    fn raw(&self) -> *mut c_void {
        self.g.raw()
    }

    /// A one-row pass's readback of `back` (NS_DS41_D2H_PINNED: through the pinned buffer)
    fn read_back(&self, back: &DevBuf, il: usize) -> Result<Vec<f32>> {
        let mode = d2h_pinned();
        let hy = d2h_hybrid().and_then(|tail| self.silo.and_then(|sl| sl.read_hybrid).map(|f| (f, tail)));
        let rw = self.silo.and_then(|sl| sl.read_wait).filter(|_| mode != 0);
        if hy.is_none() && rw.is_none() {
            return back.to_f32();
        }
        let n = back.floats() * 4;
        let mut pin = self.rb_pin.lock().unwrap();
        if pin.as_ref().is_none_or(|h| h.as_slice().len() < n) {
            // (any copy into the old one finished: each call below waits for its own, or synced the GPU on an error)
            *pin = None;
            *pin = Some(HostBuf::new(&self.g, n)?);
        }
        let h = pin.as_mut().expect("made above");
        let r = if let Some((f, tail)) = hy {
            // asleep until `tail` before the layer's usual wait is over, then spinning (an estimate that runs long: the
            // rest spun; one that runs short: the copy found done on waking, and the average comes down)
            let t0 = std::time::Instant::now();
            let est = self.rb_ema.lock().unwrap().get(il).copied().unwrap_or(0.0);
            let sleep = ((est - tail) * 1e9).max(0.0) as i64;
            // SAFETY: n bytes of the card's buffer into the pinned buffer (at least n), waited for before it returns.
            let r = unsafe { f(self.raw(), h.as_mut_slice().as_mut_ptr().cast(), back.ptr(), n, sleep) };
            let w = t0.elapsed().as_secs_f64();
            let mut e = self.rb_ema.lock().unwrap();
            if e.len() <= il {
                e.resize(il + 1, 0.0);
            }
            e[il] = if e[il] == 0.0 { w } else { e[il] + (w - e[il]) / 8.0 };
            r
        } else {
            let rw = rw.expect("one of the two");
            // SAFETY: n bytes of the card's buffer into the pinned buffer (at least n), waited for before it returns.
            unsafe { rw(self.raw(), h.as_mut_slice().as_mut_ptr().cast(), back.ptr(), n, c_int::from(mode == 2)) }
        };
        if r != 0 {
            let x = ffi::check(r, "the router readback (pinned)");
            // the copy may still be queued: done before the buffer is written again or freed
            let _ = self.g.sync();
            x?;
        }
        let b = &h.as_slice()[..n];
        Ok(b.chunks_exact(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn mv(&self, m: &Mat, row0: usize, rows: usize, x: *const f32, xs: usize, y: *mut f32, ys: usize, n: usize) -> Result<()> {
        // a draft's check (NS_DS41_ROWS_SILO): the silo's few-row product, the same bits
        if (2..=8).contains(&n) && self.mvn_many(n, &[(m, row0, rows, x, xs, y, ys)])? {
            return Ok(());
        }
        // SAFETY: rows [row0, row0 + rows) of the matrix; x n rows of xs floats (cols read), y n rows of ys (rows written).
        let w = unsafe { (m.buf.ptr() as *const u8).add(row0 * m.rb) };
        // a one-row pass on the silo's product of the same bits (Q5_K: the faster one; F32 and Q8_0 alone stay on the
        // engine's, as fast)
        if let Some(s) = self.silo.filter(|_| n == 1 && m.ty.code() == 13 && silo_decode() && (x as usize).is_multiple_of(16) && (w as usize).is_multiple_of(16)) {
            let ty = m.ty.code() as c_int;
            // SAFETY: as above; the silo takes the type at this many columns.
            if unsafe { (s.mv1_supported)(ty, m.cols as i64) } != 0 {
                self.times.lock().unwrap().mv1 += 1;
                return ffi::check(unsafe { (s.mv1)(self.raw(), ty, w.cast(), m.rb as i64, x, y, rows as i64, m.cols as i64) }, "silo mv1");
            }
        }
        // a pass of many rows on the silo's tensor-core product (not the same bits: never a decode step or a draft's check)
        if let Some(s) = self.silo.filter(|_| n >= self.silo_rows && xs.is_multiple_of(4) && (x as usize).is_multiple_of(16)) {
            let ty = m.ty.code() as c_int;
            // SAFETY: as above; the silo takes the type at this many columns.
            if unsafe { (s.mm_supported)(ty, m.cols as i64) } != 0 {
                return ffi::check(unsafe { (s.mm)(self.raw(), ty, w.cast(), m.rb as i64, x, xs as i64, y, ys as i64, rows as i64, m.cols as i64, n as i64) }, "silo mm");
            }
        }
        ffi::check(unsafe { (self.k.mv)(self.raw(), m.ty.code() as c_int, w.cast(), x, xs as i64, y, ys as i64, rows as i64, m.cols as i64, n as i64) }, "mv")
    }

    /// One-row products of one type and width in one launch of the silo's (the same bits as one at a time): entries (the
    /// matrix, its first row, rows, x, y). False when the silo is not there or does not take them (nothing done)
    fn mv1_many(&self, m: &Mat, e: &[(usize, usize, *const f32, *mut f32)], others: &[(&Mat, usize, usize, *const f32, *mut f32)]) -> Result<bool> {
        let Some(s) = self.silo.filter(|_| silo_decode()) else { return Ok(false) };
        let ty = m.ty.code() as c_int;
        let all: Vec<(&Mat, usize, usize, *const f32, *mut f32)> = e.iter().map(|&(r0, n, x, y)| (m, r0, n, x, y)).chain(others.iter().copied()).collect();
        // SAFETY: arithmetic only.
        if all.len() > 8 || all.iter().any(|a| a.0.ty != m.ty || a.0.cols != m.cols || !(a.3 as usize).is_multiple_of(16)) || unsafe { (s.mv1_supported)(ty, m.cols as i64) } == 0 {
            return Ok(false);
        }
        // SAFETY: rows [r0, r0 + n) of each matrix (rb bytes apart); x a row of cols, y n values.
        let w: Vec<*const c_void> = all.iter().map(|a| unsafe { (a.0.buf.ptr() as *const u8).add(a.1 * a.0.rb) as *const c_void }).collect();
        if w.iter().any(|p| !(*p as usize).is_multiple_of(16)) {
            return Ok(false);
        }
        let rb: Vec<i64> = all.iter().map(|a| a.0.rb as i64).collect();
        let xs: Vec<*const f32> = all.iter().map(|a| a.3).collect();
        let ys: Vec<*mut f32> = all.iter().map(|a| a.4).collect();
        let rows: Vec<i64> = all.iter().map(|a| a.2 as i64).collect();
        // SAFETY: as above, n entries each.
        self.times.lock().unwrap().mv1_many += 1;
        ffi::check(unsafe { (s.mv1_many)(self.raw(), ty, all.len() as c_int, w.as_ptr(), rb.as_ptr(), xs.as_ptr(), ys.as_ptr(), rows.as_ptr(), m.cols as i64) }, "silo mv1_many")?;
        Ok(true)
    }

    /// Products of a pass of `t` rows (2 to 8) in one launch of the silo's few-row kernel (NS_DS41_ROWS_SILO; the same bits
    /// as one row at a time): entries (the matrix, its first row, rows, x, x's row stride, y, y's row stride), all of one
    /// type and width. False when it is off, the silo has none or does not take them (nothing done)
    #[allow(clippy::type_complexity)]
    fn mvn_many(&self, t: usize, e: &[(&Mat, usize, usize, *const f32, usize, *mut f32, usize)]) -> Result<bool> {
        if !(2..=8).contains(&t) || e.is_empty() || e.len() > 8 || !rows_silo() {
            return Ok(false);
        }
        let Some((s, f)) = self.silo.and_then(|s| s.mvn_many.map(|f| (s, f))) else { return Ok(false) };
        let m = e[0].0;
        let ty = m.ty.code() as c_int;
        // SAFETY: arithmetic only.
        if e.iter().any(|a| a.0.ty != m.ty || a.0.cols != m.cols || !(a.3 as usize).is_multiple_of(16) || !a.4.is_multiple_of(4)) || unsafe { (s.mv1_supported)(ty, m.cols as i64) } == 0 {
            return Ok(false);
        }
        // SAFETY: rows [r0, r0 + n) of each matrix (rb bytes apart).
        let w: Vec<*const c_void> = e.iter().map(|a| unsafe { (a.0.buf.ptr() as *const u8).add(a.1 * a.0.rb) as *const c_void }).collect();
        if w.iter().any(|p| !(*p as usize).is_multiple_of(16)) {
            return Ok(false);
        }
        let rb: Vec<i64> = e.iter().map(|a| a.0.rb as i64).collect();
        let rows: Vec<i64> = e.iter().map(|a| a.2 as i64).collect();
        let xs: Vec<*const f32> = e.iter().map(|a| a.3).collect();
        let xst: Vec<i64> = e.iter().map(|a| a.4 as i64).collect();
        let ys: Vec<*mut f32> = e.iter().map(|a| a.5).collect();
        let yst: Vec<i64> = e.iter().map(|a| a.6 as i64).collect();
        self.times.lock().unwrap().mvn += 1;
        // SAFETY: as above: x t rows of xst floats (cols read), y t rows of yst (rows written), each entry.
        ffi::check(unsafe { f(self.raw(), ty, e.len() as c_int, w.as_ptr(), rb.as_ptr(), xs.as_ptr(), xst.as_ptr(), ys.as_ptr(), yst.as_ptr(), rows.as_ptr(), m.cols as i64, t as i64) },
                   "silo mvn_many")?;
        Ok(true)
    }

    /// (m1 . x1, m2 . x2) for T rows: one launch of the silo's for a one-row pass when it takes both
    fn mm_pair(&self, m1: &Mat, x1: &DevBuf, m2: &Mat, x2: &DevBuf, t: usize) -> Result<(DevBuf, DevBuf)> {
        if t == 1 {
            let (y1, y2) = (self.arena.f32(m1.rows)?, self.arena.f32(m2.rows)?);
            if self.mv1_many(m1, &[(0, m1.rows, x1.fp(), y1.fp())], &[(m2, 0, m2.rows, x2.fp(), y2.fp())])? {
                return Ok((y1, y2));
            }
            self.mv(m1, 0, m1.rows, x1.fp(), m1.cols, y1.fp(), m1.rows, 1)?;
            self.mv(m2, 0, m2.rows, x2.fp(), m2.cols, y2.fp(), m2.rows, 1)?;
            return Ok((y1, y2));
        }
        if (2..=8).contains(&t) && rows_silo() {
            let (y1, y2) = (self.arena.f32(t * m1.rows)?, self.arena.f32(t * m2.rows)?);
            if self.mvn_many(t, &[(m1, 0, m1.rows, x1.fp(), m1.cols, y1.fp(), m1.rows), (m2, 0, m2.rows, x2.fp(), m2.cols, y2.fp(), m2.rows)])? {
                return Ok((y1, y2));
            }
            self.mv(m1, 0, m1.rows, x1.fp(), m1.cols, y1.fp(), m1.rows, t)?;
            self.mv(m2, 0, m2.rows, x2.fp(), m2.cols, y2.fp(), m2.rows, t)?;
            return Ok((y1, y2));
        }
        Ok((self.mm(m1, x1, t)?, self.mm(m2, x2, t)?))
    }

    /// y [T][rows] = m . x [T][cols]
    fn mm(&self, m: &Mat, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let y = self.arena.f32(t * m.rows)?;
        self.mv(m, 0, m.rows, x.fp(), m.cols, y.fp(), m.rows, t)?;
        Ok(y)
    }

    fn rms(&self, x: &DevBuf, w: Option<&DevBuf>, y: &DevBuf, t: usize, c: usize) -> Result<()> {
        let wp = w.map_or(std::ptr::null(), |w| w.fp() as *const f32);
        // SAFETY: T rows of C floats each.
        ffi::check(unsafe { (self.k.rms_norm)(self.raw(), x.fp(), c as i64, wp, y.fp(), c as i64, t as i64, c as i64, self.hp.eps) }, "rms_norm")
    }

    #[allow(clippy::too_many_arguments)]
    fn rope(&self, x: &DevBuf, rs: usize, t: usize, h: usize, hs: usize, off: usize, pos0: usize, pstep: usize, ratio: usize, inverse: bool) -> Result<()> {
        self.rope_with(&self.ropes[usize::from(ratio != 0)], x, rs, t, h, hs, off, pos0, pstep, inverse)
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_with(&self, r: &Rope, x: &DevBuf, rs: usize, t: usize, h: usize, hs: usize, off: usize, pos0: usize, pstep: usize, inverse: bool) -> Result<()> {
        // SAFETY: T rows of H heads, dims [off, off + n_dims) of each, inside the buffer.
        ffi::check(unsafe {
            (self.k.rope)(self.raw(), x.fp(), rs as i64, t as i64, h as i64, hs as i64, off as i64, r.n_dims as i64, pos0 as i64, pstep as i64, r.theta_scale, r.freq_scale,
                          r.ext_factor, r.corr[0], r.corr[1], r.mscale, c_int::from(inverse))
        }, "rope")
    }

    fn tap(&self, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>, name: &str, il: Option<usize>, b: &DevBuf) -> Result<()> {
        match il {
            Some(i) => tap(&format!("{name}-{i}"), b),
            None => tap(name, b),
        }
    }

    /// Rows `toks` after the session's; the logits of the last `n_out`
    pub fn pass(&self, s: &mut Sess, toks: &[u32], n_out: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Vec<Vec<f32>>> {
        if s.pos + toks.len() > s.max_ctx {
            return Err(e(format!("{} tokens past a session of {}", s.pos + toks.len(), s.max_ctx)));
        }
        let t0 = std::time::Instant::now();
        let snap = (toks.len() <= 8).then(|| (*self.times.lock().unwrap(), self.store.lock().unwrap().stats));
        // a picture's rows made before the chunks take the arena (the tower runs in it)
        if toks.iter().any(|&x| crate::vision::is_image(x)) {
            self.images_ready(toks)?;
        }
        let mut out = Vec::new();
        let first_out = toks.len().saturating_sub(n_out);
        let mut at = 0;
        let k = self.group_k;
        while at < toks.len() {
            // NS_DS41_GROUP_CHUNKS: full chunks with no outputs, not the pass's last, k at a time layer by layer
            let full = (toks.len() - at) / self.chunk;
            let kk = if at + full * self.chunk >= toks.len() { full.saturating_sub(1) } else { full }.min(k);
            if kk >= 2 && first_out >= at + kk * self.chunk {
                self.group(s, &toks[at..at + kk * self.chunk], kk, tap)?;
                at += kk * self.chunk;
                continue;
            }
            let end = (at + self.chunk).min(toks.len());
            let want = first_out.max(at)..end;
            out.extend(self.chunk(s, &toks[at..end], want.start - at..want.end - at, tap)?);
            at = end;
        }
        let sb = snap.map(|_| self.store.lock().unwrap().stats);
        let mut tm = self.times.lock().unwrap();
        if let (Some((a, sa)), Some(sb)) = (snap, sb) {
            let d = [1.0, t0.elapsed().as_secs_f64(), tm.layers_s - a.layers_s, tm.ffn_s - a.ffn_s, tm.experts_s - a.experts_s, tm.place_s - a.place_s,
                     tm.host_s - a.host_s, tm.card_s - a.card_s, tm.ex_s.iter().sum::<f64>() - a.ex_s.iter().sum::<f64>(),
                     (sb.uploads - sa.uploads) as f64, (sb.host - sa.host) as f64, (sb.demand_reads - sa.demand_reads) as f64,
                     tm.stage_s[0] - a.stage_s[0], tm.stage_s[1] - a.stage_s[1], tm.stage_s[2] - a.stage_s[2], tm.stage_s[3] - a.stage_s[3],
                     tm.stage_s[4] - a.stage_s[4], tm.stage_s[5] - a.stage_s[5]];
            let b = &mut tm.by_rows[toks.len()];
            b.iter_mut().zip(d).for_each(|(x, y)| *x += y);
        }
        tm.tokens += toks.len() as u64;
        tm.passes += 1;
        tm.fed_hash = fnv(tm.fed_hash, toks);
        if toks.len() > 1 {
            let n = toks.len().div_ceil(self.chunk) as u64;
            tm.multi_passes += 1;
            tm.multi_chunks += n;
            tm.last_chunk = (toks.len() - (n as usize - 1) * self.chunk) as u64;
            tm.one_row_chunks += u64::from(tm.last_chunk == 1);
            tm.prompt_hash = fnv(tm.prompt_hash, toks);
        }
        tm.total_s += t0.elapsed().as_secs_f64();
        Ok(out)
    }

    /// `k` full chunks of `toks`, layer by layer: each layer's chunks in turn before the next layer, so that a layer's
    /// experts come to the card once for them all (NS_DS41_GROUP_CHUNKS). No outputs, no drafter. Each chunk's attention
    /// sees what it would alone: a layer's own state holds the chunks before it only; a source layer's compressed rows
    /// past its positions are there, but its count of rows stops at its own end
    fn group(&self, s: &mut Sess, toks: &[u32], k: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<()> {
        if !self.lend {
            return self.group_in(s, toks, k, tap);
        }
        // NS_DS41_GROUP_LEND: the tail out of the experts' cache before the group writes it (its copies and readers
        // waited for), back after the group's work is done (also after an error, once the card is idle; while that wait
        // fails the tail stays out of both)
        self.store.lock().unwrap().take_tail()?;
        let r = self.group_in(s, toks, k, tap);
        // (done: group_in waited for its work; after an error the store waits, and keeps the tail out if that fails)
        let back = self.store.lock().unwrap().lend_tail(r.is_ok());
        match (r, back) {
            (Ok(()), back) => back,
            (Err(x), Ok(())) => {
                eprintln!("deepseek41: a group failed ({x}); the card waited for, the tail lent again");
                Err(x)
            }
            (Err(x), Err(b)) => {
                eprintln!("deepseek41: a group failed ({x}), then waiting for the card failed too ({b}); the tail stays out");
                Err(x)
            }
        }
    }

    fn group_in(&self, s: &mut Sess, toks: &[u32], k: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<()> {
        let (hp, ar) = (&self.hp, &self.arena);
        let (t, c, pos0) = (self.chunk, hp.n_embd, s.pos);
        ar.reset();
        // each chunk's lasting buffers: the first in the arena, the others in buffers kept for this
        // SAFETY: a constant.
        let npart = unsafe { (self.k.hc_part)() } as usize;
        let sizes = group_sizes(hp, &self.layers, t);
        let per: usize = sizes.iter().map(|n| n.next_multiple_of(256)).sum();
        let mut gb = self.gbufs.lock().unwrap();
        // (lent: one buffer, the store's tail, each chunk's part as group_bytes sizes it)
        let stride = per + (2 << 20);
        while !self.lend && gb.len() < k - 1 {
            gb.push(DevBuf::new(&self.g, per)?);
        }
        if self.lend && gb.first().is_none_or(|b| b.len < (k - 1) * stride) {
            return Err(e("the group's buffers: the VRAM tail is short"));
        }
        let part = ar.f32(t * npart)?;
        struct Cb {
            x: DevBuf,
            x2: DevBuf,
            hc: [DevBuf; 6],
            sel: HashMap<usize, (DevBuf, usize)>,
            cand: Option<(DevBuf, usize)>,
            have_pre: bool,
        }
        let mut cbs: Vec<Cb> = Vec::with_capacity(k);
        for i in 0..k {
            let mut at = 0;
            let mut take = |n: usize| -> Result<DevBuf> {
                if i == 0 {
                    return ar.bytes(n);
                }
                let v = if self.lend { gb[0].view((i - 1) * stride + at, n)? } else { gb[i - 1].view(at, n)? };
                at += n.next_multiple_of(256);
                Ok(v)
            };
            let (x, x2) = (take(sizes[0])?, take(sizes[1])?);
            let hc = [take(sizes[2])?, take(sizes[3])?, take(sizes[4])?, take(sizes[5])?, take(sizes[6])?, take(sizes[7])?];
            let mut sel = HashMap::new();
            let mut cand = None;
            for l in &self.layers {
                if l.indexer {
                    sel.insert(l.il, (take(t * hp.idx_top_k * 4)?, 0));
                }
                if l.cand_source {
                    cand = Some((take(t * hp.cand_blocks * 4)?, 0));
                }
            }
            let mark = ar.mark();
            let emb = self.embed_rows(&toks[i * t..(i + 1) * t])?;
            for h in 0..4 {
                x.copy_2d(h * c * 4, 4 * c * 4, &emb, 0, c * 4, c * 4, t)?;
            }
            ar.rewind(mark);
            cbs.push(Cb { x, x2, hc, sel, cand, have_pre: false });
        }
        // the tokens before each chunk, for Engram's n-grams
        let ng = hp.engram.as_ref().map_or(0, |g| g.ngram);
        let mut all: Vec<u32> = s.toks[s.toks.len().saturating_sub(ng)..].to_vec();
        let base = all.len();
        all.extend_from_slice(toks);
        self.gpass(t, 0);
        let tl = std::time::Instant::now();
        for l in &self.layers {
            let il = l.il;
            // (NS_DS41_TEST_FAULT=group: a failure half-way, the first half's work queued)
            if il == self.layers.len() / 2 && test_fault("group") {
                return Err(e("test fault: a group failed half-way"));
            }
            let w = &self.w[il];
            for (i, cb) in cbs.iter_mut().enumerate() {
                let (p0, ct) = (pos0 + i * t, &toks[i * t..(i + 1) * t]);
                let mark = ar.mark();
                let [pre_a, post_a, comb_a, pre_f, post_f, comb_f] = &cb.hc;
                if let (Some(m), Some(eg)) = (l.engram, &w.eng) {
                    self.engram(&all[..base + i * t], p0, ct, m, eg, &cb.x)?;
                }
                self.mix(&cb.x, &w.hc_attn, pre_a, post_a, comb_a, &part, t)?;
                let a_in = ar.f32(t * c)?;
                let wp = if cb.have_pre { pre_f.fp() as *const f32 } else { std::ptr::null() };
                // SAFETY: T rows of 4 streams of C.
                ffi::check(unsafe { (self.k.hc_pre)(self.raw(), cb.x.fp(), wp, a_in.fp(), t as i64, c as i64) }, "hc_pre")?;
                let y = self.attention(s, l, w, &a_in, t, p0, &mut cb.sel, &mut cb.cand, tap)?;
                // SAFETY: T rows of the streams.
                ffi::check(unsafe { (self.k.hc_post)(self.raw(), y.fp(), cb.x.fp(), post_a.fp(), comb_a.fp(), cb.x2.fp(), t as i64, c as i64) }, "hc_post")?;
                self.mix(&cb.x2, &w.hc_ffn, pre_f, post_f, comb_f, &part, t)?;
                cb.have_pre = true;
                let f_in = ar.f32(t * c)?;
                // SAFETY: as above.
                ffi::check(unsafe { (self.k.hc_pre)(self.raw(), cb.x2.fp(), pre_a.fp(), f_in.fp(), t as i64, c as i64) }, "hc_pre")?;
                // (the layer's next call is this layer's again, but for the last chunk)
                self.store.lock().unwrap().hold = i + 1 < k;
                let tf = std::time::Instant::now();
                let z = self.ffn(l, w, &f_in, ct, tap);
                self.store.lock().unwrap().hold = false;
                let z = z?;
                self.times.lock().unwrap().ffn_s += tf.elapsed().as_secs_f64();
                // SAFETY: as above.
                ffi::check(unsafe { (self.k.hc_post)(self.raw(), z.fp(), cb.x2.fp(), post_f.fp(), comb_f.fp(), cb.x.fp(), t as i64, c as i64) }, "hc_post")?;
                ar.rewind(mark);
            }
        }
        self.times.lock().unwrap().layers_s += tl.elapsed().as_secs_f64();
        // the chunks' kernels done before the buffers kept for them are written again
        self.g.sync()?;
        s.toks.extend_from_slice(toks);
        s.last = Some(pos0 + (k - 1) * t);
        s.last_one = t == 1;
        s.pos += k * t;
        Ok(())
    }

    fn chunk(&self, s: &mut Sess, toks: &[u32], outs: std::ops::Range<usize>, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Vec<Vec<f32>>> {
        let (hp, ar) = (&self.hp, &self.arena);
        let (t, c, pos0) = (toks.len(), hp.n_embd, s.pos);
        ar.reset();
        // the streams: every one a copy of the token's embedding row
        let emb = self.embed_rows(toks)?;
        let x = ar.f32(t * 4 * c)?;
        let x2 = ar.f32(t * 4 * c)?;
        for h in 0..4 {
            x.copy_2d(h * c * 4, 4 * c * 4, &emb, 0, c * 4, c * 4, t)?;
        }
        self.tap(tap, "hc_init", None, &x)?;
        let small = |n: usize| ar.f32(t * n);
        let (pre_a, post_a, comb_a) = (small(4)?, small(4)?, small(16)?);
        let (pre_f, post_f, comb_f) = (small(4)?, small(4)?, small(16)?);
        // SAFETY: a constant.
        let part = ar.f32(t * unsafe { (self.k.hc_part)() } as usize)?;
        // the top-k of each index source and the candidate blocks, for the layers after it
        let mut sel: HashMap<usize, (DevBuf, usize)> = HashMap::new();
        let mut cand: Option<(DevBuf, usize)> = None;
        for l in &self.layers {
            if l.indexer {
                sel.insert(l.il, (ar.bytes(t * hp.idx_top_k * 4)?, 0));
            }
            if l.cand_source {
                cand = Some((ar.bytes(t * hp.cand_blocks * 4)?, 0));
            }
        }
        // the drafter's features [T][taps][C]: the streams' mean into its target layers
        let feats = match &self.draft {
            Some(dr) => Some(ar.f32(t * dr.taps.len() * c)?),
            None => None,
        };
        let mut have_pre = false;
        self.gpass(t, pos0);
        let tl = std::time::Instant::now();
        for l in &self.layers {
            let il = l.il;
            let w = &self.w[il];
            let mark = ar.mark();
            if let (Some(m), Some(eg)) = (l.engram, &w.eng) {
                self.engram(&s.toks, s.pos, toks, m, eg, &x)?;
                self.tap(tap, "engram_out", Some(il), &x)?;
                self.gmark(0, l);
            }
            if let (Some(dr), Some(fb)) = (&self.draft, &feats) {
                if let Some(j) = dr.taps.iter().position(|&x| x == il) {
                    let mean = ar.f32(t * c)?;
                    // SAFETY: T rows of 4 streams of C, T rows of C.
                    ffi::check(unsafe { (self.k.hc_mean)(self.raw(), x.fp(), mean.fp(), t as i64, c as i64) }, "hc_mean")?;
                    self.tap(tap, "layer_inp", Some(il), &mean)?;
                    let nt = dr.taps.len();
                    fb.copy_2d(j * c * 4, nt * c * 4, &mean, 0, c * 4, c * 4, t)?;
                }
            }
            let mut st = self.stage_timer();
            self.mix(&x, &w.hc_attn, &pre_a, &post_a, &comb_a, &part, t)?;
            let a_in = ar.f32(t * c)?;
            let wp = if have_pre { pre_f.fp() as *const f32 } else { std::ptr::null() };
            // SAFETY: T rows of 4 streams of C.
            ffi::check(unsafe { (self.k.hc_pre)(self.raw(), x.fp(), wp, a_in.fp(), t as i64, c as i64) }, "hc_pre")?;
            self.tap(tap, "hc_attn_pre", Some(il), &a_in)?;
            st.lap(0)?;
            self.gmark(1, l);
            let y = self.attention(s, l, w, &a_in, t, pos0, &mut sel, &mut cand, tap)?;
            // (attention's own laps timed it)
            st.restart();
            self.tap(tap, "attn_out", Some(il), &y)?;
            // SAFETY: T rows of the streams.
            ffi::check(unsafe { (self.k.hc_post)(self.raw(), y.fp(), x.fp(), post_a.fp(), comb_a.fp(), x2.fp(), t as i64, c as i64) }, "hc_post")?;
            self.tap(tap, "hc_attn_post", Some(il), &x2)?;
            self.mix(&x2, &w.hc_ffn, &pre_f, &post_f, &comb_f, &part, t)?;
            have_pre = true;
            let f_in = ar.f32(t * c)?;
            // SAFETY: as above.
            ffi::check(unsafe { (self.k.hc_pre)(self.raw(), x2.fp(), pre_a.fp(), f_in.fp(), t as i64, c as i64) }, "hc_pre")?;
            self.tap(tap, "hc_ffn_pre", Some(il), &f_in)?;
            st.lap(0)?;
            self.gmark(6, l);
            let tf = std::time::Instant::now();
            let z = self.ffn(l, w, &f_in, toks, tap)?;
            self.times.lock().unwrap().ffn_s += tf.elapsed().as_secs_f64();
            st.lap(5)?;
            self.tap(tap, "ffn_out", Some(il), &z)?;
            // SAFETY: as above.
            ffi::check(unsafe { (self.k.hc_post)(self.raw(), z.fp(), x2.fp(), post_f.fp(), comb_f.fp(), x.fp(), t as i64, c as i64) }, "hc_post")?;
            self.tap(tap, "l_out", Some(il), &x)?;
            ar.rewind(mark);
        }
        self.times.lock().unwrap().layers_s += tl.elapsed().as_secs_f64();
        // the head: the last layer's FFN pre-mix
        let h = ar.f32(t * c)?;
        // SAFETY: as above.
        ffi::check(unsafe { (self.k.hc_pre)(self.raw(), x.fp(), pre_f.fp(), h.fp(), t as i64, c as i64) }, "hc_pre")?;
        self.tap(tap, "hc_out", None, &h)?;
        self.rms(&h, Some(&self.out_norm), &h, t, c)?;
        self.tap(tap, "result_norm", None, &h)?;
        let mut rows = Vec::new();
        if !outs.is_empty() {
            let n = outs.len();
            let lg = ar.f32(n * hp.n_vocab)?;
            // SAFETY: rows outs of h, in bounds.
            self.mv(&self.output, 0, hp.n_vocab, unsafe { h.fp().add(outs.start * c) }, c, lg.fp(), hp.n_vocab, n)?;
            self.tap(tap, "result_output", None, &lg)?;
            let v = lg.to_f32()?;
            rows = v.chunks_exact(hp.n_vocab).map(<[f32]>::to_vec).collect();
        }
        if let (Some(dr), Some(fb)) = (&self.draft, &feats) {
            self.inject(dr, s, fb, t, pos0, tap)?;
        }
        s.toks.extend_from_slice(toks);
        s.last = Some(pos0);
        s.last_one = t == 1;
        s.pos += t;
        Ok(rows)
    }

    /// The tokens' embedding rows [T][C], in the arena
    fn embed_rows(&self, toks: &[u32]) -> Result<DevBuf> {
        let (t, c) = (toks.len(), self.hp.n_embd);
        let mut raw = Vec::with_capacity(t * self.embed_rb);
        for &x in toks {
            // a picture's position: row 0's (its own row is written over it: image_spans)
            let x = if crate::vision::is_image(x) { 0 } else { x as usize };
            if x >= self.hp.n_vocab {
                return Err(e(format!("token {x} past the vocabulary of {}", self.hp.n_vocab)));
            }
            raw.extend_from_slice(&self.embed[x * self.embed_rb..(x + 1) * self.embed_rb]);
        }
        let rb = self.arena.bytes(raw.len())?;
        rb.write(0, &raw)?;
        let emb = self.arena.f32(t * c)?;
        // SAFETY: T rows of the embedding's type into T rows of C floats.
        ffi::check(unsafe { (self.k.dequant)(self.raw(), self.embed_ty.code() as c_int, rb.ptr(), t as i64, c as i64, emb.ptr(), 0) }, "dequant")?;
        if toks.iter().any(|&x| crate::vision::is_image(x)) {
            self.image_spans(toks, &emb)?;
        }
        Ok(emb)
    }

    #[allow(clippy::too_many_arguments)]
    fn mix(&self, x: &DevBuf, hc: &Hc, pre: &DevBuf, post: &DevBuf, comb: &DevBuf, part: &DevBuf, t: usize) -> Result<()> {
        // SAFETY: T rows of the streams; the mixes' outputs T rows each.
        ffi::check(unsafe {
            (self.k.hc_mix)(self.raw(), x.fp(), hc.func.fp(), hc.scale.fp(), hc.base.fp(), pre.fp(), post.fp(), comb.fp(), part.fp(), t as i64, self.hp.n_embd as i64,
                            self.hp.eps, self.hp.hc_eps, self.hp.hc_iters as c_int)
        }, "hc_mix")
    }

    /// The Engram module `m` on the streams x (section 1.1)
    /// (`before`: the tokens before `toks`, at least the n-gram's; `pos`: the first of `toks`' positions)
    fn engram(&self, before: &[u32], pos: usize, toks: &[u32], m: usize, eg: &Eng, x: &DevBuf) -> Result<()> {
        let t1 = std::time::Instant::now();
        let (gm, table) = (self.hp.engram.as_ref().ok_or_else(|| e("no Engram constants"))?, self.table.as_ref().ok_or_else(|| e("no Engram table"))?);
        let (t, cols, c) = (toks.len(), gm.cols(), self.hp.n_embd);
        let mut ids = vec![0i32; t * cols];
        let mut hist: Vec<u32> = before[before.len().saturating_sub(gm.ngram)..].to_vec();
        for (i, &tok) in toks.iter().enumerate() {
            let prev = &hist[hist.len().saturating_sub(gm.ngram - 1)..];
            engram::hash(gm, m, Some(tok), pos + i, prev, &mut ids[i * cols..(i + 1) * cols]);
            hist.push(tok);
        }
        let mut raw = vec![0u8; ids.len() * table.row_bytes];
        let timed = engram_times();
        let tr = std::time::Instant::now();
        let slow = if timed { table.read_timed(&ids, &mut raw, std::time::Duration::from_micros(30))? } else { table.read(&ids, &mut raw).map(|_| (0, 0.0))? };
        let read_s = tr.elapsed().as_secs_f64();
        // a picture's position takes nothing from the Engram (model.py: its gate shut): its rows zero, so the gate adds
        // nothing (its n-grams are the pad already: a picture's id is a dead token)
        for (i, &tok) in toks.iter().enumerate() {
            if crate::vision::is_image(tok) {
                raw[i * cols * table.row_bytes..(i + 1) * cols * table.row_bytes].fill(0);
            }
        }
        let ar = &self.arena;
        let rb = ar.bytes(raw.len())?;
        rb.write(0, &raw)?;
        let rows = ar.f32(t * cols * gm.dim)?;
        // SAFETY: T cols rows of the table's type, gm.dim each.
        ffi::check(unsafe { (self.k.dequant)(self.raw(), table.ty as c_int, rb.ptr(), (t * cols) as i64, gm.dim as i64, rows.ptr(), 0) }, "dequant")?;
        let kv = self.mm(&eg.kv, &rows, t)?;
        // SAFETY: T rows of the streams and of (4 + 1) C.
        ffi::check(unsafe { (self.k.engram)(self.raw(), x.fp(), kv.fp(), eg.gate.fp(), t as i64, c as i64, self.hp.eps) }, "engram")?;
        let all = t1.elapsed().as_secs_f64();
        let mut tm = self.times.lock().unwrap();
        tm.engram_s += all;
        if timed {
            let mut u = ids.clone();
            u.sort_unstable();
            u.dedup();
            let x = &mut tm.engram_x[usize::from(t > 1)];
            for (k, v) in [1.0, ids.len() as f64, u.len() as f64, read_s, slow.0 as f64, slow.1, all - read_s].into_iter().enumerate() {
                x[k] += v;
            }
        }
        Ok(())
    }

    /// The compressor of a source layer: the pass's rows behind the unfinished block, its closed blocks into the rows
    fn compress(&self, s: &Sess, l: &Layer, cp: &Comp, a: &DevBuf, t: usize, pos0: usize) -> Result<()> {
        let (hp, ar) = (&self.hp, &self.arena);
        let (r, d, id) = (l.ratio, hp.head_dim, hp.idx_dim);
        // NS_DS41_COMP1=1: a one-row pass's products straight into the pending rows (no copies through a scratch block)
        if t == 1 && self.comp1_on(l) {
            return self.compress1(s, l, cp, a, pos0);
        }
        let skv = self.mm(&cp.kv, a, t)?;
        let ssc = match &cp.gate {
            Some(gm) => Some(self.mm(gm, a, t)?),
            None => None,
        };
        let np = pos0 % r;
        let (pk, ps) = s.pend.get(&l.il).ok_or_else(|| e("a compressor without its state"))?;
        let (kv, sc) = if np > 0 {
            let kv = ar.f32((np + t) * d)?;
            kv.copy_within(0, pk, 0, np * d * 4)?;
            kv.copy_within(np * d * 4, &skv, 0, t * d * 4)?;
            let sc = match &ssc {
                Some(x) => {
                    let sc = ar.f32((np + t) * d)?;
                    sc.copy_within(0, ps, 0, np * d * 4)?;
                    sc.copy_within(np * d * 4, x, 0, t * d * 4)?;
                    Some(sc)
                }
                None => None,
            };
            (kv, sc)
        } else {
            (skv, ssc)
        };
        if let Some((hk, hs)) = s.hist.get(&l.il) {
            hk.copy_within(0, &kv, 0, (np + t) * d * 4)?;
            if let Some(x) = &sc {
                hs.copy_within(0, x, 0, (np + t) * d * 4)?;
            }
        }
        let nb = (np + t) / r;
        let b0 = (pos0 - np) / r;
        if nb > 0 {
            let pooled = ar.f32(nb * d)?;
            let scp = sc.as_ref().map_or(std::ptr::null(), |x| x.fp() as *const f32);
            // SAFETY: nb blocks of r rows of d.
            ffi::check(unsafe { (self.k.comp_pool)(self.raw(), kv.fp(), scp, pooled.fp(), nb as i64, r as i64, d as i64) }, "comp_pool")?;
            self.rms(&pooled, Some(&cp.norm), &pooled, nb, d)?;
            let ik = self.mm(&cp.ik, &pooled, nb)?;
            self.rms(&ik, Some(&cp.ik_norm), &ik, nb, id)?;
            let rd = hp.rope_dims;
            self.rope(&ik, id, nb, 1, id, id - rd, b0 * r, r, r, false)?;
            self.rope(&pooled, d, nb, 1, d, d - rd, b0 * r, r, r, false)?;
            let rows = s.comp.get(&l.il).ok_or_else(|| e("a compressor without its rows"))?;
            let w = (d + id) * 4;
            rows.copy_2d(b0 * w, w, &pooled, 0, d * 4, d * 4, nb)?;
            rows.copy_2d(b0 * w + d * 4, w, &ik, 0, id * 4, id * 4, nb)?;
        }
        let rem = np + t - nb * r;
        if rem > 0 {
            let (pk, ps) = s.pend.get(&l.il).ok_or_else(|| e("a compressor without its state"))?;
            pk.copy_within(0, &kv, nb * r * d * 4, rem * d * 4)?;
            if let Some(x) = &sc {
                ps.copy_within(0, x, nb * r * d * 4, rem * d * 4)?;
            }
        }
        Ok(())
    }

    /// Whether a one-row pass's compressor of layer l runs as compress1 (NS_DS41_COMP1=1, a ratio past 1, products of d rows)
    fn comp1_on(&self, l: &Layer) -> bool {
        let d = self.hp.head_dim;
        l.ratio > 1 && comp1() && self.w[l.il].comp.as_ref().is_some_and(|cp| cp.kv.rows == d && cp.gate.as_ref().is_none_or(|g| g.rows == d))
    }

    /// compress() for a one-row pass (ratio > 1): kv and the gate made in place as the pending block's row np (pend holds
    /// r rows), and at the block's last row the block pooled from pend itself. The same values as compress()'s (the same
    /// products, the same pool of the same rows). No history copy: pend's rows before np are not written, so a rollback of
    /// this pass (to pos0: rows 0..np) finds them as they were (rollback_rows skips this layer's restore)
    fn compress1(&self, s: &Sess, l: &Layer, cp: &Comp, a: &DevBuf, pos0: usize) -> Result<()> {
        let (hp, ar) = (&self.hp, &self.arena);
        let (r, d, id) = (l.ratio, hp.head_dim, hp.idx_dim);
        let np = pos0 % r;
        let (pk, ps) = s.pend.get(&l.il).ok_or_else(|| e("a compressor without its state"))?;
        // SAFETY: row np of the r rows of d of each.
        let (ky, sy) = unsafe { (pk.fp().add(np * d), ps.fp().add(np * d)) };
        let others: Vec<(&Mat, usize, usize, *const f32, *mut f32)> = cp.gate.iter().map(|g| (g, 0, d, a.fp() as *const f32, sy)).collect();
        if !self.mv1_many(&cp.kv, &[(0, d, a.fp(), ky)], &others)? {
            self.mv(&cp.kv, 0, d, a.fp(), cp.kv.cols, ky, d, 1)?;
            if let Some(g) = &cp.gate {
                self.mv(g, 0, d, a.fp(), g.cols, sy, d, 1)?;
            }
        }
        // (no history: a rollback of this pass keeps pend's rows before np, which it did not write - rollback_rows)
        if np + 1 < r {
            return Ok(());
        }
        let b0 = (pos0 - np) / r;
        let pooled = ar.f32(d)?;
        let scp = if cp.gate.is_some() { ps.fp() as *const f32 } else { std::ptr::null() };
        // SAFETY: one block of r rows of d.
        ffi::check(unsafe { (self.k.comp_pool)(self.raw(), pk.fp(), scp, pooled.fp(), 1, r as i64, d as i64) }, "comp_pool")?;
        self.rms(&pooled, Some(&cp.norm), &pooled, 1, d)?;
        let ik = self.mm(&cp.ik, &pooled, 1)?;
        self.rms(&ik, Some(&cp.ik_norm), &ik, 1, id)?;
        let rd = hp.rope_dims;
        self.rope(&ik, id, 1, 1, id, id - rd, b0 * r, r, r, false)?;
        self.rope(&pooled, d, 1, 1, d, d - rd, b0 * r, r, r, false)?;
        let rows = s.comp.get(&l.il).ok_or_else(|| e("a compressor without its rows"))?;
        let w = (d + id) * 4;
        rows.copy_2d(b0 * w, w, &pooled, 0, d * 4, d * 4, 1)?;
        rows.copy_2d(b0 * w + d * 4, w, &ik, 0, id * 4, id * 4, 1)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, s: &Sess, l: &Layer, w: &Lw, a_in: &DevBuf, t: usize, pos0: usize, sel: &mut HashMap<usize, (DevBuf, usize)>,
                 cand: &mut Option<(DevBuf, usize)>, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let (hp, ar) = (&self.hp, &self.arena);
        let (c, h, d, rd, il) = (hp.n_embd, hp.n_head, hp.head_dim, hp.rope_dims, l.il);
        let a = ar.f32(t * c)?;
        let mut st = self.stage_timer();
        self.rms(a_in, Some(&w.attn_norm), &a, t, c)?;
        self.tap(tap, "attn_norm", Some(il), &a)?;
        let (qr, kv) = self.mm_pair(&w.q_a, &a, &w.kv, &a, t)?;
        let ring = &s.ring[il];
        let rp = &self.ropes[usize::from(l.ratio != 0)];
        // NS_DS41_QKV_SILO=1: the norms in one launch, the ropes and the window's copy in another (the same bits)
        let fused = self.silo.filter(|_| silo_decode() && qkv_silo() && t < 16 && rp.n_dims == rd && t <= ring_rows(self.chunk)).and_then(|sl| sl.qkv);
        let q = if let Some((norm, rope)) = fused {
            // SAFETY: T rows of q_lora and of d, in place.
            ffi::check(unsafe { norm(self.raw(), qr.fp(), w.q_a_norm.fp(), hp.q_lora as i64, kv.fp(), w.kv_norm.fp(), d as i64, t as i64, hp.eps) }, "qkv_norm")?;
            self.tap(tap, "qr_norm", Some(il), &qr)?;
            let q = self.mm(&w.q_b, &qr, t)?;
            // SAFETY: T rows of h heads of d, T rows of d, the ring of ring_rows rows of d.
            ffi::check(unsafe {
                rope(self.raw(), q.fp(), h as i64, kv.fp(), ring.fp(), ring_rows(self.chunk) as i64, t as i64, d as i64, rd as i64, pos0 as i64, rp.theta_scale,
                     rp.freq_scale, rp.ext_factor, rp.corr[0], rp.corr[1], rp.mscale)
            }, "qkv_rope")?;
            self.tap(tap, "q", Some(il), &q)?;
            self.tap(tap, "kv", Some(il), &kv)?;
            q
        } else {
            self.rms(&qr, Some(&w.q_a_norm), &qr, t, hp.q_lora)?;
            self.tap(tap, "qr_norm", Some(il), &qr)?;
            let q = self.mm(&w.q_b, &qr, t)?;
            self.rope(&q, h * d, t, h, d, d - rd, pos0, 1, l.ratio, false)?;
            self.tap(tap, "q", Some(il), &q)?;
            self.rms(&kv, Some(&w.kv_norm), &kv, t, d)?;
            self.rope(&kv, d, t, 1, d, d - rd, pos0, 1, l.ratio, false)?;
            self.tap(tap, "kv", Some(il), &kv)?;
            // SAFETY: T rows of d into the ring of ring_rows rows.
            ffi::check(unsafe { (self.k.window_put)(self.raw(), kv.fp(), ring.fp(), ring_rows(self.chunk) as i64, pos0 as i64, t as i64, d as i64) }, "window_put")?;
            q
        };
        st.lap(1)?;
        self.gmark(2, l);
        if let (true, Some(cp)) = (l.compressor, &w.comp) {
            self.compress(s, l, cp, &a, t, pos0)?;
            self.gmark(13, l);
        }
        let n = (pos0 + t).checked_div(l.ratio).unwrap_or(0);
        let rowsz = d + hp.idx_dim;
        if let (true, true, Some(ix), Some(src)) = (l.indexer, n > 0, &w.idx, l.kv_src) {
            let iq = self.mm(&ix.q_b, &qr, t)?;
            let (ih, id) = (hp.idx_heads, hp.idx_dim);
            self.rope(&iq, ih * id, t, ih, id, id - rd, pos0, 1, l.ratio, false)?;
            let iw = self.mm(&ix.proj, &a, t)?;
            // SAFETY: T rows of ih.
            ffi::check(unsafe { (self.k.scale)(self.raw(), iw.fp(), (t * ih) as i64, 1.0 / ((id * ih) as f32).sqrt()) }, "scale")?;
            self.gmark(14, l);
            let ld = n.next_multiple_of(8);
            let score = ar.f32(t * ld)?;
            let keys = s.comp.get(&src).ok_or_else(|| e("no compressed rows"))?;
            let (cp, nc) = match (l.use_cand, cand.as_ref()) {
                (true, Some((cb, nc))) => (cb.ptr() as *const i32, *nc),
                _ => (std::ptr::null(), 0),
            };
            // a few rows (a decode step, a draft's check) on the silo's scores when NS_DS41_IDX_SILO=1: the same bits, a warp a key
            let blk = if cp.is_null() { 1 } else { hp.cand_block as i64 };
            // SAFETY: arithmetic only.
            let fast = self.silo.filter(|_| silo_decode() && idx_silo()).and_then(|sl| sl.idx_score).filter(|f| unsafe { (f.0)(t as i64, ih as i64, id as i64, blk) } != 0);
            // SAFETY: T rows of ih heads of id; n keys of rows rowsz; the score [T][ld]; cand [T][nc] or null.
            ffi::check(unsafe {
                (fast.map_or(self.k.idx_score, |f| f.1))(self.raw(), iq.fp(), iw.fp(), keys.fp(), rowsz as i64, d as i64, score.fp(), t as i64, ih as i64, id as i64, n as i64,
                                   ld as i64, pos0 as i64, l.ratio as i64, cp, nc as i64, hp.cand_block as i64)
            }, "idx_score")?;
            self.gmark(15, l);
            self.tap(tap, "idx_score", Some(il), &score)?;
            let kk = n.min(hp.idx_top_k);
            let sb = sel.get_mut(&il).ok_or_else(|| e("no top-k buffer"))?;
            // SAFETY: T rows of n scores ld apart, kk places each.
            ffi::check(unsafe { (self.k.topk)(self.raw(), score.fp(), sb.0.ptr().cast(), t as i64, n as i64, ld as i64, kk as i64) }, "topk")?;
            sb.1 = kk;
            if l.cand_source {
                let blk = hp.cand_block;
                let nbld = n.div_ceil(blk);
                let bs = ar.f32(t * nbld)?;
                // SAFETY: T rows of nbld blocks.
                ffi::check(unsafe { (self.k.block_max)(self.raw(), score.fp(), bs.fp(), t as i64, n as i64, ld as i64, blk as i64, nbld as i64, pos0 as i64, l.ratio as i64) },
                           "block_max")?;
                let nc = nbld.min(hp.cand_blocks);
                let cb = cand.as_mut().ok_or_else(|| e("no candidate buffer"))?;
                // SAFETY: T rows of nbld, nc places each.
                ffi::check(unsafe { (self.k.topk)(self.raw(), bs.fp(), cb.0.ptr().cast(), t as i64, nbld as i64, nbld as i64, nc as i64) }, "topk")?;
                cb.1 = nc;
            }
        }
        st.lap(2)?;
        self.gmark(3, l);
        let out = ar.f32(t * h * d)?;
        let scale = 1.0 / (d as f32).sqrt();
        let (comp, cs, sp, kk, ratio) = match (n > 0, l.kv_src, l.topk_src) {
            (true, Some(src), Some(ts)) => {
                let (sb, kk) = sel.get(&ts).ok_or_else(|| e(format!("layer {il}: no top-k of layer {ts}")))?;
                let rows = s.comp.get(&src).ok_or_else(|| e("no compressed rows"))?;
                (rows.fp() as *const f32, rowsz, sb.ptr() as *const i32, *kk, l.ratio)
            }
            _ => (std::ptr::null(), 0, std::ptr::null(), 0, l.ratio.max(1)),
        };
        // a few rows (a decode step, a draft's check) on the silo's attention: the same bits, 512 threads a head
        let fast = self.silo.filter(|_| silo_decode()).filter(|sl| unsafe { (sl.attend_supported)(t as i64, h as i64, d as i64, hp.window as i64, kk as i64) } != 0);
        if fast.is_some() {
            self.times.lock().unwrap().attend1 += 1;
        }
        // NS_DS41_ATT_PAIR=1: the silo's attention two heads a block (attendx_k<2>: each key row read once for both)
        let pair = fast.filter(|_| att_pair() && h % 2 == 0).and_then(|sl| sl.attend_cfg);
        // NS_DS41_ATT_ROPE=1: the output's inverse rope in the attention's own launch
        let rp = &self.ropes[usize::from(l.ratio != 0)];
        let folded = fast.filter(|_| att_rope() && d == 512 && rp.n_dims == rd).and_then(|sl| sl.attend_rope);
        if let Some(ar) = folded {
            // (a draft's check of rows_hg4() rows or more, NS_DS41_ROWS_SILO: four heads a block, each key row read once for four)
            let hg = if t >= rows_hg4() && rows_silo() && h % 4 == 0 && hp.window + kk <= 1024 { 4 } else if pair.is_some() { 2 } else { 1 };
            // SAFETY: as below.
            ffi::check(unsafe {
                ar(self.raw(), hg, q.fp(), ring.fp(), ring_rows(self.chunk) as i64, comp, cs as i64, sp, kk as i64, w.sinks.fp(), out.fp(), t as i64, h as i64, d as i64,
                   pos0 as i64, hp.window as i64, ratio as i64, scale, rd as i64, rp.theta_scale, rp.freq_scale, rp.ext_factor, rp.corr[0], rp.corr[1], rp.mscale)
            }, "attend")?;
        } else if let Some(acfg) = pair {
            // SAFETY: as below.
            ffi::check(unsafe {
                acfg(self.raw(), 2, q.fp(), ring.fp(), ring_rows(self.chunk) as i64, comp, cs as i64, sp, kk as i64, w.sinks.fp(), out.fp(), t as i64, h as i64, d as i64,
                     pos0 as i64, hp.window as i64, ratio as i64, scale)
            }, "attend")?;
        } else {
            // SAFETY: q [T][h][d], the ring, the rows and their top-k as checked above.
            ffi::check(unsafe {
                (fast.map_or(self.k.attend, |sl| sl.attend))(self.raw(), q.fp(), ring.fp(), ring_rows(self.chunk) as i64, comp, cs as i64, sp, kk as i64, w.sinks.fp(), out.fp(), t as i64,
                                                             h as i64, d as i64, pos0 as i64, hp.window as i64, ratio as i64, scale)
            }, "attend")?;
        }
        // (folded: the output already rotated - tapped under its own name, so attn_raw / attn_comp keep their meaning)
        let tn = match (folded.is_some(), l.ratio == 0) {
            (false, true) => "attn_raw",
            (false, false) => "attn_comp",
            (true, true) => "attn_raw_roped",
            (true, false) => "attn_comp_roped",
        };
        self.tap(tap, tn, Some(il), &out)?;
        if folded.is_none() {
            self.rope(&out, h * d, t, h, d, d - rd, pos0, 1, l.ratio, true)?;
        }
        st.lap(3)?;
        self.gmark(4, l);
        // the output in groups: heads 8g..8g+8 through rows g of o_a
        let (og, ol) = (hp.o_groups, hp.o_lora);
        let gw = h * d / og;
        let oa = ar.f32(t * og * ol)?;
        // SAFETY: as below.
        let groups: Vec<(usize, usize, *const f32, *mut f32)> = (0..og).map(|gi| (gi * ol, ol, unsafe { out.fp().add(gi * gw) } as *const f32, unsafe { oa.fp().add(gi * ol) })).collect();
        let one = t == 1 && self.mv1_many(&w.o_a, &groups, &[])?;
        // (a draft's check: the groups in one launch of the silo's few-row products)
        let few: Vec<(&Mat, usize, usize, *const f32, usize, *mut f32, usize)> = groups.iter().map(|&(r0, n, x, y)| (&w.o_a, r0, n, x, h * d, y, og * ol)).collect();
        let one = one || (t > 1 && self.mvn_many(t, &few)?);
        for gi in (0..og).filter(|_| !one) {
            // SAFETY: group gi's columns of out, its rows of oa.
            self.mv(&w.o_a, gi * ol, ol, unsafe { out.fp().add(gi * gw) }, h * d, unsafe { oa.fp().add(gi * ol) }, og * ol, t)?;
        }
        self.tap(tap, "attn_wo_a", Some(il), &oa)?;
        let y = self.mm(&w.o_b, &oa, t)?;
        st.lap(4)?;
        self.gmark(5, l);
        Ok(y)
    }

    /// `bytes` into `sb` through the next pinned buffer of the ring (its last copy waited for first: long done, four
    /// calls back), the copy on the stream, the host going on
    /// NS_DS41_SMALL_PINNED=2: `bytes` in the next pinned buffer of the ring, the card reading them there (no copy for the
    /// copy engine to queue behind the store's uploads); the buffer's last reader's ticket is set after the FFN's add
    fn small_view(&self, bytes: &[u8]) -> Result<DevBuf> {
        let mut r = self.small.lock().unwrap();
        let i = r.0 % RING;
        r.0 += 1;
        if r.1.len() <= i {
            r.1.push((HostBuf::new(&self.g, bytes.len().max(1 << 16))?, None));
        }
        if let Some(t) = r.1[i].1.take() {
            self.g.wait_ticket(t)?;
        }
        if r.1[i].0.len < bytes.len() {
            r.1[i].0 = HostBuf::new(&self.g, bytes.len().next_power_of_two())?;
        }
        let hb = &mut r.1[i].0;
        hb.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        hb.device_view(0, bytes.len())
    }

    /// A stamp on the card's stream (NS_DS41_GPU_TIMES)
    fn stamp(&self) -> Option<i64> {
        let a = nextcuda_core::api().ok()?;
        let mut t = 0i64;
        // SAFETY: an event on this GPU's stream.
        (unsafe { (a.stamp)(self.g.raw(), &mut t) } == 0).then_some(t)
    }

    /// NS_DS41_GPU_TIMES: a pass begins; every 16th one-row pass is sampled
    fn gpass(&self, t: usize, pos0: usize) {
        if !gpu_times() {
            return;
        }
        let mut g = self.gm.lock().unwrap();
        g.marks.clear();
        g.prev = None;
        g.on = t == 1 && {
            g.passes += 1;
            (g.passes - 1).is_multiple_of(16)
        };
        g.long = usize::from(pos0 >= 4096);
        g.base = Some(std::time::Instant::now());
    }

    /// NS_DS41_GPU_TIMES: piece `p` of layer l queued (a sampled pass only)
    fn gmark(&self, p: usize, l: &Layer) {
        if !gpu_times() {
            return;
        }
        let mut g = self.gm.lock().unwrap();
        let Some(base) = g.base.filter(|_| g.on) else { return };
        if let Some(tk) = self.stamp() {
            g.marks.push((p, gclass(l), tk, base.elapsed().as_secs_f64()));
        }
    }

    /// NS_DS41_GPU_TIMES: the readback (after the routers' mark) just returned: the card is done with every mark. Its
    /// time on the CPU's clock is now (the readback's copy and wake-up counted in the routers'): each mark's, now less the
    /// card's time from it to the routers' mark
    fn gsettle(&self, l: &Layer) {
        if !gpu_times() {
            return;
        }
        let mut g = self.gm.lock().unwrap();
        let Some(base) = g.base.filter(|_| g.on) else { return };
        let now = base.elapsed().as_secs_f64();
        let marks = std::mem::take(&mut g.marks);
        let Some(&(7, _, anchor, wait0)) = marks.last() else { return };
        let Ok(a) = nextcuda_core::api() else { return };
        let long = g.long;
        let mut acc = self.gdec.lock().unwrap();
        for &(p, cl, tk, cpu) in &marks {
            let mut ns = 0f64;
            if tk != anchor {
                // SAFETY: two stamps of this GPU's stream, both done.
                unsafe { (a.elapsed)(self.g.raw(), tk, anchor, &mut ns) };
            }
            let gd = now - ns * 1e-9;
            if let Some((pg, pc)) = g.prev {
                let lag = gd - cpu;
                let exposed = (gd.min(now) - pg.max(wait0)).max(0.0);
                let e = &mut acc[gdec_at(p, cl, long)];
                for (k, v) in [1.0, gd - pg, cpu - pc, exposed, lag, f64::from(u8::from(lag < 30e-6))].into_iter().enumerate() {
                    e[k] += v;
                }
            }
            g.prev = Some((gd, cpu));
        }
        let e = &mut acc[gdec_at(8, gclass(l), long)];
        e[0] += 1.0;
        e[2] += now - wait0;
        e[3] += now - wait0;
    }

    /// The stamps queued so far into Times::gpu_s (after a sync: they are done)
    fn settle_stamps(&self) {
        let v = std::mem::take(&mut *self.gstamps.lock().unwrap());
        let dv = std::mem::take(&mut *self.dstamps.lock().unwrap());
        let Ok(a) = nextcuda_core::api() else { return };
        let mut tm = self.times.lock().unwrap();
        for (b, k, t0, t1) in dv {
            let mut ns = 0f64;
            // SAFETY: two tickets of this GPU's stream.
            unsafe { (a.elapsed)(self.g.raw(), t0, t1, &mut ns) };
            tm.dec[b][3 + k] += ns * 1e-9;
        }
        for (k, t0, t1) in v {
            let mut ns = 0f64;
            // SAFETY: two tickets of this GPU's stream.
            unsafe { (a.elapsed)(self.g.raw(), t0, t1, &mut ns) };
            tm.gpu_s[k] += ns * 1e-9;
        }
    }

    fn write_small(&self, sb: &DevBuf, bytes: &[u8]) -> Result<()> {
        let mut r = self.small.lock().unwrap();
        let i = r.0 % RING;
        r.0 += 1;
        if r.1.len() <= i {
            r.1.push((HostBuf::new(&self.g, bytes.len().max(1 << 16))?, None));
        }
        if let Some(t) = r.1[i].1.take() {
            self.g.wait_ticket(t)?;
        }
        if r.1[i].0.len < bytes.len() {
            r.1[i].0 = HostBuf::new(&self.g, bytes.len().next_power_of_two())?;
        }
        let (hb, tk) = &mut r.1[i];
        hb.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        sb.write_pinned(0, hb, bytes.len())?;
        *tk = self.g.ticket()?;
        Ok(())
    }

    fn ffn(&self, l: &Layer, w: &Lw, f_in: &DevBuf, toks: &[u32], tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let t = toks.len();
        let (hp, ar) = (&self.hp, &self.arena);
        let (c, ff, kx, il) = (hp.n_embd, hp.ffn_expert, hp.n_used, l.il);
        // what the host reads in one copy: the FFN's input (the host's experts take it), the router's logits, and in a
        // decode step the next layer's router's on this input (its guess of that layer's experts, read meanwhile)
        let ne = hp.n_expert;
        let wn = self.w.get(il + 1).filter(|_| self.hx.prefetch && t < SCAN_ROWS && il + 1 < hp.n_layer);
        let back = ar.f32(t * c + t * ne * (1 + usize::from(wn.is_some())))?;
        let fx = back.view(0, t * c * 4)?;
        self.rms(f_in, Some(&w.ffn_norm), &fx, t, c)?;
        self.tap(tap, "ffn_norm", Some(il), &fx)?;
        let lg = back.view(t * c * 4, t * ne * 4)?;
        let gx = match wn {
            Some(wn) => {
                let gx = ar.f32(t * c)?;
                self.rms(f_in, Some(&wn.ffn_norm), &gx, t, c)?;
                Some(gx)
            }
            None => None,
        };
        // (a decode step: both routers in one launch of the silo's, the same bits)
        // SAFETY: the last t rows of ne in `back`.
        let gl = unsafe { back.fp().add(t * c + t * ne) };
        let both = match (wn, &gx) {
            (Some(wn), Some(gx)) if t == 1 => self.mv1_many(&w.gate_inp, &[(0, ne, fx.fp(), lg.fp())], &[(&wn.gate_inp, 0, ne, gx.fp(), gl)])?,
            // (a draft's check: both routers in one launch of the silo's few-row products)
            (Some(wn), Some(gx)) => self.mvn_many(t, &[(&w.gate_inp, 0, ne, fx.fp(), c, lg.fp(), ne), (&wn.gate_inp, 0, ne, gx.fp(), c, gl, ne)])?,
            _ => false,
        };
        if !both {
            self.mv(&w.gate_inp, 0, ne, fx.fp(), c, lg.fp(), ne, t)?;
        }
        self.tap(tap, "ffn_moe_logits", Some(il), &lg)?;
        if let (false, Some(wn), Some(gx)) = (both, wn, &gx) {
            self.mv(&wn.gate_inp, 0, ne, gx.fp(), c, gl, ne, t)?;
        }
        self.gmark(7, l);
        let tw = std::time::Instant::now();
        let c0 = if t == 1 { thread_cpu_s() } else { 0.0 };
        let all = if t == 1 { self.read_back(&back, il)? } else { back.to_f32()? };
        if t == 1 {
            let mut tm = self.times.lock().unwrap();
            tm.rb[0] += 1.0;
            tm.rb[1] += tw.elapsed().as_secs_f64();
            tm.rb[2] += thread_cpu_s() - c0;
        }
        if t == 1 && cpu::early_wake() {
            cpu::wake_early(&self.pool);
        }
        self.gsettle(l);
        let dt = decode_times() && t == 1;
        if dt {
            // (the wait just now: the card's work since the last one-row call's experts were queued)
            let prev = self.dlast.lock().unwrap().take();
            if let (Some(b), true) = (prev, il > 0) {
                self.times.lock().unwrap().dec[b][1] += tw.elapsed().as_secs_f64();
            }
        }
        if gpu_times() || dt {
            self.settle_stamps();
        }
        let (x, rest) = all.split_at(t * c);
        let (logits, gl) = rest.split_at(t * ne);
        let guess = wn.map(|wn| route_ids(gl, &wn.bias, ne, kx));
        self.times.lock().unwrap().card_s += tw.elapsed().as_secs_f64();
        let (ids, wts) = match self.vision.as_ref().and_then(|v| v.bias_vl[il].as_ref()).filter(|_| toks.iter().any(|&x| crate::vision::is_image(x))) {
            // a picture's positions route by the layer's image bias (model.py: bias_vl), each row apart
            Some(bvl) => {
                let (mut ids, mut wts) = (Vec::with_capacity(t * kx), Vec::with_capacity(t * kx));
                for (r, &tok) in toks.iter().enumerate() {
                    let b = if crate::vision::is_image(tok) { bvl } else { &w.bias };
                    let (i, x) = route(&logits[r * ne..(r + 1) * ne], b, ne, kx, hp.expert_scale);
                    ids.extend(i);
                    wts.extend(x);
                }
                (ids, wts)
            }
            None => route(logits, &w.bias, ne, kx, hp.expert_scale),
        };
        let mut uniq: Vec<usize> = ids.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let at: HashMap<usize, usize> = uniq.iter().enumerate().map(|(i, &x)| (x, i)).collect();
        let mut uses = vec![0usize; uniq.len()];
        ids.iter().for_each(|x| uses[at[x]] += 1);
        let host: Vec<bool> = uses.iter().map(|&n| self.hx.on && n <= self.hx.rows).collect();
        let t1 = std::time::Instant::now();
        let (places, ticket, tks) = {
            let mut st = self.store.lock().unwrap();
            let r = st.place(il, &uniq, &host, self.hx.upload, t == 1, t >= SCAN_ROWS, t >= SCAN_ROWS.max(ahead_rows()))?;
            let tks = st.tickets.clone();
            if let Some(tr) = place_trace() {
                let pass = self.times.lock().unwrap().passes;
                let mut b = Vec::with_capacity(uniq.len() * 12);
                for (i, &x) in uniq.iter().enumerate() {
                    b.extend((pass as u32).to_le_bytes());
                    b.extend((t as u16).to_le_bytes());
                    b.extend([il as u8, st.kinds[i], u8::from(t >= SCAN_ROWS), u8::from(host[i])]);
                    b.extend((x as u16).to_le_bytes());
                    b.extend((uses[i] as u16).to_le_bytes());
                }
                use std::io::Write;
                let _ = tr.lock().unwrap().write_all(&b);
            }
            (r.0, r.1, tks)
        };
        if let Some(g) = guess {
            self.store.lock().unwrap().prefetch(il + 1, &g)?;
        }
        let tp = std::time::Instant::now();
        self.times.lock().unwrap().place_s += tp.duration_since(t1).as_secs_f64();
        let n = t * kx;
        // the card's entries first, then the host's: entry i's row of the experts' outputs
        let (mut card, on_host): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| matches!(places[at[&ids[i]]], Where::Card(_)));
        // the card's entries of an expert together, in tiles of up to 8 that read its weights once (NS_DS41_GROUP: those
        // on the card already first, then the ones copied now, in their copies' order)
        let gsize = if self.hx.q8 && (t >= SCAN_ROWS || (t > 1 && rows_group())) { group_size() } else { 0 };
        let copied = |i: usize| gsize > 0 && tks[at[&ids[i]]].is_some();
        card.sort_by_key(|&i| (copied(i), ids[i]));
        let mut tiles: Vec<[i32; 2]> = Vec::new();
        for (j, &i) in card.iter().enumerate() {
            match tiles.last_mut() {
                Some(tl) if ids[card[tl[0] as usize]] == ids[i] && tl[1] < 8 => tl[1] += 1,
                _ => tiles.push([j as i32, 1]),
            }
        }
        let tmax = tiles.iter().map(|tl| tl[1]).max().unwrap_or(1) as i64;
        // NS_DS41_GROUP=N: the tiles in groups, each its tiles, its entries and the ticket its products wait for: those on
        // the card first (no wait), then every N experts copied (their last copy's ticket); each tile's first entry then
        // counted from its group's
        let mut groups: Vec<(usize, usize, usize, usize, Option<i64>)> = Vec::new();
        if gsize > 0 {
            let mut experts = 0;
            for (k, tl) in tiles.iter().enumerate() {
                let i = card[tl[0] as usize];
                let tk = tks[at[&ids[i]]];
                let new_expert = k == 0 || ids[card[tiles[k - 1][0] as usize]] != ids[i];
                let start = match groups.last() {
                    None => true,
                    Some(g) => g.4.is_none() != tk.is_none() || (tk.is_some() && new_expert && experts == gsize),
                };
                if start {
                    groups.push((k, k, tl[0] as usize, tl[0] as usize, tk));
                    experts = 0;
                }
                if new_expert && tk.is_some() {
                    experts += 1;
                }
                let g = groups.last_mut().expect("a group");
                g.1 = k + 1;
                g.3 = (tl[0] + tl[1]) as usize;
                if tk.is_some() {
                    g.4 = tk;
                }
            }
            for g in &groups {
                for tl in &mut tiles[g.0..g.1] {
                    tl[0] -= g.2 as i32;
                }
            }
        }
        let mut row_of = vec![0i32; n];
        for (r, &i) in card.iter().chain(&on_host).enumerate() {
            row_of[i] = r as i32;
        }
        let nc = card.len();
        let db_ = if dt { Some(dec_bucket(on_host.len(), tks.iter().zip(&places).filter(|(t, p)| t.is_some() && matches!(p, Where::Card(_))).count())) } else { None };
        // the small arrays in one copy: the card's entries' matrices, their rows of x; every entry's row of the outputs
        // and its weight; the ids as floats (llama.cpp's ffn_moe_topk, its int32 ids: to_check.py converts the reference's)
        let mut small: Vec<u8> = Vec::with_capacity(3 * nc * 8 + nc * 4 + 3 * n * 4);
        for k in 0..3 {
            for &i in &card {
                let Where::Card(p) = places[at[&ids[i]]] else { unreachable!() };
                small.extend([p.gate, p.up, p.down][k].to_le_bytes());
            }
        }
        card.iter().for_each(|&i| small.extend(((i / kx) as i32).to_le_bytes()));
        tiles.iter().flatten().for_each(|v| small.extend(v.to_le_bytes()));
        row_of.iter().for_each(|r| small.extend(r.to_le_bytes()));
        wts.iter().for_each(|w| small.extend(w.to_le_bytes()));
        ids.iter().for_each(|&x| small.extend((x as f32).to_le_bytes()));
        // (prompt passes only, as the other modes: a decode step's small reads across the bus cost its products more
        // than the copy's wait, which is short there; decode steps keep the plain copy)
        let zc = small_mode() == 2 && t >= SCAN_ROWS;
        let ts = std::time::Instant::now();
        let sb = if zc { self.small_view(&small)? } else { ar.bytes(small.len())? };
        if zc {
            // (nothing to copy)
        } else if small_mode() == 1 && t >= SCAN_ROWS {
            self.write_small(&sb, &small)?;
        } else {
            // (the driver stages a pageable source and the call waits for the card's queue: for a prompt pass, behind
            // the store's copies to the card, before the host starts its experts)
            sb.write_async(0, &small)?;
        }
        let tq = std::time::Instant::now();
        let (o_x, o_t) = (3 * nc * 8, 3 * nc * 8 + nc * 4);
        let o_r = o_t + tiles.len() * 8;
        let (rb, wb, ti) = (sb.view(o_r, n * 4)?, sb.view(o_r + n * 4, n * 4)?, sb.view(o_r + 2 * n * 4, n * 4)?);
        self.tap(tap, "ffn_moe_topk", Some(il), &ti)?;
        let db = ar.f32(n * c)?;
        // NS_DS41_SHARED_FIRST: the shared expert queued before the card's experts (it needs no copy: it runs while they come)
        let early = if shared_first() && t >= SCAN_ROWS { Some(self.shared(w, &fx, t, il)?) } else { None };
        if nc > 0 {
            let (pb, xb, tb) = (sb.view(0, o_x)?, sb.view(o_x, nc * 4)?, sb.view(o_t, tiles.len() * 8)?);
            let (gb, ub, hb) = (ar.f32(nc * ff)?, ar.f32(nc * ff)?, ar.f32(nc * ff)?);
            let pp = |k: usize| unsafe { (pb.ptr() as *const u8).add(k * nc * 8) as *const c_void };
            let gt = gpu_times() && t >= SCAN_ROWS;
            let s0 = if gt || db_.is_some() { self.stamp() } else { None };
            if let (Some(tk), true) = (ticket, groups.is_empty()) {
                self.g.await_ticket(tk)?;
            }
            let s1 = if gt || db_.is_some() { self.stamp() } else { None };
            if let (Some(b), Some(a), Some(c)) = (db_, s0, s1) {
                self.dstamps.lock().unwrap().push((b, 0, a, c));
            }
            if let (Some(a), Some(b)) = (s0, s1) {
                self.gstamps.lock().unwrap().push((0, a, b));
            }
            if !groups.is_empty() {
                self.q8_groups(l, &fx, t, &pp, &xb, (&tb, tmax), nc, &db, &groups)?;
            } else if self.hx.q8 {
                self.q8_experts(l, &fx, t, &pp, &xb, (&tb, tiles.len(), tmax), nc, &db)?;
            } else {
            // SAFETY: nc entries: the pointers on the card, x rows of fx, outputs nc rows (the first of db).
            unsafe {
                ffi::check((self.k.mv_ptrs)(self.raw(), l.gate_ty.code() as c_int, pp(0), xb.ptr().cast(), fx.fp(), gb.fp(), ff as i64, c as i64, nc as i64), "mv_ptrs")?;
                ffi::check((self.k.mv_ptrs)(self.raw(), l.gate_ty.code() as c_int, pp(1), xb.ptr().cast(), fx.fp(), ub.fp(), ff as i64, c as i64, nc as i64), "mv_ptrs")?;
                ffi::check((self.k.swiglu)(self.raw(), gb.fp(), ub.fp(), hb.fp(), (nc * ff) as i64, hp.clamp[il]), "swiglu")?;
                ffi::check((self.k.mv_ptrs)(self.raw(), l.down_ty.code() as c_int, pp(2), std::ptr::null(), hb.fp(), db.fp(), c as i64, ff as i64, nc as i64), "mv_ptrs")?;
            }
            }
        }
        self.gmark(9, l);
        let s2 = if gpu_times() && t >= SCAN_ROWS { self.stamp() } else { None };
        let d2 = if db_.is_some() && nc > 0 { self.stamp() } else { None };
        // the shared expert queued behind them
        let sh = match early {
            Some(sh) => sh,
            None => self.shared(w, &fx, t, il)?,
        };
        self.gmark(10, l);
        if let Some(b) = db_ {
            let d3 = self.stamp();
            let mut g = self.dstamps.lock().unwrap();
            // (the products: from the uploads' wait passed, the last stamp before d2, to d2)
            if let (Some(d2), Some(&(gb, 0, _, d1))) = (d2, g.last()) {
                if gb == b {
                    g.push((b, 1, d1, d2));
                }
            }
            if let (Some(a), Some(c)) = (d2, d3) {
                g.push((b, 2, a, c));
            }
            self.times.lock().unwrap().dec[b][0] += 1.0;
        }
        if let Some(a) = s2 {
            if let Some(b) = self.stamp() {
                let mut g = self.gstamps.lock().unwrap();
                // (the products' interval from the ticket's wait passed: the last stamp queued before s2)
                if let Some(&(0, _, s1)) = g.last() {
                    g.push((1, s1, a));
                }
                g.push((2, a, b));
            }
        }
        {
            let te = std::time::Instant::now();
            let mut tm = self.times.lock().unwrap();
            tm.ex_s[0] += ts.duration_since(tp).as_secs_f64();
            tm.ex_s[1] += tq.duration_since(ts).as_secs_f64();
            tm.ex_s[2] += te.duration_since(tq).as_secs_f64();
        }
        // the host's entries while the card works: one read of an expert for every row that takes it
        if !on_host.is_empty() {
            let th = std::time::Instant::now();
            let mut jobs: Vec<(usize, cpu::Job)> = on_host.iter().map(|&i| {
                let Where::Host([g, u, d]) = places[at[&ids[i]]] else { unreachable!() };
                (i, cpu::Job { gate: g, up: u, down: d, weight: 1.0, row: i / kx })
            }).collect();
            // (NS_DS41_HOST_INLINE, one row: each expert once, so no uses to bring together; on_host's order kept)
            let inline = t == 1 && cpu::host_inline();
            if !inline {
                jobs.sort_by_key(|(_, j)| (j.gate as usize, j.row));
            }
            let js: Vec<cpu::Job> = jobs.iter().map(|j| j.1).collect();
            let lay = cpu::Layout { d: c, n_ff: ff, gu: l.gate_ty.code() as i32, down: l.down_ty.code() as i32, clamp: hp.clamp[il] };
            let mut y = vec![0f32; js.len() * c];
            // SAFETY: whole experts in page-locked RAM slots the store keeps until its next call.
            unsafe { cpu::expert_rows(&self.pool, &js, &lay, x, &mut y) };
            let tr = std::time::Instant::now();
            // into db's rows after the card's, in the order of on_host
            let ordered = if inline {
                y
            } else {
                let mut ordered = vec![0f32; on_host.len() * c];
                let slot: HashMap<usize, usize> = on_host.iter().enumerate().map(|(r, &i)| (i, r)).collect();
                for (k, (i, _)) in jobs.iter().enumerate() {
                    ordered[slot[i] * c..][..c].copy_from_slice(&y[k * c..][..c]);
                }
                ordered
            };
            if t == 1 && cpu::piece_times() {
                cpu::piece(4, tr);
            }
            let tt = std::time::Instant::now();
            db.write(nc * c * 4, draft::bytes_of(&ordered))?;
            let mut tm = self.times.lock().unwrap();
            tm.tail_s += tt.elapsed().as_secs_f64();
            tm.host_s += tt.duration_since(th).as_secs_f64();
            if let Some(b) = db_ {
                tm.dec[b][2] += tt.duration_since(th).as_secs_f64();
            }
        }
        self.gmark(11, l);
        if let Some(b) = db_ {
            *self.dlast.lock().unwrap() = Some(b);
        }
        self.times.lock().unwrap().experts_s += t1.elapsed().as_secs_f64();
        let moe = ar.f32(t * c)?;
        // SAFETY: T rows of kx entries, each a row of db.
        ffi::check(unsafe { (self.k.combine_at)(self.raw(), db.fp(), rb.ptr().cast(), wb.fp(), moe.fp(), t as i64, kx as i64, c as i64) }, "combine_at")?;
        self.tap(tap, "ffn_moe_out", Some(il), &moe)?;
        self.tap(tap, "ffn_shexp", Some(il), &sh)?;
        // SAFETY: T rows of C.
        ffi::check(unsafe { (self.k.add)(self.raw(), moe.fp(), sh.fp(), (t * c) as i64) }, "add")?;
        self.gmark(12, l);
        if zc {
            // (the small arrays' last reader queued: the ring's buffer is free again after this)
            let mut r = self.small.lock().unwrap();
            let i = (r.0 + RING - 1) % RING;
            r.1[i].1 = self.g.ticket()?;
        }
        Ok(moe)
    }
}

/// NS_DS41_STAGE_TIMES: the wall time between laps, the card waited for at each, into Times::stage_s
pub(crate) struct StageTimer<'a> {
    m: Option<&'a Model<'a>>,
    t: std::time::Instant,
}

impl StageTimer<'_> {
    fn restart(&mut self) {
        self.t = std::time::Instant::now();
    }

    fn lap(&mut self, i: usize) -> Result<()> {
        if let Some(m) = self.m {
            m.g.sync()?;
            m.times.lock().unwrap().stage_s[i] += self.t.elapsed().as_secs_f64();
            self.t = std::time::Instant::now();
        }
        Ok(())
    }
}

impl<'a> Model<'a> {
    fn stage_timer(&'a self) -> StageTimer<'a> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("NS_DS41_STAGE_TIMES").as_deref() == Ok("1"));
        StageTimer { m: on.then_some(self), t: std::time::Instant::now() }
    }
}

impl Model<'_> {
    /// The card's nc routed entries as the host multiplies them (cpu::expert_rows): fx's rows as int8 (`xb` the row of
    /// each entry), gate and up, the middle, its int8, down into db's first nc rows
    #[allow(clippy::too_many_arguments)]
    /// The shared expert on `fx`'s `t` rows
    fn shared(&self, w: &Lw, fx: &DevBuf, t: usize, il: usize) -> Result<DevBuf> {
        let ff = self.hp.ffn_expert;
        let (sg, su) = self.mm_pair(&w.sh_gate, fx, &w.sh_up, fx, t)?;
        // SAFETY: T rows of ff.
        ffi::check(unsafe { (self.k.swiglu)(self.raw(), sg.fp(), su.fp(), sg.fp(), (t * ff) as i64, self.hp.clamp_shared[il]) }, "swiglu")?;
        self.mm(&w.sh_down, &sg, t)
    }

    /// As q8_experts, a group of tiles at a time, each after its copies' ticket (NS_DS41_GROUP): the groups' tiles count
    /// their entries from the group's first, so each group's products see their own pointers, rows and outputs
    #[allow(clippy::too_many_arguments)]
    fn q8_groups(&self, l: &Layer, fx: &DevBuf, t: usize, pp: &dyn Fn(usize) -> *const c_void, xb: &DevBuf, tiles: (&DevBuf, i64), nc: usize, db: &DevBuf,
                 groups: &[(usize, usize, usize, usize, Option<i64>)]) -> Result<()> {
        let (tb, tmax) = (tiles.0.ptr() as *const i32, tiles.1);
        let (hp, ar) = (&self.hp, &self.arena);
        let (c, ff) = (hp.n_embd, hp.ffn_expert);
        let (nq, nf) = (c.next_multiple_of(512), ff.next_multiple_of(512));
        let (qx, dx) = (ar.bytes(2 * t * nq)?, ar.f32(2 * t * nq / 256)?);
        let (gb, ub, hb) = (ar.f32(nc * ff)?, ar.f32(nc * ff)?, ar.f32(nc * ff)?);
        let (qh, dh) = (ar.bytes(2 * nc * nf)?, ar.f32(2 * nc * nf / 256)?);
        let raw = self.raw();
        let (gu, dn) = (l.gate_ty.code() as c_int, l.down_ty.code() as c_int);
        // SAFETY: the buffers above, of the sizes the kernels take; each group's entries e0..e1 within nc, its tiles
        // within the tile array; the entries' matrices on the card once the group's ticket is passed.
        unsafe {
            ffi::check((self.k.q8_act)(raw, fx.fp(), c as i64, t as i64, c as i64, cpu::LOSS, qx.ptr(), dx.fp()), "q8_act")?;
            for &(t0, t1, e0, e1, tk) in groups {
                if let Some(tk) = tk {
                    self.g.await_ticket(tk)?;
                }
                let (ng, nt) = (e1 - e0, (t1 - t0) as i64);
                let p = |k: usize| (pp(k) as *const u64).add(e0) as *const c_void;
                let tg = tb.add(2 * t0);
                let xg = (xb.ptr() as *const i32).add(e0);
                let (g, u, h) = (gb.fp().add(e0 * ff), ub.fp().add(e0 * ff), hb.fp().add(e0 * ff));
                let (q, d) = ((qh.ptr() as *mut i8).add(2 * e0 * nf), dh.fp().add(2 * e0 * nf / 256));
                ffi::check((self.k.q8_mv)(raw, gu, p(0), tg, nt, tmax, xg, qx.ptr(), dx.fp(), t as i64, g, ff as i64, c as i64), "q8_mv")?;
                ffi::check((self.k.q8_mv)(raw, gu, p(1), tg, nt, tmax, xg, qx.ptr(), dx.fp(), t as i64, u, ff as i64, c as i64), "q8_mv")?;
                ffi::check((self.k.q8_middle)(raw, g, u, h, (ng * ff) as i64, hp.clamp[l.il]), "q8_middle")?;
                ffi::check((self.k.q8_act)(raw, h, ff as i64, ng as i64, ff as i64, cpu::LOSS_MIDDLE, q.cast(), d), "q8_act")?;
                ffi::check((self.k.q8_mv)(raw, dn, p(2), tg, nt, tmax, std::ptr::null(), q.cast(), d, ng as i64, db.fp().add(e0 * c), c as i64, ff as i64), "q8_mv")?;
            }
        }
        Ok(())
    }

    fn q8_experts(&self, l: &Layer, fx: &DevBuf, t: usize, pp: &dyn Fn(usize) -> *const c_void, xb: &DevBuf, tiles: (&DevBuf, usize, i64), nc: usize, db: &DevBuf)
                  -> Result<()> {
        let (tb, nt, tmax) = (tiles.0.ptr() as *const i32, tiles.1 as i64, tiles.2);
        let (hp, ar) = (&self.hp, &self.arena);
        let (c, ff) = (hp.n_embd, hp.ffn_expert);
        let (nq, nf) = (c.next_multiple_of(512), ff.next_multiple_of(512));
        let (qx, dx) = (ar.bytes(2 * t * nq)?, ar.f32(2 * t * nq / 256)?);
        let (gb, ub, hb) = (ar.f32(nc * ff)?, ar.f32(nc * ff)?, ar.f32(nc * ff)?);
        let (qh, dh) = (ar.bytes(2 * nc * nf)?, ar.f32(2 * nc * nf / 256)?);
        let raw = self.raw();
        // SAFETY: the buffers above, of the sizes the kernels take; the entries' matrices on the card.
        unsafe {
            ffi::check((self.k.q8_act)(raw, fx.fp(), c as i64, t as i64, c as i64, cpu::LOSS, qx.ptr(), dx.fp()), "q8_act")?;
            let gu = l.gate_ty.code() as c_int;
            ffi::check((self.k.q8_mv)(raw, gu, pp(0), tb, nt, tmax, xb.ptr().cast(), qx.ptr(), dx.fp(), t as i64, gb.fp(), ff as i64, c as i64), "q8_mv")?;
            ffi::check((self.k.q8_mv)(raw, gu, pp(1), tb, nt, tmax, xb.ptr().cast(), qx.ptr(), dx.fp(), t as i64, ub.fp(), ff as i64, c as i64), "q8_mv")?;
            ffi::check((self.k.q8_middle)(raw, gb.fp(), ub.fp(), hb.fp(), (nc * ff) as i64, hp.clamp[l.il]), "q8_middle")?;
            ffi::check((self.k.q8_act)(raw, hb.fp(), ff as i64, nc as i64, ff as i64, cpu::LOSS_MIDDLE, qh.ptr(), dh.fp()), "q8_act")?;
            ffi::check((self.k.q8_mv)(raw, l.down_ty.code() as c_int, pp(2), tb, nt, tmax, std::ptr::null(), qh.ptr(), dh.fp(), nc as i64, db.fp(), c as i64, ff as i64),
                       "q8_mv")?;
        }
        Ok(())
    }
}

/// This thread's CPU time (s): CLOCK_THREAD_CPUTIME_ID
fn thread_cpu_s() -> f64 {
    #[repr(C)]
    struct Ts {
        s: i64,
        ns: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clk: i32, ts: *mut Ts) -> i32;
    }
    let mut ts = Ts { s: 0, ns: 0 };
    // SAFETY: a timespec to fill; 3 is CLOCK_THREAD_CPUTIME_ID on Linux.
    unsafe { clock_gettime(3, &mut ts) };
    ts.s as f64 + ts.ns as f64 * 1e-9
}

/// NS_DS41_D2H_PINNED: a one-row pass's router readback into a pinned buffer (the silo's ns_ds41s_read_wait), waited
/// for by `1` cudaStreamSynchronize (as now), `2` an event made with cudaEventBlockingSync (the thread sleeps); unset or
/// without the silo: DevBuf::to_f32
fn d2h_pinned() -> i32 {
    static N: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("NS_DS41_D2H_PINNED").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// NS_DS41_D2H_HYBRID=TAIL_US: a one-row pass's router readback through the pinned buffer, the main thread asleep for
/// its layer's average wait (an average of the last ~8 tokens') less TAIL_US, then spinning (the silo's
/// ns_ds41s_read_hybrid; it sets the thread's timer slack to 1 ns). Unset, or without the silo: as NS_DS41_D2H_PINNED
fn d2h_hybrid() -> Option<f64> {
    static N: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_DS41_D2H_HYBRID").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v >= 0.0).map(|v| v * 1e-6))
}

/// The router on the host (section 1.5): p = sqrt(softplus(logit)), the top `k` of p + bias (in that order, ties to the
/// lower expert), weights p / (their sum + 1e-20) x scale; ggml's float operations in its order
pub fn route(logits: &[f32], bias: &[f32], n_expert: usize, k: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
    if route_select() && 0 < k && k < n_expert {
        return route_top(logits, bias, n_expert, k, scale);
    }
    route_sorted(logits, bias, n_expert, k, scale)
}

/// NS_DS41_ROUTE_SELECT=1: the router's top k found by selection, only those k sorted (the same experts, order and weights)
/// and the next layer's guess not sorted at all
fn route_select() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_ROUTE_SELECT").as_deref() == Ok("1"))
}

/// `route`'s order of two experts by their p + bias (keys[x]): higher first, ties to the lower expert
fn by_key(keys: &[f32]) -> impl Fn(&usize, &usize) -> std::cmp::Ordering + '_ {
    |&a, &b| keys[b].total_cmp(&keys[a]).then(a.cmp(&b))
}

fn router_p(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }.sqrt()
}

/// `route` by selection: 0 < k < n_expert
pub fn route_top(logits: &[f32], bias: &[f32], n_expert: usize, k: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let mut ids = Vec::with_capacity(logits.len() / n_expert * k);
    let mut wts = Vec::with_capacity(ids.capacity());
    let mut p = vec![0f32; n_expert];
    let mut keys = vec![0f32; n_expert];
    let mut order: Vec<usize> = Vec::with_capacity(n_expert);
    for row in logits.chunks_exact(n_expert) {
        for i in 0..n_expert {
            p[i] = router_p(row[i]);
            keys[i] = p[i] + bias[i];
        }
        order.clear();
        order.extend(0..n_expert);
        order.select_nth_unstable_by(k - 1, by_key(&keys));
        let top = &mut order[..k];
        top.sort_by(by_key(&keys));
        let sum = top.iter().fold(0f32, |s, &i| s + p[i]) + 1e-20;
        for &i in top.iter() {
            ids.push(i);
            wts.push(p[i] / sum * scale);
        }
    }
    (ids, wts)
}

/// The experts `route` takes, as a set (sorted, no repeats; no weights)
pub fn route_ids(logits: &[f32], bias: &[f32], n_expert: usize, k: usize) -> Vec<usize> {
    if !(route_select() && 0 < k && k < n_expert) {
        let mut g = route_sorted(logits, bias, n_expert, k, 1.0).0;
        g.sort_unstable();
        g.dedup();
        return g;
    }
    let mut g = Vec::with_capacity(logits.len() / n_expert * k);
    let mut keys = vec![0f32; n_expert];
    let mut order: Vec<usize> = Vec::with_capacity(n_expert);
    for row in logits.chunks_exact(n_expert) {
        for i in 0..n_expert {
            keys[i] = router_p(row[i]) + bias[i];
        }
        order.clear();
        order.extend(0..n_expert);
        order.select_nth_unstable_by(k - 1, by_key(&keys));
        g.extend_from_slice(&order[..k]);
    }
    g.sort_unstable();
    g.dedup();
    g
}

/// `route` as ggml has it: every expert sorted
pub fn route_sorted(logits: &[f32], bias: &[f32], n_expert: usize, k: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let mut ids = Vec::with_capacity(logits.len() / n_expert * k);
    let mut wts = Vec::with_capacity(ids.capacity());
    for row in logits.chunks_exact(n_expert) {
        let p: Vec<f32> = row.iter().map(|&x| if x > 20.0 { x } else { x.exp().ln_1p() }.sqrt()).collect();
        let mut order: Vec<usize> = (0..n_expert).collect();
        order.sort_by(|&a, &b| (p[b] + bias[b]).total_cmp(&(p[a] + bias[a])).then(a.cmp(&b)));
        let top = &order[..k];
        let sum = top.iter().fold(0f32, |s, &i| s + p[i]) + 1e-20;
        for &i in top {
            ids.push(i);
            wts.push(p[i] / sum * scale);
        }
    }
    (ids, wts)
}

/// Bytes of VRAM a session of `ctx` tokens takes
pub fn session_bytes(hp: &Hp, layers: &[Layer], chunk: usize, ctx: usize) -> usize {
    let d = hp.head_dim;
    let mut b = hp.n_layer * ring_rows(chunk) * d * 4;
    for l in layers.iter().filter(|l| l.compressor) {
        b += (ctx / l.ratio + 1) * (d + hp.idx_dim) * 4 + 2 * l.ratio * d * 4;
    }
    b
}

/// The arena: a pass of `chunk` rows, its largest layer (the indexer's scores over the context)
pub fn work_bytes(hp: &Hp, chunk: usize, ctx: usize) -> usize {
    crate::plan::work_bytes(hp, chunk, ctx) as usize * 3 / 2 + (64 << 20)
}

pub type R<T> = ModelResult<T>;

#[cfg(test)]
mod group_tests {
    use super::{expert_room, group_k};

    #[test]
    fn groups_fit_the_context_and_not_a_drafter() {
        assert_eq!(group_k(5, 32768, 1024, false), 5);
        assert_eq!(group_k(5, 32768, 1024, true), 1, "a drafter's passes are not grouped");
        assert_eq!(group_k(5, 4096, 1024, false), 3, "4095 rows before the last: 3 full chunks");
        assert_eq!(group_k(5, 3073, 1024, false), 3);
        assert_eq!(group_k(5, 3072, 1024, false), 2);
        assert_eq!(group_k(5, 2048, 1024, false), 1, "one full chunk: no group");
        assert_eq!(group_k(1, 32768, 1024, false), 1);
        assert_eq!(group_k(9, 32768, 1024, false), 9);
    }

    #[test]
    fn the_experts_vram_keeps_the_reserve() {
        let gib = 1u64 << 30;
        assert_eq!(expert_room(None, 10 * gib, 2 * gib, gib), 7 * gib);
        assert_eq!(expert_room(Some(5 * gib), 10 * gib, 2 * gib, gib), 5 * gib);
        assert_eq!(expert_room(Some(9 * gib), 10 * gib, 2 * gib, gib), 7 * gib, "an amount asked for past the room");
        assert_eq!(expert_room(Some(gib), gib, 2 * gib, gib), 0);
    }
}

#[cfg(test)]
mod saved_tests {
    #[test]
    fn a_checkpoint_reads_back_as_written() {
        let k = super::Saved { pos: 3, toks: vec![7, 8, 9], bufs: vec![vec![1, 2, 3], Vec::new(), vec![255; 1000]] };
        let mut b = Vec::new();
        k.write_to(&mut b).unwrap();
        let r = super::Saved::read_from(&mut b.as_slice()).unwrap();
        assert_eq!((r.pos, r.toks, r.bufs), (k.pos, k.toks, k.bufs));
        b[0] = b'X';
        assert!(super::Saved::read_from(&mut b.as_slice()).is_err());
    }
}

#[cfg(test)]
mod route_tests {
    use super::{route_sorted, route_top};

    fn rows(seed: u64, n: usize, ne: usize, ties: bool) -> (Vec<f32>, Vec<f32>) {
        let mut s = seed;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        // ties: values from a few levels, so many experts' p + bias are equal
        let mut v = |sc: f32| if ties { (next() * 4.0).floor() * sc } else { (next() - 0.5) * 2.0 * sc };
        let logits: Vec<f32> = (0..n * ne).map(|_| v(6.0)).collect();
        let bias: Vec<f32> = (0..ne).map(|i| if ties && i % 3 == 0 { 0.0 } else { v(0.5) }).collect();
        (logits, bias)
    }

    #[test]
    fn selection_is_the_sort() {
        for (seed, ties) in (1..200u64).map(|s| (s, s % 2 == 0)) {
            for (ne, k) in [(384, 6), (384, 1), (384, 383), (16, 8), (2, 1)] {
                let (logits, bias) = rows(seed * 7919 + ne as u64, 3, ne, ties);
                let a = route_sorted(&logits, &bias, ne, k, 1.5);
                let b = route_top(&logits, &bias, ne, k, 1.5);
                assert_eq!(a.0, b.0, "ids, seed {seed} ne {ne} k {k}");
                assert_eq!(a.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "weights");
                let mut g = a.0.clone();
                g.sort_unstable();
                g.dedup();
                // (route_ids' selection path, without the env switch)
                let mut keys = vec![0f32; ne];
                let mut s = Vec::new();
                for row in logits.chunks_exact(ne) {
                    for i in 0..ne {
                        keys[i] = super::router_p(row[i]) + bias[i];
                    }
                    let mut o: Vec<usize> = (0..ne).collect();
                    o.select_nth_unstable_by(k - 1, super::by_key(&keys));
                    s.extend_from_slice(&o[..k]);
                }
                s.sort_unstable();
                s.dedup();
                assert_eq!(g, s, "guess set");
            }
        }
    }

    /// `cargo test --release -p nextcuda-llm-deepseek41 -- --ignored --nocapture route_rate`
    #[test]
    #[ignore]
    fn route_rate() {
        let (logits, bias) = rows(41, 2000, 384, false);
        for (name, f) in [("sort", route_sorted as fn(&[f32], &[f32], usize, usize, f32) -> (Vec<usize>, Vec<f32>)), ("select", route_top)] {
            let t0 = std::time::Instant::now();
            let mut n = 0;
            for row in logits.chunks_exact(384) {
                n += f(row, &bias, 384, 6, 1.5).0.len();
            }
            println!("{name}: {:.2} us a row ({n})", t0.elapsed().as_secs_f64() / 2000.0 * 1e6);
        }
    }
}
