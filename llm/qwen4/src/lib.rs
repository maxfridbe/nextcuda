//! Qwen4-35B-A3B (Qwen's first Qwen4: transformers' `qwen4_moe`, the Qwen4-Exp architecture; llama.cpp / Basalt call it
//! `qwen4exp`) from a Basalt NVFP4 pack (`.basalt`, opened as a GGUF by `nextcuda-gguf`). The model, from
//! `modeling_qwen4_moe.py`:
//!
//! - the residual is four streams of 2,048 (hyper-connections): before each mixer and each MoE a gated read mixes the
//!   streams into one input (grouped RMS norm, a rank-256 gate, the mean), and the block's output is added back to each
//!   stream with its own weight (2 sigmoid);
//! - 40 layers: three gated DeltaNet (32 value / 16 key heads of 128, a sigmoid output gate) then one QSA attention
//!   (16 query / 2 KV heads of 256, rotary on 64, a sigmoid gate; an indexer picks 512 groups of 4 tokens a query once
//!   the context is past 2,048 - before that it sees every token, and the attention is plain causal), ten times;
//! - each layer's MoE: 256 experts of 512 (softmax top-8, renormalized) + one shared expert behind a sigmoid gate;
//! - the second layer adds the per-layer n-gram embedding (PLE, `ple.rs`): hashed bigram and trigram rows of a 160M-row
//!   table, gated by each stream and run through a dilated causal convolution;
//! - the head reads the streams' final mix.
//!
//! The memory plan is one card's (the last of the GPUs given): every dense weight, the head, the caches and as many
//! experts as fit stay in VRAM (the hottest first, by the expert profile beside the model); the other experts sit in
//! page-locked host memory, which the expert kernels read in place over PCIe; the token rows are in host memory too,
//! and the n-gram table is read from the file a row at a time. The kernels: `kernels/llm/qwen4/qw4.cu` and the
//! qwen35, nemotronh and inkling2 engines' (ffi.rs).

mod echo;
mod ffi;
pub mod cpu;
pub mod ple;
pub mod vision;

use std::any::Any;
use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use nextcuda_core::{Arena, DevBuf, Error, Gpu, HostBuf};
use nextcuda_gguf::{GType, Gguf, Tensor};
use nextcuda_llm::{At, EngineOption, PICTURE_INDEX_BITS, PICTURE_TOKEN};
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, ExpertStats, GpuInfo, LoadOptions, Result, Sampler, Session,
                   SessionState, Tap};

pub const ARCH: &str = "qwen4exp";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "drafts", env: "NS_QW4_DRAFTS", value: "N", help: "tokens the GGUF's MTP layer drafts a step at most (default 1, at most 7; PIPESTOP ends a chain sooner; 0: none)", at: At::Load },
    EngineOption { name: "echo", env: "NS_QW4_ECHO", value: "0|1", help: "prompt-lookup echoes via O(1) bigram voting: default on when MTP is loaded with NS_QW4_DRAFTS<=1 (reuses idle prompt arena for rollback snapshots, 0 extra expert-slot VRAM); 1 forces on (including standalone NS_QW4_DRAFTS=0 or multi-draft MTP); 0: off", at: At::Load },
    EngineOption { name: "echo-min", env: "NS_QW4_ECHO_MIN", value: "N", help: "with echo: minimum matching prefix length, 2 to 24 (default 8)", at: At::Load },
    EngineOption { name: "echo-max", env: "NS_QW4_ECHO_MAX", value: "N", help: "with echo: maximum echoed tokens proposed per step, 1 to 16 (default 4)", at: At::Load },
    EngineOption { name: "echo-share", env: "NS_QW4_ECHO_SHARE", value: "P", help: "with echo: minimum share of votes an echo candidate needs (default 0.5)", at: At::Load },
    EngineOption { name: "kv", env: "NS_QW4_KV", value: "f16|sjk4", help: "the attention cache: half rows (f16, default) or llamAmpere's SJ-KVaRN 4/4 sealed records (sjk4: a quarter of the memory)", at: At::Load },
    EngineOption { name: "mtp-file", env: "NS_QW4_MTP_FILE", value: "PATH", help: "the MTP layer for a model without one (default: mtp-*.gguf beside the model)", at: At::Load },
    EngineOption { name: "vision", env: "NS_QW4_VISION", value: "PATH|0", help: "the vision tower (default: mmproj*.gguf beside the model; 0: none)", at: At::Load },
    EngineOption { name: "vision-idle-s", env: "NS_QW4_VISION_IDLE_S", value: "SECONDS", help: "how long the vision tower's weights stay in host memory after a picture (default 300; 0: read for each picture)", at: At::Load },
    EngineOption { name: "prompt-products", env: "NS_QW4_PROMPT_MM", value: "rows|half", help: "a prompt's products of a type without the int8 tiles (Q5_K): the matrix expanded to half and one GEMM (half, the default) or eight rows a launch (rows)", at: At::Load },
    EngineOption { name: "stage-order", env: "NS_QW4_STAGE_ORDER", value: "early|late", help: "when a prompt layer starts the next layer's staging copy: before its own uploads and kernels (early, the default) or after they are queued (late: where a stream's small copies wait behind a large one, Windows)", at: At::Load },
    EngineOption { name: "host-experts", env: "NS_QW4_HOST_EXPERTS", value: "gpu|cpu|split", help: "where the experts with no VRAM slot run: read in place by the GPU, computed on the CPU, or split (a GGUF: the CPU for decode, the GPU with staging for prompts); default by the link's measured speed", at: At::Load },
    EngineOption { name: "chunk", env: "NS_QW4_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default 512)", at: At::Load },
    EngineOption { name: "reserve-mib", env: "NS_QW4_RESERVE_MIB", value: "MIB", help: "VRAM left free after the experts are placed (default 600)", at: At::Load },
    EngineOption { name: "experts-vram", env: "NS_QW4_EXPERTS_VRAM", value: "N", help: "experts in VRAM at most (default: as many as fit)", at: At::Load },
    EngineOption { name: "profile", env: "NS_QW4_PROFILE", value: "PATH", help: "the expert profile that decides which experts go to VRAM (default: expert-profile.qw4, else qwen4exp-*.prof beside the model)", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH, ffi::SILO], name: "Qwen4-35B-A3B (gated DeltaNet + QSA sparse attention, hyper-connections, n-gram embedding, 256 NVFP4 experts: a Basalt pack)",
                 load, info, kernels: None, chat: nextcuda_tok::qwen4_chat, options: OPTIONS, prepare: None }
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
    pub hc: usize,
    pub hc_rank: usize,
    pub heads: usize,
    pub heads_kv: usize,
    pub head: usize,
    pub n_rot: usize,
    pub theta: f32,
    pub eps: f32,
    pub recurrent: Vec<bool>,
    pub gdn_k_heads: usize,
    pub gdn_v_heads: usize,
    pub gdn_dim: usize,
    pub gdn_conv: usize,
    /// the DeltaNet's output gate: sigmoid (Qwen4-35B-A3B) or silu
    pub gdn_sigmoid: bool,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_group: usize,
    /// an MTP layer (nextn_predict_layers): its drafts keep a QSA cache of their own
    pub mtp: bool,
    /// the rows a layer's parts run at once (the sessions' SJ ring holds one): a prompt pass's sub-chunk (NS_QW4_SUB),
    /// at most the pass (NS_QW4_CHUNK, or the engine's default for the experts' format)
    pub chunk: usize,
    pub experts: usize,
    pub used: usize,
    pub ff: usize,
    pub shared_ff: usize,
    pub norm_topk: bool,
    pub ple_layer: Option<usize>,
    pub ple_dim: usize,
    pub ple_conv: usize,
    pub ple_dil: usize,
    pub vocab: usize,
    pub ctx: usize,
}

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).map(|v| v as f32);
        let need = |k: &str| u(k).ok_or_else(|| format!("{ARCH}.{k} missing"));
        // llama.cpp's GGUFs count the MTP layer as the last block (nextn_predict_layers)
        let layers = need("block_count")? - u("nextn_predict_layers").unwrap_or(0);
        let mut recurrent: Vec<bool> = f
            .arch_meta("attention.recurrent_layers")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|x| x.as_u64() == Some(1)).collect())
            .ok_or("qwen4exp.attention.recurrent_layers missing")?;
        if recurrent.len() < layers {
            return Err(format!("{} recurrent flags for {layers} layers", recurrent.len()));
        }
        recurrent.truncate(layers);
        let ple_layers: Vec<usize> = f.arch_meta("ple.layers").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
        if ple_layers.len() > 1 {
            return Err(format!("{} PLE layers (this engine takes one)", ple_layers.len()));
        }
        let ngram = u("ple.ngram_size").unwrap_or(3);
        let g = Geometry {
            layers,
            n_embd: need("embedding_length")?,
            hc: need("hyper_connection.count")?,
            hc_rank: need("hyper_connection.low_rank")?,
            heads: need("attention.head_count")?,
            heads_kv: need("attention.head_count_kv")?,
            head: need("attention.key_length")?,
            n_rot: need("rope.dimension_count")?,
            theta: fl("rope.freq_base").unwrap_or(1e7),
            eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            recurrent,
            gdn_k_heads: need("ssm.group_count")?,
            gdn_v_heads: need("ssm.time_step_rank")?,
            gdn_dim: need("ssm.state_size")?,
            gdn_conv: need("ssm.conv_kernel")?,
            gdn_sigmoid: f.arch_meta("ssm.output_gate_activation").and_then(|v| v.as_str()) != Some("silu"),
            idx_heads: need("attention.indexer.head_count")?,
            idx_dim: need("attention.indexer.key_length")?,
            idx_budget: need("attention.indexer.top_k")?,
            mtp: u("nextn_predict_layers").unwrap_or(0) > 0,
            chunk: chunk_env(),
            idx_group: f
                .arch_meta("attention.compress_ratios")
                .and_then(|v| v.as_array())
                .and_then(|a| a.iter().filter_map(|x| x.as_u64()).find(|x| *x > 0))
                .unwrap_or(4) as usize,
            experts: need("expert_count")?,
            used: need("expert_used_count")?,
            ff: need("expert_feed_forward_length")?,
            shared_ff: u("expert_shared_feed_forward_length").unwrap_or(0),
            norm_topk: f.arch_meta("expert_weights_norm").and_then(|v| v.as_u64()).unwrap_or(1) == 1,
            ple_layer: ple_layers.first().copied(),
            ple_dim: u("embedding_length_per_layer_input").unwrap_or(128),
            ple_conv: u("ple.conv_kernel").unwrap_or(4),
            ple_dil: ngram,
            vocab: f.tensor("token_embd.weight").map(|t| t.shape[0] as usize).ok_or("token_embd.weight missing")?,
            ctx: u("context_length").unwrap_or(1 << 20),
        };
        if g.head != 256 || !g.heads.is_multiple_of(g.heads_kv) || !matches!(g.heads / g.heads_kv, 1 | 2 | 4 | 6 | 8) {
            return Err(format!("{} / {} attention heads of {} (heads of 256, 1-8 query heads a KV head here)", g.heads, g.heads_kv, g.head));
        }
        if g.gdn_dim != 128 || !g.gdn_v_heads.is_multiple_of(g.gdn_k_heads) {
            return Err(format!("DeltaNet heads of {} ({} / {}): heads of 128 here", g.gdn_dim, g.gdn_v_heads, g.gdn_k_heads));
        }
        if g.used > 16 || g.experts > 1024 {
            return Err(format!("{} experts, {} a token (at most 1024 and 16 here)", g.experts, g.used));
        }
        Ok(g)
    }

    fn qsa_layers(&self) -> usize {
        self.recurrent.iter().filter(|r| !**r).count()
    }
    fn hc_dim(&self) -> usize {
        self.hc * self.n_embd
    }
    /// half bytes of K and V a token, every QSA layer; and the indexer's float32 raw key
    /// a token's bytes in a session of ctx tokens: the QSA layers and the MTP layer's (the drafts' cache: half rows when
    /// sj_draft_half)
    fn kv_per_token(&self, ctx: usize) -> usize {
        let half = 2 * self.heads_kv * self.head * 2 + self.idx_dim * 4 + self.idx_dim * 2 / self.idx_group;
        // (records in host memory: only the indexer's group keys a token on the card)
        // (and the records' scales mirrored on the card, sj_hdr_on)
        let mirror = if sj_hdr_on() { self.heads_kv * SJ_HDR / SJ_G + if sj_pool_cells() > 0 { 4 } else { 0 } } else { 0 };
        let sealed = if sj_on() && sj_host(ctx) { self.qsa_per_token() - self.heads_kv * SJ_REC / SJ_G + mirror } else { self.qsa_per_token() };
        let draft = if !self.mtp { 0 } else if sj_on() && !sj_draft_half(ctx) { sealed } else { half };
        self.qsa_layers() * sealed + draft
    }
    /// pinned host memory a token (sj_host: the sealed records of every QSA layer, and the draft cache's when it is
    /// sealed too)
    fn host_per_token(&self, ctx: usize) -> usize {
        if !(sj_on() && sj_host(ctx)) {
            return 0;
        }
        (self.qsa_layers() + usize::from(self.mtp && !sj_draft_half(ctx))) * self.heads_kv * SJ_REC / SJ_G
    }
    /// a QSA layer's bytes a token: K and V (half rows, or NS_QW4_KV=sjk4's records), the indexer's keys
    fn qsa_per_token(&self) -> usize {
        let ick = self.idx_dim * 2 / self.idx_group;
        // (the sealed cache keeps the raw indexer keys in its ring: fixed_state)
        if sj_on() { self.heads_kv * SJ_REC / SJ_G + ick } else { 2 * self.heads_kv * self.head * 2 + self.idx_dim * 4 + ick }
    }
    /// a session's fixed state: each DeltaNet's recurrent matrix and convolution rows, the PLE convolution's rows
    fn fixed_state(&self) -> usize {
        let conv_ch = 2 * self.gdn_k_heads * self.gdn_dim + self.gdn_v_heads * self.gdn_dim;
        let gdn = self.recurrent.iter().filter(|r| **r).count() * (self.gdn_v_heads * self.gdn_dim * self.gdn_dim + (self.gdn_conv - 1) * conv_ch) * 4;
        let sj = if sj_on() {
            self.qsa_layers() * (2 * self.heads_kv * (sj_ring(self.chunk) + SJ_S) * self.head * 2 + sj_ring(self.chunk) * self.idx_dim * 4)
                + self.mtp as usize * (2 * self.heads_kv * (sj_ring(self.chunk) + SJ_S) * self.head * 2 + sj_ring(self.chunk) * self.idx_dim * 4)
                + 2 * self.heads_kv * SJ_SCRATCH * self.head * 2
        } else {
            0
        };
        gdn + (self.ple_conv - 1) * self.ple_dil * self.hc_dim() * 4 + sj
    }
    /// Bytes for one DeltaNet rollback snapshot across all recurrent layers.
    fn gdn_snap_bytes(&self) -> usize {
        let conv_ch = 2 * self.gdn_k_heads * self.gdn_dim + self.gdn_v_heads * self.gdn_dim;
        self.recurrent.iter().filter(|r| **r).count() * (self.gdn_v_heads * self.gdn_dim * self.gdn_dim + (self.gdn_conv - 1) * conv_ch) * 4
    }
    /// What drafting/echoing adds to a session: `snap_perm` permanent DeltaNet rollback snapshots plus PLE/stream scratch for up to `verify_max` drafts.
    fn draft_state_for(&self, snap_perm: usize, verify_max: usize) -> usize {
        let ple = (self.ple_conv - 1) * self.ple_dil * self.hc_dim() * 4;
        snap_perm * self.gdn_snap_bytes() + ple + (2 * (verify_max + 1) + 2) * self.hc_dim() * 4
    }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = Geometry::read(f)?;
    Ok(format!(
        "{ARCH}: {} layers of {} ({} streams, gate rank {}), {} DeltaNet + {} QSA ({} / {} heads of {}, indexer {} x {} picking {} tokens in groups of {}), \
         {} experts of {} ({} a token) + a shared one of {}, PLE on layer {:?}, vocabulary {}, context {}",
        g.layers, g.n_embd, g.hc, g.hc_rank, g.layers - g.qsa_layers(), g.qsa_layers(), g.heads, g.heads_kv, g.head, g.idx_heads, g.idx_dim, g.idx_budget,
        g.idx_group, g.experts, g.ff, g.used, g.shared_ff, g.ple_layer, g.vocab, g.ctx
    ))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(Qwen4::load(f, gpus, o, log)?))
}

/// A matrix in its stored blocks, [rows][cols], in VRAM
struct Mat {
    buf: DevBuf,
    ty: GType,
    rows: usize,
    cols: usize,
}

/// A hyper-connection read: its grouped norm, the gate's two low-rank matrices, the injection weights (none: the final
/// mix)
struct Hc {
    norm: DevBuf,
    down: Mat,
    up: Mat,
    inject: Option<Mat>,
    /// down and inject as one product (one-row passes), when they sit together
    down_inject: Option<Mat>,
}

struct Gdn {
    /// qkv and z, beta and alpha as one product each (one-row passes), when they sit together
    qkvz: Option<Mat>,
    ba: Option<Mat>,
    qkv: Mat,
    z: Mat,
    alpha: Mat,
    beta: Mat,
    a: DevBuf,
    dt: DevBuf,
    conv: DevBuf,
    norm: DevBuf,
    out: Mat,
}

struct Qsa {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    idx_q: Mat,
    idx_k: Mat,
    idx_q_norm: DevBuf,
    idx_k_norm: DevBuf,
}

enum Mixer {
    Gdn(Gdn),
    Qsa(Qsa),
}

struct Ple {
    key: Mat,
    value: Mat,
    norm_key: DevBuf,
    norm_query: DevBuf,
    norm_conv: DevBuf,
    conv: DevBuf,
}

struct Layer {
    hc_attn: Hc,
    hc_ffn: Hc,
    mixer: Mixer,
    router: Mat,
    /// the shared expert's gate and up as one product (one-row passes), when they sit together
    sh_gu: Option<Mat>,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    sh_inp: Mat,
    ple: Option<Ple>,
}

/// The GGUF's MTP layer (llama.cpp's last block, `blk.{layers}`): the target's final streams h (one RMS norm over all
/// four, `nextn.hnorm`) through the hidden half of `eh_proj` per stream, the next token's row (`nextn.enorm`) through its
/// embedding half added to every stream; then a QSA layer with its own cache and 256 experts (all in VRAM), and the head
/// read through its own mix (`nextn.hc_head_*`). A draft step chains on the layer's own output streams
struct Mtp {
    layer: Layer,
    /// eh_proj in its own type [d][2 d]: each stream's row [embedding | hidden] (NS_QW4_MTP_SWAP=1: the other way round)
    /// in one product (it was expanded to two float32 halves: 32 MiB read every draft step)
    eh: Mat,
    eh_swap: bool,
    enorm: DevBuf,
    hnorm: DevBuf,
    head_hc: Hc,
    _blobs: DevBuf,
    table: DevBuf,
    counts: DevBuf,
    types: (GType, GType, GType),
    up_off: usize,
    down_off: usize,
}

/// A session's drafting state: the MTP layer's cache; the target's final streams of the last row read (`pend`, the next
/// draft's hidden input) and a draft step's own (`chain`); the last pass's final streams (up to `drafts + 1` rows) and
/// its snapshots - each DeltaNet's state and convolution rows after each row but the last, the n-gram convolution's
/// state before the pass and the pass's rows - so a verify pass can be cut back to its first rows
struct DraftState {
    cache: Option<QsaCache>,
    pend: DevBuf,
    chain: DevBuf,
    rows: DevBuf,
    snaps: Vec<(DevBuf, DevBuf)>,
    /// Transient DeltaNet snapshots carved from the idle prompt arena during echo verify passes (`t - 1 > snap_perm`).
    tmp_snaps: Vec<(DevBuf, DevBuf)>,
    ple_old: DevBuf,
    ple_rows: DevBuf,
    /// the last pass was snapped: (its first position, its rows)
    of: Option<(usize, usize)>,
}

impl DraftState {
    fn active_snaps(&self) -> &[(DevBuf, DevBuf)] {
        if self.tmp_snaps.is_empty() { &self.snaps } else { &self.tmp_snaps }
    }
}

/// Prompt-lookup echo policy (Sneo O(1) bigram voting): enabled automatically when MTP is loaded with `drafts <= 1`
/// (unless disabled), or explicitly with `NS_QW4_ECHO=1` (including standalone `NS_QW4_DRAFTS=0`).
#[derive(Clone, Copy, Debug)]
struct EchoPol {
    min: usize,
    max: usize,
    share: f32,
}

impl EchoPol {
    fn of_env(has_mtp: bool, drafts: usize) -> Option<EchoPol> {
        let on = match env_usize("NS_QW4_ECHO") {
            Some(v) => v != 0,
            None => has_mtp && drafts <= 1 && env_usize("NS_QW4_COPY_FIRST").unwrap_or(4) > 0,
        };
        on.then(|| {
            let max_default = env_usize("NS_QW4_COPY_FIRST").unwrap_or(4).max(1);
            let min_default = env_usize("NS_QW4_COPY_FIRST_MIN").unwrap_or(8);
            EchoPol {
                min: env_usize("NS_QW4_ECHO_MIN").unwrap_or(min_default).clamp(2, echo::REACH),
                max: env_usize("NS_QW4_ECHO_MAX").unwrap_or(max_default).clamp(1, 16),
                share: std::env::var("NS_QW4_ECHO_SHARE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.5),
            }
        })
    }
}

fn draft_graph_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("NS_QW4_DRAFT_GRAPH").is_ok_and(|v| v == "0"))
}

fn mtp_eh8_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_QW4_MTP_EH8").is_ok_and(|v| v == "1"))
}

fn mtp_attend_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_QW4_MTP_ATTEND").is_ok_and(|v| v == "1"))
}

fn device_sample_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("NS_QW4_DEVICE_SAMPLE").is_ok_and(|v| v == "0"))
}

fn ait_mma_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| !std::env::var("NS_QW4_AIT_MMA").is_ok_and(|v| v == "0"))
}

/// The routed experts: each layer's 256 blobs (gate, up, down rows in NVFP4, then the FP32 scales). Every expert has a
/// copy in page-locked host memory, which the expert kernels can read in place over PCIe; a VRAM slab of slots is a
/// cache over them, filled at load by the expert profile and adapted as decode routes (`adapt`). Per layer a device
/// table holds every expert's address (its slot's, else its host copy's), which the kernels read.
struct Experts {
    fmt: ExpertFmt,
    /// a GGUF's layers' matrix types and offsets (empty for a pack)
    lq: Vec<LayerQ>,
    /// the experts with no VRAM slot computed on the CPU (a slow link to host memory): its threads, and the blob of
    /// zeros the device tables give those experts
    pool: Option<cpu::Pool>,
    zero: Option<DevBuf>,
    /// NS_QW4_HOST_EXPERTS=split: the CPU computes them for decode (the ring) only; a prompt pass's go through the GPU,
    /// staged (a fast link whose in-place reads still cost decode more than the CPU does)
    split: bool,
    /// decode passes between two looks at the routing, and the most experts copied in at each
    swap_every: usize,
    swap_max: usize,
    blob: usize,
    up_off: usize,
    down_off: usize,
    scale_off: usize,
    vram: Option<DevBuf>,
    host: Vec<HostBuf>,
    /// [layer] the experts' device addresses (u64 [experts])
    table: Vec<DevBuf>,
    n_vram: usize,
    /// a prompt pass's staging: the host experts a layer uses, copied in once (NS_QW4_STAGE blobs) instead of read in
    /// place by every group of 16 rows; and the ticket of the last layer's expert kernels, which it waits for
    stage: Option<DevBuf>,
    stage_n: usize,
    stage_done: Mutex<Option<i64>>,
    /// NVFP4: the slab's coldest slots lent to prompt passes (first slot, slots, the prompt arena's bytes at their start,
    /// the staging after it): see `lend_set`
    lend: Option<(usize, usize, usize)>,
    /// `adapt`'s copies (experts into their new slots, then the changed table rows from tstage, pinned) on the copy
    /// lane: the next pass's stream waits for this ticket on the GPU (the host never waits; the copies overlap the
    /// sampling and the draft steps). A synchronous copy each was ~0.1 ms of idle GPU a swap
    adapt_done: Mutex<Option<i64>>,
    tstage: Mutex<HostBuf>,
    /// the second table staging (adapt's slot pointers, pushed after the swaps' copies) and that push's ticket: the next
    /// adapt waits for it on the host before it writes either staging again
    tstage2: Mutex<HostBuf>,
    swap_pending: Mutex<Option<i64>>,
    /// a GGUF's prompt staging in two halves (layer l in half l % 2): what each half holds and when it is ready / free
    pf: Mutex<Prefetch>,
    /// decode passes' routing counts on the GPU, i32 [layers][experts], since the last `adapt`
    counts: DevBuf,
    cache: Mutex<Cache>,
    /// the CPU's experts' ring for decode passes (a slow link): see Ring
    ring: Option<Ring>,
}

/// The CPU's experts through a ring (Basalt's doorbell): per layer a slot of pinned memory the GPU posts its routing and
/// rows into (ids [pairs] i32, weights [pairs] f32, rows [t][d] f32) and rings (`posted`), the host's ring thread
/// computes the CPU's share, leaves the weighted sums in the layer's `extra` slot and rings back (`done`: the pass's
/// number << 1 | whether there are sums), and one GPU thread waits for that before the layer's finish. The host
/// launches a whole pass and never waits inside it. Words: posted [layers], done [layers], abort; each buffer's device
/// address is its host address (pinned, mapped)
struct Ring {
    back: DevBuf,
    extra: DevBuf,
    words: DevBuf,
    /// whether a layer has sums, for the finish: i32 [layers] (device memory)
    has: DevBuf,
    back_sz: usize,
    extra_sz: usize,
    layers: usize,
    seq: std::sync::atomic::AtomicU32,
    _mem: (HostBuf, HostBuf, HostBuf),
}

impl Ring {
    fn word(&self, i: usize) -> &std::sync::atomic::AtomicU32 {
        // SAFETY: words is pinned host memory of 2 layers + 1 u32, 4-byte aligned, alive with the ring.
        unsafe { &*(self.words.ptr().cast::<std::sync::atomic::AtomicU32>().add(i)) }
    }
    fn abort(&self) -> &std::sync::atomic::AtomicU32 {
        self.word(2 * self.layers)
    }
    /// the pass's number as the GPU reads it (set before each launch: a kept graph's kernels read it, not an argument)
    fn seqw(&self) -> *const u32 {
        // SAFETY: word 2 layers + 1 of words (pinned, mapped).
        unsafe { self.words.ptr().cast::<u32>().add(2 * self.layers + 1) }
    }
}

/// Sets the ring's abort word unless disarmed: a pass that fails part way does not leave the GPU waiting for a layer
/// the ring thread will never answer
struct RingGuard<'a>(Option<&'a Ring>);

impl Drop for RingGuard<'_> {
    fn drop(&mut self) {
        if let Some(r) = self.0 {
            r.abort().store(1, std::sync::atomic::Ordering::Release);
        }
    }
}

/// The ring thread of a decode pass `seq` of `t` rows: layer by layer, as the GPU posts it, the experts with no VRAM slot
/// computed here from the posted routing and rows, their weighted sums left in the layer's extra slot, the layer
/// answered. Stops on the abort word (the pass failed) or after ~10 s without a post
fn ring_serve(ex: &Experts, g: &Geometry, seq: u32, t: usize) -> std::result::Result<(), String> {
    use std::sync::atomic::Ordering;
    let (r, pool) = (ex.ring.as_ref().ok_or("no ring")?, ex.pool.as_ref().ok_or("no pool")?);
    let (d, kk, ff) = (g.n_embd, g.used, g.ff);
    let pairs = t * kk;
    // (NS_QW4_CPU_PIN=1: this thread on the CPU below the pool's workers)
    cpu::pin_to(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).saturating_sub(pool.threads()));
    for l in 0..r.layers {
        pool.arm();
        let t0 = Instant::now();
        let mut spins = 0u32;
        while r.word(l).load(Ordering::Acquire) != seq {
            if r.abort().load(Ordering::Acquire) != 0 {
                pool.disarm();
                return Err("the pass stopped".into());
            }
            spins += 1;
            if spins & 1023 == 0 && t0.elapsed() > std::time::Duration::from_secs(10) {
                pool.disarm();
                return Err(format!("layer {l} was never posted"));
            }
            std::hint::spin_loop();
        }
        // SAFETY: the layer's slot, written by the GPU before it rang (posted is released after the rows).
        let back = unsafe { std::slice::from_raw_parts(r.back.ptr().cast::<u8>().add(l * r.back_sz), pairs * 8 + t * d * 4) };
        let i32_at = |i: usize| i32::from_le_bytes(back[4 * i..4 * i + 4].try_into().unwrap());
        let f32_at = |i: usize| f32::from_le_bytes(back[4 * i..4 * i + 4].try_into().unwrap());
        let mut by: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        {
            let c = ex.cache.lock().unwrap();
            for p in 0..pairs {
                let x = i32_at(p) as usize;
                if c.slot_of[l * g.experts + x].is_none() {
                    match by.iter_mut().find(|e| e.0 == x) {
                        Some(e) => e.1.push((p / kk, f32_at(pairs + p))),
                        None => by.push((x, vec![(p / kk, f32_at(pairs + p))])),
                    }
                }
            }
        }
        // by expert, as the CPU's sums have always been added
        by.sort_unstable_by_key(|e| e.0);
        let tw = Instant::now();
        let mut has = 0u32;
        if !by.is_empty() {
            let xf: Vec<f32> = (0..t * d).map(|i| f32_at(2 * pairs + i)).collect();
            let host = ex.host[l].as_slice();
            let work: Vec<cpu::Work> = by.iter().map(|(x, ps)| cpu::Work { blob: &host[x * ex.blob..(x + 1) * ex.blob], pairs: ps.clone() }).collect();
            let mut part = vec![0f32; t * d];
            let (fmt, up_off, down_off) = match ex.fmt {
                ExpertFmt::Nvfp4 => (cpu::Fmt::Nvfp4 { scale_off: ex.scale_off }, ex.up_off, ex.down_off),
                ExpertFmt::Quant { .. } => {
                    let q = ex.lq[l];
                    (cpu::Fmt::Gguf(q.types.0, q.types.1, q.types.2), q.up_off, q.down_off)
                }
            };
            cpu::experts(pool, &work, &xf, &mut part, d, ff, fmt, up_off, down_off);
            // SAFETY: the layer's extra slot (t rows), read by the GPU only after done below.
            unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), r.extra.fp().add(l * r.extra_sz / 4), t * d) };
            has = 1;
        }
        r.word(r.layers + l).store(((seq & 0x7FFF_FFFF) << 1) | has, Ordering::Release);
        ring_prof(by.len(), tw, t0);
    }
    pool.disarm();
    Ok(())
}

/// A layer's share for the CPU: the rows read back, and each expert's (token, weight) pairs
type CpuShare = (Vec<u8>, Vec<(usize, Vec<(usize, f32)>)>);

/// A GGUF layer's expert matrices: their types and where up and down start in the blob (gate at 0), and where down
/// ends. unsloth's dynamic (UD) files change the types from layer to layer (UD-IQ2_M: IQ2_S / IQ3_XXS in 8 layers,
/// IQ3_XXS / IQ3_S in 32), so each layer has its own; the blob - a VRAM slot - is the largest layer's.
#[derive(Clone, Copy, Debug)]
struct LayerQ {
    types: (GType, GType, GType),
    up_off: usize,
    down_off: usize,
    end: usize,
}

/// How an expert's blob is stored: a Basalt pack's NVFP4 (this engine's kernels), or a GGUF's k-quant / i-quant
/// matrices (nemotronh's decode products on Q8_1 rows)
#[derive(Clone, Copy, Debug, PartialEq)]
enum ExpertFmt {
    Nvfp4,
    Quant { gate: GType, up: GType, down: GType },
}

/// The slots lent to prompt passes: their experts (copied back when decode resumes), the small arena they stand in for,
/// and the staging inside them
struct Lent {
    owners: Vec<(usize, usize)>,
    base: DevBuf,
    stage: DevBuf,
}

/// The two halves of a prompt's staging: [half] the layer it holds, its (expert, slot) pairs, the ticket of its copy
/// and the ticket of the last expert kernels that read it (a new copy into the half waits for those)
#[derive(Default)]
struct Prefetch {
    layer: [Option<usize>; 2],
    staged: [Vec<(usize, usize)>; 2],
    ready: [Option<i64>; 2],
    done: [Option<i64>; 2],
}

/// Where each expert is and how often it was asked for
struct Cache {
    /// [slot] the (layer, expert) it holds
    owner: Vec<(usize, usize)>,
    /// [layer * experts + expert] its slot
    slot_of: Vec<Option<usize>>,
    /// [layer][expert] its address (the device tables' copy)
    table_host: Vec<Vec<u64>>,
    /// routings since the load, and a decaying score that decides the swaps
    total: Vec<u64>,
    score: Vec<f32>,
    /// routed to VRAM / to host memory since the load, and the swaps made
    hits: u64,
    misses: u64,
    /// decode's alone (the routing counts `adapt` reads: passes of a few rows)
    dhits: u64,
    dmisses: u64,
    swaps: u64,
    passes: usize,
}

/// NS_QW4_TIME=1: the GPU synced between a pass's parts and each part's time summed (the report prints them)
struct Timing {
    on: bool,
    /// NS_QW4_TIME=gpu (with NS_PROFILE=gpu): device timestamps at the marks, no syncs (passes uncaptured)
    dev: bool,
    last: Mutex<Instant>,
    parts: Mutex<Vec<(&'static str, f64, u64)>>,
    stamps: Mutex<(Option<i64>, Vec<(&'static str, i64, i64)>)>,
    /// a prompt pass: not counted (its rows would swamp a decode profile)
    skip: std::sync::atomic::AtomicBool,
    /// inside the MTP layer: its marks dropped, the whole of it one part ("mtp layer")
    quiet: std::sync::atomic::AtomicBool,
}

/// the MTP layer's time as one part (its QSA layer's marks would mix with the pass's own)
struct Quiet<'a>(&'a Timing, &'a Gpu, &'static str);
impl<'a> Quiet<'a> {
    fn new(t: &'a Timing, gpu: &'a Gpu, name: &'static str) -> Quiet<'a> {
        t.mark(gpu, "(between)");
        // NS_QW4_TIME_MTP=1: the MTP layer's own marks kept (its parts then mix with the pass's of the same name)
        static OPEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*OPEN.get_or_init(|| std::env::var("NS_QW4_TIME_MTP").is_ok_and(|v| v == "1")) {
            t.quiet.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Quiet(t, gpu, name)
    }
}
impl Drop for Quiet<'_> {
    fn drop(&mut self) {
        self.0.quiet.store(false, std::sync::atomic::Ordering::Relaxed);
        self.0.mark(self.1, self.2);
    }
}

impl Timing {
    fn new() -> Timing {
        let v = std::env::var("NS_QW4_TIME").unwrap_or_default();
        Timing { on: v == "1" || v == "gpu", dev: v == "gpu", last: Mutex::new(Instant::now()), parts: Mutex::new(Vec::new()),
                 stamps: Mutex::new((None, Vec::new())), skip: std::sync::atomic::AtomicBool::new(false),
                 quiet: std::sync::atomic::AtomicBool::new(false) }
    }
    fn add(&self, name: &'static str, dt: f64) {
        if self.skip.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let mut p = self.parts.lock().unwrap();
        match p.iter_mut().find(|x| x.0 == name) {
            Some(x) => {
                x.1 += dt;
                x.2 += 1;
            }
            None => p.push((name, dt, 1)),
        }
    }
    /// the device timestamps so far into the parts (waits for them)
    fn settle(&self, gpu: &Gpu) {
        if !self.dev {
            return;
        }
        let v = std::mem::take(&mut self.stamps.lock().unwrap().1);
        let Ok(a) = nextcuda_core::api() else { return };
        for (name, t0, t1) in v {
            let mut ns = 0f64;
            // SAFETY: two tickets of this GPU's stream; waits for them.
            unsafe { (a.elapsed)(gpu.raw(), t0, t1, &mut ns) };
            self.add(name, ns * 1e-9);
        }
    }
    /// the time since the last mark, to `name` (after the GPU's work so far)
    fn mark(&self, gpu: &Gpu, name: &'static str) {
        if !self.on || self.quiet.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if self.dev {
            let Ok(a) = nextcuda_core::api() else { return };
            let mut tk = 0i64;
            // SAFETY: an event on the GPU's stream.
            unsafe { (a.stamp)(gpu.raw(), &mut tk) };
            let mut st = self.stamps.lock().unwrap();
            if let Some(t0) = st.0 {
                st.1.push((name, t0, tk));
            }
            st.0 = Some(tk);
            return;
        }
        let _ = gpu.sync();
        let mut last = self.last.lock().unwrap();
        let dt = last.elapsed().as_secs_f64();
        *last = Instant::now();
        drop(last);
        self.add(name, dt);
    }
    fn lines(&self) -> Vec<String> {
        let p = self.parts.lock().unwrap();
        let total: f64 = p.iter().map(|x| x.1).sum();
        p.iter().map(|(n, t, c)| format!("qwen4 time: {n:<14} {:9.1} ms {:5.1}% ({c} times)", t * 1e3, 100.0 * t / total.max(1e-12))).collect()
    }
}

pub struct Qwen4<'g> {
    g: Geometry,
    file: &'g Gguf,
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    _slab: DevBuf,
    /// the token rows (page-locked host memory): a pass copies its tokens' rows out into the staging
    _embd_host: HostBuf,
    embd_ty: GType,
    layers: Vec<Layer>,
    out_hc: Hc,
    head: Mat,
    /// the MTP draft's head: the first NS_QW4_DRAFT_VOCAB rows of the head (llamAmpere's draft shortlist; BPE ids run
    /// roughly most frequent first), a view - None: the whole head
    draft_head: Option<Mat>,
    /// NS_QW4_DRAFT_MAP: the draft head's row s is token draft_ids[s] (llamAmpere's shortlist, the rows as Q4_0)
    draft_ids: Option<Vec<u32>>,
    /// a draft step as one CUDA graph (llamAmpere drafts inside its graphs too): kept by (the pending or chained streams'
    /// address, the MTP cache's, dense attention) -> (exec, the context bucket it was captured for); the position on the
    /// device in posd_draft. The keys seen once (a key's first step runs plainly). A new bucket re-captures into the same
    /// exec (cudaGraphExecUpdate), and at most graphs_kept() are kept (the oldest dropped): kept a bucket each, a server's
    /// graphs grew until an instantiation ran out of memory
    draft_graphs: Mutex<(Vec<((usize, usize, bool), usize, usize)>, Vec<(usize, usize, bool)>)>,
    posd_draft: DevBuf,
    experts: Experts,
    hash: Option<ple::Hash>,
    ple_table: Option<Tensor>,
    arena: Arena,
    chunk: usize,
    work: Mutex<()>,
    /// a decode/verify pass's layers as one CUDA graph, kept a row count (t -> cudaGraphExec_t); NS_QW4_GRAPH=0: off
    /// the kept graphs: (rows, the session's state address, dense attention), the exec (0: none yet) and the context
    /// bucket it was captured for (another re-captures into it); and the row counts seen (a row count's first pass runs
    /// plainly). At most graphs_kept(), the oldest dropped
    graphs: Mutex<(Vec<((usize, usize, bool), usize, usize)>, Vec<usize>)>,
    graph_on: bool,
    /// NS_QW4_REPLAY (default on): a kept graph launched again as it is, the position on the device (posd), instead of
    /// recorded again each pass (1.3-2.7 ms of host time a pass the GPU waited through)
    replay: bool,
    posd: DevBuf,
    load_s: f64,
    load_bytes: u64,
    fit: usize,
    /// the load planned the sealed records in host memory (sj_host at its context): every session keeps them there
    sj_host_plan: bool,
    time: Timing,
    /// the silo's FP4 tensor-core prompt experts, when this GPU runs them (NVFP4 experts on Blackwell; NS_SILO=0: none)
    silo: Option<&'static ffi::Silo>,
    /// the passes of this many rows or more take the silo's FP4 experts (NS_QW4_FP4_ROWS; W4A4 costs a little accuracy)
    fp4_rows: usize,
    /// the experts' slots lent to prompt passes now (Experts::lend), and the rows a pass runs without them
    lent: Mutex<Option<Lent>>,
    base_rows: usize,
    exact: bool,
    /// NS_QW4_INK_MV=1: the decode products of F32 / BF16 / Q8_0 through inkling2's kernel, not this engine's
    ink_mv: bool,
    /// NS_QW4_PROMPT_INT8=1: a prompt's products on the int8 tiles (qwen35's), the activations rounded to 8 bits
    prompt_int8: bool,
    /// the next prompt pass's last rows that take the precise experts (feed_until's tail, under the FP4 products' threshold):
    /// that pass's MoE splits there instead of a pass of their own
    tail_rows: std::sync::atomic::AtomicUsize,
    /// a prompt pass's MoE tables (the experts' addresses, bounds, rows' tokens and slots): pinned host memory the kernels
    /// read in place - an upload queued on the one host-to-device copy engine behind the next layer's expert prefetch
    /// (~340 MB, 12 ms) and every layer's MoE waited for it. Rewritten by the next MoE call only after its routing read
    /// (a sync of the stream) has seen these kernels done.
    tables: Mutex<(HostBuf, DevBuf)>,
    /// moe_chunks' scope: its MoE calls leave the next layer's staging to it
    stage_hold: std::sync::atomic::AtomicBool,
    /// a long pass's layer's matrices in int8 (NS_QW4_DENSE_I8): the arena room (base, bytes), its used bytes and the
    /// matrices in it by their buffer's address - converted once for all the layer's sub-chunks
    i8w: Mutex<Option<(usize, usize, usize, Vec<(usize, usize)>)>>,
    /// the next prompt pass's n-gram rows, read while the pass before it ran (feed_until): its position, rows, values
    ple_pre: Mutex<Option<(usize, usize, Vec<f32>)>>,
    /// a prompt's rows shared by the products that read them (half_rows' scope, read by mm): their half copy and their
    /// int8 terms, each made by the first product that wants it
    half: Mutex<Option<Rows>>,
    /// a prompt's Q8_0 products (the hyper-connection matrices) on the int8 tiles: NS_QW4_PROMPT_INT8=q8
    prompt_q8: bool,
    /// NS_QW4_PROMPT_MM (half by default; rows: the decode products): a prompt's products of a type without the int8 tiles (Q5_K ...) through the matrix
    /// expanded to half and one GEMM, not the decode products eight rows a launch (512 launches a 4,096-row pass)
    prompt_half: bool,
    /// NS_QW4_STAGE_ORDER=late: a prompt layer's staging copy for the next layer started after the layer's own
    /// uploads and kernels are queued (moe_grouped)
    stage_late: bool,
    /// NS_QW4_FUSE=0: one-row passes through the separate launches, not the fused ones
    fuse: bool,
    /// the fused hyper-connection read's arrival counter (a u32, zero between launches; NS_QW4_HC_FUSE=1: on)
    hc_cnt: Option<DevBuf>,
    /// the n-gram rows' reader threads (asleep between passes)
    io: cpu::Pool,
    /// the prefetch's readers (feed_until: the next pass's n-gram rows while a pass reads its own on `io`)
    io_next: cpu::Pool,
    /// the silo variant's own reader of those rows, when this GPU's variant has one (ple::gather; NS_QW4_ROWS_SILO=0: not taken)
    rows_read: Option<ple::RowsRead>,
    /// a variant's prompt experts for a GGUF (ns_qw4s_gguf_moe_scratch, ns_qw4s_gguf_moe: silo.h), when it has them
    gguf_moe: Option<(GgufMoeScratch, GgufMoe)>,
    /// pinned staging for a pass's uploads, its device address: the token rows (raw, `chunk` of them) then the n-gram
    /// embedding [chunk][n_embd] f32; and the ids 0..chunk on the device (the token rows' kernel reads the staged rows)
    stage: Mutex<(HostBuf, DevBuf)>,
    stage_ple: usize,
    local_ids: DevBuf,
    mtp: Option<Mtp>,
    /// tokens drafted a step (NS_QW4_DRAFTS)
    drafts: usize,
    /// prompt-lookup echo policy (NS_QW4_ECHO)
    echo: Option<EchoPol>,
    /// maximum speculative tokens verified in one pass (max of MTP drafts and echo max)
    verify_max: usize,
    /// permanent DeltaNet rollback snapshots pre-allocated per session (`drafts` when the arena hosts echo snapshots)
    snap_perm: usize,
    /// the vision tower (a projector beside the model), its weights read on demand
    vision: Option<Vision>,
    /// the pictures prompts name (`add_picture`), by key: the tower's rows
    pictures: Mutex<std::collections::HashMap<u32, Arc<Pic>>>,
    /// the id a picture's cell hashes as in the n-gram embedding (`ple.image_token_id`, `<|image_pad|>`)
    image_token: u32,
}

/// What the vision tower made of a picture: its cells' rows [nx * ny][n_embd] (float32, host) and its grid
struct Pic {
    rows: Vec<f32>,
    nx: usize,
    ny: usize,
    /// when a prompt last named it (`pic_tick`): the longest unnamed goes first
    used: std::sync::atomic::AtomicU64,
}

/// Pictures kept (each n x 8 KiB of host memory, ~8 MiB at 1,024 cells). A prompt's pictures are given one by one before
/// it runs, so one with more than this many cannot be read
const PICS_KEPT: usize = 48;

/// A new number per call, for `Pic::used`
fn pic_tick() -> u64 {
    static T: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    T.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A picture kept under `key`, the longest unnamed ones dropped for it: never an arbitrary one, which may be another
/// picture of the prompt being prepared
fn keep_pic(m: &mut std::collections::HashMap<u32, Arc<Pic>>, key: u32, p: Pic) {
    while m.len() >= PICS_KEPT && !m.contains_key(&key) {
        let Some(old) = m.iter().min_by_key(|(_, p)| p.used.load(std::sync::atomic::Ordering::Relaxed)).map(|(k, _)| *k) else { break };
        m.remove(&old);
    }
    m.insert(key, Arc::new(p));
}

#[cfg(test)]
mod pic_tests {
    use super::*;

    #[test]
    fn a_prompts_pictures_stay_while_older_ones_go() {
        let pic = || Pic { rows: vec![], nx: 1, ny: 1, used: pic_tick().into() };
        let mut m = std::collections::HashMap::new();
        for k in 0..PICS_KEPT as u32 {
            keep_pic(&mut m, k, pic());
        }
        // a prompt names picture 0 (kept before) and six new ones
        m[&0].used.store(pic_tick(), std::sync::atomic::Ordering::Relaxed);
        for k in 1000..1006 {
            keep_pic(&mut m, k, pic());
        }
        assert_eq!(m.len(), PICS_KEPT);
        assert!(m.contains_key(&0) && (1000..1006).all(|k| m.contains_key(&k)));
        assert!((1..7).all(|k| !m.contains_key(&k)), "the longest unnamed went");
    }
}

/// The vision tower's file and its weights in host memory while pictures come (dropped after `idle` without one by a
/// watcher thread)
struct Vision {
    path: std::path::PathBuf,
    held: Arc<Mutex<Option<(Arc<vision::Tower>, Instant)>>>,
    idle: std::time::Duration,
}

impl Vision {
    fn new(path: std::path::PathBuf) -> Vision {
        let idle = std::time::Duration::from_secs(env_usize("NS_QW4_VISION_IDLE_S").unwrap_or(300) as u64);
        let held: Arc<Mutex<Option<(Arc<vision::Tower>, Instant)>>> = Arc::new(Mutex::new(None));
        let watch = Arc::downgrade(&held);
        if !idle.is_zero() {
            let _ = std::thread::Builder::new().name("qwen4-vision-idle".into()).spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_secs(5));
                let Some(h) = watch.upgrade() else { return };
                let mut h = h.lock().unwrap();
                if h.as_ref().is_some_and(|(_, at)| at.elapsed() >= idle) {
                    *h = None;
                }
            });
        }
        Vision { path, held, idle }
    }

    /// The tower's weights, read from the file when they are not held
    fn tower(&self, log: &mut dyn FnMut(String)) -> Result<Arc<vision::Tower>> {
        let mut h = self.held.lock().unwrap();
        if let Some((t, at)) = h.as_mut() {
            *at = Instant::now();
            return Ok(t.clone());
        }
        let t0 = Instant::now();
        let t = Arc::new(vision::Tower::load(&self.path)?);
        log(format!("qwen4 vision: {} blocks, {:.2} GiB read from {} in {:.2} s", t.blocks(), t.bytes as f64 / (1u64 << 30) as f64, self.path.display(),
                    t0.elapsed().as_secs_f64()));
        if !self.idle.is_zero() {
            *h = Some((t.clone(), Instant::now()));
        }
        Ok(t)
    }
}

/// The projector beside the model (NS_QW4_VISION, else the first `mmproj*.gguf` in its folder; NS_QW4_VISION=0: none)
fn vision_path(f: &Gguf) -> Option<std::path::PathBuf> {
    match std::env::var("NS_QW4_VISION") {
        Ok(v) if v == "0" => return None,
        Ok(v) if !v.is_empty() => return Some(v.into()),
        _ => {}
    }
    let dir = f.paths.first()?.parent()?;
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("mmproj") && n.ends_with(".gguf"))).collect();
    found.sort();
    found.into_iter().next()
}

/// A picture token's (key, index)
fn picture_of(id: u32) -> Option<(u32, usize)> {
    let mask = (1u32 << PICTURE_INDEX_BITS) - 1;
    (id & PICTURE_TOKEN != 0).then(|| (id & !PICTURE_TOKEN & !mask, (id & mask) as usize))
}

/// A picture's cells in a session: from cell `start`, `cols` x `rows` of them. Its M-RoPE positions are (base, base +
/// row, base + column), base its first cell's text position; the text after it goes on from base + max(cols, rows)
#[derive(Clone, Copy, Debug, PartialEq)]
struct Span {
    start: usize,
    cols: usize,
    rows: usize,
}

impl Span {
    fn len(&self) -> usize {
        self.cols * self.rows
    }
}

/// A cell's M-RoPE position (t, h, w) with the session's pictures (llama.cpp's for Qwen-VL: a text cell's three equal)
fn rope_pos(spans: &[Span], cell: usize) -> [i32; 3] {
    let mut shift = 0;
    for sp in spans {
        if cell < sp.start {
            break;
        }
        if cell < sp.start + sp.len() {
            let base = (sp.start - shift) as i32;
            let i = cell - sp.start;
            return [base, base + (i / sp.cols) as i32, base + (i % sp.cols) as i32];
        }
        shift += sp.len() - sp.cols.max(sp.rows);
    }
    let p = (cell - shift) as i32;
    [p, p, p]
}

/// A pass's rotary positions when its session holds pictures: the rows' [3][t] and the indexer groups' first cells'
/// [3][g1 - g0] (groups g0 = p0 / group .. g1 = (p0 + t) / group), int32 on the card
struct RopeRows {
    pos3: DevBuf,
    gpos: DevBuf,
}

/// A QSA layer's caches: K and V [kv heads][cap][head] half, the indexer's raw keys [cap][d] and its groups' compressed
/// keys [cap / group][d], float32
struct QsaCache {
    k: DevBuf,
    v: DevBuf,
    iraw: DevBuf,
    ick: DevBuf,
    /// NS_QW4_KV=sjk4: the sealed 4-bit cache; k and v are then views of the session's half scratch (shared by the
    /// layers), the positions a layer's attention reads decoded into it first
    sj: Option<Sj>,
}

/// llamAmpere's SJ-KVaRN 4/4 records (kernels/llm/qwen4/qw4.cu): a record per (group of SJ_G positions past the sink,
/// KV head), the newest positions in a half ring of SJ_RING rows, the first SJ_S in a half sink, the sealed groups'
/// count on the device
struct Sj {
    rec: DevBuf,
    /// the records' pinned host memory when NS_QW4_SJ_HOST puts them there (rec its device view; read over the bus)
    _host: Option<nextcuda_core::HostBuf>,
    rk: DevBuf,
    rv: DevBuf,
    sk: DevBuf,
    sv: DevBuf,
    sealed: DevBuf,
    bits: DevBuf,
    ngmax: usize,
    /// records in host memory: their scales mirrored in VRAM, [group][KV head] of SJ_HDR bytes (the seal writes both; a
    /// decode step's keys read only their codes over the bus)
    hdr: Option<DevBuf>,
    /// and a hot pool of their codes (llamAmpere's QSA CLOCK paging): a decode pass's selections copied into VRAM cells
    /// once, read there while they stay selected
    pool: Option<SjPool>,
}

/// cells [c][KV head][256] (K codes, V codes), the position's cell (or -1), the cell's position, the pass that last
/// used it, (CLOCK hand, pass)
struct SjPool {
    cells: DevBuf,
    map: DevBuf,
    owner: DevBuf,
    stamp: DevBuf,
    st: DevBuf,
    n: usize,
}

impl SjPool {
    fn new(gpu: &Arc<Gpu>, n: usize, hk: usize, positions: usize) -> Result<SjPool> {
        let p = SjPool { cells: DevBuf::new(gpu, n * hk * SJ_D_ROW)?, map: DevBuf::new(gpu, positions * 4)?, owner: DevBuf::new(gpu, n * 4)?,
                         stamp: DevBuf::new(gpu, n * 4)?, st: DevBuf::new(gpu, 8)?, n };
        p.stamp.fill(0)?;
        p.st.fill(0)?;
        p.clear()?;
        Ok(p)
    }
    /// every entry dropped (the records rewritten other than by a seal)
    fn clear(&self) -> Result<()> {
        self.map.fill(0xff)?;
        self.owner.fill(0xff)
    }
    /// bytes a session's pool of n cells, apart from its map (4 bytes a position)
    fn bytes(n: usize, hk: usize) -> usize {
        n * (hk * SJ_D_ROW + 8) + 8
    }
}

/// NS_QW4_SJ_POOL: the hot pool's cells (tokens) a sealed cache in host memory (default 32,768, as llamAmpere; 0: none)
fn sj_pool_cells() -> usize {
    if !sj_hdr_on() {
        return 0;
    }
    env_usize("NS_QW4_SJ_POOL").unwrap_or(32768)
}

impl Sj {
    fn hdr_ptr(&self) -> *mut std::ffi::c_void {
        self.hdr.as_ref().map_or(std::ptr::null_mut(), |h| h.ptr())
    }
    fn map_ptr(&self) -> *mut i32 {
        self.pool.as_ref().map_or(std::ptr::null_mut(), |p| p.map.ptr().cast())
    }
}

const SJ_S: usize = 128;
const SJ_G: usize = 128;
const SJ_REC: usize = 35072;
/// a record's scales (its bytes past the codes, 2 x SJ_G x SJ_D / 2)
const SJ_HDR: usize = SJ_REC - SJ_G * SJ_D_ROW;
const SJ_D_ROW: usize = 256;
/// a group is sealed once it ends this many positions before a pass (a draft's positions past the accepted ones stay in the ring)
const SJ_MARGIN: usize = 16;
/// the dense attention's scratch rows (the sealed cache): at least the indexer's budget, a group's tail and a pass
const SJ_SCRATCH: usize = 4096;

/// NS_QW4_KV=sjk4: the attention cache as llamAmpere's SJ-KVaRN 4/4 records (f16 / unset: half rows)
/// NS_QW4_SJ_INKERNEL=1 (a check): prompt rows' sparse attention decoding each tile in the kernel, not once into a buffer
fn sj_inkernel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_QW4_SJ_INKERNEL").is_ok_and(|v| v == "1"))
}
fn adapt_decay() -> f32 {
    static D: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("NS_QW4_ADAPT_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.9f32).clamp(0.0, 1.0))
}

/// NS_QW4_RINGPROF: the ring thread's layers - the experts it computed, its time on them, its wait for the post - every
/// 4,096 layers
fn ring_prof(n: usize, tw: Instant, t0: Instant) {
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static ACC: Mutex<(u64, u64, f64, f64, f64)> = Mutex::new((0, 0, 0.0, 0.0, 0.0));
    if !*ON.get_or_init(|| std::env::var("NS_QW4_RINGPROF").is_ok()) {
        return;
    }
    let mut a = ACC.lock().unwrap();
    let work = tw.elapsed().as_secs_f64() * 1e6;
    a.0 += 1;
    a.1 += n as u64;
    a.2 += work;
    a.3 += (t0.elapsed().as_secs_f64() * 1e6 - work).max(0.0);
    if n > 0 {
        a.4 += work;
    }
    if a.0 % 4096 == 0 {
        eprintln!("[ringprof] {:.2} experts a layer, {:.1} us of work a layer ({:.1} us a layer with work), {:.1} us waiting for posts",
                  a.1 as f64 / a.0 as f64, a.2 / a.0 as f64, a.4 / a.0.max(1) as f64, a.3 / a.0 as f64);
    }
}

/// BF16 values (rows of whole 32-value blocks) as Q8_0 blocks (nextcuda_gguf's quantizer)
fn bf16_to_q8_0(b: &[u8]) -> Vec<u8> {
    let v: Vec<f32> = b.chunks_exact(2).map(|c| nextcuda_gguf::quant::bf16_val(u16::from_le_bytes([c[0], c[1]]))).collect();
    let mut out = Vec::with_capacity(v.len() / 32 * 34);
    nextcuda_gguf::quant::q8_0(&v, &mut out);
    out
}

/// NS_QW4_RING_GRAPH=0: a decode pass with the CPU's ring not captured or replayed as a CUDA graph
fn ring_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_QW4_RING_GRAPH").map_or(true, |v| v != "0"))
}

/// NS_QW4_DEC_SILO=0: decode's NVFP4 experts on this engine's own float kernels, not the silo's integer ones
fn dec_silo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_QW4_DEC_SILO").map_or(true, |v| v != "0"))
}
fn chunk_env() -> usize {
    env_usize("NS_QW4_CHUNK").unwrap_or(512).clamp(32, 16384)
}
fn sj_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_QW4_KV").is_ok_and(|v| v == "sjk4" || v == "sjkvarn4" || v == "4"))
}
/// the sealed cache's prompt attention over the packed union of the rows' selected positions (NS_QW4_SJ_UNION=0: over
/// the selected 32-key tiles)
fn sj_union_on() -> bool {
    static U: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *U.get_or_init(|| std::env::var("NS_QW4_SJ_UNION").map_or(true, |v| v != "0"))
}
/// NS_QW4_SKIP (timing ablation only: the output is wrong): parts of the pass left out - hcr, hcw, gdn, qsa, moe
/// NS_QW4_TWICE=part,...: a timing check - these pure parts of a pass run twice (output and routing unchanged; the
/// pass's extra time is the part's cost in the graphs): hcr, proj, moex, shared, sparse, head
fn reps(part: &str) -> usize {
    static S: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    1 + usize::from(S.get_or_init(|| std::env::var("NS_QW4_TWICE").map(|v| v.split(',').map(|x| x.trim().to_string()).collect()).unwrap_or_default()).iter().any(|x| x == part))
}
/// NS_QW4_HC2=0: the hyper-connection read's older kernels (norm, gate, up-mix: 3 launches) at 1 to 4 rows too
/// NS_QW4_I8_TWO=1: every int8 product with the activations' two terms (else one, but in the hyper-connection reads)
fn i8_two() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_QW4_I8_TWO") == Some(1))
}

/// NS_QW4_HC_MIX=0: a long pass's hyper-connection up product and mix as two launches (mm_mix off)
fn hc_mix_off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_QW4_HC_MIX") == Some(0))
}

fn hc2_on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| !std::env::var("NS_QW4_HC2").is_ok_and(|v| v == "0"))
}
fn skip(part: &str) -> bool {
    static S: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    S.get_or_init(|| std::env::var("NS_QW4_SKIP").map(|v| v.split(',').map(|x| x.trim().to_string()).collect()).unwrap_or_default()).iter().any(|x| x == part)
}
/// the sealed records in pinned host memory, read by the GPU over the bus (llamAmpere's host KV paging, without its hot
/// pool): NS_QW4_SJ_HOST=1 always, 0 never; default past 64K of context, where VRAM for experts is short (494K: 6,418
/// -> 9,032 experts in VRAM, decode 48.6 -> 85.8 tok/s, prompt -5%; 128K: decode +5%, prompt -3.5%)
/// MemAvailable, bytes (0 unknown)
fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<usize>().ok())
        .map_or(0, |kb| kb * 1024)
}
/// NS_QW4_SJ_HDR=0: records in host memory read their scales over the bus too (no VRAM mirror)
fn sj_hdr_on() -> bool {
    std::env::var("NS_QW4_SJ_HDR").map_or(true, |v| v != "0")
}
fn sj_host(ctx: usize) -> bool {
    sj_on() && match std::env::var("NS_QW4_SJ_HOST").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => ctx > 65536,
    }
}
/// the drafts' (MTP layer's) cache as half rows under the sealed cache: NS_QW4_SJ_DRAFT=0 always, =1 never (sealed as
/// the layers'), default up to 128K tokens. llamAmpere never puts its draft cache in SJ-KVaRN (tq5_0 / turbo4 a token);
/// sealed, the drafts lose ~10% of their acceptance (10K: 147 of 197 against 162 of 199)
fn sj_draft_half(ctx: usize) -> bool {
    match std::env::var("NS_QW4_SJ_DRAFT").as_deref() {
        Ok("0") => true,
        Ok("1") => false,
        _ => ctx <= 131072,
    }
}
/// the newest positions kept as half rows, never sealed: NS_QW4_SJ_TAIL (default 4,096, llamAmpere's staging tail; at
/// least SJ_MARGIN) - the recent context the attention leans on most stays exact
fn sj_tail() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("NS_QW4_SJ_TAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(4096usize).max(SJ_MARGIN))
}
/// rows x (its address, its floats) a scope's products share: their half copy at xh and (a long pass's int8 products) their
/// int8 terms at xq - hi [t][k], lo [t][k], the scales [t]; 0 none - each filled (the _ok flags) by the first that wants it
#[derive(Clone, Copy)]
struct Rows {
    x: usize,
    len: usize,
    xh: usize,
    xh_ok: bool,
    xq: usize,
    xq_ok: bool,
}

/// half_rows' scope: its rows forgotten when it ends
struct HalfGuard<'a>(&'a Mutex<Option<Rows>>);
impl Drop for HalfGuard<'_> {
    fn drop(&mut self) {
        *self.0.lock().unwrap() = None;
    }
}

/// NS_QW4_DENSE_I8 (default on; 0: half GEMMs): a long prompt pass's quantized dense products on the silo's int8 tensor
/// cores (i8gemm.cu), a layer's matrices turned to int8 once for all its sub-chunks (Blackwell: the FP4 silo's cards).
/// 5070: a 28K prompt's GEMMs 2.41 -> 1.61 s on the GPU, 4,115 -> 4,195 tok/s, 59K 4,350 -> 4,425; KL 0.028
fn dense_i8_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_QW4_DENSE_I8").map_or(true, |v| v != "0"))
}

/// NS_QW4_I8_CACHE_MIB (default 64; a layer of the 35B-A3B: 37-43 MiB): a long pass's room for its layer's matrices in int8 (NS_QW4_DENSE_I8)
fn i8_cache_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize("NS_QW4_I8_CACHE_MIB").unwrap_or(64) << 20)
}

/// NS_QW4_SWAP_BEHIND (default on): the expert cache's swaps copied while decode runs (adapt)
fn swap_behind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_QW4_SWAP_BEHIND").map_or(true, |v| v != "0"))
}

/// NS_QW4_GDN_CHUNK (default on): a prompt pass's DeltaNet on the silo's chunked kernels
fn gdn_chunk_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_QW4_GDN_CHUNK").map_or(true, |v| v != "0"))
}
/// a long prompt pass's MoE rows a launch (NS_QW4_MOE_ROWS, default 8192; 5070, 24,850 tokens: 2,048 2,531 tok/s,
/// 8,192 2,863, 16,384 2,555 - the larger arena's lent slots cost more than the longer products gain)
fn moe_rows() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| env_usize("NS_QW4_MOE_ROWS").unwrap_or(8192).max(64))
}
/// the ring's rows: the tail, a prompt chunk, a group being sealed and slack (NS_QW4_SJ_RING: more)
fn sj_ring(chunk: usize) -> usize {
    let r = std::env::var("NS_QW4_SJ_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize);
    r.max(sj_tail() + chunk + 3 * SJ_G).next_multiple_of(SJ_G)
}

/// A conversation: per DeltaNet its recurrent matrices and convolution rows, per QSA layer its caches, the PLE
/// convolution's rows and the tokens read (the n-gram hashes read the last ones)
pub struct QSession {
    pos: usize,
    max_ctx: usize,
    gdn: Vec<(DevBuf, DevBuf)>,
    qsa: Vec<QsaCache>,
    ple: DevBuf,
    hist: Vec<u32>,
    last_rows: usize,
    draft: Option<DraftState>,
    /// the pictures' cells read, in order (none: every position is its cell, the text-only path)
    spans: Vec<Span>,
    /// NS_QW4_KV=sjk4: the half scratch K, V [kv heads][cap][head] the layers' attention reads, and the selection bits
    _scr: Option<(DevBuf, DevBuf, DevBuf)>,
}

impl SessionState for QSession {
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

struct QDecoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    draft: bool,
    drafts: Vec<u32>,
    drafted: u64,
    accepted: u64,
    cf: CopyFirst,
    ix: echo::Echo,
    ad: Adaptive,
}

/// llamAmpere's adaptive draft depth (common/speculative-adaptive.h; its qwen4 MTP default: n-max 4, n-min-adaptive 3):
/// the depth starts at the floor, climbs one after climb(depth) verifies in a row accepted every draft, and drops one
/// once the drafts rejected since add up to max(5 depth, 20). The ceiling is NS_QW4_DRAFTS, the floor
/// NS_QW4_DRAFT_MIN (3; 0: no controller, always the ceiling)
#[derive(Default)]
struct Adaptive {
    floor: usize,
    cur: usize,
    climb: usize,
    drop: usize,
}

impl Adaptive {
    fn new(cap: usize) -> Adaptive {
        let floor = env_usize("NS_QW4_DRAFT_MIN").unwrap_or(3);
        Adaptive { floor, cur: if floor == 0 { cap } else { floor.min(cap.max(1)) }, ..Default::default() }
    }
    fn depth(&self, cap: usize) -> usize {
        if self.floor == 0 { cap } else { self.cur.min(cap) }
    }
    fn update(&mut self, drafted: usize, accepted: usize, cap: usize) {
        if self.floor == 0 || drafted == 0 {
            return;
        }
        let floor = self.floor.max(1);
        if accepted >= drafted {
            self.drop = 0;
            let need = match self.cur { 1 => 2, 2 => 4, 3 => 6, 4 => 5, 5 => 4, 6 => 3, _ => 2 };
            self.climb += 1;
            if self.cur < cap && self.climb >= need {
                self.cur += 1;
                self.climb = 0;
            }
        } else {
            self.climb = 0;
            if self.cur > floor {
                self.drop += drafted - accepted;
                if self.drop >= (self.cur * 5).max(20) {
                    self.cur -= 1;
                    self.drop = 0;
                }
            }
        }
    }
}

/// llamAmpere's copy-first (common/speculative-copy.h, its qwen4 defaults: LLAMA_SPEC_COPY_FIRST=4, _MIN 8, _START 3,
/// _COOL 2, _SRC all): when the last `min` tokens (the pending one included) repeat an earlier stretch of the session
/// (prompt or reply), the round verifies up to `max` tokens read from that stretch and the MTP layer does not draft -
/// a summary quoting its source, code repeating itself. The span starts at `start` and doubles after a full accept; a
/// partial accept drops it back, and one of less than half starts a cool-down (`cool` rounds, doubling per poor span in
/// a row). NS_QW4_COPY_FIRST=0: off
#[derive(Default)]
struct CopyFirst {
    max: usize,
    min: usize,
    start: usize,
    cool_base: usize,
    span: usize,
    cool: usize,
    fail: u32,
    hot: bool,
    /// the span verified this round (0: the MTP layer drafted)
    n: usize,
}

impl CopyFirst {
    fn from_env() -> CopyFirst {
        CopyFirst { max: env_usize("NS_QW4_COPY_FIRST").unwrap_or(4).min(16), min: env_usize("NS_QW4_COPY_FIRST_MIN").unwrap_or(8).clamp(2, 64),
                    start: env_usize("NS_QW4_COPY_FIRST_START").unwrap_or(3).max(1), cool_base: env_usize("NS_QW4_COPY_FIRST_COOL").unwrap_or(2), ..Default::default() }
    }
    /// the span to try this round (0: none); counts down a cool-down
    fn want(&mut self, cap: usize) -> usize {
        if self.max == 0 {
            return 0;
        }
        if self.cool > 0 {
            self.cool -= 1;
            return 0;
        }
        let w = if self.hot { self.max } else { self.max.min(if self.span > 0 { self.span } else { self.start }) };
        w.min(cap)
    }
    /// the most recent earlier occurrence of hist ++ [last]'s last `min` tokens: the `n` tokens after it (read on
    /// through the proposed span itself, so a periodic repeat continues)
    fn propose(&self, hist: &[u32], last: u32, n: usize) -> Vec<u32> {
        let h = hist.len();
        let mut span = Vec::new();
        if n == 0 || h == 0 {
            return span;
        }
        let mut next = None;
        for p in (0..h).rev() {
            if hist[p] != last {
                continue;
            }
            let mut len = 1;
            while len < self.min && p >= len && hist[p - len] == hist[h - len] {
                len += 1;
            }
            if len >= self.min {
                next = Some(p + 1);
                break;
            }
        }
        let Some(next) = next else { return span };
        for i in 0..n {
            let k = next + i;
            span.push(if k < h { hist[k] } else if k == h { last } else { span[k - h - 1] });
        }
        span
    }
    fn on_accept(&mut self, acc: usize) {
        let n = std::mem::take(&mut self.n);
        let acc = acc.min(n);
        let cur = if self.span > 0 { self.span } else { self.start };
        if acc >= n {
            self.fail = 0;
            if n >= 4 {
                self.hot = true;
            }
            self.span = self.max.min(cur.max(n) * 2);
            return;
        }
        self.span = self.start;
        if acc * 2 < n {
            self.hot = false;
            if self.cool_base > 0 {
                self.fail = (self.fail + 1).min(8);
                self.cool = 64.min(self.cool_base << (self.fail - 1));
            }
        } else {
            self.fail = 0;
        }
    }
}

impl DecoderState for QDecoder {
    fn drafts(&self) -> (u64, u64) {
        (self.drafted, self.accepted)
    }
    fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A conversation's whole state in host memory: the tokens read, then every buffer's live bytes in session order
struct QCheckpoint {
    pos: usize,
    hist: Vec<u32>,
    bufs: Vec<Vec<u8>>,
    bytes: usize,
    spans: Vec<Span>,
}

const MAGIC: &[u8; 8] = b"NSQWEN41";
/// a checkpoint with pictures: the spans after the tokens (one without keeps the first form, so the disk cache stays valid)
const MAGIC2: &[u8; 8] = b"NSQWEN42";

impl CheckpointState for QCheckpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(if self.spans.is_empty() { MAGIC } else { MAGIC2 })?;
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        w.write_all(&(self.hist.len() as u64).to_le_bytes())?;
        for t in &self.hist {
            w.write_all(&t.to_le_bytes())?;
        }
        if !self.spans.is_empty() {
            w.write_all(&(self.spans.len() as u64).to_le_bytes())?;
            for sp in &self.spans {
                for v in [sp.start, sp.cols, sp.rows] {
                    w.write_all(&(v as u64).to_le_bytes())?;
                }
            }
        }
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

fn read_checkpoint(r: &mut dyn std::io::Read) -> std::io::Result<QCheckpoint> {
    let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b) as usize)
    };
    let mut m = [0u8; 8];
    r.read_exact(&mut m)?;
    if &m != MAGIC && &m != MAGIC2 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a qwen4 checkpoint"));
    }
    let pos = u(r)?;
    let nh = u(r)?;
    let mut hist = Vec::with_capacity(nh);
    for _ in 0..nh {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        hist.push(u32::from_le_bytes(b));
    }
    let mut spans = Vec::new();
    if &m == MAGIC2 {
        for _ in 0..u(r)? {
            spans.push(Span { start: u(r)?, cols: u(r)?, rows: u(r)? });
        }
    }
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
    Ok(QCheckpoint { pos, hist, bufs, bytes, spans })
}

fn sess(s: &Session) -> Result<&QSession> {
    s.get::<QSession>().ok_or_else(|| e("a session of another engine"))
}
fn sess_mut(s: &mut Session) -> Result<&mut QSession> {
    s.get_mut::<QSession>().ok_or_else(|| e("a session of another engine"))
}

/// The tensor a weight is stored in and its rows (first, count): the weight itself, or - llama.cpp's converter writes the
/// products that read one input as one weight, [a rows | b rows] - its rows of `attn_qkv_gate` (the DeltaNet's qkv,
/// then z), `ssm_beta_alpha` (beta, then alpha) or `hc_*_down_inject` (the gate's rank rows, then the injection's)
fn resolve<'f>(f: &'f Gguf, g: &Geometry, name: &str) -> Option<(&'f Tensor, usize, usize)> {
    if let Some(t) = f.tensor(name) {
        let rows = if t.shape.len() >= 2 { t.shape[0] as usize } else { 1 };
        return Some((t, 0, rows));
    }
    let (blk, rest) = name.rsplit_once('.').map(|(a, _)| a).and_then(|a| a.rsplit_once('.'))?;
    let kd = g.gdn_k_heads * g.gdn_dim;
    let vd = g.gdn_v_heads * g.gdn_dim;
    let (merged, r0, rows) = match rest {
        "attn_qkv" => ("attn_qkv_gate", 0, 2 * kd + vd),
        "attn_gate" => ("attn_qkv_gate", 2 * kd + vd, vd),
        "ssm_beta" => ("ssm_beta_alpha", 0, g.gdn_v_heads),
        "ssm_alpha" => ("ssm_beta_alpha", g.gdn_v_heads, g.gdn_v_heads),
        "hc_attn_down" => ("hc_attn_down_inject", 0, g.hc_rank),
        "hc_attn_inject" => ("hc_attn_down_inject", g.hc_rank, g.hc),
        "hc_ffn_down" => ("hc_ffn_down_inject", 0, g.hc_rank),
        "hc_ffn_inject" => ("hc_ffn_down_inject", g.hc_rank, g.hc),
        _ => return None,
    };
    let t = f.tensor(&format!("{blk}.{merged}.weight"))?;
    (t.shape.len() == 2 && r0 + rows <= t.shape[0] as usize).then_some((t, r0, rows))
}

/// The MTP file beside a model that has no MTP layer of its own: NS_QW4_MTP_FILE, else the first `mtp-*.gguf` in the
/// model's folder (unsloth's standalone MTP layers: `mtp-Qwen4-35B-A3B-Q5_K.gguf` ...)
fn mtp_path(f: &Gguf) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("NS_QW4_MTP_FILE") {
        return (!p.is_empty()).then(|| p.into());
    }
    let dir = f.paths.first()?.parent()?;
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("mtp-") && n.ends_with(".gguf"))).collect();
    found.sort();
    found.into_iter().next()
}

/// The expert profile (Basalt's format): `1, layers, experts, n, n` (u32), then n (layer, expert) pairs (u16) hottest
/// first
fn read_profile(p: &std::path::Path, layers: usize, experts: usize) -> std::result::Result<Vec<(usize, usize)>, String> {
    let b = std::fs::read(p).map_err(|x| format!("{}: {x}", p.display()))?;
    if b.len() < 20 {
        return Err(format!("{}: too short", p.display()));
    }
    let u = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
    if u(0) != 1 || u(1) != layers || u(2) != experts {
        return Err(format!("{}: a profile of {}x{} (this model is {layers}x{experts})", p.display(), u(1), u(2)));
    }
    let n = u(4);
    if b.len() < 20 + 4 * n {
        return Err(format!("{}: truncated", p.display()));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = 20 + 4 * i;
        let l = u16::from_le_bytes([b[o], b[o + 1]]) as usize;
        let x = u16::from_le_bytes([b[o + 2], b[o + 3]]) as usize;
        if l < layers && x < experts {
            out.push((l, x));
        }
    }
    Ok(out)
}

fn write_profile(p: &std::path::Path, layers: usize, experts: usize, ranked: &[(usize, usize)]) -> std::io::Result<()> {
    let mut b = Vec::with_capacity(20 + 4 * ranked.len() + 4 * layers * experts);
    for v in [1u32, layers as u32, experts as u32, ranked.len() as u32, ranked.len() as u32] {
        b.extend(v.to_le_bytes());
    }
    let mut rank = vec![-1i32; layers * experts];
    for (i, (l, x)) in ranked.iter().enumerate() {
        b.extend((*l as u16).to_le_bytes());
        b.extend((*x as u16).to_le_bytes());
        rank[l * experts + x] = i as i32;
    }
    for r in rank {
        b.extend(r.to_le_bytes());
    }
    let tmp = p.with_extension("tmp");
    std::fs::write(&tmp, &b)?;
    std::fs::rename(&tmp, p)
}

const MV_ROWS: usize = 16;

type GgufMoeScratch = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> usize;
#[allow(clippy::type_complexity)]
type GgufMoe = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, *const u64, *const i32, i64, *const i32, *const i32, *const f32, i64, i64, i64, i64, i64,
                                    *mut c_void, usize, *mut f32) -> c_int;
/// the rows a pass runs in the arena of its own when prompt passes borrow the experts' slots (decode, verify, a short turn)
const LEND_BASE_ROWS: usize = 64;

impl<'g> Qwen4<'g> {
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Qwen4<'g>> {
        let t0 = Instant::now();
        let mut g = Geometry::read(f).map_err(e)?;
        let k = ffi::api()?;
        let gpu = gpus.last().ok_or_else(|| e("no GPU"))?.clone();
        if gpus.len() > 1 {
            log(format!("qwen4: one card - {} (the others unused)", gpu.name));
        }
        // the MTP layer from a file beside the model when the model has none (the NVFP4 pack: unsloth's standalone
        // `mtp-Qwen4-35B-A3B-*.gguf`, blk.40 alone taken from it), unless drafting is off
        let drafts = env_usize("NS_QW4_DRAFTS").unwrap_or(1).min(7);
        let ml = g.layers;
        let side: Option<Gguf> = if o.draft && drafts > 0 && f.tensor(&format!("blk.{ml}.nextn.eh_proj.weight")).is_none() {
            match mtp_path(f) {
                Some(p) => match Gguf::open(&p) {
                    Ok(m) if m.architecture() == ARCH && m.tensor(&format!("blk.{ml}.nextn.eh_proj.weight")).is_some() => {
                        log(format!("qwen4: the MTP layer from {}", p.display()));
                        Some(m)
                    }
                    Ok(_) => {
                        log(format!("qwen4: {} holds no blk.{ml} MTP layer of {ARCH}; no drafts", p.display()));
                        None
                    }
                    Err(x) => {
                        log(format!("qwen4: {}: {} - no drafts", p.display(), x.0));
                        None
                    }
                },
                None => None,
            }
        } else {
            None
        };
        // (the MTP layer's cache counted in the plan as a GGUF's own is)
        if side.is_some() {
            g.mtp = true;
        }
        // NVFP4 (NS_QW4_LEND not 0): passes of up to NS_QW4_CHUNK rows (16384) in an arena lent by the experts' slab, the
        // arena of its own only for LEND_BASE_ROWS (decode, verify, a short turn); else an arena for NS_QW4_CHUNK (512)
        let lend_req = f.tensor("blk.0.ffn_exps.basalt").is_some() && std::env::var("NS_QW4_LEND").map_or(true, |v| v != "0");
        let chunk = env_usize("NS_QW4_CHUNK").unwrap_or(if lend_req { 16384 } else { 512 }).clamp(32, 65536);
        // a long pass's layers in sub-chunks (Basalt's 16K-row passes: each host expert over the bus once a pass, while
        // only the streams are the pass's size - a layer's parts at most NS_QW4_SUB rows at a time, 2048)
        let sub = env_usize("NS_QW4_SUB").unwrap_or(2048).clamp(MV_ROWS.max(32), 16384).min(chunk);
        g.chunk = sub;
        // a tensor of the model, else of the MTP file (only its blk.{ml} rows are asked for there)
        let get = |name: &str| f.tensor(name).or_else(|| side.as_ref().and_then(|m| m.tensor(name))).ok_or_else(|| e(format!("{name} missing")));
        // the file a tensor of `get` is in
        let file_of = |t: &Tensor| -> &Gguf {
            match &side {
                Some(m) if f.tensor(&t.name).is_none_or(|x| !std::ptr::eq(x, t)) => m,
                _ => f,
            }
        };
        // ---- the dense weights: one VRAM slab, each tensor at a 256-byte boundary (F16 convolution taps widened)
        let mut names: Vec<String> = vec!["output.weight".into(), "output_hc_norm.weight".into(), "output_hc_down.weight".into(), "output_hc_up.weight".into()];
        for l in 0..g.layers {
            // the weights one-row passes read as one product side by side in the slab (each a multiple of 256 bytes, so
            // nothing pads between): down and inject, gate and up, qkv and z, beta and alpha - as llama.cpp merges them
            let mut p: Vec<&str> = vec!["hc_attn_norm", "hc_attn_down", "hc_attn_inject", "hc_attn_up", "hc_ffn_norm", "hc_ffn_down", "hc_ffn_inject", "hc_ffn_up",
                                        "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp"];
            if g.recurrent[l] {
                p.extend(["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_conv1d", "ssm_norm", "ssm_out"]);
            } else {
                p.extend(["attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "indexer.q_proj", "indexer.k_proj", "indexer.q_norm",
                          "indexer.k_norm"]);
            }
            if g.ple_layer == Some(l) {
                p.extend(["ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d"]);
            }
            names.extend(p.iter().map(|p| format!("blk.{l}.{p}.weight")));
            if g.recurrent[l] {
                names.push(format!("blk.{l}.ssm_a"));
                names.push(format!("blk.{l}.ssm_dt.bias"));
            }
        }
        // the MTP layer (a GGUF's last block, or the file beside the model), unless drafting is off
        let want_mtp = o.draft && drafts > 0 && get(&format!("blk.{ml}.nextn.eh_proj.weight")).is_ok();
        if want_mtp {
            for p in ["hc_attn_norm", "hc_attn_down", "hc_attn_inject", "hc_attn_up", "hc_ffn_norm", "hc_ffn_down", "hc_ffn_inject", "hc_ffn_up", "ffn_gate_inp",
                      "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm",
                      "attn_k_norm", "indexer.q_proj", "indexer.k_proj", "indexer.q_norm", "indexer.k_norm", "nextn.eh_proj", "nextn.enorm", "nextn.hnorm",
                      "nextn.hc_head_norm", "nextn.hc_head_down", "nextn.hc_head_up"] {
                names.push(format!("blk.{ml}.{p}.weight"));
            }
        }
        // small convolution weights the kernels read as float32: F16 (unsloth's files) or BF16 (llamAmpere's)
        let widen = |t: &Tensor| matches!(t.ty, GType::F16 | GType::BF16) && t.shape.len() <= 2 && t.name.contains("conv1d");
        // the hyper-connections' BF16 matrices (a Basalt pack's) as Q8_0: half their bytes, which a decode token reads 40
        // times over (0.67 GB of the token's 3.0 at BF16), on the products' Q8_0 path (Basalt reads 8-bit copies of them
        // too: its hc8). NS_QW4_HC_BF16=1: as they are
        let hc_bf16 = std::env::var("NS_QW4_HC_BF16").is_ok_and(|v| v == "1");
        let narrow = |t: &Tensor| !hc_bf16 && t.ty == GType::BF16 && t.shape.len() == 2 && (t.name.contains(".hc_") || t.name.starts_with("output_hc_"))
            && !t.name.contains("_norm") && t.shape[1] % 32 == 0;
        let stored_bytes = |t: &Tensor| if widen(t) { t.elements() as usize * 4 } else if narrow(t) { t.elements() as usize / 32 * 34 } else { t.bytes as usize };
        // each name to the tensor that stores it and its rows: itself, or (llama.cpp's GGUFs) rows of a merged weight
        let src = |name: &str| -> Result<(&Tensor, usize, usize)> {
            resolve(f, &g, name).or_else(|| side.as_ref().and_then(|m| resolve(m, &g, name))).ok_or_else(|| e(format!("{name} missing")))
        };
        let mut stored: Vec<String> = Vec::new();
        for n in &names {
            let s = src(n)?.0.name.clone();
            if !stored.contains(&s) {
                stored.push(s);
            }
        }
        let mut at = Vec::with_capacity(stored.len());
        let mut total = 0usize;
        for n in &stored {
            let t = get(n)?;
            total = total.next_multiple_of(256);
            at.push(total);
            total += stored_bytes(t);
        }
        let slab = DevBuf::new(&gpu, total)?;
        let mut buf = Vec::new();
        for (n, off) in stored.iter().zip(&at) {
            let t = get(n)?;
            buf.resize(t.bytes as usize, 0);
            file_of(t).read_into(t, 0, &mut buf).map_err(|x| e(x.0))?;
            if widen(t) {
                let bf = t.ty == GType::BF16;
                let w: Vec<u8> = buf
                    .chunks(2)
                    .flat_map(|c| {
                        let h = u16::from_le_bytes([c[0], c[1]]);
                        if bf { f32::from_bits((h as u32) << 16) } else { ple::f16(h) }.to_le_bytes()
                    })
                    .collect();
                slab.write(*off, &w)?;
            } else if narrow(t) {
                slab.write(*off, &bf16_to_q8_0(&buf))?;
            } else {
                slab.write(*off, &buf)?;
            }
        }
        // a name's rows in the slab: [rows][cols]
        let place = |name: &str| -> Result<(DevBuf, GType, usize, usize)> {
            let (t, r0, rows) = src(name)?;
            let i = stored.iter().position(|n| *n == t.name).ok_or_else(|| e(format!("{name} not loaded")))?;
            let all_rows = if t.shape.len() >= 2 { t.shape[0] as usize } else { 1 };
            let cols = *t.shape.last().unwrap_or(&1) as usize;
            let bytes = stored_bytes(t);
            let rb = bytes / all_rows;
            if t.ty.rotated() && (r0 % 16 != 0 || rows % 16 != 0) {
                return Err(e(format!("{name}: rows {r0}.. of {}, an AI+ type's rows come 16 together", t.name)));
            }
            Ok((slab.view(at[i] + r0 * rb, rows * rb)?, if widen(t) { GType::F32 } else if narrow(t) { GType::Q8_0 } else { t.ty }, rows, cols))
        };
        let view = |name: &str| -> Result<DevBuf> { Ok(place(name)?.0) };
        let mat = |name: &str| -> Result<Mat> {
            let (buf, ty, rows, cols) = place(name)?;
            // NS_QW4_MATS: each dense matrix's type and size at load (blk.0's and the head)
            if std::env::var_os("NS_QW4_MATS").is_some() && (name.starts_with("blk.0.") || name.starts_with("blk.3.") || !name.starts_with("blk.")) {
                eprintln!("[mat] {name}: {} {rows} x {cols}, {:.2} MB", ty.name(), buf.len as f64 / 1e6);
            }
            Ok(Mat { buf, ty, rows, cols })
        };
        // two matrices that sit back to back in the slab, of one type and width, as one [a rows + b rows] (None: apart)
        let joined = |a: &str, b: &str| -> Result<Option<Mat>> {
            let (x, y) = (mat(a)?, mat(b)?);
            let start = x.buf.ptr() as usize - slab.ptr() as usize;
            if x.ty != y.ty || x.cols != y.cols || y.buf.ptr() as usize != x.buf.ptr() as usize + x.buf.len {
                return Ok(None);
            }
            Ok(Some(Mat { buf: slab.view(start, x.buf.len + y.buf.len)?, ty: x.ty, rows: x.rows + y.rows, cols: x.cols }))
        };
        let floats = |name: &str| -> Result<DevBuf> {
            let (buf, ty, _, _) = place(name)?;
            if ty != GType::F32 {
                return Err(e(format!("{name}: {} (float32 expected)", ty.name())));
            }
            Ok(buf)
        };
        let hc = |p: &str, inject: bool| -> Result<Hc> {
            Ok(Hc { norm: floats(&format!("{p}_norm.weight"))?, down: mat(&format!("{p}_down.weight"))?, up: mat(&format!("{p}_up.weight"))?,
                    inject: if inject { Some(mat(&format!("{p}_inject.weight"))?) } else { None },
                    down_inject: if inject { joined(&format!("{p}_down.weight"), &format!("{p}_inject.weight"))? } else { None } })
        };
        let _ = &view;
        let mk_layer = |l: usize, rec: bool| -> Result<Layer> {
            let n = |p: &str| format!("blk.{l}.{p}.weight");
            let mixer = if rec {
                Mixer::Gdn(Gdn { qkvz: joined(&n("attn_qkv"), &n("attn_gate"))?, ba: joined(&n("ssm_beta"), &n("ssm_alpha"))?,
                                 qkv: mat(&n("attn_qkv"))?, z: mat(&n("attn_gate"))?, alpha: mat(&n("ssm_alpha"))?, beta: mat(&n("ssm_beta"))?,
                                 a: floats(&format!("blk.{l}.ssm_a"))?, dt: floats(&format!("blk.{l}.ssm_dt.bias"))?, conv: floats(&n("ssm_conv1d"))?,
                                 norm: floats(&n("ssm_norm"))?, out: mat(&n("ssm_out"))? })
            } else {
                Mixer::Qsa(Qsa { q: mat(&n("attn_q"))?, k: mat(&n("attn_k"))?, v: mat(&n("attn_v"))?, o: mat(&n("attn_output"))?, q_norm: floats(&n("attn_q_norm"))?,
                                 k_norm: floats(&n("attn_k_norm"))?, idx_q: mat(&n("indexer.q_proj"))?, idx_k: mat(&n("indexer.k_proj"))?,
                                 idx_q_norm: floats(&n("indexer.q_norm"))?, idx_k_norm: floats(&n("indexer.k_norm"))? })
            };
            let ple = if g.ple_layer == Some(l) {
                Some(Ple { key: mat(&n("ple_key"))?, value: mat(&n("ple_value"))?, norm_key: floats(&n("ple_norm_key"))?, norm_query: floats(&n("ple_norm_query"))?,
                           norm_conv: floats(&n("ple_norm_conv"))?, conv: floats(&n("ple_conv1d"))? })
            } else {
                None
            };
            Ok(Layer { hc_attn: hc(&format!("blk.{l}.hc_attn"), true)?, hc_ffn: hc(&format!("blk.{l}.hc_ffn"), true)?, mixer, router: mat(&n("ffn_gate_inp"))?,
                       sh_gu: joined(&n("ffn_gate_shexp"), &n("ffn_up_shexp"))?, sh_gate: mat(&n("ffn_gate_shexp"))?, sh_up: mat(&n("ffn_up_shexp"))?, sh_down: mat(&n("ffn_down_shexp"))?,
                       sh_inp: mat(&n("ffn_gate_inp_shexp"))?, ple })
        };
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            layers.push(mk_layer(l, g.recurrent[l])?);
        }
        let out_hc = hc("output_hc", false)?;
        let head = mat("output.weight")?;
        // ---- the token rows: page-locked host memory, a pass's rows copied out of it
        let et = get("token_embd.weight")?;
        let mut embd_host = HostBuf::new(&gpu, et.bytes as usize)?;
        f.read_into(et, 0, embd_host.as_mut_slice()).map_err(|x| e(x.0))?;
        // ---- the n-gram table: its hashing constants; the table stays in the file
        let (hash, ple_table) = match g.ple_layer {
            Some(_) => {
                let arr = |k: &str| -> Result<Vec<u64>> {
                    f.arch_meta(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).ok_or_else(|| e(format!("{ARCH}.{k} missing")))
                };
                let h = ple::Hash {
                    ngram: g.ple_dil,
                    heads_per_ngram: f.arch_meta("ple.heads_per_ngram").and_then(|v| v.as_u64()).unwrap_or(8) as usize,
                    multipliers: arr("ple.layer_multipliers")?,
                    vocab: arr("ple.head_vocab_sizes")?,
                    offsets: arr("ple.head_offsets")?,
                    eos: f.arch_meta("ple.eos_token_id").and_then(|v| v.as_u64()).ok_or_else(|| e("qwen4exp.ple.eos_token_id missing"))? as u32,
                };
                if h.heads() * g.ple_dim != g.n_embd || h.vocab.len() != h.heads() || h.offsets.len() != h.heads() || h.multipliers.len() != h.ngram {
                    return Err(e("the n-gram embedding's constants do not fit its width"));
                }
                (Some(h), Some(get("per_layer_token_embd.weight")?.clone()))
            }
            None => (None, None),
        };
        // ---- the prompt products' room, the arena
        // SAFETY: the GPU's handle.
        ffi::check(unsafe { (k.mmq_reserve)(gpu.raw()) }, "the prompt products' room")?;
        let actx = g.ctx.min(o.kv.0.max(4096));
        // a long pass's room for a layer's int8 matrices: an NVFP4 pack on a card of the FP4 silo (NS_QW4_DENSE_I8)
        let i8 = dense_i8_on() && f.tensor("blk.0.ffn_exps.basalt").is_some() && matches!(ffi::silo_on(&gpu), Ok(Some(s)) if s.fp4);
        let lend_arena = if lend_req { Self::arena_pass(&g, chunk, sub, actx, i8) } else { 0 };
        let arena_bytes = if lend_req { Self::arena_bytes(&g, chunk.min(LEND_BASE_ROWS), actx) } else { Self::arena_pass(&g, chunk, sub, actx, i8) };
        let arena = Arena::new(&gpu, arena_bytes)?;
        // ---- the MTP layer: its weights in the slab (eh_proj in its own type), its experts in VRAM
        let mtp = if want_mtp {
            let layer = mk_layer(ml, false)?;
            let eh = mat(&format!("blk.{ml}.nextn.eh_proj.weight"))?;
            let (er, ec) = (eh.rows, eh.cols);
            if er != g.n_embd || ec != 2 * g.n_embd {
                return Err(e(format!("nextn.eh_proj is {er} x {ec}; {} x {} expected", g.n_embd, 2 * g.n_embd)));
            }
            let eh_swap = std::env::var("NS_QW4_MTP_SWAP").is_ok_and(|v| v == "1");
            let ty = |r: &str| get(&format!("blk.{ml}.ffn_{r}_exps.weight")).map(|t| t.ty);
            let types = (ty("gate")?, ty("up")?, ty("down")?);
            let mb = |t: GType, rows: usize, cols: usize| t.bytes((rows * cols) as u64).map(|b| b as usize).ok_or_else(|| e(format!("{}: not whole blocks", t.name())));
            let (gb, ub, db) = (mb(types.0, g.ff, g.n_embd)?, mb(types.1, g.ff, g.n_embd)?, mb(types.2, g.n_embd, g.ff)?);
            let blob = gb + ub + db;
            let ne = g.experts;
            let blobs = DevBuf::new(&gpu, ne * blob)?;
            let mut hb = vec![0u8; ne * blob];
            for (r, off, len) in [("gate", 0, gb), ("up", gb, ub), ("down", gb + ub, db)] {
                let name = format!("blk.{ml}.ffn_{r}_exps.weight");
                let t = get(&name)?;
                if t.bytes as usize != ne * len {
                    return Err(e(format!("{name}: {} bytes, {} expected", t.bytes, ne * len)));
                }
                let mut m = vec![0u8; t.bytes as usize];
                file_of(t).read_into(t, 0, &mut m).map_err(|y| e(y.0))?;
                for x in 0..ne {
                    hb[x * blob + off..x * blob + off + len].copy_from_slice(&m[x * len..(x + 1) * len]);
                }
            }
            blobs.write(0, &hb)?;
            drop(hb);
            let table = DevBuf::new(&gpu, ne * 8)?;
            table.write(0, &(0..ne).flat_map(|x| (blobs.ptr() as u64 + (x * blob) as u64).to_le_bytes()).collect::<Vec<u8>>())?;
            let counts = DevBuf::new(&gpu, ne * 4)?;
            counts.fill(0)?;
            log(format!("qwen4: the MTP layer (blk.{ml}), {drafts} draft(s) a step: its experts {:.2} GiB in VRAM", (ne * blob) as f64 / (1u64 << 30) as f64));
            Some(Mtp { layer, eh, eh_swap, enorm: floats(&format!("blk.{ml}.nextn.enorm.weight"))?, hnorm: floats(&format!("blk.{ml}.nextn.hnorm.weight"))?,
                       head_hc: hc(&format!("blk.{ml}.nextn.hc_head"), false)?, _blobs: blobs, table, counts, types, up_off: gb, down_off: gb + ub })
        } else {
            None
        };
        // ---- the sessions' room, then the experts in what is left
        let free = gpu.free_or_guess()? as usize;
        // (and the kept CUDA graphs' execs: ~16 MiB a pass's pair of halves, ~2 its draft graph - measured; nothing else
        // held room for them, and at a 1M context the arena took what had been spare: cudaGraphInstantiate out of memory)
        let reserve = (env_usize("NS_QW4_RESERVE_MIB").unwrap_or(600) + graphs_kept() * 20) << 20;
        let (want_tokens, sessions) = (o.kv.0, o.kv.1.max(1));
        let want_tokens = if want_tokens == usize::MAX || want_tokens == 0 { 32768 } else { want_tokens };
        // a session's own context (several slots: their total decides where the records go - in host memory past 64K in
        // all, the most room for experts - but only a session past 64K of its own gets a hot pool: a pool works from
        // ~32K cells, a 32K session's whole context; 4 slots of 32K with pools held 660 fewer experts, decode -10%)
        let each = want_tokens.div_ceil(sessions);
        // Keep echo rollback snapshots out of the VRAM expert budget by hosting them in the idle prompt arena
        // during echo verify passes (`t <= 17` needs < 48 MiB of arena scratch).
        let gdn_snap = g.gdn_snap_bytes();
        let arena_snap_cap = arena.len().saturating_sub(48 << 20) / gdn_snap.max(1);
        let explicit_max = env_usize("NS_QW4_ECHO_MAX").is_some();
        let echo = EchoPol::of_env(mtp.is_some(), drafts).map(|mut ep| {
            if !explicit_max && arena_snap_cap > 0 {
                ep.max = ep.max.min(arena_snap_cap.max(drafts));
            }
            ep
        });
        let verify_max = if mtp.is_some() { drafts.max(echo.map_or(0, |p| p.max)) } else { echo.map_or(0, |p| p.max) };
        let snap_perm = if verify_max == 0 {
            0
        } else if arena_snap_cap >= verify_max {
            drafts
        } else {
            verify_max
        };
        if let Some(ep) = echo {
            log(format!(
                "qwen4: prompt-lookup echoes (O(1) bigram index): min={}, max={}, share={:.2}{}{}",
                ep.min,
                ep.max,
                ep.share,
                if mtp.is_none() { " (standalone, no MTP weights)" } else { "" },
                if snap_perm < verify_max { " (arena snapshots, 0 extra expert VRAM)" } else { "" }
            ));
        }
        // drafting's own state a session (the DeltaNet snapshots, the n-gram state's copy, the pass's streams; its cache is in kv_per_token)
        let d_fixed = if verify_max > 0 { g.draft_state_for(snap_perm, verify_max) } else { 0 };
        // (records in host memory: each sealed cache's hot pool)
        let pools = if sj_on() && sj_host(each) && sj_pool_cells() > 0 {
            (g.qsa_layers() + usize::from(g.mtp && !sj_draft_half(each))) * SjPool::bytes(sj_pool_cells(), g.heads_kv)
        } else {
            0
        };
        let state = want_tokens * g.kv_per_token(want_tokens) + sessions * (g.fixed_state() + d_fixed + pools);
        // SAFETY: the GPU's handle; 9 MiB of decode scratch (graph captures never allocate)
        ffi::check(unsafe { (k.decode_scratch)(gpu.raw()) }, "decode scratch")?;
        // (32 MiB of slack: ~10 MiB is allocated between the experts' fill and the room counted below, which left the room
        // short of the context planned - 479,744 of 494,000 tokens, 6,966 of 8,192)
        let budget = free.saturating_sub(reserve + state + (32 << 20));
        // the longest pass the lent slots hold (halving from NS_QW4_CHUNK, not below the sub-chunk): a load short of room
        // for the asked one runs shorter passes, not the 64-row ones of no lending at all (a 15x slower prompt)
        let (chunk, lend_arena) = if lend_req {
            let blob = f.meta("basalt.experts.blob_bytes").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let stage_bytes = env_usize("NS_QW4_STAGE").unwrap_or(512) / 2 * 2 * blob;
            let keep = g.layers * env_usize("NS_QW4_LEND_KEEP").unwrap_or(16);
            let room = (budget / blob.max(1)).min(g.layers * g.experts).saturating_sub(keep) * blob;
            let mut c = chunk;
            while c > sub && Self::arena_pass(&g, c, sub, actx, i8).next_multiple_of(256) + stage_bytes > room {
                c = (c / 2).max(sub);
            }
            if c < chunk {
                log(format!("qwen4: prompt passes of {c} rows (the lent slots hold no more; {chunk} asked)"));
            }
            (c, Self::arena_pass(&g, c, sub, actx, i8))
        } else {
            (chunk, lend_arena)
        };
        let experts = Self::load_experts(f, &g, &gpu, budget, lend_arena, log)?;
        // (lending refused - too few slots: passes as long as the arena of its own holds)
        let chunk = if lend_req && experts.lend.is_none() { chunk.min(LEND_BASE_ROWS) } else { chunk };
        let base_rows = if experts.lend.is_some() { chunk.min(LEND_BASE_ROWS) } else { chunk };
        let free_after = gpu.free_or_guess()? as usize;
        let mut fit = free_after.saturating_sub(reserve + sessions * (g.fixed_state() + d_fixed + pools)) / g.kv_per_token(want_tokens).max(1);
        // records in host memory (planned for a long context): every session of this load keeps them there (the VRAM
        // above has no room for them), and the context is capped by half the host's available memory
        let host_tok = g.host_per_token(want_tokens);
        if host_tok > 0 {
            fit = fit.min(mem_available() / 2 / sessions / host_tok);
        }
        log(format!(
            "qwen4: {:.2} GiB of dense weights on {}, {} of {} experts in VRAM ({:.2} GiB), {} in host memory ({:.2} GiB), arena {} MiB, room for {fit} tokens of context \
             ({:.2} KiB a token on the card{}, {} MiB a session's state)",
            total as f64 / (1u64 << 30) as f64, gpu.name, experts.n_vram, g.layers * g.experts, (experts.n_vram * experts.blob) as f64 / (1u64 << 30) as f64,
            g.layers * g.experts - experts.n_vram, ((g.layers * g.experts - experts.n_vram) * experts.blob) as f64 / (1u64 << 30) as f64, arena_bytes >> 20,
            g.kv_per_token(want_tokens) as f64 / 1024.0,
            if host_tok > 0 { format!(" + {:.2} KiB in pinned host memory", host_tok as f64 / 1024.0) } else { String::new() }, g.fixed_state() >> 20
        ));
        // the pass's staging (pinned) and the local ids
        let erb = et.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as usize;
        let rows_max = chunk.max(MV_ROWS);
        let stage_ple = (rows_max * erb).next_multiple_of(256);
        let mut tables_host = HostBuf::new(&gpu, (moe_rows().max(chunk) * g.used * 40 + (64 << 10)).next_multiple_of(4096))?;
        let tables_dev = tables_host.device_view(0, tables_host.len)?;
        let mut stage_host = HostBuf::new(&gpu, stage_ple + rows_max * g.n_embd * 4)?;
        let stage_dev = stage_host.device_view(0, stage_host.len)?;
        let local_ids = DevBuf::new(&gpu, rows_max * 4)?;
        local_ids.write(0, &(0..rows_max as i32).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let posd = DevBuf::new(&gpu, 64)?;
        let io = cpu::Pool::new(env_usize("NS_QW4_IO_THREADS").unwrap_or(128).max(1));
        let io_next = cpu::Pool::new(env_usize("NS_QW4_IO_THREADS").unwrap_or(128).max(1));
        // an op only a variant of the silo holds (the default silo has none: the engine's reads then)
        let rows_read: Option<ple::RowsRead> = match nextcuda_core::silo_for(ffi::SILO, gpu.index) {
            Ok(Some(s)) if !std::env::var("NS_QW4_ROWS_SILO").is_ok_and(|v| v == "0") => {
                let p = s.symbol("ns_qw4s_rows_read");
                // SAFETY: the symbol is declared in silo.h with this signature.
                (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, ple::RowsRead>(p) })
            }
            _ => None,
        };
        if rows_read.is_some() {
            log("qwen4: the n-gram rows read by the silo variant (ns_qw4s_rows_read)".to_string());
        }
        // (the same: a variant's op for a prompt pass's routed GGUF experts; NS_QW4_MOE_SILO=0: the engine's own)
        let gguf_moe: Option<(GgufMoeScratch, GgufMoe)> = match nextcuda_core::silo_for(ffi::SILO, gpu.index) {
            Ok(Some(s)) if !std::env::var("NS_QW4_MOE_SILO").is_ok_and(|v| v == "0") => {
                let (a, b) = (s.symbol("ns_qw4s_gguf_moe_scratch"), s.symbol("ns_qw4s_gguf_moe"));
                // SAFETY: the symbols are declared in silo.h with these signatures.
                (!a.is_null() && !b.is_null())
                    .then(|| unsafe { (std::mem::transmute::<*mut c_void, GgufMoeScratch>(a), std::mem::transmute::<*mut c_void, GgufMoe>(b)) })
            }
            _ => None,
        };
        if gguf_moe.is_some() {
            log("qwen4: a prompt's routed experts by the silo variant (ns_qw4s_gguf_moe)".to_string());
        }
        // ---- pictures: the projector beside the model, read on the first picture; a picture's cell hashes as the image
        // token (the model's `ple.image_token_id`, else the tokenizer's `<|image_pad|>`)
        let image_token = f.arch_meta("ple.image_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).or_else(|| {
            f.meta("tokenizer.ggml.tokens").and_then(|v| v.as_array()).and_then(|a| a.iter().position(|t| t.as_str() == Some("<|image_pad|>"))).map(|i| i as u32)
        });
        let vision = match (vision_path(f), image_token) {
            (Some(p), Some(_)) => match Gguf::open(&p) {
                Ok(m) if m.meta("clip.projector_type").and_then(|v| v.as_str()) == Some("qwen3vl_merger") => {
                    log(format!("qwen4: pictures through {} (its weights read on the first picture)", p.display()));
                    Some(Vision::new(p))
                }
                Ok(_) => {
                    log(format!("qwen4: {} is not a Qwen3-VL projector; no pictures", p.display()));
                    None
                }
                Err(x) => {
                    log(format!("qwen4: {}: {}; no pictures", p.display(), x.0));
                    None
                }
            },
            (Some(p), None) => {
                log(format!("qwen4: {} beside the model, but the model names no image token; no pictures", p.display()));
                None
            }
            _ => None,
        };
        let image_token = image_token.unwrap_or(0);
        let silo = match experts.fmt {
            ExpertFmt::Nvfp4 => match ffi::silo_on(&gpu) {
                Ok(Some(s)) => {
                    log(format!("qwen4: the silo ({}): decode's experts on its integer kernels{}", s.path.display(),
                                if s.fp4 { ", the prompt's on the FP4 tensor cores" } else { "" }));
                    Some(s)
                }
                Ok(None) => None,
                Err(x) => {
                    log(format!("qwen4: the silo: {}; the engine's own kernels", x.0));
                    None
                }
            },
            ExpertFmt::Quant { .. } => None,
        };
        // (opt-in, NS_QW4_HC_FUSE=1: faster with the timing marks, 0.1 - 0.5 ms a pass slower in the graphs)
        let hc_cnt = if !std::env::var("NS_QW4_HC_FUSE").is_ok_and(|v| v == "1") { None } else {
            let b = DevBuf::new(&gpu, 16)?;
            b.fill(0)?;
            Some(b)
        };
        let mut q = Qwen4 { draft_ids: None, draft_graphs: Mutex::new((Vec::new(), Vec::new())), posd_draft: DevBuf::new(&gpu, 64)?, load_bytes: (total + experts.n_vram * experts.blob) as u64, g, file: f, gpu, k, _slab: slab, _embd_host: embd_host, embd_ty: et.ty, layers,
                   out_hc, draft_head: {
                       let n = env_usize("NS_QW4_DRAFT_VOCAB").unwrap_or(0) / 16 * 16;
                       if n > 0 && n < head.rows && head.buf.len % head.rows == 0 {
                           Some(Mat { buf: head.buf.view(0, head.buf.len / head.rows * n)?, ty: head.ty, rows: n, cols: head.cols })
                       } else {
                           None
                       }
                   }, head, experts, hash, ple_table, arena, chunk, work: Mutex::new(()), graphs: Mutex::new((Vec::new(), Vec::new())), graph_on: !std::env::var("NS_QW4_GRAPH").is_ok_and(|v| v == "0"),
                   replay: !std::env::var("NS_QW4_REPLAY").is_ok_and(|v| v == "0") && !std::env::var("NS_GRAPH_FP").is_ok_and(|v| v == "1"),
                   posd, load_s: t0.elapsed().as_secs_f64(), fit, sj_host_plan: host_tok > 0, time: Timing::new(), silo, fp4_rows: env_usize("NS_QW4_FP4_ROWS").unwrap_or(512), lent: Mutex::new(None), base_rows, 
                   exact: std::env::var("NS_QW4_EXACT").is_ok_and(|v| v == "1"), ink_mv: std::env::var("NS_QW4_INK_MV").is_ok_and(|v| v == "1"),
                   prompt_int8: std::env::var("NS_QW4_PROMPT_INT8").is_ok_and(|v| v == "1"), tail_rows: std::sync::atomic::AtomicUsize::new(0), ple_pre: Mutex::new(None), half: Mutex::new(None), prompt_q8: std::env::var("NS_QW4_PROMPT_INT8").is_ok_and(|v| v == "q8"), prompt_half: std::env::var("NS_QW4_PROMPT_MM").map_or(true, |v| v != "rows"), stage_late: std::env::var("NS_QW4_STAGE_ORDER").is_ok_and(|v| v == "late"), fuse: std::env::var("NS_QW4_FUSE").map_or(true, |v| v != "0"),
                   hc_cnt,
                   io, io_next, rows_read, gguf_moe, tables: Mutex::new((tables_host, tables_dev)), stage_hold: std::sync::atomic::AtomicBool::new(false), i8w: Mutex::new(None), stage: Mutex::new((stage_host, stage_dev)), stage_ple, local_ids, mtp, drafts, echo, verify_max, snap_perm, vision, pictures: Mutex::new(std::collections::HashMap::new()),
                   image_token };
        q.draft_map(log)?;
        q.warm_gemm();
        Ok(q)
    }

    /// cuBLAS's kernels loaded at load, not in the first long prompt (178 ms of a 28K prompt on the 5070, cuBLAS reading
    /// its kernel images on its first product): a router-shaped half product of 2,048 rows on scratch buffers (the
    /// router's matrix is float; NS_QW4_WARM=0: none)
    fn warm_gemm(&self) {
        if env_usize("NS_QW4_WARM") == Some(0) || self.layers.is_empty() {
            return;
        }
        let r = &self.layers[0].router;
        if !matches!(r.ty, GType::F32 | GType::BF16 | GType::F16) {
            return;
        }
        let t = 2048usize;
        let (Ok(w), Ok(x), Ok(y)) = (DevBuf::new(&self.gpu, r.rows * r.cols * 2), DevBuf::new(&self.gpu, t * r.cols * 2), DevBuf::new(&self.gpu, t * r.rows * 4)) else { return };
        let _ = w.fill(0).and(x.fill(0));
        // SAFETY: w [rows][cols] and x [t][cols] halves (zeros), y [t][rows] floats.
        let _ = unsafe { (self.k.gemm_f16)(self.raw(), w.ptr(), x.ptr(), y.fp(), t as i64, r.rows as i64, r.cols as i64) };
        let _ = self.gpu.sync();
    }

    /// The arena a pass of `chunk` rows in sub-chunks of `sub` needs: the pass's token rows, streams and FFN input rows,
    /// a sub-chunk's parts, and the MoE's rows over moe_rows() of them
    fn arena_pass(g: &Geometry, chunk: usize, sub: usize, ctx: usize, i8: bool) -> usize {
        if chunk <= sub {
            return Self::arena_bytes(g, chunk, ctx);
        }
        let mr = moe_rows().max(sub).min(chunk);
        // a MoE row: the shared expert's, the router's, the routes' f32 gate/up and down rows, the FP4 rows and tables
        let moe_row = 4 * (2 * g.shared_ff + g.n_embd + 1 + g.experts + 2 * g.used + g.used * (g.ff + g.n_embd)) + g.used * (g.n_embd + g.ff + 64);
        Self::arena_bytes(g, sub, ctx) + 4 * chunk * (g.hc_dim() + 2 * g.n_embd + g.hc) + moe_row * mr + if i8 { i8_cache_bytes() } else { 0 }
    }

    /// The arena a pass of `chunk` rows needs at a context of `ctx` (the indexer's scores are [rows][ctx / group])
    fn arena_bytes(g: &Geometry, chunk: usize, ctx: usize) -> usize {
        let (c, d, hd) = (chunk, g.n_embd, g.hc_dim());
        let conv_ch = 2 * g.gdn_k_heads * g.gdn_dim + g.gdn_v_heads * g.gdn_dim;
        let vd = g.gdn_v_heads * g.gdn_dim;
        let per_row = 4 * (hd * 4 // the streams, the norm, the gate's up rows, the PLE's
            + conv_ch * 2 + vd * 6 // the DeltaNet's
            + g.heads * g.head * 4 // the attention's
            + g.used * (g.ff + d) + g.shared_ff * 2 + d * 4 + g.experts);
        let idx = c * (ctx / g.idx_group + 1) * 4 + c * (g.idx_budget + g.idx_group) * 4;
        // the largest matrix expanded for a prompt product, the products' quantized rows, a few rows' logits
        let deq = 4 * (g.n_embd * g.hc_dim()).max(g.heads * g.head * 2 * g.n_embd);
        per_row * c + idx + deq + 4 * c * hd + MV_ROWS * g.vocab * 4 + (64 << 20)
    }

    /// The experts: the profile's hottest in a VRAM slab up to `budget` bytes, the rest in page-locked host memory
    fn load_experts(f: &Gguf, g: &Geometry, gpu: &Arc<Gpu>, budget: usize, lend_arena: usize, log: &mut dyn FnMut(String)) -> Result<Experts> {
        let (layers, ne) = (g.layers, g.experts);
        // the blob of an expert: a Basalt pack's as it is (NVFP4 gate, up, down rows, then the FP32 scales); a GGUF's made
        // here from its three tensors' slices (gate rows, up rows, down rows in their own types)
        let fmt = if f.tensor("blk.0.ffn_exps.basalt").is_some() {
            if f.meta("basalt.experts.gate_type").and_then(|v| v.as_u64()) != Some(40) || f.meta("basalt.experts.down_type").and_then(|v| v.as_u64()) != Some(40) {
                return Err(e("the pack's experts are not NVFP4 (experts.layout v6)"));
            }
            ExpertFmt::Nvfp4
        } else {
            let ty = |r: &str| f.tensor(&format!("blk.0.ffn_{r}_exps.weight")).map(|t| t.ty).ok_or_else(|| e(format!("blk.0.ffn_{r}_exps.weight missing")));
            ExpertFmt::Quant { gate: ty("gate")?, up: ty("up")?, down: ty("down")? }
        };
        let lq: Vec<LayerQ> = match fmt {
            ExpertFmt::Nvfp4 => Vec::new(),
            ExpertFmt::Quant { .. } => (0..layers)
                .map(|l| {
                    let ty = |r: &str| f.tensor(&format!("blk.{l}.ffn_{r}_exps.weight")).map(|t| t.ty).ok_or_else(|| e(format!("blk.{l}.ffn_{r}_exps.weight missing")));
                    let (gate, up, down) = (ty("gate")?, ty("up")?, ty("down")?);
                    if gate.rotated() != up.rotated() {
                        return Err(e(format!("layer {l}: gate {} and up {} (one rotated, one not) share an activation", gate.name(), up.name())));
                    }
                    let mb = |t: GType, rows: usize, cols: usize| t.bytes((rows * cols) as u64).map(|b| b as usize).ok_or_else(|| e(format!("{}: not whole blocks", t.name())));
                    let (gb, ub, db) = (mb(gate, g.ff, g.n_embd)?, mb(up, g.ff, g.n_embd)?, mb(down, g.n_embd, g.ff)?);
                    if (gb | ub) % 16 != 0 {
                        return Err(e("an expert matrix of a size not 16-byte aligned"));
                    }
                    Ok(LayerQ { types: (gate, up, down), up_off: gb, down_off: gb + ub, end: gb + ub + db })
                })
                .collect::<Result<Vec<_>>>()?,
        };
        let (blob, up_off, down_off, scale_off) = match fmt {
            ExpertFmt::Nvfp4 => {
                let blob = f.meta("basalt.experts.blob_bytes").and_then(|v| v.as_u64()).ok_or_else(|| e("basalt.experts.blob_bytes missing"))? as usize;
                let gu = g.ff * g.n_embd / 64 * 36;
                if 3 * gu + 16 != blob {
                    return Err(e(format!("an expert blob of {blob} bytes; {} expected for experts of {} x {}", 3 * gu + 16, g.ff, g.n_embd)));
                }
                (blob, gu, 2 * gu, 3 * gu)
            }
            ExpertFmt::Quant { .. } => {
                // a slot holds the largest layer's expert, 16-byte aligned (the half expansion's stores)
                let blob = lq.iter().map(|q| q.end).max().unwrap_or(0).next_multiple_of(16);
                (blob, lq[0].up_off, lq[0].down_off, blob)
            }
        };
        // the ranking: our own profile, else the pack's beside the model, else every layer's experts in turn
        let dir = f.paths[0].parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let mut ranked: Vec<(usize, usize)> = Vec::new();
        let candidates: Vec<std::path::PathBuf> = match std::env::var_os("NS_QW4_PROFILE") {
            Some(p) => vec![p.into()],
            None => {
                // the server's own (it writes NS_EXPERT_PROFILE when it stops), the one beside the model, the pack's
                let mut v: Vec<std::path::PathBuf> = std::env::var_os("NS_EXPERT_PROFILE").map(Into::into).into_iter().collect();
                v.push(dir.join("expert-profile.qw4"));
                if let Ok(rd) = std::fs::read_dir(&dir) {
                    let mut profs: Vec<_> = rd.filter_map(|d| d.ok()).map(|d| d.path()).filter(|p| p.extension().is_some_and(|x| x == "prof")).collect();
                    profs.sort();
                    v.extend(profs);
                }
                v
            }
        };
        for p in &candidates {
            if !p.exists() {
                continue;
            }
            match read_profile(p, layers, ne) {
                Ok(r) => {
                    log(format!("qwen4: expert profile {} ({} ranked)", p.display(), r.len()));
                    ranked = r;
                    break;
                }
                Err(x) => log(format!("qwen4: {x}")),
            }
        }
        let mut seen = vec![false; layers * ne];
        ranked.retain(|(l, x)| !std::mem::replace(&mut seen[l * ne + x], true));
        for x in 0..ne {
            for l in 0..layers {
                if !seen[l * ne + x] {
                    ranked.push((l, x));
                }
            }
        }
        let cap = env_usize("NS_QW4_EXPERTS_VRAM").unwrap_or(usize::MAX);
        // two halves (NVFP4 and a GGUF alike), a layer's host experts copied into one on the
        // copy lane while the layer before computes from the other (llamAmpere's prompt streamer, by expert: its
        // `llama-ink-stream`), used by prompt passes when the GPU reads host memory (a fast link)
        let stage_n = match fmt {
            // (512: a whole layer a half - the experts past a half were read in place over the bus by every 128-token block
            // of the FP4 products; 5070, 24,850 tokens: 320 2,960 tok/s, 512 3,157)
            ExpertFmt::Nvfp4 => env_usize("NS_QW4_STAGE").unwrap_or(512) / 2 * 2,
            _ => env_usize("NS_QW4_STAGE").unwrap_or(192) / 2 * 2,
        };
        let stage_bytes = stage_n * blob;
        // NVFP4 with lend_arena: the prompt arena and the staging in the slab's coldest slots, lent to prompt passes
        // (decode keeps them as experts); when the slab would be under twice their size, a staging of its own
        let lend_bytes = lend_arena.next_multiple_of(256) + stage_bytes;
        let lend_slots = lend_bytes.div_ceil(blob);
        let all = (budget / blob).min(cap).min(layers * ne);
        // (decode keeps at least NS_QW4_LEND_KEEP slots a layer, 16: a long pass's arena may take the rest - Basalt
        // streams every expert through its 16K-row passes; the lent experts are copied back when decode resumes)
        let keep = layers * env_usize("NS_QW4_LEND_KEEP").unwrap_or(16);
        let lending = lend_arena > 0 && matches!(fmt, ExpertFmt::Nvfp4) && all >= lend_slots + keep;
        let n_vram = if lending { all } else { (budget.saturating_sub(stage_bytes) / blob).min(cap).min(layers * ne) };
        let lend = lending.then_some((n_vram - lend_slots, lend_slots, lend_arena.next_multiple_of(256)));
        // every expert's host copy, a layer at a time (17 GiB: page-locked, the GPU reads it in place). Refused when it
        // leaves the host less than NS_QW4_HOST_HEADROOM_MIB (6 GiB) available: page-locked memory cannot be reclaimed,
        // and the n-gram table's reads need the page cache - the Cyber Q6_K GGUF's 24.6 GiB on a 31 GB box starved the
        // guest for 35 minutes (2026-12-12), unreachable, its other services with it
        let need = layers * ne * blob;
        let headroom = env_usize("NS_QW4_HOST_HEADROOM_MIB").unwrap_or(6144) << 20;
        let avail = mem_available();
        if avail > 0 && need + headroom > avail {
            return Err(e(format!(
                "the experts' host copies need {:.1} GiB of page-locked memory and {:.1} GiB is available ({:.1} GiB kept for the page cache, NS_QW4_HOST_HEADROOM_MIB): a smaller quant, or a host with more memory",
                need as f64 / (1u64 << 30) as f64, avail as f64 / (1u64 << 30) as f64, headroom as f64 / (1u64 << 30) as f64)));
        }
        let mut host = Vec::with_capacity(layers);
        let mut table_host = vec![vec![0u64; ne]; layers];
        for (l, row) in table_host.iter_mut().enumerate() {
            let mut hb = HostBuf::new(gpu, ne * blob)?;
            match fmt {
                ExpertFmt::Nvfp4 => {
                    let t = f.tensor(&format!("blk.{l}.ffn_exps.basalt")).ok_or_else(|| e(format!("blk.{l}.ffn_exps.basalt missing")))?;
                    f.read_into(t, 0, hb.as_mut_slice()).map_err(|y| e(y.0))?;
                }
                ExpertFmt::Quant { .. } => {
                    // a tensor [experts][rows][cols]: expert x's matrix is its x-th slice
                    let q = lq[l];
                    for (r, off, len) in [("gate", 0, q.up_off), ("up", q.up_off, q.down_off - q.up_off), ("down", q.down_off, q.end - q.down_off)] {
                        let name = format!("blk.{l}.ffn_{r}_exps.weight");
                        let t = f.tensor(&name).ok_or_else(|| e(format!("{name} missing")))?;
                        if t.bytes as usize != ne * len {
                            return Err(e(format!("{name}: {} bytes, {} expected", t.bytes, ne * len)));
                        }
                        let mut m = vec![0u8; t.bytes as usize];
                        f.read_into(t, 0, &mut m).map_err(|y| e(y.0))?;
                        let dst = hb.as_mut_slice();
                        for x in 0..ne {
                            dst[x * blob + off..x * blob + off + len].copy_from_slice(&m[x * len..(x + 1) * len]);
                        }
                    }
                }
            }
            let base = hb.device_view(0, hb.len)?.ptr() as u64;
            for (x, a) in row.iter_mut().enumerate() {
                *a = base + (x * blob) as u64;
            }
            host.push(hb);
        }
        // the VRAM slots, the profile's hottest first
        let vram = if n_vram > 0 { Some(DevBuf::new(gpu, n_vram * blob)?) } else { None };
        let mut owner = Vec::with_capacity(n_vram);
        let mut slot_of = vec![None; layers * ne];
        if let Some(v) = &vram {
            let base = v.ptr() as u64;
            for (slot, (l, x)) in ranked[..n_vram].iter().enumerate() {
                v.write(slot * blob, &host[*l].as_slice()[x * blob..(x + 1) * blob])?;
                table_host[*l][*x] = base + (slot * blob) as u64;
                owner.push((*l, *x));
                slot_of[l * ne + x] = Some(slot);
            }
        }
        // where the experts with no slot are computed: on the GPU from their host copy, or - a link to host memory slower
        // than 4 GB/s, measured here with a 32 MiB copy (the 3060 on a PCIe x1 slot: ~1 GB/s) - on the CPU
        let cpu_ok = match fmt {
            ExpertFmt::Quant { .. } => lq.iter().all(|q| cpu::supported(q.types.0) && cpu::supported(q.types.1) && cpu::supported(q.types.2)),
            ExpertFmt::Nvfp4 => true,
        };
        let probe = (32usize << 20).min(host[0].len);
        let tmp = DevBuf::new(gpu, probe)?;
        let t0 = Instant::now();
        tmp.write(0, &host[0].as_slice()[..probe])?;
        let gbs = probe as f64 / t0.elapsed().as_secs_f64() / 1e9;
        drop(tmp);
        let host_cpu = cpu_ok
            && match std::env::var("NS_QW4_HOST_EXPERTS").as_deref() {
                Ok("cpu") | Ok("split") => true,
                Ok("gpu") => false,
                // (an NVFP4 pack on any link: decode's misses through the ring beside the GPU, as Basalt's - 5070 at
                // 28 GB/s, 256 tokens: 1K 101.1 -> 102.0 tok/s, 8K 97.7 -> 105.6, 59K 80.7 -> 92.6)
                _ => gbs < 4.0 || matches!(fmt, ExpertFmt::Nvfp4),
            };
        // half the CPU's threads: the workers spin through a decode layer, and the host thread that drives the GPU (and the
        // driver's own) keep a core (8 vCPUs, 256 tokens: 4 threads 49.5 tok/s, 6 44-48, 8 35-39)
        let split = host_cpu && matches!(fmt, ExpertFmt::Quant { .. }) && std::env::var("NS_QW4_HOST_EXPERTS").is_ok_and(|v| v == "split");
        let threads = env_usize("NS_QW4_CPU_THREADS").unwrap_or_else(|| std::thread::available_parallelism().map(|n| (n.get() / 2).max(1)).unwrap_or(4));
        log(format!("qwen4: host memory to {} at {gbs:.1} GB/s: the experts without a VRAM slot {}", gpu.name,
                    if split { format!("on the CPU for decode ({threads} threads), staged to the GPU for prompts") } else if host_cpu { format!("on the CPU ({threads} threads)") } else { "read in place by the GPU".into() }));
        let zero = if host_cpu {
            let z = DevBuf::new(gpu, blob)?;
            z.fill(0)?;
            Some(z)
        } else {
            None
        };
        let dev_row = |l: usize, row: &[u64], slot_of: &[Option<usize>]| -> Vec<u8> {
            row.iter()
                .enumerate()
                .flat_map(|(x, a)| match (&zero, slot_of[l * ne + x]) {
                    (Some(z), None) => (z.ptr() as u64).to_le_bytes(),
                    _ => a.to_le_bytes(),
                })
                .collect()
        };
        let mut table = Vec::with_capacity(layers);
        for (l, t) in table_host.iter().enumerate() {
            let b = DevBuf::new(gpu, ne * 8)?;
            b.write(0, &dev_row(l, t, &slot_of))?;
            table.push(b);
        }
        // a slow link makes a copy into VRAM dear (1.7 MB: ~2 ms at 1 GB/s): fewer, rarer swaps. A fast one follows decode
        // every pass with up to 128 swaps, as llamAmpere's expert cache admits each miss: on the A5000 (PCIe 4.0 x8, 12.6
        // GB/s, 7,000 experts in VRAM) host reads fell from 21% to 10% of a 256-token answer and decode rose from 46.8
        // to 64.8 tok/s with one draft (49.5 -> 55.8 without; was every 4 passes, 32 swaps)
        let (swap_every, swap_max) = if gbs < 4.0 { (16, 4) } else { (1, 128) };
        let swap_every = env_usize("NS_QW4_ADAPT_EVERY").unwrap_or(swap_every).max(1);
        let swap_max = env_usize("NS_QW4_SWAPS").unwrap_or(swap_max);
        let pool = if host_cpu { Some(cpu::Pool::new(threads)) } else { None };
        let counts = DevBuf::new(gpu, layers * ne * 4)?;
        counts.fill(0)?;
        // the profile's order as the first scores: a small head start that decode's own routing soon outweighs
        let mut score = vec![0f32; layers * ne];
        for (i, (l, x)) in ranked.iter().enumerate() {
            score[l * ne + x] = 0.5 * (1.0 - i as f32 / ranked.len() as f32);
        }
        let cache = Cache { owner, slot_of, table_host, total: vec![0; layers * ne], score, hits: 0, misses: 0, dhits: 0, dmisses: 0, swaps: 0, passes: 0 };
        let stage = if stage_n > 0 && (!host_cpu || split) && lend.is_none() { Some(DevBuf::new(gpu, stage_n * blob)?) } else { None };
        if let Some((_, n, _)) = lend {
            log(format!("qwen4: {n} of the VRAM experts' slots lent to prompt passes (a {} MiB arena and {stage_n} experts' staging)", lend_arena >> 20));
        }
        let ring = match &pool {
            Some(_) if std::env::var("NS_QW4_RING").map_or(true, |v| v != "0") => {
                let back_sz = (MV_ROWS * g.used * 8 + MV_ROWS * g.n_embd * 4).next_multiple_of(256);
                let extra_sz = MV_ROWS * g.n_embd * 4;
                let (mut b, mut x, mut w) = (HostBuf::new(gpu, layers * back_sz)?, HostBuf::new(gpu, layers * extra_sz)?, HostBuf::new(gpu, (2 * layers + 2) * 4)?);
                if b.pinned() && x.pinned() && w.pinned() {
                    w.as_mut_slice().fill(0);
                    let (back, extra, words) = (b.device_view(0, b.len)?, x.device_view(0, x.len)?, w.device_view(0, w.len)?);
                    let has = DevBuf::new(gpu, layers * 4)?;
                    Some(Ring { back, extra, words, has, back_sz, extra_sz, layers, seq: std::sync::atomic::AtomicU32::new(0), _mem: (b, x, w) })
                } else {
                    None
                }
            }
            _ => None,
        };
        Ok(Experts { fmt, lq, pool, zero, split, swap_every, swap_max, blob, up_off, down_off, scale_off, vram, host, table, n_vram, stage, stage_n, stage_done: Mutex::new(None), lend, adapt_done: Mutex::new(None), tstage: Mutex::new(HostBuf::new(gpu, layers * ne * 8)?), tstage2: Mutex::new(HostBuf::new(gpu, layers * ne * 8)?), swap_pending: Mutex::new(None), pf: Mutex::new(Prefetch::default()), counts,
                     cache: Mutex::new(cache), ring })
    }

    /// After a decode pass: every few passes the routing counts are read, the scores decay and take them in, and host
    /// experts asked for more than the coldest VRAM ones are copied into their slots (NS_QW4_ADAPT=0: never; the GPU
    /// is idle here - the pass read its logits back)
    fn adapt(&self, prompt: bool) -> Result<()> {
        let g = &self.g;
        let ex = &self.experts;
        let ne = g.experts;
        let lent = self.lent.lock().unwrap().is_some();
        let mut c = ex.cache.lock().unwrap();
        c.passes += 1;
        let every = ex.swap_every;
        if !prompt && !c.passes.is_multiple_of(every) {
            return Ok(());
        }
        // the counts since the last time, as hits and misses against where the experts were
        let mut raw = vec![0u8; g.layers * ne * 4];
        ex.counts.read(0, &mut raw)?;
        ex.counts.fill(0)?;
        // the scores' memory (NS_QW4_ADAPT_DECAY): a pass's counts weigh decay^age
        let decay = adapt_decay();
        for i in 0..g.layers * ne {
            let n = i32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]) as u64;
            c.total[i] += n;
            if c.slot_of[i].is_some() {
                c.hits += n;
                c.dhits += n;
            } else {
                c.misses += n;
                c.dmisses += n;
            }
            c.score[i] = c.score[i] * decay + n as f32;
        }
        let (Some(v), true) = (&ex.vram, std::env::var("NS_QW4_ADAPT").map_or(true, |x| x != "0")) else { return Ok(()) };
        // (no swaps while slots are lent: the slots and their owners are the lend's until decode takes them back)
        if lent {
            return Ok(());
        }
        let max_swaps = ex.swap_max;
        // the hottest host experts against the coldest slots
        let mut want: Vec<usize> = (0..g.layers * ne).filter(|i| c.slot_of[*i].is_none() && c.score[*i] > 0.5).collect();
        // (nothing to bring in, the usual case once the cache has settled: no sort of every slot - it cost ~0.4 ms of
        // host time a decode pass, the GPU waiting)
        if want.is_empty() {
            return Ok(());
        }
        want.sort_by(|a, b| c.score[*b].total_cmp(&c.score[*a]));
        let n_cold = want.len().min(max_swaps).min(c.owner.len());
        let mut cold: Vec<usize> = (0..c.owner.len()).collect();
        let cold_cmp = |a: &usize, b: &usize| {
            let (sa, sb) = (c.owner[*a], c.owner[*b]);
            c.score[sa.0 * ne + sa.1].total_cmp(&c.score[sb.0 * ne + sb.1])
        };
        if n_cold > 0 && n_cold < cold.len() {
            cold.select_nth_unstable_by(n_cold - 1, cold_cmp);
            cold.truncate(n_cold);
        }
        cold.sort_by(cold_cmp);
        let base = v.ptr() as u64;
        let mut changed = vec![false; g.layers];
        let mut last: Option<i64> = None;
        // two phases (NS_QW4_SWAP_BEHIND, default on): the next pass waits only for the tables with the evicted and the
        // incoming experts both on their host copies; the copies into the slots and the slot pointers follow on the copy
        // lane while decode runs (it waited for every swap's copies: up to 128 x 1.7 MB, ~8 ms a pass after a long prompt)
        let behind = swap_behind();
        if behind {
            if let Some(p) = ex.swap_pending.lock().unwrap().take() {
                self.gpu.wait_ticket(p)?;
            }
        }
        let mut incoming = Vec::new();
        for (w, slot) in want.into_iter().zip(cold).take(max_swaps) {
            let (ol, ox) = c.owner[slot];
            if c.score[w] <= 1.5 * c.score[ol * ne + ox] + 0.5 {
                break;
            }
            let (nl, nx) = (w / ne, w % ne);
            c.table_host[ol][ox] = ex.host[ol].as_slice().as_ptr() as u64 + (ox * ex.blob) as u64;
            if behind {
                c.table_host[nl][nx] = ex.host[nl].as_slice().as_ptr() as u64 + (nx * ex.blob) as u64;
                incoming.push((nl, nx, slot));
            } else {
                last = Some(v.copy_from_host_async(slot * ex.blob, &ex.host[nl], nx * ex.blob, ex.blob, &[])?);
                c.table_host[nl][nx] = base + (slot * ex.blob) as u64;
            }
            c.slot_of[ol * ne + ox] = None;
            c.slot_of[w] = Some(slot);
            c.owner[slot] = (nl, nx);
            changed[ol] = true;
            changed[nl] = true;
            c.swaps += 1;
        }
        let first = self.push_tables(&c, &changed, last)?;
        if first.is_some() {
            *ex.adapt_done.lock().unwrap() = first;
        }
        if behind && !incoming.is_empty() {
            let mut changed2 = vec![false; g.layers];
            let mut last2 = None;
            for (nl, nx, slot) in incoming {
                // (after the first push: the evicted owners no longer point at these slots)
                let after: Vec<i64> = first.into_iter().collect();
                last2 = Some(v.copy_from_host_async(slot * ex.blob, &ex.host[nl], nx * ex.blob, ex.blob, &after)?);
                c.table_host[nl][nx] = base + (slot * ex.blob) as u64;
                changed2[nl] = true;
            }
            *ex.swap_pending.lock().unwrap() = self.push_tables_from(&c, &changed2, last2, true)?;
        }
        Ok(())
    }

    /// The changed layers' device tables from the cache's, on the copy lane after `last`; the last copy's ticket
    fn push_tables(&self, c: &Cache, changed: &[bool], last: Option<i64>) -> Result<Option<i64>> {
        self.push_tables_from(c, changed, last, false)
    }

    /// push_tables from the first table staging or (second) the other one
    fn push_tables_from(&self, c: &Cache, changed: &[bool], mut last: Option<i64>, second: bool) -> Result<Option<i64>> {
        let ex = &self.experts;
        let ne = self.g.experts;
        let mut ts = if second { ex.tstage2.lock().unwrap() } else { ex.tstage.lock().unwrap() };
        for (l, ch) in changed.iter().enumerate() {
            if *ch {
                // an expert with no slot: its host copy's address, or (the CPU computes it) the blob of zeros
                let row: Vec<u8> = c.table_host[l]
                    .iter()
                    .enumerate()
                    .flat_map(|(x, a)| match (&ex.zero, c.slot_of[l * ne + x]) {
                        (Some(z), None) => (z.ptr() as u64).to_le_bytes(),
                        _ => a.to_le_bytes(),
                    })
                    .collect();
                // (the staging rows are free: the last adapt's copies were done before this pass's counts were read)
                ts.as_mut_slice()[l * ne * 8..(l + 1) * ne * 8].copy_from_slice(&row);
                let after: Vec<i64> = last.into_iter().collect();
                last = Some(ex.table[l].copy_from_host_async(0, &ts, l * ne * 8, ne * 8, &after)?);
            }
        }
        Ok(last)
    }

    /// A prompt's buffers in the experts' slots (Experts::lend), or the slots back to decode. Lending: the slots' experts
    /// read from host memory (their table rows), the arena moved onto the slots' start and the staging after it. Taking
    /// back: the experts copied into their slots again on the copy lane after the prompt's kernels, the tables after
    /// them; the next pass's stream waits for that (adapt_done) before its experts are read
    fn lend_set(&self, want: bool) -> Result<()> {
        let ex = &self.experts;
        let (Some((first, n, arena)), Some(v)) = (ex.lend, &ex.vram) else { return Ok(()) };
        let mut lent = self.lent.lock().unwrap();
        if want == lent.is_some() {
            return Ok(());
        }
        // (the last adapt's copies into their slots done first: a slot lent now must not take an expert afterwards)
        if let Some(p) = ex.swap_pending.lock().unwrap().take() {
            self.gpu.wait_ticket(p)?;
        }
        let ne = self.g.experts;
        // the last swaps' copies into the slots done before the arena writes there (this stream)
        if let Some(t) = ex.adapt_done.lock().unwrap().take() {
            self.gpu.await_ticket(t)?;
        }
        let mut c = ex.cache.lock().unwrap();
        let mut changed = vec![false; self.g.layers];
        let base = v.ptr() as u64;
        let mut last = None;
        if want {
            let mut owners = Vec::with_capacity(n);
            for slot in first..first + n {
                let (ol, ox) = c.owner[slot];
                owners.push((ol, ox));
                c.slot_of[ol * ne + ox] = None;
                c.table_host[ol][ox] = ex.host[ol].as_slice().as_ptr() as u64 + (ox * ex.blob) as u64;
                changed[ol] = true;
            }
            let region = v.view(first * ex.blob, n * ex.blob)?;
            let stage = region.view(arena, n * ex.blob - arena)?;
            let small = self.arena.swap(region.view(0, arena)?);
            *lent = Some(Lent { owners, base: small, stage });
        } else {
            let l = lent.take().unwrap();
            self.arena.swap(l.base);
            // after the prompt's kernels let go of the slots; a run of one layer's consecutive experts a copy
            let after: Vec<i64> = self.gpu.ticket()?.into_iter().collect();
            let mut i = 0;
            while i < l.owners.len() {
                let (ol, ox) = l.owners[i];
                let mut j = i + 1;
                while j < l.owners.len() && l.owners[j] == (ol, ox + j - i) {
                    j += 1;
                }
                last = Some(v.copy_from_host_async((first + i) * ex.blob, &ex.host[ol], ox * ex.blob, (j - i) * ex.blob, &after)?);
                i = j;
            }
            for (i, (ol, ox)) in l.owners.iter().enumerate() {
                c.slot_of[ol * ne + ox] = Some(first + i);
                c.table_host[*ol][*ox] = base + ((first + i) * ex.blob) as u64;
                changed[*ol] = true;
            }
        }
        // the staging starts empty either way: its halves free once this stream gets here
        *ex.pf.lock().unwrap() = Prefetch { done: [self.gpu.ticket()?, self.gpu.ticket()?], ..Default::default() };
        let last = self.push_tables(&c, &changed, last)?;
        *ex.adapt_done.lock().unwrap() = last;
        Ok(())
    }

    /// The prompt staging: the lent slots' while lent, else the staging of its own (a GGUF's, NVFP4 not lending)
    fn stage_buf(&self) -> Option<DevBuf> {
        if let Some(l) = self.lent.lock().unwrap().as_ref() {
            return l.stage.view(0, l.stage.len).ok();
        }
        self.experts.stage.as_ref().and_then(|b| b.view(0, b.len).ok())
    }

    fn raw(&self) -> *mut c_void {
        self.gpu.raw()
    }

    /// y [t][w.rows] = x [t][w.cols] . W^T: float32 rows through the inkling2 products where they take the type (F32, Q8_0,
    /// BF16), else the k-quants' decode products on Q8_1 rows; a prompt's rows through the int8 tensor-core tiles, or
    /// (F32 / F16 / BF16) the matrix expanded to float32 and cuBLAS
    /// A hyper-connection read's up product and the streams' mix in one (the silo's int8 tiles, a long pass's layers):
    /// mixed [t][d] = the mean over the hc streams of sigmoid(up . low) nrm. The matrix kept as int8 rows interleaved by
    /// stream; false when the int8 path is not there (the caller runs the product and hc_mix).
    fn mm_mix(&self, w: &Mat, low: *const f32, t: usize, nrm: *const f32, mixed: *mut f32) -> Result<bool> {
        let (k, a, g) = (self.k, &self.arena, &self.g);
        let Some(s) = self.silo else { return Ok(false) };
        let (rows, cols) = (w.rows, w.cols);
        let ty = w.ty.code() as c_int;
        // SAFETY: arithmetic only.
        let ours = unsafe { (k.mmvq_supported)(ty) } != 0;
        if g.hc != 4 || rows != 4 * g.n_embd || (g.n_embd % 32) != 0 || cols % 16 != 0 || !ours || self.exact || hc_mix_off() {
            return Ok(false);
        }
        let mark = a.mark();
        let wb = rows * cols + rows * 4;
        // the kept rows under the matrix's address + 1 (interleaved: not the plain rows mm keeps)
        let key = w.buf.ptr() as usize + 1;
        let kept = {
            let mut c = self.i8w.lock().unwrap();
            match c.as_mut() {
                Some((base, cap, used, m)) => match m.iter().find(|e| e.0 == key) {
                    Some(e) => Some((base.wrapping_add(e.1), true)),
                    None if *used + wb.next_multiple_of(256) <= *cap => {
                        let at = *used;
                        m.push((key, at));
                        *used += wb.next_multiple_of(256);
                        Some((base.wrapping_add(at), false))
                    }
                    None => None,
                },
                None => return Ok(false),
            }
        };
        let w8 = if kept.is_some() { None } else { Some(a.bytes(wb)?) };
        let w8p = kept.map(|k| k.0).unwrap_or_else(|| w8.as_ref().unwrap().ptr() as usize) as *mut u8;
        let xq = a.bytes(t * cols * 2 + t * 4)?;
        let xqp = xq.ptr() as *mut u8;
        // SAFETY: the matrix [rows][cols] to half, then interleaved int8 rows and scales; low [t][cols] to its int8 terms;
        // nrm [t][rows], mixed [t][d].
        unsafe {
            if !kept.is_some_and(|k| k.1) {
                let wh = a.bytes(rows * cols * 2)?;
                ffi::check((k.dequant_f16_2d)(self.raw(), ty, w.buf.ptr(), rows as i64, cols as i64, wh.ptr()), "to half")?;
                ffi::check((s.i8_weights_hc)(self.raw(), wh.ptr(), rows as i64, cols as i64, 4, w8p.cast(), w8p.add(rows * cols).cast()), "matrix to int8")?;
            }
            ffi::check((s.i8_rows)(self.raw(), low.cast(), 0, t as i64, cols as i64, xqp.cast(), xqp.add(t * cols).cast(), xqp.add(2 * t * cols).cast()), "rows to int8")?;
            ffi::check((s.i8_gemm_mix)(self.raw(), xqp.cast(), xqp.add(t * cols).cast(), xqp.add(2 * t * cols).cast(), w8p.cast(), w8p.add(rows * cols).cast(), nrm,
                                       mixed, t as i64, g.n_embd as i64, cols as i64), "up and mix i8")?;
        }
        a.rewind(mark);
        Ok(true)
    }

    fn mm(&self, w: &Mat, x: *const f32, t: usize, y: *mut f32) -> Result<()> {
        let (k, a) = (self.k, &self.arena);
        let ty = w.ty.code() as c_int;
        let (n, kk) = (w.rows as i64, w.cols as i64);
        // SAFETY: arithmetic only.
        let (mv, mmvq, mmq) = unsafe { ((k.mv_supported)(ty, kk) != 0, (k.mmvq_supported)(ty) != 0, (k.mmq_supported)(ty) != 0 && kk % 256 == 0) };
        // SAFETY: arithmetic only.
        if t <= MV_ROWS && !self.ink_mv && unsafe { (k.qmv_supported)(ty, kk) } != 0 {
            // SAFETY: the matrix's rows, x [t][cols], y [t][rows].
            return ffi::check(unsafe { (k.qmv)(self.raw(), ty, w.buf.ptr(), x, y, kk, n, t as i64) }, "mv");
        }
        // NS_QW4_EXACT=1 (a check): no rounding of the activations - the float32-row products where they take the type,
        // else the matrix expanded to float32 (cuBLAS), never the Q8_1 / int8 rows
        let (mmvq, mmq) = if self.exact { (false, false) } else { (mmvq, mmq) };
        if self.exact && mv {
            let mut r = 0;
            while r < t {
                let m = MV_ROWS.min(t - r);
                // SAFETY: rows r..r+m of x [t][cols] and y [t][rows].
                ffi::check(unsafe { (k.mv)(self.raw(), ty, w.buf.ptr(), x.add(r * kk as usize), y.add(r * n as usize), kk, n, m as i64) }, "mv")?;
                r += m;
            }
            return Ok(());
        }
        if t <= MV_ROWS && mv {
            // SAFETY: the matrix's blocks, x [t][cols], y [t][rows].
            return ffi::check(unsafe { (k.mv)(self.raw(), ty, w.buf.ptr(), x, y, kk, n, t as i64) }, "mv");
        }
        // a prompt's rows of a type without the int8 tiles: the decode products eight columns at a time - except an AI+
        // type, whose levels cost more to decode than the expansion to half once and a GEMM
        if (t <= MV_ROWS || (!mmq && !w.ty.rotated() && !self.prompt_half)) && mmvq {
            let mark = a.mark();
            // SAFETY: arithmetic only; then x's Q8_1 rows, eight a product.
            let qb = a.bytes(unsafe { (k.q8_1_bytes)(kk, t as i64) })?;
            ffi::check(unsafe { (k.quantize_for)(self.raw(), ty, x, t as i64, kk, qb.ptr()) }, "quantize")?;
            let row = unsafe { (k.q8_1_bytes)(kk, 1) };
            let mut r = 0;
            while r < t {
                let m = 8.min(t - r);
                // SAFETY: rows r..r+m of x's Q8_1 rows and of y.
                ffi::check(unsafe { (k.mmvq)(self.raw(), ty, w.buf.ptr(), qb.ptr().cast::<u8>().add(r * row).cast(), y.add(r * n as usize), kk, n, m as i64) },
                           "mmvq")?;
                r += m;
            }
            a.rewind(mark);
            return Ok(());
        }
        let mark = a.mark();
        // a prompt's rows: the matrix expanded to half, the rows to half, cuBLAS on the tensor cores with float32 sums -
        // the int8 tiles (NS_QW4_PROMPT_INT8=1) rounded the activations to 8 bits, 6% of perplexity at 3K tokens
        // SAFETY: arithmetic only.
        let (ours, ink) = (unsafe { (k.mmvq_supported)(ty) } != 0, matches!(w.ty, GType::F32 | GType::BF16 | GType::Q8_0));
        if (ours || ink) && !self.exact && !(self.prompt_int8 && mmq) && !(self.prompt_q8 && mmq && w.ty == GType::Q8_0) {
            let wh = a.bytes(w.rows * w.cols * 2)?;
            // the rows in half once for the products that share them (half_rows)
            let rc = (*self.half.lock().unwrap()).filter(|c| c.x == x as usize && c.len == t * w.cols);
            // a quantized matrix on the silo's int8 tensor cores (NS_QW4_DENSE_I8): its rows to int8 with a
            // scale each, the activations to two int8 terms (about 16 bits); the float matrices (the router) stay in half
            // (only in a long pass's layers, whose matrices are kept for its sub-chunks: one pass's conversions each product
            // cost more than the int8 products save - 1K tokens 900 -> 845 tok/s)
            let keep_on = self.i8w.lock().unwrap().is_some();
            if let Some(s) = self.silo.filter(|_| keep_on && ours && kk % 16 == 0 && !matches!(w.ty, GType::F32 | GType::BF16 | GType::F16)) {
                let (rows, cols) = (w.rows, w.cols);
                // the matrix's int8 rows: kept in the layer's room (a long pass's sub-chunks), else made for this product
                let wb = rows * cols + rows * 4;
                let kept = {
                    let mut c = self.i8w.lock().unwrap();
                    match c.as_mut() {
                        Some((base, cap, used, m)) => match m.iter().find(|e| e.0 == w.buf.ptr() as usize) {
                            Some(e) => Some((base.wrapping_add(e.1), true)),
                            None if *used + wb.next_multiple_of(256) <= *cap => {
                                let at = *used;
                                m.push((w.buf.ptr() as usize, at));
                                *used += wb.next_multiple_of(256);
                                Some((base.wrapping_add(at), false))
                            }
                            None => None,
                        },
                        None => None,
                    }
                };
                let w8 = if kept.is_some() { None } else { a.bytes(wb).ok() };
                let w8a = kept.map(|k| k.0).or(w8.as_ref().map(|b| b.ptr() as usize));
                // the rows' int8 terms: the scope's shared ones (made once for its products), else this product's own
                let shared = rc.filter(|c| c.xq != 0);
                let own = if shared.is_some() { None } else { a.bytes(t * cols * 2 + t * 4).ok() };
                if let (Some(w8a), Some(xqa)) = (w8a, shared.map(|c| c.xq).or(own.as_ref().map(|b| b.ptr() as usize))) {
                    let (w8p, xqp) = (w8a as *mut u8, xqa as *mut u8);
                    // SAFETY: the matrix [n][k] to half then int8 rows and scales (w8: codes then scales; a kept one as
                    // made for an earlier sub-chunk, in stream order); x [t][k] (its cached half, or the floats) to xq
                    // (hi [t][k], lo [t][k], scales [t]); y [t][n].
                    unsafe {
                        if !kept.is_some_and(|k| k.1) {
                            ffi::check((k.dequant_f16_2d)(self.raw(), ty, w.buf.ptr(), n, kk, wh.ptr()), "to half")?;
                            ffi::check((s.i8_weights)(self.raw(), wh.ptr(), n, kk, w8p.cast(), w8p.add(rows * cols).cast()), "matrix to int8")?;
                        }
                        if !shared.is_some_and(|c| c.xq_ok) {
                            let (src, half) = match rc {
                                Some(c) if c.xh_ok => (c.xh as *const c_void, 1),
                                _ => (x.cast::<c_void>(), 0),
                            };
                            ffi::check((s.i8_rows)(self.raw(), src, half, t as i64, kk, xqp.cast(), xqp.add(t * cols).cast(), xqp.add(2 * t * cols).cast()), "rows to int8")?;
                            if shared.is_some() {
                                if let Some(c) = self.half.lock().unwrap().as_mut() {
                                    c.xq_ok = true;
                                }
                            }
                        }
                        // the activations' first int8 term alone (Basalt's W8A8) but in the hyper-connection reads' products (their
                        // input the streams' 8,192 normed values): KL 0.029 -> 0.034 with every product on one term, no change
                        // measurable without those (six runs each of the 2,900-token check); NS_QW4_I8_TWO=1: two terms everywhere
                        let xl: *const c_void = if kk as usize != self.g.hc_dim() && !i8_two() { std::ptr::null() } else { xqp.add(t * cols).cast() };
                        ffi::check((s.i8_gemm)(self.raw(), xqp.cast(), xl.cast(), xqp.add(2 * t * cols).cast(), w8p.cast(), w8p.add(rows * cols).cast(), y, n,
                                               t as i64, n, kk), "gemm i8")?;
                    }
                    a.rewind(mark);
                    return Ok(());
                }
            }
            // the scope's half copy, made here when no product before this one wanted it
            let cached = match rc {
                Some(c) => {
                    if !c.xh_ok {
                        // SAFETY: x [t][k] floats to the scope's half copy.
                        ffi::check(unsafe { (k.to_half)(self.raw(), x, c.xh as *mut c_void, (t * w.cols) as i64) }, "rows to half")?;
                        if let Some(c) = self.half.lock().unwrap().as_mut() {
                            c.xh_ok = true;
                        }
                    }
                    Some(c.xh)
                }
                None => None,
            };
            let xh = match cached {
                Some(_) => wh.view(0, 0)?,
                None => a.bytes(t * w.cols * 2)?,
            };
            let xh_ptr = cached.map_or(xh.ptr(), |p| p as *mut c_void);
            // SAFETY: the matrix [n][k] to half, x [t][k] to half, y [t][n] = x . W^T.
            unsafe {
                // the 2-D form: an AI+ type's rows come 16 together and are turned back from its rotation
                ffi::check(if ours { (k.dequant_f16_2d)(self.raw(), ty, w.buf.ptr(), n, kk, wh.ptr()) } else { (k.ink_dequant_f16)(self.raw(), ty, w.buf.ptr(), n * kk, wh.ptr()) },
                           "to half")?;
                if cached.is_none() {
                    ffi::check((k.to_half)(self.raw(), x, xh_ptr, (t * w.cols) as i64), "rows to half")?;
                }
                ffi::check((k.gemm_f16)(self.raw(), wh.ptr(), xh_ptr, y, t as i64, n, kk), "gemm f16")?;
            }
            a.rewind(mark);
            return Ok(());
        }
        if mmq && !self.exact {
            // SAFETY: arithmetic only; then x in the tile products' layout and the product.
            let qb = a.bytes(unsafe { (k.mmq_q8_bytes)(kk, t as i64) })?;
            ffi::check(unsafe { (k.mmq_quantize)(self.raw(), ty, x, t as i64, kk, qb.ptr()) }, "mmq quantize")?;
            ffi::check(unsafe { (k.mmq)(self.raw(), ty, w.buf.ptr(), n, kk, qb.ptr(), t as i64, y) }, "mmq")?;
        } else {
            let wf = a.f32(w.rows * w.cols)?;
            // SAFETY: the matrix expanded to float32, then y [t][n] = x [t][k] . wf [n][k]^T.
            ffi::check(unsafe { (k.dequant_f32_2d)(self.raw(), ty, w.buf.ptr(), n, kk, wf.fp()) }, "dequant")?;
            ffi::check(unsafe { (k.gemm)(self.raw(), t as i64, n, kk, x, kk, wf.fp(), y, n, 0) }, "gemm")?;
        }
        a.rewind(mark);
        Ok(())
    }

    /// A hyper-connection read of the streams x [t][hc][n_embd]: the mixed input [t][n_embd] and (with the injection)
    /// the streams' write weights [t][hc]
    /// Whether a one-row pass takes the fused launches for these matrices (NS_QW4_FUSE=0: never)
    fn fusable(&self, t: usize, ms: &[&Mat]) -> bool {
        self.fusable_rows(t, 1, ms)
    }

    /// as fusable, for paths that take up to `max_t` rows (a verify pass's)
    fn fusable_rows(&self, t: usize, max_t: usize, ms: &[&Mat]) -> bool {
        // SAFETY: arithmetic only.
        t >= 1 && t <= max_t && self.fuse && !self.exact && !self.ink_mv && ms.iter().all(|m| unsafe { (self.k.qmv_supported)(m.ty.code() as c_int, m.cols as i64) } != 0)
    }

    /// A prompt MoE's tables into the pinned mapped buffer (self.tables), its device view: no copy on the copy engine
    fn table_rows(&self, all: &[u8]) -> Result<DevBuf> {
        let mut t = self.tables.lock().unwrap();
        if all.len() > t.0.len || !t.0.pinned() {
            // (a host without pinned memory, or a pass past the planned rows: the plain upload)
            let up = self.arena.bytes(all.len())?;
            up.write(0, all)?;
            return Ok(up);
        }
        t.0.as_mut_slice()[..all.len()].copy_from_slice(all);
        // into VRAM on the stream (the kernels read them many times: from host memory over a bus busy with the expert
        // prefetch the FP4 products ran 2 -> 9 ms) - by a kernel reading the mapped memory, not the copy engine, where
        // they queued behind the layer's expert staging (~1.3 ms before each MoE chunk's plan, 0.21 s of a 28K prompt)
        let up = self.arena.bytes(all.len())?;
        // SAFETY: all.len() bytes of the mapped buffer's device view to the arena buffer, in stream order.
        ffi::check(unsafe { (self.k.copy_bytes)(self.raw(), up.ptr(), t.1.ptr(), all.len() as i64) }, "tables")?;
        Ok(up)
    }

    /// A prompt pass's rows x [t][cols] in half and in int8 terms once (arena buffers, the caller's to rewind; each made by
    /// the first product that wants it), for every product of the returned guard's scope that reads them (mm's half path:
    /// 0.6 s of a 24,850-token prompt was the same rows converted again for each product). x must not change while the
    /// guard lives.
    fn half_rows(&self, x: &DevBuf, t: usize, cols: usize) -> Result<Option<HalfGuard<'_>>> {
        if t <= MV_ROWS || self.exact {
            return Ok(None);
        }
        let xh = self.arena.bytes(t * cols * 2)?;
        // (the int8 terms' room only in a long pass's layers, where the products take them; none when the arena is short)
        let xq = if self.i8w.lock().unwrap().is_some() && self.silo.is_some() { self.arena.bytes(t * cols * 2 + t * 4).ok() } else { None };
        *self.half.lock().unwrap() = Some(Rows { x: x.fp() as usize, len: t * cols, xh: xh.ptr() as usize, xh_ok: false, xq: xq.map_or(0, |b| b.ptr() as usize),
                                                 xq_ok: false });
        Ok(Some(HalfGuard(&self.half)))
    }

    /// `pre`: the previous block's output and write weights, added into x first (hc_add: in the norm's pass where it can)
    fn hc_read(&self, h: &Hc, x: &DevBuf, t: usize, pre: Option<(&DevBuf, &DevBuf)>) -> Result<(DevBuf, Option<DevBuf>)> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (hd, d) = (g.hc_dim(), g.n_embd);
        // a long pass's rows (on the int8 products): the write, the norm and the rows' int8 terms in one pass of the streams
        // (four passes of rms_groups / to_half / the int8 rows before: 0.84 s of a 28K prompt with hc_add)
        let mut hg_pre = None;
        let mut nrm_pre = None;
        if t > MV_ROWS && !self.exact && g.hc <= 8 && d % 4 == 0 && hd <= 12288 && self.i8w.lock().unwrap().is_some() {
            if let Some(s) = self.silo {
                let nrm = a.f32(t * hd)?;
                let hg = self.half_rows(&nrm, t, hd)?;
                let rc = (*self.half.lock().unwrap()).filter(|c| c.xq != 0);
                if let Some(c) = rc {
                    let xq = c.xq as *mut u8;
                    let (po, pi) = pre.map_or((std::ptr::null(), std::ptr::null()), |p| (p.0.fp() as *const f32, p.1.fp() as *const f32));
                    // SAFETY: x [t][hc][d] (+= o [t][d] inj [t][hc]), the norm's weight [hc][d], nrm [t][hc d], xq the scope's
                    // int8 terms of nrm (hi, lo [t][hc d], scales [t]).
                    ffi::check(unsafe { (s.i8_norm_rows)(self.raw(), x.fp(), po, pi, h.norm.fp(), t as i64, g.hc as i64, d as i64, g.eps, nrm.fp(), xq.cast(),
                                                         xq.add(t * hd).cast(), xq.add(2 * t * hd).cast()) }, "hc norm int8")?;
                    if let Some(c) = self.half.lock().unwrap().as_mut() {
                        c.xq_ok = true;
                    }
                    hg_pre = hg;
                    nrm_pre = Some(nrm);
                }
            }
        }
        if let (Some((o, inj)), None) = (pre, &nrm_pre) {
            // SAFETY: x [t][hc][d], o [t][d], inj [t][hc].
            ffi::check(unsafe { (k.hc_add)(self.raw(), x.fp(), o.fp(), inj.fp(), t as i64, g.hc as i64, d as i64) }, "hc write")?;
        }
        // one row: the gate's rank rows and the injection rows in one product with their activations, then the up rows,
        // their sigmoid and the streams' mean in one more (3 launches, not 7)
        let low_m = if h.inject.is_some() { h.down_inject.as_ref() } else { Some(&h.down) };
        // 1 to 4 rows: the norm folded into the gate and the up-mix, 2 launches with the weights copied as they are used
        // (ns_qw4_hc_read2; NS_QW4_HC2=0: the kernels below). The gate's rows at t > 1 in the split layout (the
        // injection weights [t][hc] after the [t][rank] rows), as the next step reads them.
        if let Some(lm) = low_m.filter(|lm| t <= 4 && hc2_on() && lm.ty.code() == 8 && h.up.ty.code() == 8 && g.hc == 4 && g.hc_rank == 256
            && d == 2048 && h.up.cols == g.hc_rank && h.up.rows == hd && lm.cols == hd && (lm.rows == 256 || lm.rows == 260)
            && (h.inject.is_some() == (lm.rows == 260))) {
            let r = lm.rows;
            let low = a.f32(t * r)?;
            let mixed = a.f32(t * d)?;
            let scratch = a.f32(t * 8 * (r + 64))?;
            let (ls, ioff, ni) = if t == 1 { (r, g.hc_rank, r) } else { (g.hc_rank, t * g.hc_rank, r - g.hc_rank) };
            // SAFETY: x [t][hc d], the norm's weight [hc d]; low [t r] floats (the injection rows from ioff); mixed [t][d].
            ffi::check(unsafe { (k.hc_read2)(self.raw(), lm.buf.ptr(), h.up.buf.ptr(), x.fp(), h.norm.fp(), low.fp(), ls as i64, low.fp().add(ioff), ni as i64,
                                             mixed.fp(), d as i64, scratch.fp(), r as i64, t as i64, g.hc_rank as i64, 1.0 / g.hc as f32, g.eps) }, "hc read")?;
            self.time.mark(&self.gpu, "hc read2");
            let inj = h.inject.as_ref().map(|_| low.view(ioff * 4, t * g.hc * 4)).transpose()?;
            return Ok((mixed, inj));
        }
        // the norm folded into the gate (2 launches): Q8_0 gate and up, 4 streams, rank 256
        if let (Some(cnt), Some(lm)) = (self.hc_cnt.as_ref(), low_m) {
            if self.fusable_rows(t, 8, &[lm, &h.up]) && lm.ty.code() == 8 && h.up.ty.code() == 8 && g.hc == 4 && g.hc_rank == 256 && d == 2048
                && h.up.cols == g.hc_rank && lm.cols == hd {
                let r = lm.rows;
                let low = a.f32(t * r)?;
                let mixed = a.f32(t * d)?;
                let nch = hd / 512;
                let scratch = a.f32(t * (nch * r + nch + g.hc))?;
                // SAFETY: x [t][hc d], the norm's weight [hc d], low [t][r], mixed [t][d], scratch as sized; cnt our stream's.
                ffi::check(unsafe { (k.hc_read_fused)(self.raw(), lm.buf.ptr(), h.up.buf.ptr(), x.fp(), h.norm.fp(), low.fp(), mixed.fp(), scratch.fp(),
                                                      cnt.ptr().cast(), r as i64, t as i64, g.hc as i64, d as i64, g.hc_rank as i64, g.hc_rank as i64,
                                                      1.0 / g.hc as f32, g.eps) }, "hc read fused")?;
                let inj = match &h.inject {
                    None => None,
                    Some(_) if t == 1 => Some(low.view(g.hc_rank * 4, g.hc * 4)?),
                    Some(_) => {
                        let inj = a.f32(t * g.hc)?;
                        inj.copy_2d(0, g.hc * 4, &low, g.hc_rank * 4, r * 4, g.hc * 4, t)?;
                        Some(inj)
                    }
                };
                return Ok((mixed, inj));
            }
        }
        let int8_read = nrm_pre.is_some();
        let nrm = match nrm_pre {
            Some(n) => n,
            None => {
                let nrm = a.f32(t * hd)?;
                // SAFETY: x and nrm [t][hc][d], the norm's weight [hc][d].
                for _ in 0..reps("hcnorm") {
                    ffi::check(unsafe { (k.rms_groups)(self.raw(), x.fp(), h.norm.fp(), nrm.fp(), t as i64, g.hc as i64, d as i64, g.eps) }, "hc norm")?;
                }
                nrm
            }
        };
        // (a verify pass's rows too: the first product takes them all, the up-mix a launch a row)
        if let Some(lm) = low_m.filter(|lm| self.fusable_rows(t, 8, &[lm, &h.up])) {
            let r = lm.rows;
            let low = a.f32(t * r)?;
            let mixed = a.f32(t * d)?;
            // SAFETY: nrm [t][hc d], low [t][rank (+ hc)], mixed [t][d]; the matrices' rows.
            self.time.mark(&self.gpu, "hc norm");
            // (t > 1, a native type: the gate's rows in the split layout - [t][rank], then the injection weights [t][hc],
            // contiguous, no copy; NS_QW4_HC_SL=0: one row after another, the weights gathered by a copy)
            static HC_SL: OnceLock<bool> = OnceLock::new();
            let sl = t > 1 && h.inject.is_some() && matches!(lm.ty.code(), 0 | 2 | 8 | 14 | 30)
                && *HC_SL.get_or_init(|| !std::env::var("NS_QW4_HC_SL").is_ok_and(|v| v == "0"));
            unsafe {
                for _ in 0..reps("hcgate") {
                ffi::check((if sl { k.qmv_ep_sl } else { k.qmv_ep })(self.raw(), lm.ty.code() as c_int, lm.buf.ptr(), nrm.fp(), low.fp(), lm.cols as i64, r as i64,
                                                                     t as i64, g.hc_rank as i64, 1.0 / g.hc as f32), "hc gate")?;
                }
                self.time.mark(&self.gpu, "hc gate");
                for _ in 0..reps("hcmix") {
                ffi::check((k.hc_upmix_rows)(self.raw(), h.up.ty.code() as c_int, h.up.buf.ptr(), low.fp(), if sl { g.hc_rank } else { r } as i64, nrm.fp(),
                                             hd as i64, mixed.fp(), d as i64, t as i64, d as i64, g.hc_rank as i64, g.hc as i64), "hc mix")?;
                }
            }
            if sl {
                return Ok((mixed, Some(low.view(t * g.hc_rank * 4, t * g.hc * 4)?)));
            }
            let inj = match &h.inject {
                None => None,
                Some(_) if t == 1 => Some(low.view(g.hc_rank * 4, g.hc * 4)?),
                // the injection weights [t][hc] gathered out of the rows [t][rank + hc]
                Some(_) => {
                    let inj = a.f32(t * g.hc)?;
                    inj.copy_2d(0, g.hc * 4, &low, g.hc_rank * 4, r * 4, g.hc * 4, t)?;
                    Some(inj)
                }
            };
            return Ok((mixed, inj));
        }
        self.time.mark(&self.gpu, "hc norm");
        // (the normed rows in half once: the down product and the injection read them)
        let _hg = match hg_pre {
            Some(hg) => Some(hg),
            None => self.half_rows(&nrm, t, hd)?,
        };
        let low = a.f32(t * g.hc_rank)?;
        self.mm(&h.down, nrm.fp(), t, low.fp())?;
        self.time.mark(&self.gpu, "hc down");
        // SAFETY: t x rank floats: silu(x / hc).
        ffi::check(unsafe { (k.act)(self.raw(), low.fp(), (t * g.hc_rank) as i64, 0, 1.0 / g.hc as f32) }, "hc gate")?;
        let mixed = a.f32(t * d)?;
        // a long pass's int8 rows: the up product and the mix in one (0.28 s of hc_mix at 28K, and up's 8,192 columns a row
        // never written)
        if !(int8_read && self.mm_mix(&h.up, low.fp(), t, nrm.fp(), mixed.fp())?) {
            let up = a.f32(t * hd)?;
            self.mm(&h.up, low.fp(), t, up.fp())?;
            self.time.mark(&self.gpu, "hc up");
            // SAFETY: up and nrm [t][hc][d], mixed [t][d].
            ffi::check(unsafe { (k.hc_mix)(self.raw(), up.fp(), nrm.fp(), mixed.fp(), t as i64, g.hc as i64, d as i64) }, "hc mix")?;
        }
        self.time.mark(&self.gpu, "hc mix");
        let inj = match &h.inject {
            Some(w) => {
                let inj = a.f32(t * g.hc)?;
                self.mm(w, nrm.fp(), t, inj.fp())?;
                // SAFETY: t x hc floats: 2 sigmoid(x / hc).
                ffi::check(unsafe { (k.act)(self.raw(), inj.fp(), (t * g.hc) as i64, 2, 1.0 / g.hc as f32) }, "hc inject")?;
                Some(inj)
            }
            None => None,
        };
        Ok((mixed, inj))
    }

    /// The gated DeltaNet of rows x [t][n_embd] into out [t][n_embd], the layer's state advanced
    /// `snap`: where the recurrence's and the convolution's state after each row but the last go (a verify pass)
    fn gdn(&self, m: &Gdn, st: &mut (DevBuf, DevBuf), x: &DevBuf, t: usize, out: &DevBuf, snap: Option<(&DevBuf, &DevBuf)>) -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (hk, hv, dd) = (g.gdn_k_heads, g.gdn_v_heads, g.gdn_dim);
        let (kd, vd) = (hk * dd, hv * dd);
        let ch = 2 * kd + vd;
        // one row: qkv + z and beta + alpha as one product each, the q / k / v expansion and norms in one kernel
        if let (Some(qz), Some(ba)) = (m.qkvz.as_ref(), m.ba.as_ref()) {
            // (a verify pass's rows too, up to 4: the products take them all; the qkv part of y, and beta and alpha, made
            // contiguous by one strided copy each for the kernels that read [t][ch] / [t][hv])
            if self.fusable_rows(t, 8, &[qz, ba, &m.out]) {
                let (y, bab, cv) = (a.f32(t * qz.rows)?, a.f32(t * ba.rows)?, a.f32(t * ch)?);
                let (qx, kx, vx, eg, o) = (a.f32(t * vd)?, a.f32(t * vd)?, a.f32(t * vd)?, a.f32(t * vd)?, a.f32(t * vd)?);
                let raw = self.raw();
                let snp = |i: usize| snap.map_or(std::ptr::null_mut(), |x| if i == 0 { x.0.fp() } else { x.1.fp() });
                // SAFETY: t rows of each buffer; y = [qkv | z] rows, bab = [beta | alpha] rows; the state's convolution rows and matrices.
                unsafe {
                    for _ in 0..reps("proj") {
                    ffi::check((k.qmv)(raw, qz.ty.code() as c_int, qz.buf.ptr(), x.fp(), y.fp(), qz.cols as i64, qz.rows as i64, t as i64), "qkvz")?;
                    ffi::check((k.qmv)(raw, ba.ty.code() as c_int, ba.buf.ptr(), x.fp(), bab.fp(), ba.cols as i64, ba.rows as i64, t as i64), "beta alpha")?;
                    }
                    self.time.mark(&self.gpu, "gdn f proj");
                    // the qkv rows contiguous (t > 1), beta's sigmoid and the gates: one launch
                    let q2 = if t == 1 { None } else { Some(a.f32(t * ch)?) };
                    let b2 = a.f32(t * hv)?;
                    ffi::check((k.gdn_unpack)(raw, y.fp(), qz.rows as i64, bab.fp(), ba.rows as i64, q2.as_ref().map_or(std::ptr::null_mut(), |b| b.fp()), b2.fp(),
                                              eg.fp(), m.dt.fp(), m.a.fp(), t as i64, ch as i64, hv as i64, dd as i64), "gdn unpack")?;
                    let qkv_in = q2.as_ref().map_or(y.fp(), |b| b.fp());
                    let be = b2.fp();
                    self.time.mark(&self.gpu, "gdn f unpack");
                    ffi::check((k.conv_silu)(raw, qkv_in, st.1.fp(), m.conv.fp(), cv.fp(), t as i64, ch as i64, g.gdn_conv as c_int, snp(1)), "conv")?;
                    ffi::check((k.gdn_prep)(raw, cv.fp(), ch as i64, qx.fp(), kx.fp(), vx.fp(), t as i64, hk as i64, hv as i64, dd as i64, 1e-6), "gdn prep")?;
                    self.time.mark(&self.gpu, "gdn f conv+prep");
                    ffi::check((k.kda_scan)(raw, qx.fp(), kx.fp(), vx.fp(), eg.fp(), be, st.0.fp(), o.fp(), t as i64, hv as i64, dd as i64, snp(0)), "scan")?;
                    self.time.mark(&self.gpu, "gdn f scan");
                    ffi::check((k.gdn_out)(raw, o.fp(), y.fp().add(ch), qz.rows as i64, m.norm.fp(), qx.fp(), t as i64, hv as i64, dd as i64, g.eps, g.gdn_sigmoid as c_int),
                               "gdn out")?;
                }
                self.time.mark(&self.gpu, "gdn f out");
                return self.mm(&m.out, qx.fp(), t, out.fp());
            }
        }
        let hg = self.half_rows(x, t, g.n_embd)?;
        let qkv = a.f32(t * ch)?;
        self.mm(&m.qkv, x.fp(), t, qkv.fp())?;
        let z = a.f32(t * vd)?;
        self.mm(&m.z, x.fp(), t, z.fp())?;
        let (al, be) = (a.f32(t * hv)?, a.f32(t * hv)?);
        self.mm(&m.alpha, x.fp(), t, al.fp())?;
        self.mm(&m.beta, x.fp(), t, be.fp())?;
        drop(hg);
        self.time.mark(&self.gpu, "gdn proj");
        let raw = self.raw();
        // a prompt pass (no rows' snapshots) on the silo's chunked DeltaNet (Basalt's, 16-token chunks on the tensor cores:
        // the convolution, norms, gates and the state's carry in two launches); NS_QW4_GDN_CHUNK=0: the scan below
        if let Some(sl) = self.silo.filter(|s| s.fp4 && snap.is_none() && t >= gdn_scan_min() && gdn_chunk_on() && g.gdn_conv == 4) {
            let o = a.f32(t * vd)?;
            // SAFETY: arithmetic only; then the rows sized above, the state's convolution rows [3][ch] and matrices [hv][d][d].
            let work = a.bytes(unsafe { (sl.gdn_work)(t as i64, hv as i64) })?;
            unsafe {
                ffi::check((sl.gdn_prompt)(raw, st.0.fp(), st.1.fp(), qkv.fp(), m.conv.fp(), al.fp(), be.fp(), m.dt.fp(), m.a.fp(), 1e-6, work.ptr(), o.fp(),
                                           t as i64, hk as i64, hv as i64, dd as i64, g.gdn_conv as i64), "gdn (silo, chunks)")?;
            }
            self.time.mark(&self.gpu, "gdn scan");
            let y = a.f32(t * vd)?;
            // SAFETY: o [t][hv][d], z [t][vd], y [t][vd].
            ffi::check(unsafe { (k.gdn_out)(raw, o.fp(), z.fp(), vd as i64, m.norm.fp(), y.fp(), t as i64, hv as i64, dd as i64, g.eps, g.gdn_sigmoid as c_int) },
                       "gdn out")?;
            return self.mm(&m.out, y.fp(), t, out.fp());
        }
        let cv = a.f32(t * ch)?;
        let (qx, kx, vx, eg, o) = (a.f32(t * vd)?, a.f32(t * vd)?, a.f32(t * vd)?, a.f32(t * vd)?, a.f32(t * vd)?);
        // SAFETY: every buffer sized above for t rows; the state's convolution rows [k-1][ch] and matrices [hv][d][d].
        unsafe {
            ffi::check((k.conv_silu)(raw, qkv.fp(), st.1.fp(), m.conv.fp(), cv.fp(), t as i64, ch as i64, g.gdn_conv as c_int, snap.map_or(std::ptr::null_mut(), |x| x.1.fp())),
                       "conv")?;
            ffi::check((k.expand)(raw, cv.fp(), ch as i64, qx.fp(), t as i64, hk as i64, hv as i64, dd as i64), "expand q")?;
            ffi::check((k.expand)(raw, cv.fp().add(kd), ch as i64, kx.fp(), t as i64, hk as i64, hv as i64, dd as i64), "expand k")?;
            ffi::check((k.expand)(raw, cv.fp().add(2 * kd), ch as i64, vx.fp(), t as i64, hv as i64, hv as i64, dd as i64), "v rows")?;
            ffi::check((k.l2_norm)(raw, qx.fp(), (t * hv) as i64, dd as i64, 1e-6), "l2 q")?;
            ffi::check((k.l2_norm)(raw, kx.fp(), (t * hv) as i64, dd as i64, 1e-6), "l2 k")?;
            ffi::check((k.gdn_gates)(raw, al.fp(), be.fp(), m.dt.fp(), m.a.fp(), eg.fp(), t as i64, hv as i64, dd as i64), "gates")?;
            self.time.mark(&self.gpu, "gdn conv+prep");
            // a prompt pass (no rows' snapshots): qwen4's own scan (one decay a head, the next row fetched early, the
            // warp sums four columns at once: 1.67 -> 0.91 s of a 28K prompt, the same bits); NS_QW4_GDN_SCAN=0: KDA's
            if snap.is_none() && t >= gdn_scan_min() {
                if gdn_check() {
                    // NS_QW4_GDN_CHECK: KDA's scan on copies of the state, the two compared
                    let (s2, o2) = (DevBuf::new(&self.gpu, st.0.len)?, DevBuf::new(&self.gpu, t * vd * 4)?);
                    s2.copy_within(0, &st.0, 0, st.0.len)?;
                    ffi::check((k.kda_scan)(raw, qx.fp(), kx.fp(), vx.fp(), eg.fp(), be.fp(), s2.fp(), o2.fp(), t as i64, hv as i64, dd as i64, std::ptr::null_mut()), "scan")?;
                    ffi::check((k.gdn_scan)(raw, qx.fp(), kx.fp(), vx.fp(), eg.fp(), be.fp(), st.0.fp(), o.fp(), t as i64, hv as i64, dd as i64), "gdn scan")?;
                    let rel = |x: &DevBuf, y: &DevBuf, n: usize| -> Result<(f64, f64)> {
                        let (x, y) = (x.view(0, n * 4)?.to_f32()?, y.view(0, n * 4)?.to_f32()?);
                        let (mut d2, mut y2, mut mx) = (0f64, 0f64, 0f64);
                        for (a, b) in x.iter().zip(&y) {
                            d2 += ((a - b) as f64).powi(2);
                            y2 += (*b as f64).powi(2);
                            mx = mx.max((a - b).abs() as f64);
                        }
                        Ok(((d2 / y2.max(1e-30)).sqrt(), mx))
                    };
                    let (ro, mo) = rel(&o, &o2, t * vd)?;
                    let (rs, ms) = rel(&st.0, &s2, st.0.len / 4)?;
                    eprintln!("[gdn check: {t} rows: output rel RMS {ro:.2e} (max {mo:.2e}), state rel RMS {rs:.2e} (max {ms:.2e})]");
                } else {
                    ffi::check((k.gdn_scan)(raw, qx.fp(), kx.fp(), vx.fp(), eg.fp(), be.fp(), st.0.fp(), o.fp(), t as i64, hv as i64, dd as i64), "gdn scan")?;
                }
            } else {
                ffi::check((k.kda_scan)(raw, qx.fp(), kx.fp(), vx.fp(), eg.fp(), be.fp(), st.0.fp(), o.fp(), t as i64, hv as i64, dd as i64,
                                        snap.map_or(std::ptr::null_mut(), |x| x.0.fp())), "scan")?;
            }
            self.time.mark(&self.gpu, "gdn scan");
            ffi::check((k.gdn_out)(raw, o.fp(), z.fp(), vd as i64, m.norm.fp(), qx.fp(), t as i64, hv as i64, dd as i64, g.eps, g.gdn_sigmoid as c_int), "gdn out")?;
        }
        self.mm(&m.out, qx.fp(), t, out.fp())
    }

    /// The QSA attention of rows x [t][n_embd] at the session's position into out [t][n_embd]
    #[allow(clippy::too_many_arguments)]
    /// `pd`: the position read on the device from this buffer (an i64 holding p0) and kvb (the bucket's most keys, a
    /// multiple of the indexer's group): every launch's arguments and every buffer's size then the same for any p0 with
    /// p0 + t <= kvb and the same dense / sparse choice, so a decode pass's graph is replayed as it is. `rp`: the pass's
    /// M-RoPE positions when a picture's cells are in reach (then never a device position). `out` None: the rows' keys and
    /// values stored, nothing attended (the MTP layer's cache rows: their output unused)
    #[allow(clippy::too_many_arguments)]
    fn qsa(&self, m: &Qsa, c: &QsaCache, p0: usize, cap: usize, x: &DevBuf, t: usize, out: Option<&DevBuf>, pd: Option<(&DevBuf, usize)>, rp: Option<&RopeRows>) -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (h, hk, hd) = (g.heads, g.heads_kv, g.head);
        let (qw, kvw) = (h * hd * 2, hk * hd);
        let qf = a.f32(if out.is_some() { t * qw } else { 1 })?;
        let _hg = self.half_rows(x, t, g.n_embd)?;
        if out.is_some() {
            self.mm(&m.q, x.fp(), t, qf.fp())?;
        }
        self.time.mark(&self.gpu, "qsa q");
        let (kf, vf) = (a.f32(t * kvw)?, a.f32(t * kvw)?);
        self.mm(&m.k, x.fp(), t, kf.fp())?;
        self.mm(&m.v, x.fp(), t, vf.fp())?;
        self.time.mark(&self.gpu, "qsa k v");
        let (qn, kn) = (a.f32(t * h * hd)?, a.f32(t * kvw)?);
        let raw = self.raw();
        // the indexer's keys: kept raw for every token, a group's compressed key made once it is complete
        let (gs, id) = (g.idx_group, g.idx_dim);
        let ik = a.f32(t * id)?;
        self.mm(&m.idx_k, x.fp(), t, ik.fp())?;
        self.time.mark(&self.gpu, "qsa idx k");
        let pdp = pd.map(|(b, _)| b.ptr().cast::<i64>().cast_const());
        if let Some(pp) = pdp {
            if p0 + t > cap {
                return Err(e("qsa: past the cache's capacity"));
            }
            // SAFETY: the raw keys [cap][id], ik [t][id], the position on the device.
            unsafe {
                if c.sj.is_some() {
                    let ri = c.iraw.len / (id * 4);
                    ffi::check((k.copy_ring)(raw, c.iraw.fp(), ik.fp(), (t * id) as i64, id as i64, ri as i64, 0, pp), "indexer raw keys")?;
                } else {
                ffi::check((k.copy_at)(raw, c.iraw.fp(), ik.fp(), (t * id) as i64, id as i64, pp), "indexer raw keys")?;
                }
                ffi::check((k.qk_norm_rope_dp)(raw, qf.fp(), qw as i64, (2 * hd) as i64, qn.fp(), (h * hd) as i64, t as i64, h as i64, hd as i64, m.q_norm.fp(),
                                               g.eps, g.n_rot as i64, g.theta, 0, pp), "q norm rope")?;
                ffi::check((k.qk_norm_rope_dp)(raw, kf.fp(), kvw as i64, hd as i64, kn.fp(), kvw as i64, t as i64, hk as i64, hd as i64, m.k_norm.fp(), g.eps,
                                               g.n_rot as i64, g.theta, 0, pp), "k norm rope")?;
                if let Some(sj) = &c.sj {
                    self.sj_store(sj, &kn, &vf, t, 0, Some(pp))?;
                } else {
                ffi::check((k.kv_store_dp)(raw, kn.fp(), kvw as i64, vf.fp(), kvw as i64, t as i64, hk as i64, hd as i64, cap as i64, pp, c.k.ptr(), c.v.ptr()),
                           "kv store")?;
                }
                if c.sj.is_some() {
                    let ri = c.iraw.len / (id * 4);
                    ffi::check((k.idx_compress_ring)(raw, c.iraw.fp(), c.ick.ptr(), m.idx_k_norm.fp(), 0, 0, t as i64, gs as i64, id as i64, g.eps, g.n_rot as i64,
                                                     g.theta, ri as i64, pp), "indexer keys")?;
                } else {
                ffi::check((k.idx_compress_dp)(raw, c.iraw.fp(), c.ick.ptr(), m.idx_k_norm.fp(), t as i64, gs as i64, id as i64, g.eps, g.n_rot as i64, g.theta, pp),
                           "indexer keys")?;
                }
            }
        } else {
        let ri = c.iraw.len / (id * 4);
        if c.sj.is_some() {
            // SAFETY: the ring [ri][id], ik [t][id].
            ffi::check(unsafe { (k.copy_ring)(raw, c.iraw.fp(), ik.fp(), (t * id) as i64, id as i64, ri as i64, p0 as i64, std::ptr::null()) }, "indexer raw keys")?;
        } else {
        c.iraw.copy_within(p0 * id * 4, &ik, 0, t * id * 4)?;
        }
        let (g0, g1) = (p0 / gs, (p0 + t) / gs);
        // SAFETY: rows sized above; the caches hold cap positions.
        unsafe {
            match rp {
                None => {
                    if out.is_some() {
                        ffi::check((k.qk_norm_rope)(raw, qf.fp(), qw as i64, (2 * hd) as i64, qn.fp(), (h * hd) as i64, t as i64, h as i64, hd as i64, m.q_norm.fp(),
                                                    g.eps, g.n_rot as i64, g.theta, p0 as i64), "q norm rope")?;
                    }
                    ffi::check((k.qk_norm_rope)(raw, kf.fp(), kvw as i64, hd as i64, kn.fp(), kvw as i64, t as i64, hk as i64, hd as i64, m.k_norm.fp(), g.eps,
                                                g.n_rot as i64, g.theta, p0 as i64), "k norm rope")?;
                }
                Some(r) => {
                    if out.is_some() {
                        ffi::check((k.qk_norm_mrope)(raw, qf.fp(), qw as i64, (2 * hd) as i64, qn.fp(), (h * hd) as i64, t as i64, h as i64, hd as i64, m.q_norm.fp(),
                                                     g.eps, g.n_rot as i64, g.theta, r.pos3.ptr().cast()), "q norm m-rope")?;
                    }
                    ffi::check((k.qk_norm_mrope)(raw, kf.fp(), kvw as i64, hd as i64, kn.fp(), kvw as i64, t as i64, hk as i64, hd as i64, m.k_norm.fp(), g.eps,
                                                 g.n_rot as i64, g.theta, r.pos3.ptr().cast()), "k norm m-rope")?;
                }
            }
            if let Some(sj) = &c.sj {
                self.sj_store(sj, &kn, &vf, t, p0, None)?;
            } else {
            ffi::check((k.kv_store)(raw, kn.fp(), kvw as i64, vf.fp(), kvw as i64, t as i64, hk as i64, hd as i64, cap as i64, p0 as i64, c.k.ptr(), c.v.ptr()),
                       "kv store")?;
            }
            if let Some(r) = rp {
                // a picture's groups rotate at their first cell's M-RoPE position (the ring's rows with the sealed cache)
                ffi::check((k.idx_compress_pos)(raw, c.iraw.fp(), c.ick.ptr(), m.idx_k_norm.fp(), g0 as i64, g1 as i64, gs as i64, id as i64, g.eps,
                                                g.n_rot as i64, g.theta, if c.sj.is_some() { ri as i64 } else { 0 }, r.gpos.ptr().cast()), "indexer keys")?;
            } else if c.sj.is_some() {
                ffi::check((k.idx_compress_ring)(raw, c.iraw.fp(), c.ick.ptr(), m.idx_k_norm.fp(), g0 as i64, g1 as i64, t as i64, gs as i64, id as i64, g.eps,
                                                 g.n_rot as i64, g.theta, ri as i64, std::ptr::null()), "indexer keys")?;
            } else {
            ffi::check((k.idx_compress)(raw, c.iraw.fp(), c.ick.ptr(), m.idx_k_norm.fp(), g0 as i64, g1 as i64, gs as i64, id as i64, g.eps, g.n_rot as i64,
                                        g.theta), "indexer keys")?;
            }
        }
        }
        self.time.mark(&self.gpu, "qsa proj+store");
        let Some(out) = out else { return Ok(()) };
        let att = a.f32(t * h * hd)?;
        let budget_groups = g.idx_budget / gs;
        // the sealed cache: its rows rotated, so the queries too (the output rotated back below); the dense attention reads
        // a half scratch of the first SJ_SCRATCH positions, the sparse one the records in place
        let cap = if let Some(_) = &c.sj {
            // SAFETY: qn [t][h][hd].
            ffi::check(unsafe { (k.sj_rot)(raw, qn.fp(), (h * hd) as i64, t as i64, h as i64) }, "sj rotate q")?;
            c.k.len / (hk * hd * 2)
        } else {
            cap
        };
        if (p0 + t) / gs <= budget_groups {
            if let Some(sj) = &c.sj {
                let n = pd.map_or(p0 + t, |(_, kvb)| kvb.min(cap));
                if p0 + t > cap {
                    return Err(e("qsa: the sealed cache's dense scratch is short"));
                }
                self.sj_gather(sj, c, None, 0, t, n, cap)?;
            }
            // every row sees all its complete groups and its own tail: plain causal attention
            if let (Some(pp), Some((_, kvb))) = (pdp, pd) {
                let kvb = kvb.min(cap);
                // SAFETY: arithmetic only; then the attention over the cache with its scratch (sized for kvb keys).
                let sc = a.f32(unsafe { (k.attn_scratch)(t as i64, h as i64, hk as i64, hd as i64, (kvb - t) as i64) }.max(1) as usize)?;
                ffi::check(unsafe { (k.attn_dp)(raw, qn.fp(), (h * hd) as i64, c.k.ptr(), c.v.ptr(), t as i64, h as i64, hk as i64, hd as i64, cap as i64, kvb as i64,
                                                pp, att.fp(), sc.fp()) }, "attention")?;
            } else {
            // SAFETY: arithmetic only; then the attention over the cache with its scratch.
            let sc = a.f32(unsafe { (k.attn_scratch)(t as i64, h as i64, hk as i64, hd as i64, p0 as i64) }.max(1) as usize)?;
            ffi::check(unsafe { (k.attn)(raw, qn.fp(), (h * hd) as i64, c.k.ptr(), c.v.ptr(), t as i64, h as i64, hk as i64, hd as i64, cap as i64, p0 as i64,
                                         att.fp(), sc.fp()) }, "attention")?;
            }
        } else {
            // the indexer: its queries' scores against the complete groups, each row's 512 best and its tail
            let ih = g.idx_heads;
            let (iq, iqn) = (a.f32(t * ih * id)?, a.f32(t * ih * id)?);
            self.mm(&m.idx_q, x.fp(), t, iq.fp())?;
            // (the device position: the bucket's groups, the later ones scored -inf)
            let ng = pd.map_or((p0 + t) / gs, |(_, kvb)| kvb / gs);
            let cap_idx = budget_groups * gs + gs - 1;
            // (prompt rows: the scores for a block of rows at a time, at most 128 MiB; graphs: all the rows)
            let srows = if pdp.is_some() { t } else { ((128usize << 20) / (ng * 4).max(1)).clamp(16, t.max(16)).min(t) };
            let (sc, idx, nsel) = (a.f32(srows * ng)?, a.bytes(t * cap_idx * 4)?, a.bytes(t * 4)?);
            // SAFETY: rows sized above.
            unsafe {
                if let Some(pp) = pdp {
                    ffi::check((k.qk_norm_rope_dp)(raw, iq.fp(), (ih * id) as i64, id as i64, iqn.fp(), (ih * id) as i64, t as i64, ih as i64, id as i64,
                                                   m.idx_q_norm.fp(), g.eps, g.n_rot as i64, g.theta, 0, pp), "indexer q")?;
                    ffi::check((k.idx_scores_dp)(raw, iqn.fp(), (ih * id) as i64, c.ick.ptr(), sc.fp(), t as i64, ih as i64, id as i64, ng as i64, gs as i64, pp),
                               "indexer scores")?;
                    self.time.mark(&self.gpu, "qsa scores");
                    ffi::check((k.idx_select_dp)(raw, sc.fp(), idx.ptr().cast(), nsel.ptr().cast(), t as i64, ng as i64, budget_groups as i64, gs as i64,
                                                 cap_idx as i64, pp), "indexer selection")?;
                } else {
                match rp {
                    None => ffi::check((k.qk_norm_rope)(raw, iq.fp(), (ih * id) as i64, id as i64, iqn.fp(), (ih * id) as i64, t as i64, ih as i64, id as i64,
                                                        m.idx_q_norm.fp(), g.eps, g.n_rot as i64, g.theta, p0 as i64), "indexer q")?,
                    Some(r) => ffi::check((k.qk_norm_mrope)(raw, iq.fp(), (ih * id) as i64, id as i64, iqn.fp(), (ih * id) as i64, t as i64, ih as i64, id as i64,
                                                            m.idx_q_norm.fp(), g.eps, g.n_rot as i64, g.theta, r.pos3.ptr().cast()), "indexer q")?,
                }
                // the scores in blocks of rows of at most 128 MiB (a 1,024-row pass at 494K: 505 MiB, half the arena,
                // and everything after it allocated past it), each block's selection made from them
                let rbk = (sc.len / (ng * 4).max(1)).min(t).max(1);
                let mut r0 = 0;
                while r0 < t {
                    let n = rbk.min(t - r0);
                    let (qo, io, no) = (iqn.fp().wrapping_add(r0 * ih * id), idx.ptr().cast::<i32>().wrapping_add(r0 * cap_idx), nsel.ptr().cast::<i32>().wrapping_add(r0));
                    ffi::check((k.idx_scores)(raw, qo, (ih * id) as i64, c.ick.ptr(), sc.fp(), n as i64, ih as i64, id as i64, ng as i64, (p0 + r0) as i64, gs as i64),
                               "indexer scores")?;
                    self.time.mark(&self.gpu, "qsa scores");
                    ffi::check((k.idx_select)(raw, sc.fp(), io, no, n as i64, ng as i64, budget_groups as i64, (p0 + r0) as i64, gs as i64, cap_idx as i64,
                                              std::ptr::null_mut()), "indexer selection")?;
                    r0 += n;
                }
                }
                self.time.mark(&self.gpu, "qsa select");
                let ring = c.sj.as_ref().map_or(0, |sj| sj.rk.len / (hk * hd * 2));
                let union_ok = sj_union_on() && pdp.is_none() && t > 16 && h == 8 * hk && hd == 256 && sparse_mma_on();
                if let (Some(sj), true) = (c.sj.as_ref(), union_ok) {
                    // llamAmpere's compact prefill: the union of the rows' selected positions packed in position order
                    // (not 32-key tiles: a 4-token group touched a whole tile, ~8x the keys a row needs), decoded once,
                    // then the half masked attention over the packed keys
                    let n = p0 + t;
                    let nw = n.div_ceil(32);
                    let (u, cbase, cnt, idx2) = (a.bytes(nw * 4)?, a.bytes(nw * 4)?, a.bytes(16)?, a.bytes(t * cap_idx * 4)?);
                    ffi::check((k.sj_union)(raw, idx.ptr().cast(), nsel.ptr().cast(), cap_idx as i64, t as i64, n as i64, u.ptr().cast(), cbase.ptr().cast(),
                                            cnt.ptr().cast(), idx2.ptr().cast()), "sj union")?;
                    let mut nb = [0u8; 4];
                    cnt.read(0, &mut nb)?;
                    let cc = i32::from_le_bytes(nb).max(0) as usize;
                    let cp = cc.max(1).next_multiple_of(32);
                    let (mwc, rb) = (cp / 32, t.div_ceil(16));
                    static SJ_ROWS: OnceLock<bool> = OnceLock::new();
                    let rows_k = *SJ_ROWS.get_or_init(|| std::env::var("NS_QW4_SJ_ROWS").map_or(true, |v| v != "0"));
                    let (mask, live, nlive) = if rows_k { (a.bytes(4)?, a.bytes(4)?, a.bytes(4)?) } else { (a.bytes(t * mwc * 4)?, a.bytes(rb * mwc * 4)?, a.bytes(rb * 4)?) };
                    if !rows_k {
                    ffi::check((k.qsa_mask)(raw, idx2.ptr().cast(), nsel.ptr().cast(), cap_idx as i64, t as i64, mwc as i64, mask.ptr().cast(), live.ptr().cast(),
                                            nlive.ptr().cast()), "sparse mask (packed)")?;
                    }
                    if !rows_k && std::env::var("NS_QW4_SJ_DEBUG").is_ok() {
                        let mut nl = vec![0u8; rb * 4];
                        nlive.read(0, &mut nl)?;
                        let tiles: i64 = nl.chunks(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64).sum();
                        eprintln!("[sj union: p0 {p0} t {t} union {cc} positions ({:.1}x a row's 2051), live tiles {tiles} over {rb} blocks ({:.0} a block, {:.0} keys)]",
                                  cc as f64 / 2051.0, tiles as f64 / rb as f64, 32.0 * tiles as f64 / rb as f64);
                    }
                    let half = hk * cp * hd * 2;
                    let (kc, vc) = (a.bytes(half)?, a.bytes(half)?);
                    ffi::check((k.sj_gather_union)(raw, sj.rec.ptr(), sj.rk.ptr(), sj.rv.ptr(), ring as i64, sj.sk.ptr(), sj.sv.ptr(), sj.sealed.ptr().cast(),
                                                   hk as i64, u.ptr().cast(), cbase.ptr().cast(), n as i64, cc as i64, cp as i64, kc.ptr(), vc.ptr()),
                               "sj gather (packed)")?;
                    self.time.mark(&self.gpu, "qsa sj gather");
                    if rows_k {
                        // a block a (row, KV head) over the row's own keys only
                        ffi::check((k.sparse_rows)(raw, qn.fp(), (h * hd) as i64, kc.ptr(), vc.ptr(), idx2.ptr().cast(), nsel.ptr().cast(), cap_idx as i64, att.fp(),
                                                   t as i64, h as i64, hk as i64, hd as i64, cp as i64), "sparse attention (packed rows)")?;
                        if std::env::var("NS_QW4_SJ_ROWS_CHECK").is_ok() {
                            let att2 = a.f32(t * h * hd)?;
                            ffi::check((k.sparse_attn)(raw, qn.fp(), (h * hd) as i64, kc.ptr(), vc.ptr(), idx2.ptr().cast(), nsel.ptr().cast(), cap_idx as i64,
                                                       att2.fp(), t as i64, h as i64, hk as i64, hd as i64, cp as i64), "sparse attention (check)")?;
                            let (mut x, mut y) = (vec![0u8; t * h * hd * 4], vec![0u8; t * h * hd * 4]);
                            att.read(0, &mut x)?;
                            att2.read(0, &mut y)?;
                            let f = |b: &[u8]| b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>();
                            let (x, y) = (f(&x), f(&y));
                            let (mut d2, mut r2, mut mx) = (0f64, 0f64, 0f32);
                            for (a, b) in x.iter().zip(&y) { d2 += ((a - b) as f64).powi(2); r2 += (*b as f64).powi(2); mx = mx.max((a - b).abs()); }
                            eprintln!("[sj rows check p0 {p0} t {t}: rel rms {:.2e}, max abs {:.2e}, nan {}]", (d2 / r2.max(1e-30)).sqrt(), mx, x.iter().any(|v| !v.is_finite()));
                        }
                    } else {
                    ffi::check((k.attn_masked_packed)(raw, qn.fp(), (h * hd) as i64, kc.ptr(), vc.ptr(), t as i64, h as i64, hk as i64, hd as i64, cp as i64,
                                                      p0 as i64, att.fp(), mask.ptr().cast(), mwc as i64, live.ptr().cast(), nlive.ptr().cast(), mwc as i64),
                               "sparse attention (sealed, packed)")?;
                    }
                } else if let Some(sj) = c.sj.as_ref().filter(|_| t > 16 && pdp.is_none() && h == 8 * hk && hd == 256 && sparse_mma_on()) {
                    let mw = (p0 + t).div_ceil(32);
                    let rb = t.div_ceil(16);
                    let (mask, live, nlive) = (a.bytes(t * mw * 4)?, a.bytes(rb * mw * 4)?, a.bytes(rb * 4)?);
                    ffi::check((k.qsa_mask)(raw, idx.ptr().cast(), nsel.ptr().cast(), cap_idx as i64, t as i64, mw as i64, mask.ptr().cast(), live.ptr().cast(),
                                            nlive.ptr().cast()), "sparse mask")?;
                    // the tiles any row selected decoded once into a compact half buffer (its size read back: a prompt pass is
                    // not a captured graph), the half kernel reading them through the tile map; past the arena, the
                    // kernel decoding each tile itself
                    let nt = (p0 + t).div_ceil(32);
                    let (tflag, kmap, cnt) = (a.bytes(nt * 4)?, a.bytes(nt * 4)?, a.bytes(16)?);
                    ffi::check((k.sj_tiles)(raw, idx.ptr().cast(), nsel.ptr().cast(), cap_idx as i64, t as i64, (p0 + t) as i64, tflag.ptr().cast(),
                                            kmap.ptr().cast(), cnt.ptr().cast()), "sj tiles")?;
                    let mut nb = [0u8; 4];
                    cnt.read(0, &mut nb)?;
                    let rows = (i32::from_le_bytes(nb).max(1) as usize) * 32;
                    let half = hk * rows * hd * 2;
                    match (a.bytes(half), a.bytes(half)) {
                        (Ok(kc), Ok(vc)) if !sj_inkernel() => {
                            ffi::check((k.sj_gather_tiles)(raw, sj.rec.ptr(), sj.rk.ptr(), sj.rv.ptr(), ring as i64, sj.sk.ptr(), sj.sv.ptr(), sj.sealed.ptr().cast(),
                                                           hk as i64, tflag.ptr().cast(), kmap.ptr().cast(), (p0 + t) as i64, rows as i64, kc.ptr(), vc.ptr()),
                                       "sj gather tiles")?;
                            self.time.mark(&self.gpu, "qsa sj gather");
                            ffi::check((k.attn_masked_map)(raw, qn.fp(), (h * hd) as i64, kc.ptr(), vc.ptr(), t as i64, h as i64, hk as i64, hd as i64, rows as i64,
                                                           p0 as i64, att.fp(), mask.ptr().cast(), mw as i64, live.ptr().cast(), nlive.ptr().cast(), mw as i64,
                                                           kmap.ptr().cast()), "sparse attention (sealed, compact)")?;
                        }
                        _ => {
                    ffi::check((k.attn_masked_sj)(raw, qn.fp(), (h * hd) as i64, t as i64, h as i64, hk as i64, p0 as i64, att.fp(), mask.ptr().cast(), mw as i64,
                                                  live.ptr().cast(), nlive.ptr().cast(), mw as i64, sj.rec.ptr(), sj.rk.ptr(), sj.rv.ptr(), sj.sk.ptr(),
                                                  sj.sv.ptr(), sj.sealed.ptr().cast(), ring as i64), "sparse attention (sealed, masked)")?;
                        }
                    }
                } else if let Some(sj) = &c.sj {
                    for _ in 0..reps("sparse") {
                    ffi::check((k.sparse_attn_sj)(raw, qn.fp(), (h * hd) as i64, idx.ptr().cast(), nsel.ptr().cast(), cap_idx as i64, att.fp(), t as i64, h as i64,
                                                  hk as i64, sj.rec.ptr(), sj.rk.ptr(), sj.rv.ptr(), sj.sk.ptr(), sj.sv.ptr(), sj.sealed.ptr().cast(),
                                                  ring as i64, sj.hdr_ptr(), sj.pool.as_ref().map_or(std::ptr::null_mut(), |p| p.cells.ptr()), sj.map_ptr(),
                                                  sj.pool.as_ref().map_or(std::ptr::null_mut(), |p| p.owner.ptr().cast()),
                                                  sj.pool.as_ref().map_or(std::ptr::null_mut(), |p| p.stamp.ptr().cast()),
                                                  sj.pool.as_ref().map_or(std::ptr::null_mut(), |p| p.st.ptr().cast()), sj.pool.as_ref().map_or(0, |p| p.n) as i64),
                                "sparse attention (sealed)")?;
                    }
                } else if t > 16 && pdp.is_none() && h == 8 * hk && hd == 256 && sparse_mma_on() {
                    // prompt rows: llamAmpere's way, the tensor-core flash attention over the keys each row selected
                    // (a bit mask), a block of 16 rows reading only the key tiles its rows chose
                    let mw = (p0 + t).div_ceil(32);
                    let rb = t.div_ceil(16);
                    let (mask, live, nlive) = (a.bytes(t * mw * 4)?, a.bytes(rb * mw * 4)?, a.bytes(rb * 4)?);
                    ffi::check((k.qsa_mask)(raw, idx.ptr().cast(), nsel.ptr().cast(), cap_idx as i64, t as i64, mw as i64, mask.ptr().cast(), live.ptr().cast(),
                                            nlive.ptr().cast()), "sparse mask")?;
                    ffi::check((k.attn_masked)(raw, qn.fp(), (h * hd) as i64, c.k.ptr(), c.v.ptr(), t as i64, h as i64, hk as i64, hd as i64, cap as i64,
                                               p0 as i64, att.fp(), mask.ptr().cast(), mw as i64, live.ptr().cast(), nlive.ptr().cast(), mw as i64),
                               "sparse attention (masked)")?;
                } else {
                ffi::check((k.sparse_attn)(raw, qn.fp(), (h * hd) as i64, c.k.ptr(), c.v.ptr(), idx.ptr().cast(), nsel.ptr().cast(), cap_idx as i64, att.fp(),
                                           t as i64, h as i64, hk as i64, hd as i64, cap as i64), "sparse attention")?;
                }
                self.time.mark(&self.gpu, "qsa sparse attn");
            }
        }
        if c.sj.is_some() {
            // SAFETY: att [t][h][hd].
            ffi::check(unsafe { (k.sj_rot)(raw, att.fp(), (h * hd) as i64, t as i64, h as i64) }, "sj rotate out")?;
        }
        self.time.mark(&self.gpu, "qsa attn");
        // SAFETY: att [t][h][hd], the gates in qf's rows.
        ffi::check(unsafe { (k.gate_mul)(raw, att.fp(), qf.fp(), qw as i64, t as i64, h as i64, hd as i64) }, "gate")?;
        self.mm(&m.o, att.fp(), t, out.fp())
    }

    /// NS_QW4_KV=sjk4: seal the complete groups before p0 (on the device: its position plus p0), then the rows
    /// [p0, p0 + t) into the ring
    fn sj_store(&self, sj: &Sj, kn: &DevBuf, vf: &DevBuf, t: usize, p0: usize, pp: Option<*const i64>) -> Result<()> {
        let (g, k, raw) = (&self.g, self.k, self.raw());
        let (hk, hd) = (g.heads_kv, g.head);
        let kvw = hk * hd;
        let ring = sj.rk.len / (hk * hd * 2);
        let pd = pp.unwrap_or(std::ptr::null());
        // SAFETY: the ring [hk][ring][hd] half, the records [ngmax][hk], the count; rows [t][kvw] float.
        unsafe {
            // a decode pass seals two groups at most (a prompt's backlog drains over the next passes), a prompt pass its rows' worth
            let maxg = if t <= 16 { 2 } else { t / SJ_G + 3 };
            ffi::check((k.sj_seal)(raw, sj.rk.ptr(), sj.rv.ptr(), ring as i64, sj.rec.ptr(), sj.ngmax as i64, sj.sealed.ptr().cast(), hk as i64, p0 as i64, pd,
                                   maxg as i64, sj_tail() as i64, sj.hdr_ptr(), sj.map_ptr()), "sj seal")?;
            ffi::check((k.sj_store)(raw, kn.fp(), kvw as i64, vf.fp(), kvw as i64, t as i64, hk as i64, hd as i64, ring as i64, p0 as i64, pd, sj.rk.ptr(),
                                    sj.rv.ptr(), sj.sk.ptr(), sj.sv.ptr()), "sj store")?;
        }
        Ok(())
    }

    /// NS_QW4_KV=sjk4: decode into the half scratch (c.k, c.v) the positions below n, or those the rows' selections name
    fn sj_gather(&self, sj: &Sj, c: &QsaCache, sel: Option<(&DevBuf, &DevBuf)>, cap_idx: usize, t: usize, n: usize, cap: usize) -> Result<()> {
        let (g, k, raw) = (&self.g, self.k, self.raw());
        let hk = g.heads_kv;
        let ring = sj.rk.len / (hk * g.head * 2);
        let (idx, nsel) = sel.map_or((std::ptr::null(), std::ptr::null()), |(a, b)| (a.ptr().cast::<i32>().cast_const(), b.ptr().cast::<i32>().cast_const()));
        // SAFETY: as in sj_store; the scratch [hk][cap][hd] half, the bits (cap / 32 words).
        ffi::check(unsafe { (k.sj_gather)(raw, sj.rec.ptr(), sj.rk.ptr(), sj.rv.ptr(), ring as i64, sj.sk.ptr(), sj.sv.ptr(), sj.sealed.ptr().cast(), hk as i64,
                                          idx, nsel, cap_idx as i64, t as i64, sj.bits.ptr().cast(), n as i64, cap as i64, c.k.ptr(), c.v.ptr()) }, "sj gather")
    }

    /// A layer's MoE in several calls (`f`: a long pass's chunks, a head and its tail): the next layer's staging copy
    /// started after the last of them, not the first - the one host-to-device copy engine takes it in order, and the
    /// later chunks' tables queued behind its ~350 MB held each layer's MoE ~12 ms (0.5 s of a 28K prompt)
    fn moe_chunks(&self, l: usize, f: impl FnOnce() -> Result<()>) -> Result<()> {
        self.stage_hold.store(true, std::sync::atomic::Ordering::Relaxed);
        let r = f();
        self.stage_hold.store(false, std::sync::atomic::Ordering::Relaxed);
        r?;
        if l < self.experts.host.len() {
            self.stage_layer(l + 1)?;
        }
        self.stage_after(l)
    }

    /// Once layer l's expert kernels are queued (their half's done ticket set): the layer after next staged into that
    /// half now, its copies waiting on the GPU for those kernels, so the copy engine runs on from the next layer's copies
    /// into these with no gap (it idled ~4 ms a layer of a 913-token prompt between this layer's tables and the next
    /// layer's staging; the tables are no longer on it). Not inside a pass's MoE chunks (moe_chunks: after the last).
    /// NS_QW4_STAGE_AHEAD=0: the next layer's staging alone, at its first MoE.
    fn stage_after(&self, l: usize) -> Result<()> {
        if self.stage_hold.load(std::sync::atomic::Ordering::Relaxed) || env_usize("NS_QW4_STAGE_AHEAD") == Some(0) || l >= self.experts.host.len() {
            return Ok(());
        }
        self.stage_layer(l + 1)?;
        self.stage_layer(l + 2)
    }

    /// The MoE of the mixed rows x [t][n_embd] into the streams xs (with the write weights inj)
    fn moe(&self, l: usize, ly: &Layer, x: &DevBuf, inj: &DevBuf, xs: &DevBuf, t: usize) -> Result<()> {
        let (g, k, a, ex) = (&self.g, self.k, &self.arena, &self.experts);
        let (d, kk) = (g.n_embd, g.used);
        let raw = self.raw();
        let _hg = self.half_rows(x, t, d)?;
        let logits = a.f32(t * g.experts)?;
        self.mm(&ly.router, x.fp(), t, logits.fp())?;
        let (ids, wts) = (a.bytes(t * kk * 4)?, a.f32(t * kk)?);
        // SAFETY: logits [t][E], ids and weights [t][K].
        ffi::check(unsafe { (k.route)(raw, logits.fp(), ids.ptr().cast(), wts.fp(), t as i64, g.experts as i64, kk as i64, g.norm_topk as c_int) }, "route")?;
        // a decode pass with experts on the CPU: the routing and the rows posted to the ring now (the ring thread computes
        // the CPU's share while the GPU runs the shared expert and its own)
        let ring = match (&ex.fmt, &ex.ring, &ex.pool) {
            (_, Some(r), Some(_)) if t <= MV_ROWS => {
                let seq = r.seq.load(std::sync::atomic::Ordering::Relaxed);
                // SAFETY: the layer's slot of the ring (back_sz bytes: pairs ids and weights, t rows), its posted word.
                ffi::check(unsafe { (k.ring_post)(raw, ids.ptr().cast(), wts.fp(), x.fp(), r.back.ptr().cast::<u8>().add(l * r.back_sz).cast(), (t * kk) as i64,
                                                  (t * d) as i64, r.words.ptr().cast::<u32>().add(l), r.seqw()) }, "ring post")?;
                Some(seq)
            }
            _ => None,
        };
        // the shared expert, on the aux stream beside the routed experts for a decode / verify pass (llamAmpere's
        // Q4_AUX_STREAM: both are small grids at a few rows); joined before moe_finish. NS_QW4_AUX=0: in line
        let sf = g.shared_ff;
        let (sg, su, sh, shg) = (a.f32(t * sf)?, a.f32(t * sf)?, a.f32(t * d)?, a.f32(t)?);
        let aux = t <= MV_ROWS && !self.time.on && aux_on() && matches!(ex.fmt, ExpertFmt::Quant { .. }) && ring.is_none();
        if aux {
            // SAFETY: the GPU's streams; ended below, waited for before moe_finish.
            ffi::check(unsafe { (k.aux_begin)(raw) }, "aux stream")?;
            // its products' scratch (mm's Q8_1 rows) stays taken: the routed experts' tables are made beside it (UD-IQ2_M's
            // shared expert has such products: their rows landed on the experts' pointers, an illegal address)
            a.hold(true);
        }
        match ly.sh_gu.as_ref().filter(|gu| self.fusable_rows(t, 8, &[gu])) {
            Some(gu) => {
                // up to 4 rows: gate and up in one product (the weights read once for all rows); SAFETY: y [t][2 sf], the
                // SwiGLU of each row into sg [t][sf].
                let y = a.f32(t * 2 * sf)?;
                unsafe {
                    ffi::check((k.qmv)(raw, gu.ty.code() as c_int, gu.buf.ptr(), x.fp(), y.fp(), gu.cols as i64, gu.rows as i64, t as i64), "shared gate up")?;
                    for i in 0..t {
                        ffi::check((k.swiglu)(raw, y.fp().add(i * 2 * sf), y.fp().add(i * 2 * sf + sf), sg.fp().add(i * sf), sf as i64, f32::INFINITY), "shared swiglu")?;
                    }
                }
            }
            None => {
                self.mm(&ly.sh_gate, x.fp(), t, sg.fp())?;
                self.mm(&ly.sh_up, x.fp(), t, su.fp())?;
                // SAFETY: t x sf floats each.
                ffi::check(unsafe { (k.swiglu)(raw, sg.fp(), su.fp(), sg.fp(), (t * sf) as i64, f32::INFINITY) }, "shared swiglu")?;
            }
        }
        for _ in 0..reps("shared") {
        self.mm(&ly.sh_down, sg.fp(), t, sh.fp())?;
        self.mm(&ly.sh_inp, x.fp(), t, shg.fp())?;
        }
        if aux {
            // SAFETY: back to the work stream.
            ffi::check(unsafe { (k.aux_end)(raw) }, "aux stream")?;
            a.hold(false);
        }
        self.time.mark(&self.gpu, "moe shared");
        let pairs = t * kk;
        if let ExpertFmt::Quant { .. } = ex.fmt {
            return self.moe_quant(l, x, inj, xs, t, &ids, &wts, &sh, &shg, ex.lq[l].types, ring, aux);
        }
        // the routed experts' entries: a pair each for a few rows (made on the GPU), grouped by expert for a prompt
        let (ptrs, beg, cnt, tok, slot);
        let n_entries;
        if t <= MV_ROWS {
            ptrs = a.bytes(pairs * 8)?;
            beg = a.bytes(pairs * 4)?;
            cnt = a.bytes(pairs * 4)?;
            tok = a.bytes(pairs * 4)?;
            slot = a.bytes(pairs * 4)?;
            // SAFETY: ids [pairs], the layer's table [E], the entries' arrays [pairs], the counts [E].
            ffi::check(unsafe { (k.moe_pairs)(raw, ids.ptr().cast(), ex.table[l].ptr().cast(), ptrs.ptr().cast(), beg.ptr().cast(), cnt.ptr().cast(),
                                              tok.ptr().cast(), slot.ptr().cast(), t as i64, kk as i64, ex.counts.ptr().cast::<i32>().add(l * g.experts)) }, "pairs")?;
            n_entries = pairs;
        } else {
            let mut hid = vec![0u8; pairs * 4];
            ids.read(0, &mut hid)?;
            let hid: Vec<usize> = hid.chunks(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect();
            let mut by: Vec<Vec<usize>> = vec![Vec::new(); g.experts];
            for (p, x) in hid.iter().enumerate() {
                by[*x].push(p);
            }
            // the layer's host experts from the staging's half the layer before filled on the copy lane while it computed,
            // and the next layer's copy started now (the GGUF's prompt streamer, stage_layer); a layer the staging was not
            // ahead of (the first pass's first) waits for its copy
            let stb = self.stage_buf();
            let staged = match &stb {
                Some(_) if l < ex.host.len() => {
                    if std::env::var_os("NS_QW4_STAGE_DEBUG").is_some() {
                        eprintln!("[stage] moe layer {l} rows {t}");
                    }
                    self.stage_layer(l)?;
                    let s = {
                        let pf = ex.pf.lock().unwrap();
                        if let Some(tk) = pf.ready[l % 2] {
                            self.gpu.await_ticket(tk)?;
                        }
                        pf.staged[l % 2].clone()
                    };
                    // (the next layer's copy started once this layer's tables are up: the one host-to-device copy
                    // engine takes them in order, and the tables behind ~340 MB of experts held every MoE 12 ms)
                    Some(s)
                }
                _ => None,
            };
            let mut cache = ex.cache.lock().unwrap();
            for (x, v) in by.iter().enumerate() {
                let i = l * g.experts + x;
                cache.total[i] += v.len() as u64;
                cache.score[i] += v.len() as f32 / 16.0;
                if cache.slot_of[i].is_some() {
                    cache.hits += v.len() as u64;
                } else {
                    cache.misses += v.len() as u64;
                }
            }
            // the staged experts read from their copies; the others not in VRAM in place over PCIe
            let mut addr: Vec<u64> = cache.table_host[l].clone();
            if let (Some(st), Some(sv)) = (&stb, &staged) {
                for (xx, slot) in sv {
                    if cache.slot_of[l * g.experts + xx].is_none() {
                        addr[*xx] = st.ptr() as u64 + (slot * ex.blob) as u64;
                    }
                }
            }
            if let (Some(st), None) = (&stb, &staged) {
                let mut want: Vec<usize> = (0..g.experts).filter(|x| !by[*x].is_empty() && cache.slot_of[l * g.experts + x].is_none()).collect();
                want.sort_by(|a, b| by[*b].len().cmp(&by[*a].len()));
                let after: Vec<i64> = ex.stage_done.lock().unwrap().iter().copied().collect();
                let mut last = None;
                for (i, x) in want.iter().take(ex.stage_n).enumerate() {
                    last = Some(st.copy_from_host_async(i * ex.blob, &ex.host[l], x * ex.blob, ex.blob, &after)?);
                    addr[*x] = st.ptr() as u64 + (i * ex.blob) as u64;
                }
                if let Some(tk) = last {
                    self.gpu.await_ticket(tk)?;
                }
            }
            // the silo's FP4 tensor-core products (Blackwell): the rows grouped by expert, every expert of the layer in two
            // launches, reading each blob where it is (VRAM, a staging slot or host memory)
            if let Some(s) = self.silo.filter(|s| s.fp4 && t >= self.fp4_rows) {
                let (mut blobs, mut bounds, mut rt, mut rs) = (Vec::new(), vec![0i32], Vec::with_capacity(pairs), Vec::with_capacity(pairs));
                for (x, v) in by.iter().enumerate() {
                    if v.is_empty() {
                        continue;
                    }
                    blobs.extend(addr[x].to_le_bytes());
                    for p in v {
                        rt.push((p / kk) as i32);
                        rs.push(*p as i32);
                    }
                    bounds.push(rt.len() as i32);
                }
                drop(cache);
                let n = blobs.len() / 8;
                let blobs_host: Vec<u64> = blobs.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                let mut all = blobs;
                let o_bounds = all.len();
                all.extend(bounds.iter().flat_map(|v| v.to_le_bytes()));
                let o_tok = all.len();
                all.extend(rt.iter().flat_map(|v| v.to_le_bytes()));
                let o_slot = all.len();
                all.extend(rs.iter().flat_map(|v| v.to_le_bytes()));
                let up = self.table_rows(&all)?;
                if stb.is_some() && l < ex.host.len() && !self.stage_hold.load(std::sync::atomic::Ordering::Relaxed) {
                    self.stage_layer(l + 1)?;
                }
                self.time.mark(&self.gpu, "moe entries");
                // SAFETY: arithmetic only.
                let scratch = a.bytes(unsafe { (s.fp4_scratch)(t as i64, pairs as i64, n as i64, d as i64, g.ff as i64) })?;
                let (act, eo) = (a.f32(pairs * g.ff)?, a.f32(pairs * d)?);
                let b = up.ptr().cast::<u8>();
                // SAFETY: the uploaded tables (n blob addresses, n + 1 bounds, the rows' tokens and slots), x [t][d], act [pairs][ff],
                // eo [pairs][d]; the blobs' layout from the load.
                unsafe {
                    ffi::check((s.fp4_moe_fin)(raw, b.cast(), blobs_host.as_ptr().cast(), b.add(o_bounds).cast(), b.add(o_tok).cast(), b.add(o_slot).cast(), n as i64,
                                               pairs as i64, x.fp(), t as i64, d as i64, g.ff as i64, ex.down_off, ex.scale_off, scratch.ptr(), act.fp(), eo.fp(),
                                               wts.fp(), kk as i64, xs.fp(), sh.fp(), shg.fp(), inj.fp(), g.hc as i64),
                               "experts (silo, FP4)")?;
                }
                if stb.is_some() {
                    let tk = self.gpu.ticket()?;
                    *ex.stage_done.lock().unwrap() = tk;
                    ex.pf.lock().unwrap().done[l % 2] = tk;
                    self.stage_after(l)?;
                }
                self.time.mark(&self.gpu, "moe experts");
                return Ok(());
            }
            let (mut hp, mut hb, mut hc, mut ht, mut hs) = (Vec::new(), Vec::new(), Vec::new(), Vec::with_capacity(pairs), Vec::with_capacity(pairs));
            for (x, v) in by.iter().enumerate() {
                for c in v.chunks(16) {
                    hp.extend(addr[x].to_le_bytes());
                    hb.extend((ht.len() as i32).to_le_bytes());
                    hc.extend((c.len() as i32).to_le_bytes());
                    for p in c {
                        ht.push((p / kk) as i32);
                        hs.push(*p as i32);
                    }
                }
            }
            drop(cache);
            n_entries = hb.len() / 4;
            // the five arrays in one upload (each its own copy and wait cost ~0.6 ms a layer)
            let mut all = hp;
            let (o_beg, o_cnt) = (all.len(), all.len() + hb.len());
            all.extend(hb);
            all.extend(hc);
            let o_tok = all.len();
            all.extend(ht.iter().flat_map(|v| v.to_le_bytes()));
            let o_slot = all.len();
            all.extend(hs.iter().flat_map(|v| v.to_le_bytes()));
            let up = self.table_rows(&all)?;
            if stb.is_some() && l < ex.host.len() && !self.stage_hold.load(std::sync::atomic::Ordering::Relaxed) {
                self.stage_layer(l + 1)?;
            }
            ptrs = up.view(0, o_beg)?;
            beg = up.view(o_beg, o_cnt - o_beg)?;
            cnt = up.view(o_cnt, o_tok - o_cnt)?;
            tok = up.view(o_tok, o_slot - o_tok)?;
            slot = up.view(o_slot, all.len() - o_slot)?;
        }
        self.time.mark(&self.gpu, "moe entries");
        let (act, eo) = (a.f32(pairs * g.ff)?, a.f32(pairs * d)?);
        // the CPU's experts (the ring, decode): their weighted sums for the finish once the ring thread answers
        let mut extra: *const f32 = std::ptr::null();
        let mut has: *const i32 = std::ptr::null();
        // a decode / verify pass's on the silo's integer kernels (int8 activations, dp4a: decmoe.cu; NS_QW4_DEC_SILO=0: these)
        // (and a prompt's precise rows, 65 and more under the FP4 threshold: its tail, a short prompt - the float kernels
        // below took ~11 ms a layer for 400-500 rows; 913 tokens 1.4 -> 1.1 s, 6,834 2.5 -> 2.2 s, KL 0.031 -> 0.029;
        // NS_QW4_DEC_TAIL=0: those)
        let dec = self.silo.filter(|_| (t <= MV_ROWS || (t > 64 && std::env::var("NS_QW4_DEC_TAIL").map_or(true, |v| v != "0"))) && dec_silo_on());
        // SAFETY: the entries made above; act [pairs][ff], eo [pairs][d]; the blobs' layout from the load.
        unsafe {
            if let Some(s) = dec {
                let scr = a.bytes((s.dec_scratch)(t as i64, d as i64))?;
                ffi::check((s.dec_moe)(raw, ptrs.ptr().cast(), beg.ptr().cast(), cnt.ptr().cast(), tok.ptr().cast(), slot.ptr().cast(), n_entries as i64, x.fp(),
                                       t as i64, act.fp(), eo.fp(), d as i64, g.ff as i64, ex.up_off as i64, ex.down_off as i64, ex.scale_off as i64,
                                       scr.ptr()), "experts (silo, decode)")?;
            } else {
            ffi::check((k.moe_gate_up)(raw, ptrs.ptr().cast(), beg.ptr().cast(), cnt.ptr().cast(), tok.ptr().cast(), slot.ptr().cast(), n_entries as i64, x.fp(),
                                       act.fp(), d as i64, g.ff as i64, ex.up_off as i64, ex.scale_off as i64), "experts gate/up")?;
            ffi::check((k.moe_down)(raw, ptrs.ptr().cast(), beg.ptr().cast(), cnt.ptr().cast(), slot.ptr().cast(), n_entries as i64, act.fp(), eo.fp(), d as i64,
                                    g.ff as i64, ex.down_off as i64, ex.scale_off as i64), "experts down")?;
            }
            if let (Some(_), Some(r)) = (ring, &ex.ring) {
                ffi::check((k.ring_wait)(raw, r.words.ptr().cast::<u32>().add(r.layers + l), r.words.ptr().cast::<u32>().add(2 * r.layers), r.seqw(),
                                         r.has.ptr().cast::<i32>().add(l)), "ring wait")?;
                extra = r.extra.fp().add(l * r.extra_sz / 4);
                has = r.has.ptr().cast::<i32>().add(l);
            }
            ffi::check((k.moe_finish)(raw, xs.fp(), eo.fp(), wts.fp(), sh.fp(), shg.fp(), inj.fp(), extra, has, t as i64, kk as i64, g.hc as i64, d as i64),
                       "moe finish")?;
        }
        if t > MV_ROWS && (ex.stage.is_some() || self.lent.lock().unwrap().is_some()) {
            // the staging slots are free once these kernels are done
            let tk = self.gpu.ticket()?;
            *ex.stage_done.lock().unwrap() = tk;
            ex.pf.lock().unwrap().done[l % 2] = tk;
            self.stage_after(l)?;
        }
        self.time.mark(&self.gpu, "moe experts");
        Ok(())
    }

    /// The routed experts of a prompt pass on the int8 tensor cores (AIT3_U experts, NS_QW4_AIT_GEMM not 0): the routes
    /// grouped by expert on the device into tiles of up to 64, one grouped GEMM for gate + up + SwiGLU and one for down
    /// (llamAmpere's expert prefill GEMM), the experts read where the table points (VRAM or mapped host memory).
    /// false: not taken (the CPU computes host experts, a ring, other types).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn ait_gemm(&self, l: usize, x: &DevBuf, ids: &DevBuf, t: usize, types: (GType, GType, GType), ring: Option<u32>,
                (pg, pd, beg, cnt, tok, slot): (&DevBuf, &DevBuf, &DevBuf, &DevBuf, &DevBuf, &DevBuf), yg: &DevBuf, eo: &DevBuf) -> Result<bool> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ex = &self.experts;
        if types != (GType::AIT3U, GType::AIT3U, GType::AIT3U) || ex.pool.is_some() || ring.is_some()
            || !*ON.get_or_init(|| std::env::var("NS_QW4_AIT_GEMM").map_or(true, |v| v != "0")) {
            return Ok(false);
        }
        let (k, a, g) = (self.k, &self.arena, &self.g);
        let (d, kk, ff, e) = (g.n_embd, g.used, g.ff, g.experts);
        let pairs = t * kk;
        let max_tiles = pairs / 64 + e;
        let raw = self.raw();
        let mark = a.mark();
        let (order, tiles, nt) = (a.bytes(pairs * 4)?, a.bytes(max_tiles * 8)?, a.bytes(16)?);
        // SAFETY: arithmetic only.
        let (xp, ap) = unsafe { (a.bytes((k.ait_prep_bytes)(d as i64, t as i64))?, a.bytes((k.ait_prep_bytes)(ff as i64, pairs as i64))?) };
        let code = GType::AIT3U.code() as c_int;
        // the layer's host experts from the staging (copied while the layer before computed; read in place over PCIe
        // a tile at a time they cost more than all the products), the next layer's copy started now: the routes'
        // table with the staged experts pointing at their copies
        let staging = ex.stage.as_ref().filter(|_| l < ex.host.len());
        let mut table = None;
        if let Some(st) = staging {
            self.stage_layer(l)?;
            let staged = {
                let pf = ex.pf.lock().unwrap();
                if let Some(tk) = pf.ready[l % 2] {
                    self.gpu.await_ticket(tk)?;
                }
                pf.staged[l % 2].clone()
            };
            self.stage_layer(l + 1)?;
            let c = ex.cache.lock().unwrap();
            let mut addr = c.table_host[l].clone();
            for (xx, slot) in staged {
                if c.slot_of[l * e + xx].is_none() {
                    addr[xx] = st.ptr() as u64 + (slot * ex.blob) as u64;
                }
            }
            drop(c);
            let tb = a.bytes(e * 8)?;
            tb.write(0, &addr.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            table = Some(tb);
        }
        let tptr: *const u64 = table.as_ref().map_or(ex.table[l].ptr().cast(), |b| b.ptr().cast());
        // SAFETY: the buffers above and the caller's (pairs entries each), the layer's table [E], the blobs' layout.
        unsafe {
            ffi::check((k.moe_pairs_ud)(raw, ids.ptr().cast(), tptr, pg.ptr().cast(), beg.ptr().cast(), cnt.ptr().cast(), tok.ptr().cast(),
                                        slot.ptr().cast(), t as i64, kk as i64, ex.counts.ptr().cast::<i32>().add(l * e), std::ptr::null_mut(), 0,
                                        pd.ptr(), ex.lq[l].down_off as i64), "pairs")?;
            ffi::check((k.ait_moe_tiles)(raw, ids.ptr().cast(), pairs as i64, e as i64, order.ptr().cast(), tiles.ptr().cast(), nt.ptr().cast(), max_tiles as i64),
                       "expert tiles")?;
            ffi::check((k.ait_prep)(raw, x.fp(), t as i64, d as i64, xp.ptr()), "experts prep")?;
            let r = (k.ait_moe_gemm)(raw, code, 1, pg.ptr(), ex.lq[l].up_off as i64, order.ptr().cast(), tiles.ptr().cast(), nt.ptr().cast(), max_tiles as i64,
                                     kk as i64, xp.ptr(), t as i64, yg.fp(), d as i64, ff as i64);
            if r == 1 {
                a.rewind(mark);
                return Ok(false);
            }
            ffi::check(r, "experts gate+up (grouped)")?;
            ffi::check((k.ait_prep)(raw, yg.fp(), pairs as i64, ff as i64, ap.ptr()), "experts prep act")?;
            ffi::check((k.ait_moe_gemm)(raw, code, 0, pd.ptr(), 0, order.ptr().cast(), tiles.ptr().cast(), nt.ptr().cast(), max_tiles as i64, 0,
                                        ap.ptr(), pairs as i64, eo.fp(), ff as i64, d as i64), "experts down (grouped)")?;
        }
        if staging.is_some() {
            // the half is free for the layer after next once these kernels are done
            ex.pf.lock().unwrap().done[l % 2] = self.gpu.ticket()?;
        }
        a.rewind(mark);
        Ok(true)
    }

    /// A GGUF's experts (k-quant / i-quant matrices in each blob): a pair an entry, made on the GPU, through nemotronh's
    /// products on Q8_1 rows - gate and up from x's rows, SwiGLU, down from the activations' rows
    #[allow(clippy::too_many_arguments)]
    /// The routed experts of a decode or verify pass on the int8 tensor cores, when the layer's experts are AIT3_U
    /// (llamAmpere's ATX files) and NS_QW4_AIT_MMA is not 0: x [t][d] -> eo [pairs][d] through yg [pairs][ff]. The
    /// pair tables as moe_quant builds them (gate and down addresses, token and slot rows). false: not taken.
    #[allow(clippy::too_many_arguments)]
    fn ait_moe(&self, types: (GType, GType, GType), x: &DevBuf, t: usize, pg: &DevBuf, pd: &DevBuf, tok: &DevBuf, slot: &DevBuf, up_off: usize, yg: &DevBuf,
               eo: &DevBuf, pairs: usize) -> Result<bool> {
        if types != (GType::AIT3U, GType::AIT3U, GType::AIT3U) || pairs > 64 || !ait_mma_on() {
            return Ok(false);
        }
        let (k, a, g) = (self.k, &self.arena, &self.g);
        let (d, ff) = (g.n_embd, g.ff);
        let raw = self.raw();
        let mark = a.mark();
        // SAFETY: arithmetic only; then x and the gate/up output to int8 a 256, and the two tensor-core launches over
        // the pair tables (gate / down addresses, rows) and buffers sized for `pairs` routes.
        let (xp, ap) = unsafe { (a.bytes((k.ait_prep_bytes)(d as i64, t as i64))?, a.bytes((k.ait_prep_bytes)(ff as i64, pairs as i64))?) };
        let code = GType::AIT3U.code() as c_int;
        for _ in 0..reps("moex") { unsafe {
            self.time.mark(&self.gpu, "moe x pairs");
            ffi::check((k.ait_prep)(raw, x.fp(), t as i64, d as i64, xp.ptr()), "experts prep")?;
            self.time.mark(&self.gpu, "moe x prep");
            for _ in 1..reps("moegu") { let _ = (k.ait_moe)(raw, code, 1, pg.ptr(), up_off as i64, tok.ptr().cast(), xp.ptr(), t as i64, yg.fp(), d as i64, ff as i64, pairs as i64); }
            let r = (k.ait_moe)(raw, code, 1, pg.ptr(), up_off as i64, tok.ptr().cast(), xp.ptr(), t as i64, yg.fp(), d as i64, ff as i64, pairs as i64);
            if r == 1 {
                a.rewind(mark);
                return Ok(false);
            }
            ffi::check(r, "experts gate+up")?;
            self.time.mark(&self.gpu, "moe x gate+up");
            ffi::check((k.ait_prep)(raw, yg.fp(), pairs as i64, ff as i64, ap.ptr()), "experts prep act")?;
            self.time.mark(&self.gpu, "moe x prep act");
            for _ in 0..reps("moedn") {
            ffi::check((k.ait_moe)(raw, code, 0, pd.ptr(), 0, slot.ptr().cast(), ap.ptr(), pairs as i64, eo.fp(), ff as i64, d as i64, pairs as i64), "experts down")?;
            }
            self.time.mark(&self.gpu, "moe x down");
        } }
        a.rewind(mark);
        Ok(true)
    }

    fn moe_quant(&self, l: usize, x: &DevBuf, inj: &DevBuf, xs: &DevBuf, t: usize, ids: &DevBuf, wts: &DevBuf, sh: &DevBuf, shg: &DevBuf,
                 types: (GType, GType, GType), ring: Option<u32>, aux: bool) -> Result<()> {
        let (g, k, a, ex) = (&self.g, self.k, &self.arena, &self.experts);
        let (d, kk, ff) = (g.n_embd, g.used, g.ff);
        let pairs = t * kk;
        let raw = self.raw();
        let (pg, pu, pd) = (a.bytes(pairs * 8)?, a.bytes(pairs * 8)?, a.bytes(pairs * 8)?);
        let (beg, cnt, tok, slot) = (a.bytes(pairs * 4)?, a.bytes(pairs * 4)?, a.bytes(pairs * 4)?, a.bytes(pairs * 4)?);
        // SAFETY: arithmetic only.
        let (xq, aq) = (a.bytes(unsafe { (k.q8_1_bytes)(d as i64, t as i64) })?, a.bytes(unsafe { (k.q8_1_bytes)(ff as i64, pairs as i64) })?);
        let (yg, yu, eo) = (a.f32(pairs * ff)?, a.f32(pairs * ff)?, a.f32(pairs * d)?);
        // the experts the CPU computes (a slow link): the pairs routed to experts with no VRAM slot, from the routing and
        // the rows read back; the GPU's products give 0 for them (their table entries are a blob of zeros)
        let mut cpu_work: Option<CpuShare> = None;
        if let (Some(pool), None, false) = (&ex.pool, ring, ex.split && t > MV_ROWS) {
            let mut raw_ids = vec![0u8; pairs * 4];
            ids.read(0, &mut raw_ids)?;
            let mut raw_w = vec![0u8; pairs * 4];
            wts.read(0, &mut raw_w)?;
            let c = ex.cache.lock().unwrap();
            let mut by: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = std::collections::BTreeMap::new();
            for p in 0..pairs {
                let x = i32::from_le_bytes(raw_ids[4 * p..4 * p + 4].try_into().unwrap()) as usize;
                if c.slot_of[l * g.experts + x].is_none() {
                    by.entry(x).or_default().push((p / kk, f32::from_le_bytes(raw_w[4 * p..4 * p + 4].try_into().unwrap())));
                }
            }
            drop(c);
            if !by.is_empty() {
                let mut hx = vec![0u8; t * d * 4];
                x.read(0, &mut hx)?;
                cpu_work = Some((hx, by.into_iter().collect()));
            }
            let _ = pool;
        }
        self.time.mark(&self.gpu, "moe entries");
        if t > MV_ROWS {
            if !self.ait_gemm(l, x, ids, t, types, ring, (&pg, &pd, &beg, &cnt, &tok, &slot), &yg, &eo)? {
                self.moe_grouped(l, x, ids, t, types, &eo)?;
            } else if {
                static AIT_GEMM_CHECK: OnceLock<bool> = OnceLock::new();
                *AIT_GEMM_CHECK.get_or_init(|| std::env::var("NS_QW4_AIT_GEMM_CHECK").is_ok_and(|v| v == "1"))
            } {
                // a check: the grouped GEMM's rows against the half-precision cuBLAS path's (relative RMS, worst row)
                let alt = a.f32(pairs * d)?;
                self.moe_grouped(l, x, ids, t, types, &alt)?;
                let rd = |b: &DevBuf| -> Result<Vec<f32>> {
                    let mut r = vec![0u8; pairs * d * 4];
                    b.read(0, &mut r)?;
                    Ok(r.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
                };
                let (u, v) = (rd(&eo)?, rd(&alt)?);
                let (mut num, mut den, mut worst) = (0f64, 0f64, 0f64);
                for p in 0..pairs {
                    let (mut n1, mut d1) = (0f64, 0f64);
                    for c in 0..d {
                        let (x1, y1) = (u[p * d + c] as f64, v[p * d + c] as f64);
                        n1 += (x1 - y1) * (x1 - y1);
                        d1 += y1 * y1;
                    }
                    num += n1;
                    den += d1;
                    if d1 > 0.0 {
                        worst = worst.max((n1 / d1).sqrt());
                    }
                }
                eprintln!("[grouped gemm check: layer {l}: {pairs} pairs, relative RMS {:.3e}, worst row {:.3e}]", (num / den.max(1e-30)).sqrt(), worst);
            }
        } else {
        // SAFETY: the arrays sized above; the layer's table [E]; the blobs' layout from the load.
        unsafe {
            ffi::check((k.moe_pairs_ud)(raw, ids.ptr().cast(), ex.table[l].ptr().cast(), pg.ptr().cast(), beg.ptr().cast(), cnt.ptr().cast(), tok.ptr().cast(),
                                        slot.ptr().cast(), t as i64, kk as i64, ex.counts.ptr().cast::<i32>().add(l * g.experts), pu.ptr(), ex.lq[l].up_off as i64,
                                        pd.ptr(), ex.lq[l].down_off as i64), "pairs")?;
            if self.ait_moe(types, x, t, &pg, &pd, &tok, &slot, ex.lq[l].up_off, &yg, &eo, pairs)? {
                // done on the tensor cores (llamAmpere's fused gate + up + SwiGLU, then down)
            } else {
            ffi::check((k.quantize_for)(raw, types.0.code() as c_int, x.fp(), t as i64, d as i64, xq.ptr()), "quantize")?;
            if types.0 == types.1 && !types.0.rotated() {
                ffi::check((k.mmvq_ptrs_swiglu)(raw, types.0.code() as c_int, pg.ptr(), pu.ptr(), tok.ptr().cast(), xq.ptr(), yg.fp(), d as i64, ff as i64, pairs as i64), "experts gate+up+swiglu")?;
            } else {
                ffi::check((k.mmvq_ptrs)(raw, types.0.code() as c_int, pg.ptr(), tok.ptr().cast(), xq.ptr(), yg.fp(), d as i64, ff as i64, pairs as i64), "experts gate")?;
                ffi::check((k.mmvq_ptrs)(raw, types.1.code() as c_int, pu.ptr(), tok.ptr().cast(), xq.ptr(), yu.fp(), d as i64, ff as i64, pairs as i64), "experts up")?;
                ffi::check((k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (pairs * ff) as i64, f32::INFINITY), "experts swiglu")?;
            }
            ffi::check((k.quantize_for)(raw, types.2.code() as c_int, yg.fp(), pairs as i64, ff as i64, aq.ptr()), "quantize act")?;
            ffi::check((k.mmvq_ptrs)(raw, types.2.code() as c_int, pd.ptr(), slot.ptr().cast(), aq.ptr(), eo.fp(), ff as i64, d as i64, pairs as i64), "experts down")?;
            }
        }
        }
        // NS_QW4_CPU_CHECK=1 (a check, the GPU computing every expert): the CPU's products for every pair against the GPU's
        static CPU_CHECK: OnceLock<bool> = OnceLock::new();
        if ex.pool.is_none() && *CPU_CHECK.get_or_init(|| std::env::var("NS_QW4_CPU_CHECK").is_ok_and(|v| v == "1")) {
            let rd = |b: &DevBuf, n: usize| -> Result<Vec<f32>> {
                let mut r = vec![0u8; n * 4];
                b.read(0, &mut r)?;
                Ok(r.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
            };
            let (hi, hw, hx, he) = (rd(ids, pairs)?, rd(wts, pairs)?, rd(x, t * d)?, rd(&eo, pairs * d)?);
            let hi: Vec<usize> = hi.iter().map(|v| v.to_bits() as usize).collect();
            let host = ex.host[l].as_slice();
            let pool = cpu::Pool::new(8);
            let (mut worst, mut big) = (0f32, 0f32);
            for p in 0..pairs {
                let w = [cpu::Work { blob: &host[hi[p] * ex.blob..(hi[p] + 1) * ex.blob], pairs: vec![(p / kk, 1.0)] }];
                let mut part = vec![0f32; t * d];
                cpu::experts(&pool, &w, &hx, &mut part, d, ff, cpu::Fmt::Gguf(types.0, types.1, types.2), ex.lq[l].up_off, ex.lq[l].down_off);
                let t0 = p / kk;
                for c in 0..d {
                    worst = worst.max((part[t0 * d + c] - he[p * d + c]).abs());
                    big = big.max(he[p * d + c].abs());
                }
            }
            let _ = hw;
            eprintln!("[cpu check: layer {l}: {pairs} pairs, largest difference {worst:.3e} of outputs up to {big:.3e}]");
        }
        // the ring (decode): one GPU thread waits for the ring thread's answer; the finish reads its sums in place when
        // there are any
        let mut extra: *const f32 = std::ptr::null();
        let mut has: *const i32 = std::ptr::null();
        if let (Some(seq), Some(r)) = (ring, &ex.ring) {
            // SAFETY: the layer's done word, the abort word, its has; its extra slot [t][d].
            unsafe {
                let _ = seq;
                ffi::check((k.ring_wait)(raw, r.words.ptr().cast::<u32>().add(r.layers + l), r.words.ptr().cast::<u32>().add(2 * r.layers), r.seqw(),
                                         r.has.ptr().cast::<i32>().add(l)), "ring wait")?;
                extra = r.extra.fp().add(l * r.extra_sz / 4);
                has = r.has.ptr().cast::<i32>().add(l);
            }
        }
        // the CPU's share (no ring: a prompt pass), its weighted sums uploaded for the finish
        if let (Some((hx, by)), Some(pool)) = (&cpu_work, &ex.pool) {
            let xf: Vec<f32> = hx.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let host = ex.host[l].as_slice();
            let work: Vec<cpu::Work> = by.iter().map(|(x, ps)| cpu::Work { blob: &host[x * ex.blob..(x + 1) * ex.blob], pairs: ps.clone() }).collect();
            let mut part = vec![0f32; t * d];
            cpu::experts(pool, &work, &xf, &mut part, d, ff, cpu::Fmt::Gguf(types.0, types.1, types.2), ex.lq[l].up_off, ex.lq[l].down_off);
            self.time.mark(&self.gpu, "moe cpu");
            let eb = a.f32(t * d)?;
            eb.write(0, &part.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            extra = eb.fp();
        }
        // SAFETY: the buffers above; extra null or [t][d]; the shared expert's rows waited for when they ran on the aux stream.
        unsafe {
            if aux {
                ffi::check((k.aux_wait)(raw), "aux stream")?;
            }
            ffi::check((k.moe_finish)(raw, xs.fp(), eo.fp(), wts.fp(), sh.fp(), shg.fp(), inj.fp(), extra, has, t as i64, kk as i64, g.hc as i64, d as i64), "moe finish")?;
        }
        self.time.mark(&self.gpu, "moe experts");
        Ok(())
    }

    /// A prompt pass's GPU experts (a GGUF's), grouped: an expert with GROUP rows or more expanded to half once and its
    /// rows through cuBLAS (gate and up, SwiGLU, down); the other pairs one entry each through the decode products. The
    /// rows of eo [pairs][d] the CPU computes (no VRAM slot, a slow link) stay 0
    /// A GGUF's prompt staging: layer `l`'s host experts (the best scored first, as many as half the staging holds) copied
    /// into half l % 2 on the copy lane, after the expert kernels that last read that half - unless it holds them already.
    /// Runs of neighbouring experts go as one copy.
    fn stage_layer(&self, l: usize) -> Result<()> {
        let ex = &self.experts;
        let Some(st) = self.stage_buf() else { return Ok(()) };
        let (layers, ne) = (ex.host.len(), self.g.experts);
        let l = l % layers;
        let (h, half) = (l % 2, ex.stage_n / 2);
        let mut pf = ex.pf.lock().unwrap();
        if pf.layer[h] == Some(l) {
            return Ok(());
        }
        let want: Vec<usize> = {
            let c = ex.cache.lock().unwrap();
            let mut w: Vec<usize> = (0..ne).filter(|x| c.slot_of[l * ne + x].is_none()).collect();
            w.sort_by(|a, b| c.score[l * ne + b].total_cmp(&c.score[l * ne + a]));
            w.truncate(half);
            w.sort_unstable();
            w
        };
        let after: Vec<i64> = pf.done[h].iter().copied().collect();
        let (mut staged, mut last) = (Vec::with_capacity(want.len()), None);
        let mut i = 0;
        while i < want.len() {
            let mut j = i + 1;
            while j < want.len() && want[j] == want[j - 1] + 1 {
                j += 1;
            }
            last = Some(st.copy_from_host_async((h * half + i) * ex.blob, &ex.host[l], want[i] * ex.blob, (j - i) * ex.blob, &after)?);
            staged.extend((i..j).map(|k| (want[k], h * half + k)));
            i = j;
        }
        if std::env::var_os("NS_QW4_STAGE_DEBUG").is_some() {
            eprintln!("[stage] layer {l} half {h}: {} experts in {} copies after {:?}, ready {:?}", want.len(), staged.len(), after, last);
        }
        pf.layer[h] = Some(l);
        pf.staged[h] = staged;
        pf.ready[h] = last;
        Ok(())
    }

    fn moe_grouped(&self, l: usize, x: &DevBuf, ids: &DevBuf, t: usize, types: (GType, GType, GType), eo: &DevBuf) -> Result<()> {
        const GROUP: usize = 8;
        let (g, k, a, ex) = (&self.g, self.k, &self.arena, &self.experts);
        let (d, kk, ff) = (g.n_embd, g.used, g.ff);
        let pairs = t * kk;
        let raw = self.raw();
        let mut rid = vec![0u8; pairs * 4];
        ids.read(0, &mut rid)?;
        let mut by: Vec<Vec<usize>> = vec![Vec::new(); g.experts];
        for p in 0..pairs {
            by[i32::from_le_bytes(rid[4 * p..4 * p + 4].try_into().unwrap()) as usize].push(p);
        }
        let mut c = ex.cache.lock().unwrap();
        let mut on_gpu = vec![false; g.experts];
        let mut active = Vec::with_capacity(g.experts);
        for (xx, v) in by.iter().enumerate() {
            let i = l * g.experts + xx;
            c.total[i] += v.len() as u64;
            c.score[i] += v.len() as f32 / 16.0;
            let resident = c.slot_of[i].is_some();
            if resident {
                c.hits += v.len() as u64;
            } else {
                c.misses += v.len() as u64;
            }
            if v.is_empty() || (!resident && ex.pool.is_some() && !ex.split) {
                continue;
            }
            on_gpu[xx] = resident;
            active.push(xx);
        }
        let mut addr = c.table_host[l].clone();
        drop(c);
        // the layer's host experts from the staging (copied while the layer before computed), and the next layer's
        // copy started now on the copy lane
        let staging = ex.stage.as_ref().filter(|_| (ex.pool.is_none() || ex.split) && l < ex.host.len());
        if let Some(st) = staging {
            self.stage_layer(l)?;
            let staged = {
                let pf = ex.pf.lock().unwrap();
                if let Some(tk) = pf.ready[l % 2] {
                    self.gpu.await_ticket(tk)?;
                }
                pf.staged[l % 2].clone()
            };
            // (NS_QW4_STAGE_ORDER=late: the next layer's copy is started below, after this layer's uploads and kernels
            // are queued - where the driver runs a stream's small copies behind a copy lane's large one, WDDM, a copy
            // started here holds this layer's tables back until it is done, and nothing of it is hidden)
            if !self.stage_late {
                self.stage_layer(l + 1)?;
            }
            let c = ex.cache.lock().unwrap();
            for (xx, slot) in staged {
                if c.slot_of[l * g.experts + xx].is_none() {
                    addr[xx] = st.ptr() as u64 + (slot * ex.blob) as u64;
                    on_gpu[xx] = true;
                }
            }
        }
        // VRAM / staged experts stay at GROUP (8): below 8 rows, dequant+FP16 GEMM moves more VRAM bytes than
        // mmvq_ptrs_k. Host-resident experts crossing PCIe are 20-50x slower per byte than VRAM, so on full prompt
        // chunks (t >= GROUP_HOST_MIN_T) when the grouped silo GEMM is active, any host expert with >= 2 rows goes
        // to `big` to be read over PCIe once; shorter prompts (< 256 rows) and all verify/decode passes stay on
        // GROUP (8) so short-prompt decode bits stay bit-identical to the baseline.
        const GROUP_HOST: usize = 2;
        const GROUP_HOST_MIN_T: usize = 256;
        let group_host = if self.gguf_moe.is_some() && t >= GROUP_HOST_MIN_T { GROUP_HOST } else { GROUP };
        let (mut small, mut big): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        for xx in active {
            let thresh = if on_gpu[xx] { GROUP } else { group_host };
            if by[xx].len() >= thresh {
                big.push(xx);
            } else {
                small.extend(&by[xx]);
            }
        }
        eo.fill(0)?;
        self.time.mark(&self.gpu, "moe stage wait");
        // the few-row pairs: an entry each
        if !small.is_empty() {
            let n = small.len();
            let mut up = Vec::with_capacity(n * 32);
            for (off, _) in [(0usize, 0), (ex.lq[l].up_off, 1), (ex.lq[l].down_off, 2)] {
                for p in &small {
                    up.extend((addr[i32::from_le_bytes(rid[4 * p..4 * p + 4].try_into().unwrap()) as usize] + off as u64).to_le_bytes());
                }
            }
            let o_tok = up.len();
            up.extend(small.iter().flat_map(|p| ((p / kk) as i32).to_le_bytes()));
            let o_id = up.len();
            up.extend((0..n as i32).flat_map(|i| i.to_le_bytes()));
            let o_slot = up.len();
            up.extend(small.iter().flat_map(|p| (*p as i32).to_le_bytes()));
            let ub = a.bytes(up.len())?;
            ub.write(0, &up)?;
            // SAFETY: arithmetic only.
            let (xq, aq) = (a.bytes(unsafe { (k.q8_1_bytes)(d as i64, t as i64) })?, a.bytes(unsafe { (k.q8_1_bytes)(ff as i64, n as i64) })?);
            let (yg, yu, yd) = (a.f32(n * ff)?, a.f32(n * ff)?, a.f32(n * d)?);
            let b = ub.ptr().cast::<u8>();
            // SAFETY: the uploaded tables (three of n addresses, then token, identity and slot rows) and the buffers above.
            unsafe {
                ffi::check((k.quantize_for)(raw, types.0.code() as c_int, x.fp(), t as i64, d as i64, xq.ptr()), "quantize")?;
                if types.0 == types.1 && !types.0.rotated() {
                    ffi::check((k.mmvq_ptrs_swiglu)(raw, types.0.code() as c_int, b.cast(), b.add(n * 8).cast(), b.add(o_tok).cast(), xq.ptr(), yg.fp(), d as i64, ff as i64, n as i64), "gate+up+swiglu")?;
                } else {
                    ffi::check((k.mmvq_ptrs)(raw, types.0.code() as c_int, b.cast(), b.add(o_tok).cast(), xq.ptr(), yg.fp(), d as i64, ff as i64, n as i64), "gate")?;
                    ffi::check((k.mmvq_ptrs)(raw, types.1.code() as c_int, b.add(n * 8).cast(), b.add(o_tok).cast(), xq.ptr(), yu.fp(), d as i64, ff as i64, n as i64), "up")?;
                    ffi::check((k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (n * ff) as i64, f32::INFINITY), "swiglu")?;
                }
                ffi::check((k.quantize_for)(raw, types.2.code() as c_int, yg.fp(), n as i64, ff as i64, aq.ptr()), "quantize act")?;
                ffi::check((k.mmvq_ptrs)(raw, types.2.code() as c_int, b.add(2 * n * 8).cast(), b.add(o_id).cast(), aq.ptr(), yd.fp(), ff as i64, d as i64, n as i64), "down")?;
                ffi::check((k.scatter_rows)(raw, yd.fp(), b.add(o_slot).cast(), eo.fp(), n as i64, d as i64), "scatter")?;
            }
        }
        self.time.mark(&self.gpu, "moe small");
        // the experts with many rows, by the silo variant's op when it has one (a batch of experts a launch) and the
        // arena has the room it asks for
        let mut done = false;
        if let (Some((scratch, op)), false) = (self.gguf_moe, big.is_empty()) {
            let rows: usize = big.iter().map(|xx| by[*xx].len()).sum();
            let mut bounds: Vec<i32> = Vec::with_capacity(big.len() + 1);
            let mut up: Vec<u8> = Vec::with_capacity(rows * 8);
            let mut n0 = 0i32;
            for xx in &big {
                bounds.push(n0);
                n0 += by[*xx].len() as i32;
                up.extend(by[*xx].iter().flat_map(|p| ((p / kk) as i32).to_le_bytes()));
            }
            bounds.push(n0);
            for xx in &big {
                up.extend(by[*xx].iter().flat_map(|p| (*p as i32).to_le_bytes()));
            }
            let addrs: Vec<u64> = big.iter().map(|xx| addr[*xx]).collect();
            let room = a.len().saturating_sub(a.mark() + up.len() + 1024);
            // SAFETY: arithmetic only.
            let need = |b: usize| unsafe { scratch(t as i64, rows as i64, big.len() as i64, d as i64, ff as i64, b as i64) };
            let mut batch = big.len().min(64);
            while batch > 4 && need(batch) > room {
                batch /= 2;
            }
            if need(batch) <= room {
                let ub = a.bytes(up.len())?;
                ub.write(0, &up)?;
                let sc = a.bytes(need(batch))?;
                // SAFETY: the host tables [n] / [n + 1], the rows' tokens and slots uploaded above, x [t][d], the blobs in
                // the load's layout, eo [pairs][d], the scratch of the size the op asked for.
                let r = unsafe {
                    op(raw, types.0.code() as c_int, types.1.code() as c_int, types.2.code() as c_int, addrs.as_ptr(), bounds.as_ptr(), big.len() as i64,
                       ub.ptr().cast(), ub.ptr().cast::<u8>().add(rows * 4).cast(), x.fp(), t as i64, d as i64, ff as i64, ex.lq[l].up_off as i64,
                       ex.lq[l].down_off as i64, sc.ptr(), need(batch), eo.fp())
                };
                match r {
                    0 => done = true,
                    1 => {}
                    _ => ffi::check(r, "experts (the silo variant)")?,
                }
            }
            static SILO_TRACE: OnceLock<bool> = OnceLock::new();
            if *SILO_TRACE.get_or_init(|| std::env::var("NS_QW4_MOE_SILO_TRACE").is_ok()) {
                eprintln!("[moe silo: layer {l}: {} experts, {rows} rows, batch {batch}, room {} MiB, taken {done}]", big.len(), room >> 20);
            }
        }
        // NS_QW4_MOE_SILO_CHECK=1 (a check): the variant's rows kept, the engine's own path run over them, the two compared
        static SILO_CHECK: OnceLock<bool> = OnceLock::new();
        let check = if done && *SILO_CHECK.get_or_init(|| std::env::var("NS_QW4_MOE_SILO_CHECK").is_ok_and(|v| v == "1")) {
            let keep = DevBuf::new(&self.gpu, pairs * d * 4)?;
            keep.copy_within(0, eo, 0, pairs * d * 4)?;
            done = false;
            Some(keep)
        } else {
            None
        };
        // else: their matrices to half once, cuBLAS over the rows
        if !big.is_empty() && !done {
            let mut up: Vec<u8> = Vec::new();
            let mut at = Vec::with_capacity(big.len());
            for xx in &big {
                at.push(up.len());
                up.extend(by[*xx].iter().flat_map(|p| ((p / kk) as i32).to_le_bytes()));
                up.extend(by[*xx].iter().flat_map(|p| (*p as i32).to_le_bytes()));
            }
            let ub = a.bytes(up.len())?;
            ub.write(0, &up)?;
            let most = big.iter().map(|xx| by[*xx].len()).max().unwrap_or(0);
            let (wh, wd) = (a.bytes(2 * ff * d * 2)?, a.bytes(d * ff * 2)?);
            let (xh, y, ah, yo) = (a.bytes(most * d * 2)?, a.f32(most * 2 * ff)?, a.bytes(most * ff * 2)?, a.f32(most * d)?);
            for (i, xx) in big.iter().enumerate() {
                let n = by[*xx].len();
                let blob = addr[*xx] as usize as *const u8;
                // SAFETY: the expert's blob (VRAM or mapped host memory) in the load's layout; the rows uploaded above.
                unsafe {
                    let rows = ub.ptr().cast::<u8>().add(at[i]);
                    let slots = rows.add(n * 4);
                    ffi::check((k.gather_half)(raw, x.fp(), rows.cast(), xh.ptr(), d as i64, n as i64), "rows to half")?;
                    ffi::check((k.dequant_f16_2d)(raw, types.0.code() as c_int, blob.cast(), ff as i64, d as i64, wh.ptr()), "gate to half")?;
                    ffi::check((k.dequant_f16_2d)(raw, types.1.code() as c_int, blob.add(ex.lq[l].up_off).cast(), ff as i64, d as i64, wh.ptr().cast::<u8>().add(ff * d * 2).cast()),
                               "up to half")?;
                    ffi::check((k.gemm_f16)(raw, wh.ptr(), xh.ptr(), y.fp(), n as i64, (2 * ff) as i64, d as i64), "gate up")?;
                    ffi::check((k.swiglu_rows_half)(raw, y.fp(), ah.ptr(), n as i64, ff as i64), "swiglu")?;
                    ffi::check((k.dequant_f16_2d)(raw, types.2.code() as c_int, blob.add(ex.lq[l].down_off).cast(), d as i64, ff as i64, wd.ptr()), "down to half")?;
                    ffi::check((k.gemm_f16)(raw, wd.ptr(), ah.ptr(), yo.fp(), n as i64, d as i64, ff as i64), "down")?;
                    ffi::check((k.scatter_rows)(raw, yo.fp(), slots.cast(), eo.fp(), n as i64, d as i64), "scatter")?;
                }
            }
        }
        if let Some(keep) = check {
            let rd = |b: &DevBuf| -> Result<Vec<f32>> {
                let mut r = vec![0u8; pairs * d * 4];
                b.read(0, &mut r)?;
                Ok(r.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
            };
            let (u, v) = (rd(&keep)?, rd(eo)?);
            let (mut num, mut den, mut worst, mut bad) = (0f64, 0f64, 0f64, 0usize);
            for p in 0..pairs {
                let (mut n1, mut d1) = (0f64, 0f64);
                for c in 0..d {
                    let (x1, y1) = (u[p * d + c] as f64, v[p * d + c] as f64);
                    n1 += (x1 - y1) * (x1 - y1);
                    d1 += y1 * y1;
                    if !x1.is_finite() {
                        bad += 1;
                    }
                }
                num += n1;
                den += d1;
                if d1 > 0.0 {
                    worst = worst.max((n1 / d1).sqrt());
                }
            }
            eprintln!("[moe silo check: layer {l}: {pairs} pairs, relative RMS {:.3e}, worst row {:.3e}, {bad} not finite]", (num / den.max(1e-30)).sqrt(), worst);
        }
        if staging.is_some() {
            if self.stage_late {
                self.stage_layer(l + 1)?;
            }
            // the half is free for the layer after next once these kernels are done
            ex.pf.lock().unwrap().done[l % 2] = self.gpu.ticket()?;
        }
        Ok(())
    }

    /// The n-gram embedding into the streams xs [t][hc][d] for `tokens` read after `prev`
    /// The n-gram embedding's layer, its rows `vals` [t][n_embd] read already (pass: on the reader threads while the
    /// first layer ran), uploaded through the pinned staging
    /// `snap`: where the state before the pass and the pass's convolution rows go (a verify pass)
    /// the n-gram rows [t][n_embd] into the pinned staging (a pass's copy, or a replayed graph's, reads them there)
    fn ple_stage(&self, vals: &[f32], t: usize) {
        let d = self.g.n_embd;
        let mut st = self.stage.lock().unwrap();
        let h = &mut st.0.as_mut_slice()[self.stage_ple..self.stage_ple + t * d * 4];
        for (i, v) in vals.iter().take(t * d).enumerate() {
            h[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn ple(&self, p: &Ple, state: &DevBuf, vals: &[f32], t: usize, xs: &DevBuf, snap: Option<(&DevBuf, &DevBuf)>) -> Result<()> {
        self.ple_stage(vals, t);
        self.ple_rows(p, state, 0, t, xs, snap)
    }

    /// The n-gram layer over rows r0..r0+t of a pass whose rows are staged (ple_stage); `xs` those rows' streams (a
    /// sub-chunk's after the one before it: the convolution's rows carry over in `state`, as between passes)
    fn ple_rows(&self, p: &Ple, state: &DevBuf, r0: usize, t: usize, xs: &DevBuf, snap: Option<(&DevBuf, &DevBuf)>) -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (d, hd) = (g.n_embd, g.hc_dim());
        let emb = a.f32(t * d)?;
        {
            let st = self.stage.lock().unwrap();
            emb.copy_within(0, &st.1, self.stage_ple + r0 * d * 4, t * d * 4)?;
        }
        let (kp, kn, v, qn, gv, gvn) = (a.f32(t * hd)?, a.f32(t * hd)?, a.f32(t * d)?, a.f32(t * hd)?, a.f32(t * hd)?, a.f32(t * hd)?);
        self.mm(&p.key, emb.fp(), t, kp.fp())?;
        self.mm(&p.value, emb.fp(), t, v.fp())?;
        let lstate = (g.ple_conv - 1) * g.ple_dil;
        let old = a.f32(lstate * hd)?;
        let raw = self.raw();
        let (tt, hc, dd) = (t as i64, g.hc as i64, d as i64);
        // SAFETY: rows sized above; the state [lstate][hd].
        unsafe {
            ffi::check((k.rms_groups)(raw, kp.fp(), p.norm_key.fp(), kn.fp(), tt, hc, dd, g.eps), "ple key norm")?;
            ffi::check((k.rms_groups)(raw, xs.fp(), p.norm_query.fp(), qn.fp(), tt, hc, dd, g.eps), "ple query norm")?;
            ffi::check((k.ple_gate)(raw, kn.fp(), qn.fp(), v.fp(), gv.fp(), tt, hc, dd), "ple gate")?;
            ffi::check((k.rms_groups)(raw, gv.fp(), p.norm_conv.fp(), gvn.fp(), tt, hc, dd, g.eps), "ple conv norm")?;
            ffi::check((k.ple_conv)(raw, xs.fp(), gv.fp(), gvn.fp(), state.fp(), old.fp(), p.conv.fp(), tt, hd as i64, g.ple_conv as c_int, g.ple_dil as c_int),
                       "ple conv")?;
        }
        if let Some((o, r)) = snap {
            o.copy_within(0, &old, 0, lstate * hd * 4)?;
            r.copy_within(0, &gvn, 0, t * hd * 4)?;
        }
        Ok(())
    }

    /// The capture under way ended: its exec kept under `gkey` (updated in place if one is kept already) and launched;
    /// aborted if `ok` is false
    fn keep_graph(&self, raw: *mut c_void, gkey: (usize, usize, bool), kvb: usize, ok: bool, dbg: bool, t_cap: Instant) -> Result<()> {
        let k = self.k;
        let mut gs = self.graphs.lock().unwrap();
        // (an evicted exec is destroyed once the capture has ended - cudaGraphExecDestroy on the capturing thread
        // invalidates the capture - and before the new one is instantiated: at a large context the card has no room for
        // both. Each pass after the cache first filled failed)
        let mut evicted = 0usize;
        let i = match gs.0.iter().position(|x| x.0 == gkey) {
            Some(i) => i,
            None => {
                if gs.0.len() >= graphs_kept() * if graph_split() { 2 } else { 1 } {
                    evicted = gs.0.remove(0).1;
                }
                gs.0.push((gkey, 0, kvb));
                gs.0.len() - 1
            }
        };
        let gs = &mut gs.0;
        gs[i].2 = kvb;
        // SAFETY: the capture begun by the caller; the slot holds this key's exec (or 0); an evicted exec is ours and no
        // longer launched (the work lock; the stream orders its last launch), destroyed after the capture ends.
        unsafe {
            if !ok {
                (k.capture_abort)(raw);
            } else {
                let mut ex_ptr = gs[i].1 as *mut c_void;
                let tl = Instant::now();
                let r = (k.capture_launch_keep_drop)(raw, &mut ex_ptr, evicted as *mut c_void);
                if dbg {
                    eprintln!("[graph] loop {:.2} ms, end+update+launch {:.2} ms", (tl - t_cap).as_secs_f64() * 1e3, tl.elapsed().as_secs_f64() * 1e3);
                }
                gs[i].1 = ex_ptr as usize;
                ffi::check(r, "graph launch")?;
                return Ok(());
            }
            if evicted != 0 {
                (k.capture_drop)(raw, evicted as *mut c_void);
            }
        }
        Ok(())
    }

    /// One forward pass of `tokens` at the session's position: the last `n_out` rows' logits
    fn pass(&self, s: &mut QSession, tokens: &[u32], n_out: usize) -> Result<Vec<Vec<f32>>> {
        self.pass_x(s, tokens, n_out, false, None).map(|x| x.0)
    }

    /// A pass; with `pick` (a greedy sampler, nothing reading the logits) each output row's argmax taken on the GPU and
    /// only the token ids read back (the logits stay in VRAM: 1 MB a row less over PCIe, no host scan of 248K floats)
    /// (`draw`, with pick: each row's token drawn on the GPU - the temperature and top-p, a uniform a position from the
    /// seed - instead of its argmax; nothing reads the logits either way)
    fn pass_x(&self, s: &mut QSession, tokens: &[u32], n_out: usize, pick: bool, draw: Option<nextcuda_llm::DeviceSampling>) -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        let w = self.work.lock().unwrap();
        self.pass_locked(&w, s, tokens, n_out, pick, draw)
    }

    #[allow(clippy::too_many_arguments)]
    fn pass_locked(&self, _w: &std::sync::MutexGuard<'_, ()>, s: &mut QSession, tokens: &[u32], n_out: usize, pick: bool, draw: Option<nextcuda_llm::DeviceSampling>) -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        let t_in = Instant::now();
        let t = tokens.len();
        if t == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if t > self.chunk.max(MV_ROWS) {
            return Err(e(format!("a pass of {t} rows (at most {})", self.chunk)));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("the session's context is full ({} + {t} tokens of {})", s.pos, s.max_ctx)));
        }
        // a prompt pass past the arena of its own: in the experts' lent slots; a shorter one gives them back
        self.lend_set(t > self.base_rows)?;
        let (g, k, a) = (&self.g, self.k, &self.arena);
        if let Some(bad) = tokens.iter().find(|x| **x & PICTURE_TOKEN == 0 && **x as usize >= g.vocab) {
            return Err(e(format!("token {bad} past the vocabulary ({})", g.vocab)));
        }
        // a picture's first cell: its span from here (its cells' positions); the n-gram hashes and the history take its
        // cells as the image token
        let pictured = tokens.iter().any(|x| x & PICTURE_TOKEN != 0);
        let mapped: Vec<u32> = if pictured {
            let pics = self.pictures.lock().unwrap();
            for (j, x) in tokens.iter().enumerate() {
                if let Some((key, i)) = picture_of(*x) {
                    let p = pics.get(&key).ok_or_else(|| e(format!("picture {key:#x}: not given to the engine")))?;
                    if i >= p.nx * p.ny {
                        return Err(e(format!("picture token {i} of {}", p.nx * p.ny)));
                    }
                    if i == 0 {
                        s.spans.push(Span { start: s.pos + j, cols: p.nx, rows: p.ny });
                    }
                }
            }
            tokens.iter().map(|x| if x & PICTURE_TOKEN != 0 { self.image_token } else { *x }).collect()
        } else {
            tokens.to_vec()
        };
        let n_out = n_out.clamp(1, t);
        self.time.skip.store(t > MV_ROWS && std::env::var("NS_QW4_TIME_PROMPT").is_err(), std::sync::atomic::Ordering::Relaxed);
        a.reset();
        let rp = self.rope_rows(&s.spans, s.pos, t)?;
        let (d, hd) = (g.n_embd, g.hc_dim());
        let raw = self.raw();
        // the n-gram rows (the second layer's): read from the file on the reader threads from now, while the token rows
        // and the first layer run
        // (read already while the pass before ran: feed_until's prefetch, for this position and these rows)
        let pre = self.ple_pre.lock().unwrap().take().filter(|p| p.0 == s.pos && p.1 == t && !pictured).map(|p| p.2);
        let ple_rows = if pre.is_some() { None } else { self.hash.as_ref().map(|h| h.rows(&s.hist, &mapped)) };
        std::thread::scope(|sc| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        let mut ple_job = match pre {
            Some(v) => Some(sc.spawn(move || Ok::<Vec<f32>, String>(v))),
            None => ple_rows.map(|rows| {
                let (file, table, dim, io, rd) = (self.file, self.ple_table.as_ref().unwrap(), g.ple_dim, &self.io, self.rows_read);
                sc.spawn(move || ple::gather(file, table, &rows, dim, Some(io), rd))
            }),
        };
        // a decode pass with experts on the CPU: the ring thread, answering each layer as the GPU posts it (the pass's own
        // number, never 0; the abort word set by the guard if this pass fails part way)
        let ex = &self.experts;
        let ring_job = match (&ex.ring, &ex.pool, &ex.fmt) {
            (Some(r), Some(_), _) if t <= MV_ROWS => {
                let mut seq = r.seq.load(std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
                if seq & 0x7FFF_FFFF == 0 {
                    seq = seq.wrapping_add(1);
                }
                r.seq.store(seq, std::sync::atomic::Ordering::Relaxed);
                // SAFETY: the mapped word the ring's kernels read; the last pass's are done (its results were read back).
                unsafe { (*(r.seqw() as *const std::sync::atomic::AtomicU32)).store(seq, std::sync::atomic::Ordering::Release) };
                r.abort().store(0, std::sync::atomic::Ordering::Release);
                let g2 = &self.g;
                Some(sc.spawn(move || ring_serve(ex, g2, seq, t)))
            }
            _ => None,
        };
        let mut ring_guard = RingGuard(ring_job.as_ref().and(ex.ring.as_ref()));
        // the token rows, into every stream: the raw rows copied out of the pinned table into the staging, one copy up,
        // the kernel reading them from VRAM (in place over a PCIe x1 link it took ~1 ms a token)
        let x0 = self.token_rows(tokens)?;
        let xs = a.f32(t * hd)?;
        // SAFETY: x0 [t][d], xs [t][hc][d].
        ffi::check(unsafe { (k.repeat)(raw, x0.fp(), xs.fp(), t as i64, g.hc as i64, d as i64) }, "streams")?;
        // a verify pass (2 ..= verify_max + 1 rows, drafting or echoing): every row's state kept for a rollback
        let snapping = s.draft.is_some() && (2..=self.verify_max + 1).contains(&t);
        if let Some(ds) = s.draft.as_mut() {
            ds.of = None;
            ds.tmp_snaps.clear();
            if snapping && t - 1 > self.snap_perm {
                let mut tmp = Vec::with_capacity(s.gdn.len());
                for (st, cv) in &s.gdn {
                    tmp.push((a.bytes((t - 1) * st.len)?, a.bytes((t - 1) * cv.len)?));
                }
                ds.tmp_snaps = tmp;
            }
        }
        let p0 = s.pos;
        let (mut gi, mut qi) = (0, 0);
        // (this pass's precise tail rows, feed_until's: taken once)
        let tail = if t > MV_ROWS { self.tail_rows.swap(0, std::sync::atomic::Ordering::Relaxed) } else { 0 };
        let tm = &self.time;
        // the last adapt's copies before this pass's experts are read (on the GPU)
        if let Some(t) = self.experts.adapt_done.lock().unwrap().take() {
            self.gpu.await_ticket(t)?;
        }
        tm.mark(&self.gpu, "embed");
        // a decode or verify pass (few rows, no CPU experts, untimed): its layers recorded and launched as one CUDA
        // graph - over a thousand kernels one launch, the GPU never waiting on the host between them (llamAmpere's
        // biggest single lever: -23 tok/s with its graphs off). The n-gram rows are joined (host only) inside.
        // (a row count's first pass runs plainly: whatever a kernel allocates on first use is then in place)
        // the position on the device for a decode / verify pass (its graph then the same at every position of a bucket)
        let gsz = g.idx_group.max(1);
        let kvb = (p0 + t).next_multiple_of(kv_bucket().max(gsz)).min(s.max_ctx);
        let dense = (p0 + t) / gsz <= g.idx_budget / gsz;
        // (a session with a picture: its positions are not the cells' indices, so no device position and no graph)
        let devpos = t <= MV_ROWS && rp.is_none();
        if devpos {
            // SAFETY: the position's i64, in stream order before the pass's kernels.
            ffi::check(unsafe { (k.set_i64)(raw, self.posd.ptr().cast(), p0 as i64) }, "position")?;
        }
        let pd = devpos.then_some((&self.posd, kvb));
        // (the session's buffers by their addresses: a graph holds them)
        let sess_key = {
            let mut v: Vec<usize> = s.gdn.iter().flat_map(|x| [x.0.ptr() as usize, x.1.ptr() as usize]).collect();
            v.extend(s.qsa.iter().flat_map(|c| [c.k.ptr() as usize, c.v.ptr() as usize, c.iraw.ptr() as usize, c.ick.ptr() as usize]));
            v.push(s.ple.ptr() as usize);
            v.push(s.max_ctx);
            if let Some(ds) = &s.draft {
                v.extend(ds.active_snaps().iter().flat_map(|x| [x.0.ptr() as usize, x.1.ptr() as usize]));
                v.extend([ds.ple_old.ptr() as usize, ds.ple_rows.ptr() as usize]);
            }
            v.iter().fold(0xcbf2_9ce4_8422_2325usize, |h, x| (h ^ x).wrapping_mul(0x100_0000_01b3))
        };
        let gkey = (t, sess_key, dense);
        // (with the CPU's ring: its kernels read the pass's number from mapped memory, so a kept graph serves every pass;
        // NS_QW4_RING_GRAPH=0: none)
        let ring_ok = (ring_job.is_none() && ex.pool.is_none()) || ring_graph_on();
        let graph = self.graph_on && (!tm.on || tm.dev) && t <= MV_ROWS && ring_ok && {
            let mut gs = self.graphs.lock().unwrap();
            gs.1.contains(&t) || {
                gs.1.push(t);
                false
            }
        };
        // the graph in two at the n-gram layer (NS_QW4_GRAPH_SPLIT=0: one): the layers before it launched while the host
        // joins the n-gram reads (0.2-0.5 ms a pass the GPU sat idle for), then the rest; part A kept under its own key
        let ple_l = self.layers.iter().position(|ly| ly.ple.is_some()).filter(|l| *l > 0 && graph_split());
        let gkey_a = (t | 1 << 40, sess_key, dense);
        // a kept graph for this key: launched as it is (the n-gram rows staged first: its copy reads the staging)
        let (kept, kept_a) = if graph && self.replay && !tm.on {
            let gs = self.graphs.lock().unwrap();
            let find = |key| gs.0.iter().find(|x| x.0 == key && x.2 == kvb).map(|x| x.1).filter(|x| *x != 0);
            let a = ple_l.and_then(|_| find(gkey_a));
            match (find(gkey), ple_l) {
                (Some(b), Some(_)) if a.is_some() => (Some(b), a),
                (Some(b), None) => (Some(b), None),
                _ => (None, None),
            }
        } else {
            (None, None)
        };
        if let Some(exec) = kept {
            hprof(0, t_in);
            if let Some(ea) = kept_a {
                prof(2, 0, t_in);
                // SAFETY: part A kept for this key, its arguments the same this pass.
                ffi::check(unsafe { (k.graph_launch)(raw, ea as *mut c_void) }, "graph replay")?;
            }
            if self.layers.iter().any(|ly| ly.ple.is_some()) {
                let tj = Instant::now();
                let vals = ple_job.take().ok_or_else(|| e("no n-gram rows"))?.join().map_err(|_| e("the n-gram reader panicked"))?.map_err(e)?;
                hprof(1, tj);
                self.ple_stage(&vals, t);
            }
            if kept_a.is_none() {
                prof(2, 0, t_in);
            }
            // SAFETY: the graph kept for this key; every argument it holds is the same this pass (the position on the device).
            ffi::check(unsafe { (k.graph_launch)(raw, exec as *mut c_void) }, "graph replay")?;
        }
        let graph = graph && kept.is_none();
        if graph {
            // SAFETY: the GPU's stream, nothing queued by another thread of this pass meanwhile (the work lock).
            ffi::check(unsafe { (k.capture_begin)(raw) }, "graph capture")?;
        }
        // (timing: a stamp at the graph's start - the interval before it is the host's recording, the GPU idle)
        tm.mark(&self.gpu, "(capture gap)");
        let t_cap = Instant::now();
        let dbg = graph && std::env::var("NS_QW4_GRAPH_DEBUG").is_ok();
        let probe = |w: &str, l: usize| {
            // SAFETY: a query of the stream's state.
            let st = if dbg { unsafe { (k.capture_status)(raw) } } else { 1 };
            if st != 1 {
                eprintln!("[graph] after layer {l}'s {w}: capture status {st}");
            }
        };
        let layers_res = (|| -> Result<()> {
        if kept.is_some() {
            return Ok(());
        }
        for (l, ly) in self.layers.iter().enumerate() {
            let mark = a.mark();
            // (the last layer's int8 matrices: their room goes with its arena)
            if let Some(c) = self.i8w.lock().unwrap().take().filter(|_| std::env::var("NS_QW4_STAGE_DEBUG").is_ok()) {
                eprintln!("[i8 matrices of layer {}: {} MiB of {}, {} kept]", l.saturating_sub(1), c.2 >> 20, c.1 >> 20, c.3.len());
            }
            if graph && ple_l == Some(l) {
                // part A ends here: kept and launched; part B's capture begun
                self.keep_graph(raw, gkey_a, kvb, true, dbg, t_cap)?;
                // SAFETY: as the capture's begin above.
                ffi::check(unsafe { (k.capture_begin)(raw) }, "graph capture")?;
            }
            // a pass longer than a sub-chunk (g.chunk): the layer's parts a sub-chunk at a time, in order - each the layer
            // over its rows as a pass of them would run it (the DeltaNet's state, the caches and the n-gram convolution
            // carrying over), the staged experts of the layer kept for all of them
            if t > g.chunk {
                if let Some(p) = &ly.ple {
                    let vals = ple_job.take().ok_or_else(|| e("a second n-gram layer"))?.join().map_err(|_| e("the n-gram reader panicked"))?.map_err(e)?;
                    self.ple_stage(&vals, t);
                }
                // the FFN half's input rows of the whole pass (its hyper-connection read a sub-chunk at a time with the
                // attention half), then the MoE over blocks of NS_QW4_MOE_ROWS: an expert's rows from the whole pass in
                // one product (2,048-row sub-chunks gave each expert ~64 rows a launch)
                let (mx_all, inj_all) = (a.f32(t * d)?, a.f32(t * g.hc)?);
                let i8c = if dense_i8_on() && self.silo.is_some_and(|s| s.fp4) { Some(a.bytes(i8_cache_bytes())?) } else { None };
                *self.i8w.lock().unwrap() = i8c.as_ref().map(|b| (b.ptr() as usize, b.len, 0, Vec::new()));
                let mut r0 = 0;
                while r0 < t {
                    let n = g.chunk.min(t - r0);
                    let m2 = a.mark();
                    let xv = xs.view(r0 * hd * 4, n * hd * 4)?;
                    if let Some(p) = &ly.ple {
                        self.ple_rows(p, &s.ple, r0, n, &xv, None)?;
                        tm.mark(&self.gpu, "ple");
                    }
                    let (mixed, inj) = self.hc_read(&ly.hc_attn, &xv, n, None)?;
                    tm.mark(&self.gpu, "hc read");
                    let out = a.f32(n * d)?;
                    match &ly.mixer {
                        Mixer::Gdn(m) => {
                            self.gdn(m, &mut s.gdn[gi], &mixed, n, &out, None)?;
                            tm.mark(&self.gpu, "deltanet");
                        }
                        Mixer::Qsa(m) => {
                            let rps = if rp.is_some() { self.rope_rows(&s.spans, p0 + r0, n)? } else { None };
                            self.qsa(m, &s.qsa[qi], p0 + r0, s.max_ctx, &mixed, n, Some(&out), None, rps.as_ref())?;
                            tm.mark(&self.gpu, "qsa");
                        }
                    }
                    let inj = inj.unwrap();
                    // (the attention's write into the streams xv in the read's pass)
                    let (mixed, inj) = self.hc_read(&ly.hc_ffn, &xv, n, Some((&out, &inj)))?;
                    tm.mark(&self.gpu, "hc read");
                    mx_all.copy_within(r0 * d * 4, &mixed, 0, n * d * 4)?;
                    inj_all.copy_within(r0 * g.hc * 4, &inj.unwrap(), 0, n * g.hc * 4)?;
                    a.rewind(m2);
                    r0 += n;
                }
                let mr = moe_rows().max(g.chunk);
                let head = t - tail.min(t);
                let mut r0 = 0;
                self.moe_chunks(l, || {
                    while r0 < t {
                        let n = if r0 < head { mr.min(head - r0) } else { t - r0 };
                        let m2 = a.mark();
                        let (mv, iv, xv) = (mx_all.view(r0 * d * 4, n * d * 4)?, inj_all.view(r0 * g.hc * 4, n * g.hc * 4)?, xs.view(r0 * hd * 4, n * hd * 4)?);
                        self.moe(l, ly, &mv, &iv, &xv, n)?;
                        a.rewind(m2);
                        r0 += n;
                    }
                    Ok(())
                })?;
                match &ly.mixer {
                    Mixer::Gdn(_) => gi += 1,
                    Mixer::Qsa(_) => qi += 1,
                }
                a.rewind(mark);
                continue;
            }
            if let Some(p) = &ly.ple {
                let vals = ple_job.take().ok_or_else(|| e("a second n-gram layer"))?.join().map_err(|_| e("the n-gram reader panicked"))?.map_err(e)?;
                let snap = s.draft.as_ref().filter(|_| snapping).map(|ds| (&ds.ple_old, &ds.ple_rows));
                self.ple(p, &s.ple, &vals, t, &xs, snap)?;
                probe("ple", l);
                tm.mark(&self.gpu, "ple");
            }
            if t <= 8 && reps("hcr") > 1 { self.hc_read(&ly.hc_attn, &xs, t, None)?; }
            let (mixed, inj) = if (t <= 8 && skip("hcr")) { (a.f32(t * d)?, Some(a.f32(t * g.hc)?)) } else { self.hc_read(&ly.hc_attn, &xs, t, None)? };
            tm.mark(&self.gpu, "hc read");
            let out = a.f32(t * d)?;
            match &ly.mixer {
                Mixer::Gdn(_) if (t <= 8 && skip("gdn")) => gi += 1,
                Mixer::Qsa(_) if (t <= 8 && skip("qsa")) => qi += 1,
                Mixer::Gdn(m) => {
                    let snap = s.draft.as_ref().filter(|_| snapping).map(|ds| {
                        let sn = ds.active_snaps();
                        (&sn[gi].0, &sn[gi].1)
                    });
                    self.gdn(m, &mut s.gdn[gi], &mixed, t, &out, snap)?;
                    gi += 1;
                    probe("deltanet", l);
                    tm.mark(&self.gpu, "deltanet");
                }
                Mixer::Qsa(m) => {
                    self.qsa(m, &s.qsa[qi], p0, s.max_ctx, &mixed, t, Some(&out), pd, rp.as_ref())?;
                    qi += 1;
                    probe("qsa", l);
                    tm.mark(&self.gpu, "qsa");
                }
            }
            let inj = inj.unwrap();
            // SAFETY: xs [t][hc][d], out [t][d], inj [t][hc]. (A prompt's rows: the write in the read's pass.)
            let long = t > MV_ROWS;
            if !long && !(t <= 8 && skip("hcw")) {
            ffi::check(unsafe { (k.hc_add)(raw, xs.fp(), out.fp(), inj.fp(), t as i64, g.hc as i64, d as i64) }, "hc write")?;
            }
            probe("hc write", l);
            if t <= 8 && reps("hcr") > 1 { self.hc_read(&ly.hc_ffn, &xs, t, None)?; }
            let (mixed, inj) = if (t <= 8 && skip("hcr")) { (a.f32(t * d)?, Some(a.f32(t * g.hc)?)) } else { self.hc_read(&ly.hc_ffn, &xs, t, long.then_some((&out, &inj)))? };
            probe("hc read", l);
            tm.mark(&self.gpu, "hc read");
            if !(t <= 8 && skip("moe")) {
                let inj = inj.unwrap();
                let head = t - tail.min(t);
                if head > 0 && head < t {
                    // the precise tail's rows apart (the head on the FP4 products when it is long enough)
                    self.moe_chunks(l, || {
                        for (r0, n) in [(0, head), (head, t - head)] {
                            let (mv, iv, xv) = (mixed.view(r0 * d * 4, n * d * 4)?, inj.view(r0 * g.hc * 4, n * g.hc * 4)?, xs.view(r0 * hd * 4, n * hd * 4)?);
                            self.moe(l, ly, &mv, &iv, &xv, n)?;
                        }
                        Ok(())
                    })?;
                } else {
                    self.moe(l, ly, &mixed, &inj, &xs, t)?;
                }
            }
            probe("moe", l);
            a.rewind(mark);
        }
        Ok(())
        })();
        *self.i8w.lock().unwrap() = None;
        if graph {
            self.keep_graph(raw, gkey, kvb, layers_res.is_ok(), dbg, t_cap)?;
        }
        layers_res?;
        if std::env::var("NS_QW4_GRAPH_DEBUG").is_ok() {
            let host = t_cap.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            let _ = self.gpu.sync();
            eprintln!("[graph {graph}] t={t} host loop {host:.2} ms, then GPU drain {:.2} ms", t1.elapsed().as_secs_f64() * 1e3);
        }
        // the MTP layer behind the pass: its cache over these rows (row i: token i with the final streams before it - the
        // pending ones, then this pass's), the last row's streams pending for the next draft
        if let (Some(ds), Some(_)) = (s.draft.as_mut(), &self.mtp) {
            if t <= self.verify_max + 1 {
                ds.rows.copy_within(0, &xs, 0, t * hd * 4)?;
            }
            let mut r0 = 0;
            while r0 < t {
                // the pass's rows in one piece (NS_QW4_MTP_ROWS: fewer; 64 pieces cost 1.9 s of a 128K prompt's 66)
                // as many as the arena still holds (a row: its indexer scores, a float a group, and ~768 KiB more), at
                // least 16; a spill past the arena would allocate, and a long session leaves no VRAM for that
                let left = a.len().saturating_sub(a.mark());
                let ng = (p0 + t) / g.idx_group.max(1) + 1;
                // (measured at 198K: ~600 KiB a row before the scores; half the room left, for the MoE's and the spare)
                let fit = (left / 2 / (ng * 4 + (768 << 10))).max(16);
                let n = env_usize("NS_QW4_MTP_ROWS").unwrap_or(fit).max(1).min(fit.max(16)).min(g.chunk).min(t - r0);
                let mark = a.mark();
                let h = a.f32(n * hd)?;
                if r0 == 0 {
                    h.copy_within(0, &ds.pend, 0, hd * 4)?;
                    if n > 1 {
                        h.copy_within(hd * 4, &xs, 0, (n - 1) * hd * 4)?;
                    }
                } else {
                    h.copy_within(0, &xs, (r0 - 1) * hd * 4, n * hd * 4)?;
                }
                let rpm = self.rope_rows(&s.spans, p0 + r0, n)?;
                self.mtp_rows(ds, &tokens[r0..r0 + n], &h, p0 + r0, s.max_ctx, false, rpm.as_ref())?;
                a.rewind(mark);
                r0 += n;
            }
            ds.pend.copy_within(0, &xs, (t - 1) * hd * 4, hd * 4)?;
            tm.mark(&self.gpu, "mtp");
        }
        if let Some(ds) = s.draft.as_mut() {
            if snapping {
                ds.of = Some((p0, t));
            }
        }
        s.pos += t;
        s.last_rows = t;
        s.hist.extend_from_slice(&mapped);
        // the final mix and the head, a few rows at a time
        let last = xs.view((t - n_out) * hd * 4, n_out * hd * 4)?;
        let (mixed, _) = self.hc_read(&self.out_hc, &last, n_out, None)?;
        tm.mark(&self.gpu, "head hc");
        let mut out = Vec::with_capacity(n_out);
        let mut picks = Vec::new();
        let logits = a.f32(MV_ROWS.min(n_out) * g.vocab)?;
        let best = if pick { Some(a.bytes(MV_ROWS * 4)?) } else { None };
        let mut r = 0;
        while r < n_out {
            let m = MV_ROWS.min(n_out - r);
            // SAFETY: rows r..r+m of the mixed rows [n_out][d].
            for _ in 0..reps("head") {
            self.mm(&self.head, unsafe { mixed.fp().add(r * d) }, m, logits.fp())?;
            }
            tm.mark(&self.gpu, "head mm");
            if let Some(b) = &best {
                match draw {
                    // SAFETY: logits [m][vocab], b [m] ints; row i drawn at its position (the token it predicts follows it).
                    Some(ds) => ffi::check(unsafe { (k.sample)(raw, logits.fp(), b.ptr().cast(), m as i64, g.vocab as i64, ds.temperature, ds.top_p, ds.seed,
                                                               (p0 + t - n_out + r) as i64) }, "sample")?,
                    // SAFETY: logits [m][vocab], b [m] ints.
                    None => ffi::check(unsafe { (k.argmax)(raw, logits.fp(), m as i64, g.vocab as i64, b.ptr().cast()) }, "argmax")?,
                }
                tm.mark(&self.gpu, "head argmax");
                let mut v = vec![0u8; m * 4];
                let tr = Instant::now();
                b.read(0, &mut v)?;
                if t <= MV_ROWS {
                    hprof(2, tr);
                }
                picks.extend(v.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            } else {
                let all = logits.view(0, m * g.vocab * 4)?.to_f32()?;
                out.extend(all.chunks(g.vocab).map(|c| c.to_vec()));
            }
            r += m;
        }
        tm.mark(&self.gpu, "head");
        // the ring thread has answered every layer by now (the head read waited for the last finish)
        ring_guard.0 = None;
        if let Some(h) = ring_job {
            h.join().map_err(|_| e("the ring thread panicked"))?.map_err(|x| e(format!("the CPU's experts: {x}")))?;
        }
        let ta = Instant::now();
        self.adapt(t > MV_ROWS)?;
        if t <= MV_ROWS {
            hprof(3, ta);
            hprof(4, t_in);
        }
        tm.mark(&self.gpu, "adapt");
        tm.settle(&self.gpu);
        Ok((out, picks))
        })
    }

    /// Tokens' rows [t][n_embd]: the raw rows copied out of the pinned table into the staging, one copy up, the kernel
    /// reading them from VRAM (in place over a PCIe x1 link it took ~1 ms a token)
    fn token_rows(&self, tokens: &[u32]) -> Result<DevBuf> {
        if tokens.iter().any(|x| x & PICTURE_TOKEN != 0) {
            // the text's rows from the table (a picture's cells as token 0), then each run of a picture's cells written
            // over with the tower's rows
            let plain: Vec<u32> = tokens.iter().map(|x| if x & PICTURE_TOKEN != 0 { 0 } else { *x }).collect();
            let x0 = self.token_rows(&plain)?;
            let d = self.g.n_embd;
            let pics = self.pictures.lock().unwrap();
            let mut j = 0;
            while j < tokens.len() {
                let Some((key, i)) = picture_of(tokens[j]) else {
                    j += 1;
                    continue;
                };
                let p = pics.get(&key).ok_or_else(|| e(format!("picture {key:#x}: not given to the engine")))?;
                let mut n = 1;
                while j + n < tokens.len() && picture_of(tokens[j + n]) == Some((key, i + n)) {
                    n += 1;
                }
                if i + n > p.nx * p.ny {
                    return Err(e(format!("picture token {} of {}", i + n - 1, p.nx * p.ny)));
                }
                let rows: Vec<u8> = p.rows[i * d..(i + n) * d].iter().flat_map(|v| v.to_le_bytes()).collect();
                x0.write(j * d * 4, &rows)?;
                j += n;
            }
            return Ok(x0);
        }
        let (k, a, d, t) = (self.k, &self.arena, self.g.n_embd, tokens.len());
        let row_bytes = self.embd_ty.bytes(d as u64).ok_or_else(|| e("the embedding's row size"))? as usize;
        let rows = a.bytes(t * row_bytes)?;
        {
            let mut st = self.stage.lock().unwrap();
            let src = self._embd_host.as_slice();
            let h = st.0.as_mut_slice();
            for (i, x) in tokens.iter().enumerate() {
                let x = *x as usize;
                h[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(&src[x * row_bytes..(x + 1) * row_bytes]);
            }
            rows.copy_within(0, &st.1, 0, t * row_bytes)?;
        }
        let x0 = a.f32(t * d)?;
        // SAFETY: the staged rows in their blocks, ids 0..t, x0 [t][d].
        ffi::check(unsafe { (k.embed)(self.raw(), self.embd_ty.code() as c_int, rows.ptr(), row_bytes as i64, self.local_ids.ptr().cast(), t as i64, d as i64, x0.fp()) },
                   "token rows")?;
        Ok(x0)
    }

    /// The MTP layer over t rows at p0: tokens with the final streams h [t][hc][d] before each. Its cache gets the rows'
    /// keys and values; with `head` (one row) the rest of the layer and the head too, its streams kept for the next step
    /// (`chain`), and the drafted token
    /// NS_QW4_DRAFT_MAP=file (llamAmpere's `llama-mtp-vocab-v1` shortlist: a header `llama-mtp-vocab-v1 n_vocab count`,
    /// then the ids; for this model its built-in flash-next-65536, docs/mtp-vocab/flash_next_65536.txt): the draft head
    /// becomes those rows of the head as Q4_0 (its LLAMA_DRAFT_HEAD_Q4), built once here from the head's own products
    /// with unit rows (8 columns a product, a 32-column block at a time), and drafts map back through the ids. A
    /// curated 65,536 instead of the first 65,536 ids, and 18 bytes per 32 values instead of the head's 6.5 bits
    fn draft_map(&mut self, log: &mut dyn FnMut(String)) -> Result<()> {
        // (unset: the built-in shortlist for Qwen4's 248,320-token vocabulary - Basalt's, data/qwen4-mtp-vocab.txt: the
        // draft head reads 106K of the rows, ~1 ms a step less on the 5070; 0: the whole head)
        const BUILT_IN: &str = include_str!("../data/qwen4-mtp-vocab.txt");
        let path = std::env::var("NS_QW4_DRAFT_MAP").ok().filter(|v| !v.is_empty());
        if path.as_deref() == Some("0") || self.mtp.is_none() {
            return Ok(());
        }
        if path.is_none() && self.head.rows != 248_320 {
            return Ok(());
        }
        let t0 = Instant::now();
        let text = match &path {
            Some(p) => std::fs::read_to_string(p).map_err(|x| e(format!("NS_QW4_DRAFT_MAP {p}: {x}")))?,
            None => BUILT_IN.to_string(),
        };
        let path = path.unwrap_or_else(|| "(built in)".into());
        let mut it = text.split_ascii_whitespace();
        let (magic, nv, cnt) = (it.next(), it.next().and_then(|v| v.parse::<usize>().ok()), it.next().and_then(|v| v.parse::<usize>().ok()));
        let head = &self.head;
        let (Some("llama-mtp-vocab-v1"), Some(nv), Some(cnt)) = (magic, nv, cnt) else { return Err(e(format!("NS_QW4_DRAFT_MAP {path}: not a llama-mtp-vocab-v1 list"))) };
        let ids: Vec<u32> = it.map(|v| v.parse::<u32>()).collect::<std::result::Result<_, _>>().map_err(|_| e("NS_QW4_DRAFT_MAP: a bad id"))?;
        if nv != head.rows || ids.len() != cnt || ids.iter().any(|i| *i as usize >= nv) || head.cols % 32 != 0 {
            return Err(e(format!("NS_QW4_DRAFT_MAP {path}: {} ids of a {nv}-token vocabulary, the head has {} rows", ids.len(), head.rows)));
        }
        let (k, gpu, n, cols) = (self.k, &self.gpu, ids.len(), head.cols);
        let rb = cols / 32 * 18;
        let out = DevBuf::new(gpu, n * rb)?;
        let idb = DevBuf::new(gpu, n * 4)?;
        idb.write(0, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        // Fast path: gather only the `n` shortlisted rows of `head` in one GPU pass and quantize directly to Q4_0
        // (reads ~230 MB once vs 256 identity-row matmuls reading 138 GB; bit-exact with q4_0_cols_k).
        // SAFETY: `head.buf` holds [head.rows][cols] in `head.ty`, `idb` holds `n` validated row indices, `out` holds [n][rb].
        let direct_rc = unsafe { (k.draft_head_q4_0)(self.raw(), head.ty.code() as c_int, head.buf.ptr(), cols as i64, idb.ptr().cast(), n as i64, out.ptr()) };
        if direct_rc == 1 {
            let x = DevBuf::new(gpu, 32 * cols * 4)?;
            let y = DevBuf::new(gpu, 32 * head.rows * 4)?;
            for cb in 0..cols / 32 {
                let mut xh = vec![0f32; 32 * cols];
                for c in 0..32 {
                    xh[c * cols + cb * 32 + c] = 1.0;
                }
                x.write(0, &xh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                for j in 0..4 {
                    // SAFETY: x [32][cols] -> y [32][rows], 8 rows a product.
                    self.mm(head, unsafe { x.fp().add(8 * j * cols) }, 8, unsafe { y.fp().add(8 * j * head.rows) })?;
                }
                // SAFETY: y [32][rows], ids [n], out [n][rb].
                ffi::check(unsafe { (k.q4_0_cols)(self.raw(), y.fp(), head.rows as i64, idb.ptr().cast(), n as i64, out.ptr(), rb as i64, cb as i64) }, "draft head q4_0")?;
            }
        } else {
            ffi::check(direct_rc, "draft head q4_0")?;
        }
        self.gpu.sync()?;
        log(format!("qwen4: draft head: {n} of {nv} rows (from {path}) as Q4_0, {:.1} MiB, built in {:.2} s", (n * rb) as f64 / (1u64 << 20) as f64, t0.elapsed().as_secs_f64()));
        self.draft_head = Some(Mat { buf: out, ty: GType::Q4_0, rows: n, cols });
        self.draft_ids = Some(ids);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_rows(&self, ds: &DraftState, tokens: &[u32], h: &DevBuf, p0: usize, cap: usize, head: bool, rp: Option<&RopeRows>) -> Result<Option<(u32, f32)>> {
        let Some(m) = &self.mtp else { return Ok(None) };
        let _q = Quiet::new(&self.time, &self.gpu, if head { "mtp draft step" } else { "mtp cache rows" });
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let t = tokens.len();
        let raw = self.raw();
        // (outside any graph: the token's row comes up from the pinned table by a host copy)
        let emb = self.token_rows(tokens)?;
        if !head {
            self.mtp_body(m, ds, &emb, h, p0, cap, t, None, None, rp)?;
            return Ok(None);
        }
        let best = a.bytes(8)?;
        // a draft step: replayed from its graph, captured, or (a key's first step, or graphs off) run plainly
        let gsz = g.idx_group.max(1);
        let kvb = (p0 + t).next_multiple_of(kv_bucket().max(gsz)).min(cap);
        let dense = (p0 + t) / gsz <= g.idx_budget / gsz;
        let Some(cache) = ds.cache.as_ref() else { return Ok(None) };
        let key = (h.ptr() as usize, cache.k.ptr() as usize ^ cap.rotate_left(40), dense);
        let use_graph = rp.is_none() && self.graph_on && self.replay && !self.time.on && t == 1 && draft_graph_on();
        let (kept, capture) = if use_graph {
            let mut gs = self.draft_graphs.lock().unwrap();
            let kept = gs.0.iter().find(|x| x.0 == key && x.2 == kvb).map(|x| x.1).filter(|x| *x != 0);
            let seen = gs.1.contains(&key);
            if !seen {
                gs.1.push(key);
            }
            (kept, kept.is_none() && seen)
        } else {
            (None, false)
        };
        let pd = if use_graph {
            // SAFETY: the position's i64, in stream order before the step's kernels.
            ffi::check(unsafe { (k.set_i64)(raw, self.posd_draft.ptr().cast(), p0 as i64) }, "draft position")?;
            Some((&self.posd_draft, kvb))
        } else {
            None
        };
        if let Some(exec) = kept {
            // SAFETY: the graph kept for this key; its buffers the same (the arena laid out alike every step).
            ffi::check(unsafe { (k.graph_launch)(raw, exec as *mut c_void) }, "draft graph")?;
        } else {
            if capture {
                // SAFETY: the GPU's stream, this thread alone on it (the work lock).
                ffi::check(unsafe { (k.capture_begin)(raw) }, "draft capture")?;
            }
            let r = self.mtp_body(m, ds, &emb, h, p0, cap, t, pd, Some(&best), rp);
            if capture {
                let mut gs = self.draft_graphs.lock().unwrap();
                // SAFETY: the capture begun above.
                unsafe {
                    if r.is_err() {
                        (k.capture_abort)(raw);
                    } else {
                        let i = gs.0.iter().position(|x| x.0 == key);
                        let mut ex_ptr = i.map_or(std::ptr::null_mut(), |i| gs.0[i].1 as *mut c_void);
                        let r = (k.capture_launch_keep)(raw, &mut ex_ptr);
                        match i {
                            Some(i) => gs.0[i] = (key, ex_ptr as usize, kvb),
                            None => {
                                if gs.0.len() >= graphs_kept() {
                                    let old = gs.0.remove(0);
                                    (k.capture_drop)(raw, old.1 as *mut c_void);
                                }
                                gs.0.push((key, ex_ptr as usize, kvb));
                            }
                        }
                        ffi::check(r, "draft graph launch")?;
                    }
                }
            }
            r?;
        }
        let mut b = [0u8; 8];
        best.read(0, &mut b)?;
        let y = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let y = self.draft_ids.as_ref().map_or(y, |ids| ids[y as usize]);
        Ok(Some((y, f32::from_le_bytes([b[4], b[5], b[6], b[7]]))))
    }

    /// The MTP layer over rows: emb [t][d] (the tokens' rows), h [t][hc d] (the streams before them); with best, a draft:
    /// the last row through the draft head, its winner and probability into best (i32, f32)
    #[allow(clippy::too_many_arguments)]
    fn mtp_body(&self, m: &Mtp, ds: &DraftState, emb: &DevBuf, h: &DevBuf, p0: usize, cap: usize, t: usize, pd: Option<(&DevBuf, usize)>, best: Option<&DevBuf>,
                rp: Option<&RopeRows>)
                -> Result<()> {
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (d, hd) = (g.n_embd, g.hc_dim());
        let raw = self.raw();
        let (en, hn) = (a.f32(t * d)?, a.f32(t * hd)?);
        // SAFETY: rows sized above; the norms' weights [d] and [hc d] (one RMS over all four streams).
        unsafe {
            ffi::check((k.rms_groups)(raw, emb.fp(), m.enorm.fp(), en.fp(), t as i64, 1, d as i64, g.eps), "mtp enorm")?;
            ffi::check((k.rms_groups)(raw, h.fp(), m.hnorm.fp(), hn.fp(), t as i64, 1, hd as i64, g.eps), "mtp hnorm")?;
        }
        let (r, cat) = (a.f32(t * hd)?, a.f32(t * g.hc * 2 * d)?);
        // SAFETY: en [t][d], hn [t][hc][d] -> cat [t][hc][2 d].
        ffi::check(unsafe { (k.eh_concat)(raw, en.fp(), hn.fp(), cat.fp(), t as i64, g.hc as i64, d as i64, m.eh_swap as c_int) }, "mtp input")?;
        // (a prompt's rows in one product - mm picks the prompt kernels; 512 eight-row products of a 1,024-row chunk
        // each read the whole matrix again: 26 us a prompt token. A few rows: 8 a product, the tensor-core products'
        // most - NS_QW4_MTP_EH8=1 keeps that for every pass)
        let rows = t * g.hc;
        let eh8 = mtp_eh8_on();
        if rows > 8 && !eh8 {
            self.mm(&m.eh, cat.fp(), rows, r.fp())?;
        }
        let mut r0 = if rows > 8 && !eh8 { rows } else { 0 };
        while r0 < rows {
            let n = 8.min(rows - r0);
            // SAFETY: rows r0..r0+n of cat [rows][2 d] and r [rows][d].
            self.mm(&m.eh, unsafe { cat.fp().add(r0 * 2 * d) }, n, unsafe { r.fp().add(r0 * d) })?;
            r0 += n;
        }
        self.time.mark(&self.gpu, "m: input");
        let ly = &m.layer;
        let (mixed, inj) = self.hc_read(&ly.hc_attn, &r, t, None)?;
        self.time.mark(&self.gpu, "m: hc attn");
        let out = a.f32(t * d)?;
        let Mixer::Qsa(q) = &ly.mixer else { return Err(e("the MTP layer is not a QSA layer")) };
        // (cache rows: their keys and values only - NS_QW4_MTP_ATTEND=1 attends them anyway, a check)
        let attend = best.is_some() || mtp_attend_on();
        let cache = ds.cache.as_ref().ok_or_else(|| e("mtp cache missing"))?;
        self.qsa(q, cache, p0, cap, &mixed, t, if attend { Some(&out) } else { None }, pd, rp)?;
        self.time.mark(&self.gpu, "m: qsa");
        let Some(best) = best else { return Ok(()) };
        // SAFETY: r [t][hc][d], out [t][d], inj [t][hc].
        ffi::check(unsafe { (k.hc_add)(raw, r.fp(), out.fp(), inj.unwrap().fp(), t as i64, g.hc as i64, d as i64) }, "mtp hc write")?;
        let (mixed, inj) = self.hc_read(&ly.hc_ffn, &r, t, None)?;
        self.time.mark(&self.gpu, "m: hc ffn");
        self.mtp_moe(m, &mixed, &inj.unwrap(), &r, t)?;
        self.time.mark(&self.gpu, "m: moe");
        let last = r.view((t - 1) * hd * 4, hd * 4)?;
        ds.chain.copy_within(0, &last, 0, hd * 4)?;
        let (mixed, _) = self.hc_read(&m.head_hc, &last, 1, None)?;
        self.time.mark(&self.gpu, "m: hc head");
        let dh = self.draft_head.as_ref().unwrap_or(&self.head);
        let logits = a.f32(dh.rows)?;
        self.mm(dh, mixed.fp(), 1, logits.fp())?;
        self.time.mark(&self.gpu, "m: head");
        // SAFETY: logits [vocab] -> the winner (i32) and its probability (f32).
        ffi::check(unsafe { (k.argmax_p)(raw, logits.fp(), dh.rows as i64, best.ptr().cast()) }, "mtp argmax")?;
        self.time.mark(&self.gpu, "m: argmax");
        Ok(())
    }

    /// The MTP layer's MoE (a few rows): its router and shared expert, its experts (all in VRAM) through the decode
    /// products, into the streams xs
    fn mtp_moe(&self, m: &Mtp, x: &DevBuf, inj: &DevBuf, xs: &DevBuf, t: usize) -> Result<()> {
        let (g, k, a, ly) = (&self.g, self.k, &self.arena, &m.layer);
        let (d, kk, ff, sf) = (g.n_embd, g.used, g.ff, g.shared_ff);
        let raw = self.raw();
        let logits = a.f32(t * g.experts)?;
        self.mm(&ly.router, x.fp(), t, logits.fp())?;
        let (ids, wts) = (a.bytes(t * kk * 4)?, a.f32(t * kk)?);
        // SAFETY: logits [t][E], ids and weights [t][K].
        ffi::check(unsafe { (k.route)(raw, logits.fp(), ids.ptr().cast(), wts.fp(), t as i64, g.experts as i64, kk as i64, g.norm_topk as c_int) }, "mtp route")?;
        let (sg, su, sh, shg) = (a.f32(t * sf)?, a.f32(t * sf)?, a.f32(t * d)?, a.f32(t)?);
        self.mm(&ly.sh_gate, x.fp(), t, sg.fp())?;
        self.mm(&ly.sh_up, x.fp(), t, su.fp())?;
        // SAFETY: t x sf floats each.
        ffi::check(unsafe { (k.swiglu)(raw, sg.fp(), su.fp(), sg.fp(), (t * sf) as i64, f32::INFINITY) }, "mtp shared swiglu")?;
        for _ in 0..reps("shared") {
        self.mm(&ly.sh_down, sg.fp(), t, sh.fp())?;
        self.mm(&ly.sh_inp, x.fp(), t, shg.fp())?;
        }
        let pairs = t * kk;
        let (pg, pu, pd) = (a.bytes(pairs * 8)?, a.bytes(pairs * 8)?, a.bytes(pairs * 8)?);
        let (beg, cnt, tok, slot) = (a.bytes(pairs * 4)?, a.bytes(pairs * 4)?, a.bytes(pairs * 4)?, a.bytes(pairs * 4)?);
        // SAFETY: arithmetic only.
        let (xq, aq) = (a.bytes(unsafe { (k.q8_1_bytes)(d as i64, t as i64) })?, a.bytes(unsafe { (k.q8_1_bytes)(ff as i64, pairs as i64) })?);
        let (yg, yu, eo) = (a.f32(pairs * ff)?, a.f32(pairs * ff)?, a.f32(pairs * d)?);
        let (tg, tu, td) = m.types;
        // SAFETY: the arrays sized above; the layer's table [E] and counts [E]; the blobs' layout from the load.
        unsafe {
            ffi::check((k.moe_pairs_ud)(raw, ids.ptr().cast(), m.table.ptr().cast(), pg.ptr().cast(), beg.ptr().cast(), cnt.ptr().cast(), tok.ptr().cast(),
                                        slot.ptr().cast(), t as i64, kk as i64, m.counts.ptr().cast(), pu.ptr(), m.up_off as i64, pd.ptr(), m.down_off as i64),
                       "mtp pairs")?;
            if !self.ait_moe((tg, tu, td), x, t, &pg, &pd, &tok, &slot, m.up_off, &yg, &eo, pairs)? {
            ffi::check((k.quantize_for)(raw, tg.code() as c_int, x.fp(), t as i64, d as i64, xq.ptr()), "mtp quantize")?;
            if tg == tu && !tg.rotated() {
                ffi::check((k.mmvq_ptrs_swiglu)(raw, tg.code() as c_int, pg.ptr(), pu.ptr(), tok.ptr().cast(), xq.ptr(), yg.fp(), d as i64, ff as i64, pairs as i64), "mtp experts gate+up+swiglu")?;
            } else {
                ffi::check((k.mmvq_ptrs)(raw, tg.code() as c_int, pg.ptr(), tok.ptr().cast(), xq.ptr(), yg.fp(), d as i64, ff as i64, pairs as i64), "mtp experts gate")?;
                ffi::check((k.mmvq_ptrs)(raw, tu.code() as c_int, pu.ptr(), tok.ptr().cast(), xq.ptr(), yu.fp(), d as i64, ff as i64, pairs as i64), "mtp experts up")?;
                ffi::check((k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (pairs * ff) as i64, f32::INFINITY), "mtp experts swiglu")?;
            }
            ffi::check((k.quantize_for)(raw, td.code() as c_int, yg.fp(), pairs as i64, ff as i64, aq.ptr()), "mtp quantize act")?;
            ffi::check((k.mmvq_ptrs)(raw, td.code() as c_int, pd.ptr(), slot.ptr().cast(), aq.ptr(), eo.fp(), ff as i64, d as i64, pairs as i64), "mtp experts down")?;
            }
            ffi::check((k.moe_finish)(raw, xs.fp(), eo.fp(), wts.fp(), sh.fp(), shg.fp(), inj.fp(), std::ptr::null(), std::ptr::null(), t as i64, kk as i64,
                                      g.hc as i64, d as i64), "mtp moe finish")?;
        }
        Ok(())
    }

    /// Drafts after `tail` (sampled, not fed yet: at s.pos): the MTP layer chained `drafts` times
    fn draft(&self, s: &QSession, tail: u32, depth: usize) -> Result<Vec<u32>> {
        let Some(ds) = &s.draft else { return Ok(Vec::new()) };
        let _w = self.work.lock().unwrap();
        let n = depth.min(self.drafts).min(s.max_ctx.saturating_sub(s.pos + 1));
        let mut out = Vec::with_capacity(n);
        let mut tok = tail;
        // llamAmpere's PIPESTOP (common/spec-pipestop.h, its qwen4 defaults): after each kept draft, stop once the
        // drafter's own top-1 probability q is under NS_QW4_PIPESTOP (0.88) or the survival estimate prod(0.25 + 0.75 q)
        // under NS_QW4_PIPESTOP_SURV (0.70), at least one draft kept - a weak draft costs a draft step and a verify
        // row and seldom survives. NS_QW4_PIPESTOP=0: always n drafts
        static STOP: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
        let (thr, thr_surv) = *STOP.get_or_init(|| {
            let f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
            (f("NS_QW4_PIPESTOP", 0.88), f("NS_QW4_PIPESTOP_SURV", 0.70))
        });
        let mut surv = 1.0f32;
        for i in 0..n {
            self.arena.reset();
            let h = if i == 0 { &ds.pend } else { &ds.chain };
            let rp = self.rope_rows(&s.spans, s.pos + i, 1)?;
            let Some((y, q)) = self.mtp_rows(ds, &[tok], h, s.pos + i, s.max_ctx, true, rp.as_ref())? else { break };
            tok = y;
            out.push(y);
            let q = if q.is_finite() { q.clamp(0.0, 1.0) } else { 0.0 };
            surv *= 0.25 + 0.75 * q;
            if thr > 0.0 && (q < thr || surv < thr_surv) {
                break;
            }
        }
        self.time.mark(&self.gpu, "mtp draft");
        self.time.settle(&self.gpu);
        Ok(out)
    }

    /// Back to the first `keep` rows of the session's last pass (a verify pass): each DeltaNet's state and convolution
    /// rows from the pass's snapshots, the n-gram convolution's state remade from the one before the pass and the kept
    /// rows, the pending streams the last kept row's; the caches' later positions are written again by later passes
    fn rollback_in(&self, s: &mut QSession, keep: usize) -> Result<()> {
        let w = self.work.lock().unwrap();
        self.rollback_locked(&w, s, keep)
    }

    fn rollback_locked(&self, _w: &std::sync::MutexGuard<'_, ()>, s: &mut QSession, keep: usize) -> Result<()> {
        if keep == s.last_rows {
            return Ok(());
        }
        let g = &self.g;
        let Some(ds) = s.draft.as_mut() else {
            return Err(e(format!("keeping {keep} of a pass of {} rows (no drafting: the recurrent states keep whole passes only)", s.last_rows)));
        };
        let Some((p0, rows)) = ds.of else {
            return Err(e("qwen4: a rollback needs the last pass's snapshots (a verify pass of 2 ..= drafts + 1 rows)"));
        };
        if p0 + rows != s.pos || keep == 0 || keep >= rows {
            return Err(e(format!("qwen4: a rollback to {keep} of a pass of {rows} rows at {p0}; the session is at {}", s.pos)));
        }
        for ((st, cv), (ss, cs)) in s.gdn.iter().zip(ds.active_snaps()) {
            st.copy_within(0, ss, (keep - 1) * st.len, st.len)?;
            cv.copy_within(0, cs, (keep - 1) * cv.len, cv.len)?;
        }
        ds.tmp_snaps.clear();
        let hd = g.hc_dim();
        if g.ple_layer.is_some() {
            let lstate = (g.ple_conv - 1) * g.ple_dil;
            // SAFETY: the pass's rows [rows][hd], the state before it and the state [lstate][hd].
            ffi::check(unsafe { (self.k.ple_state)(self.raw(), ds.ple_rows.fp(), ds.ple_old.fp(), s.ple.fp(), keep as i64, hd as i64, lstate as i64) }, "ple rollback")?;
        }
        if self.mtp.is_some() {
            ds.pend.copy_within(0, &ds.rows, (keep - 1) * hd * 4, hd * 4)?;
        }
        ds.of = None;
        s.hist.truncate(s.hist.len() - (rows - keep));
        s.spans.retain(|sp| sp.start < p0 + keep);
        s.pos = p0 + keep;
        s.last_rows = keep;
        Ok(())
    }

    /// The rotary positions of t rows from cell p0 when the session holds pictures (None: none, every position its cell)
    fn rope_rows(&self, spans: &[Span], p0: usize, t: usize) -> Result<Option<RopeRows>> {
        if spans.is_empty() {
            return Ok(None);
        }
        let gs = self.g.idx_group;
        let (g0, g1) = (p0 / gs, (p0 + t) / gs);
        let ng = g1 - g0;
        let mut pos3 = vec![0i32; 3 * t];
        for j in 0..t {
            let p = rope_pos(spans, p0 + j);
            for (s, v) in p.iter().enumerate() {
                pos3[s * t + j] = *v;
            }
        }
        let mut gpos = vec![0i32; 3 * ng.max(1)];
        for gi in 0..ng {
            let p = rope_pos(spans, (g0 + gi) * gs);
            for (s, v) in p.iter().enumerate() {
                gpos[s * ng + gi] = *v;
            }
        }
        let up = |v: &[i32]| -> Result<DevBuf> {
            let b = self.arena.bytes(v.len() * 4)?;
            b.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            Ok(b)
        };
        Ok(Some(RopeRows { pos3: up(&pos3)?, gpos: up(&gpos)? }))
    }

    /// A picture (RGB8 rows, w x h) through the vision tower, kept under `key` for the prompts that name its cells:
    /// sized as llama.cpp's mtmd sizes it, smaller when the arena cannot hold its work
    pub fn add_picture_rgb(&self, key: u32, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize)> {
        let v = self.vision.as_ref().ok_or_else(|| e("this model has no vision tower (no mmproj beside it)"))?;
        if rgb.len() != w * h * 3 || w == 0 || h == 0 {
            return Err(e(format!("a {w}x{h} picture of {} bytes (RGB: {})", rgb.len(), w * h * 3)));
        }
        let kk = key & !PICTURE_TOKEN & !((1 << PICTURE_INDEX_BITS) - 1);
        if let Some(p) = self.pictures.lock().unwrap().get(&kk) {
            p.used.store(pic_tick(), std::sync::atomic::Ordering::Relaxed);
            return Ok((p.nx, p.ny));
        }
        let t0 = Instant::now();
        let tower = v.tower(&mut |l| eprintln!("{l}"))?;
        let _w = self.work.lock().unwrap();
        // the tower's work in the lent slots' arena (the prompt naming the picture follows)
        self.lend_set(true)?;
        let arena = &self.arena;
        let (mut tw, mut th) = vision::target_size(w, h);
        while tower.work_bytes((tw / vision::PATCH) * (th / vision::PATCH)) > arena.len() && tw * th > vision::MIN_TOKENS * vision::ALIGN * vision::ALIGN {
            let a = vision::ALIGN;
            (tw, th) = (((tw * 9 / 10) / a).max(1) * a, ((th * 9 / 10) / a).max(1) * a);
        }
        let pic = nextcuda_diffusion::picture::Picture { width: w as u32, height: h as u32, channels: 3, data: rgb.to_vec() };
        let sized = if (tw, th) == (w, h) { pic } else { pic.resize_bicubic(tw as u32, th as u32) };
        let f: Vec<f32> = sized.data.iter().map(|b| *b as f32).collect();
        arena.reset();
        let nsd = nextcuda_diffusion::kernels::Nsd::new(&self.gpu)?;
        let seen = tower.see(&nsd, arena, &f, th, tw);
        drop(nsd);
        arena.reset();
        let (rows, (nx, ny)) = seen?;
        if tower.out != self.g.n_embd {
            return Err(e(format!("the vision tower gives {} wide rows; the model takes {}", tower.out, self.g.n_embd)));
        }
        if nx * ny > 1 << PICTURE_INDEX_BITS {
            return Err(e(format!("a picture of {nx} x {ny} cells (at most {})", 1 << PICTURE_INDEX_BITS)));
        }
        eprintln!("qwen4 vision: a {w}x{h} picture as {tw}x{th}, {nx} x {ny} cells, in {:.2} s", t0.elapsed().as_secs_f64());
        keep_pic(&mut self.pictures.lock().unwrap(), kk, Pic { rows, nx, ny, used: pic_tick().into() });
        Ok((nx, ny))
    }

    fn feed_until(&self, s: &mut QSession, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync)) -> Result<(usize, Vec<f32>)> {
        let mut read = 0;
        let mut last = Vec::new();
        // the prompt's last NS_QW4_FP4_TAIL tokens (fp4_rows - 1) a pass of their own under the FP4 products' rows: the
        // rows the answer reads most closely not rounded to FP4 (W4A4 on every row of a 2,900-token prompt: KL 0.036 to
        // transformers; the last 511 kept: see docs/ports/qwen4.md)
        let tail = if self.silo.is_some_and(|s| s.fp4) && tokens.len() >= self.fp4_rows {
            env_usize("NS_QW4_FP4_TAIL").unwrap_or(self.fp4_rows - 1).min(self.fp4_rows - 1).min(tokens.len())
        } else {
            0
        };
        // one set of passes (NS_QW4_TAIL_PASS=1: the tail a pass of its own, as before): the last pass's MoE takes its
        // last `tail` rows on the precise experts (a pass of their own cost a whole pass more - 913 tokens 1.6 -> 0.8 s);
        // the last pass at least that long
        let own = std::env::var("NS_QW4_TAIL_PASS").is_ok_and(|v| v == "1");
        let head = tokens.len() - tail;
        // a long prompt's first pass short (NS_QW4_FIRST_PASS rows, Basalt's short first chunk): its n-gram rows are read
        // before its second layer can run, the next pass's while this one runs
        let first = if self.hash.is_some() { env_usize("NS_QW4_FIRST_PASS").unwrap_or(4096) } else { 0 };
        fn split(s: &[u32], first: usize, chunk: usize) -> Vec<&[u32]> {
            if first > 0 && first < chunk && s.len() > chunk {
                std::iter::once(&s[..first]).chain(s[first..].chunks(chunk)).collect()
            } else {
                s.chunks(chunk).collect()
            }
        }
        let mut parts: Vec<&[u32]> = if own {
            split(&tokens[..head], first, self.chunk).into_iter().chain(tokens[head..].chunks(self.chunk)).collect()
        } else {
            split(tokens, first, self.chunk)
        };
        if !own && tail > 0 && parts.len() >= 2 && parts[parts.len() - 1].len() < tail {
            let n = parts.len();
            let cut = tokens.len() - tail;
            let start = tokens.len() - parts[n - 1].len() - parts[n - 2].len();
            parts[n - 2] = &tokens[start..cut];
            parts[n - 1] = &tokens[cut..];
        }
        let last_i = parts.len().saturating_sub(1);
        // the next pass's n-gram rows read from the file on a thread while this one runs (Basalt's: a 16K pass waited
        // ~250 ms after its first layer for its own); not across a picture's cells
        let (file, table, dim, io, rd) = (self.file, self.ple_table.as_ref(), self.g.ple_dim, &self.io_next, self.rows_read);
        std::thread::scope(|sc| -> Result<()> {
            let mut next: Option<(usize, usize, std::thread::ScopedJoinHandle<'_, std::result::Result<Vec<f32>, String>>)> = None;
            for (i, c) in parts.iter().enumerate() {
                if read > 0 && stop(read) {
                    break;
                }
                if let Some((pos, n, h)) = next.take() {
                    if let Ok(Ok(v)) = h.join() {
                        *self.ple_pre.lock().unwrap() = Some((pos, n, v));
                    }
                }
                if let (Some(hash), Some(tb), Some(nc)) = (self.hash.as_ref(), table, parts.get(i + 1)) {
                    if c.iter().chain(nc.iter()).all(|x| x & PICTURE_TOKEN == 0) {
                        let keep = s.hist.len().saturating_sub(16);
                        let prev: Vec<u32> = s.hist[keep..].iter().chain(c.iter()).copied().collect();
                        let rows = hash.rows(&prev, nc);
                        next = Some((s.pos + c.len(), nc.len(), sc.spawn(move || ple::gather(file, tb, &rows, dim, Some(io), rd))));
                    }
                }
                if !own && i == last_i && tail > 0 {
                    self.tail_rows.store(tail.min(c.len()), std::sync::atomic::Ordering::Relaxed);
                }
                last = self.pass(s, c, 1)?.pop().unwrap_or_default();
                read += c.len();
            }
            Ok(())
        })?;
        self.tail_rows.store(0, std::sync::atomic::Ordering::Relaxed);
        *self.ple_pre.lock().unwrap() = None;
        Ok((read, last))
    }

    fn new_session(&self, max_ctx: usize) -> Result<QSession> {
        let g = &self.g;
        let max_ctx = max_ctx.max(g.idx_group);
        let conv_ch = 2 * g.gdn_k_heads * g.gdn_dim + g.gdn_v_heads * g.gdn_dim;
        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        let kvh = g.heads_kv * max_ctx * g.head * 2;
        let scr = if sj_on() {
            if g.head != 256 {
                return Err(e("NS_QW4_KV=sjk4: head 256 only"));
            }
            // the dense attention's half scratch: the positions it covers (the indexer's budget, a tail, a pass's rows)
            let rows = SJ_SCRATCH.min(max_ctx.next_multiple_of(32));
            let kvs = g.heads_kv * rows * g.head * 2;
            let (a, b, c) = (DevBuf::new(&self.gpu, kvs)?, DevBuf::new(&self.gpu, kvs)?, DevBuf::new(&self.gpu, (rows.div_ceil(32) * 4).max(4))?);
            a.fill(0)?;
            b.fill(0)?;
            Some((a, b, c))
        } else {
            None
        };
        let ring = sj_ring(self.g.chunk);
        let new_qsa = || -> Result<QsaCache> {
            // the indexer's raw keys: every position, or (the sealed cache) a ring of the newest - a group's compressed key
            // is made from them once it is complete, nothing else reads them
            let iraw = DevBuf::new(&self.gpu, if scr.is_some() { ring } else { max_ctx } * g.idx_dim * 4)?;
            let ick = DevBuf::new(&self.gpu, (max_ctx / g.idx_group + 1) * g.idx_dim * 2)?;
            let Some((a, b, c)) = &scr else {
                return Ok(QsaCache { k: DevBuf::new(&self.gpu, kvh)?, v: DevBuf::new(&self.gpu, kvh)?, iraw, ick, sj: None });
            };
            let ngmax = max_ctx.saturating_sub(SJ_S) / SJ_G;
            let half = |n: usize| -> Result<DevBuf> {
                let d = DevBuf::new(&self.gpu, n)?;
                d.fill(0)?;
                Ok(d)
            };
            let rlen = (ngmax * g.heads_kv * SJ_REC).max(16);
            // the records in pinned host memory (sj_host: a long session), the ring and sink stay on the card
            let (mut hdr, mut pool) = (None, None);
            let (rec, host) = if sj_host(max_ctx) || self.sj_host_plan {
                let mut hb = nextcuda_core::HostBuf::new(&self.gpu, rlen)?;
                if hb.pinned() {
                    if sj_hdr_on() {
                        hdr = Some(DevBuf::new(&self.gpu, (ngmax * g.heads_kv * SJ_HDR).max(16))?);
                        if sj_pool_cells() > 0 && sj_host(max_ctx) {
                            pool = Some(SjPool::new(&self.gpu, sj_pool_cells(), g.heads_kv, SJ_S + ngmax * SJ_G)?);
                        }
                    }
                    (hb.device_view(0, rlen)?, Some(hb))
                } else {
                    (DevBuf::new(&self.gpu, rlen)?, None)
                }
            } else {
                (DevBuf::new(&self.gpu, rlen)?, None)
            };
            let sj = Sj { rec, _host: host, rk: half(g.heads_kv * ring * g.head * 2)?,
                          rv: half(g.heads_kv * ring * g.head * 2)?, sk: half(g.heads_kv * SJ_S * g.head * 2)?, sv: half(g.heads_kv * SJ_S * g.head * 2)?,
                          sealed: half(4)?, bits: c.view(0, c.len)?, ngmax, hdr, pool };
            Ok(QsaCache { k: a.view(0, a.len)?, v: b.view(0, b.len)?, iraw, ick, sj: Some(sj) })
        };
        for l in 0..g.layers {
            if g.recurrent[l] {
                let s = DevBuf::new(&self.gpu, g.gdn_v_heads * g.gdn_dim * g.gdn_dim * 4)?;
                let c = DevBuf::new(&self.gpu, (g.gdn_conv - 1) * conv_ch * 4)?;
                s.fill(0)?;
                c.fill(0)?;
                gdn.push((s, c));
            } else {
                qsa.push(new_qsa()?);
            }
        }
        let ple = DevBuf::new(&self.gpu, ((g.ple_conv - 1) * g.ple_dil * g.hc_dim() * 4).max(4))?;
        ple.fill(0)?;
        let draft = if self.verify_max > 0 {
            let (hd, v) = (g.hc_dim(), self.verify_max + 1);
            // the drafts' cache: allocated only when the MTP layer is loaded (standalone echoes need only snapshots)
            let cache = if self.mtp.is_some() {
                Some(if scr.is_some() && sj_draft_half(max_ctx) {
                    QsaCache { k: DevBuf::new(&self.gpu, kvh)?, v: DevBuf::new(&self.gpu, kvh)?, iraw: DevBuf::new(&self.gpu, max_ctx * g.idx_dim * 4)?,
                               ick: DevBuf::new(&self.gpu, (max_ctx / g.idx_group + 1) * g.idx_dim * 2)?, sj: None }
                } else {
                    new_qsa()?
                })
            } else {
                None
            };
            let mut snaps = Vec::with_capacity(if self.snap_perm > 0 { gdn.len() } else { 0 });
            if self.snap_perm > 0 {
                for (a, b) in &gdn {
                    snaps.push((DevBuf::new(&self.gpu, self.snap_perm * a.len)?, DevBuf::new(&self.gpu, self.snap_perm * b.len)?));
                }
            }
            let pend = DevBuf::f32(&self.gpu, hd)?;
            pend.fill(0)?;
            Some(DraftState { cache, pend, chain: DevBuf::f32(&self.gpu, hd)?, rows: DevBuf::f32(&self.gpu, v * hd)?, snaps,
                              tmp_snaps: Vec::new(), ple_old: DevBuf::new(&self.gpu, ple.len)?, ple_rows: DevBuf::f32(&self.gpu, v * hd)?, of: None })
        } else {
            None
        };
        Ok(QSession { pos: 0, max_ctx, gdn, qsa, ple, hist: Vec::new(), last_rows: 0, draft, spans: Vec::new(), _scr: scr })
    }

    /// Every buffer of a session with its live bytes (a checkpoint's order)
    fn live(&self, s: &QSession, pos: usize) -> Vec<(DevBuf, usize)> {
        let g = &self.g;
        let mut v = Vec::new();
        for (a, b) in &s.gdn {
            v.push((a.view(0, a.len).unwrap(), a.len));
            v.push((b.view(0, b.len).unwrap(), b.len));
        }
        for c in &s.qsa {
            if let Some(sj) = &c.sj {
                // the sink, the ring, the records sealed by pos at most and their count
                let ng = (pos.saturating_sub(SJ_S) / SJ_G).min(sj.ngmax);
                for b in [&sj.sk, &sj.sv, &sj.rk, &sj.rv, &sj.sealed] {
                    v.push((b.view(0, b.len).unwrap(), b.len));
                }
                let n = ng * g.heads_kv * SJ_REC;
                v.push((sj.rec.view(0, n).unwrap(), n));
                v.push((c.iraw.view(0, c.iraw.len).unwrap(), c.iraw.len));
                let ngi = pos / g.idx_group;
                v.push((c.ick.view(0, ngi * g.idx_dim * 2).unwrap(), ngi * g.idx_dim * 2));
                continue;
            }
            // K and V per KV head: the first pos rows of each head's block
            for kv in [&c.k, &c.v] {
                for h in 0..g.heads_kv {
                    let row = g.head * 2;
                    v.push((kv.view(h * s.max_ctx * row, pos * row).unwrap(), pos * row));
                }
            }
            v.push((c.iraw.view(0, pos * g.idx_dim * 4).unwrap(), pos * g.idx_dim * 4));
            let ng = pos / g.idx_group;
            v.push((c.ick.view(0, ng * g.idx_dim * 2).unwrap(), ng * g.idx_dim * 2));
        }
        v.push((s.ple.view(0, s.ple.len).unwrap(), s.ple.len));
        v
    }

    /// Experts routed since the load, (to VRAM, to host memory); and the counts [layer][expert] (as of the last `adapt`)
    fn routed(&self) -> (u64, u64, Vec<u64>, u64) {
        let _ = self.adapt(true);
        let c = self.experts.cache.lock().unwrap();
        (c.hits, c.misses, c.total.clone(), c.swaps)
    }
}

impl Engine for Qwen4<'_> {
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
        self.mtp.is_some() || self.echo.is_some()
    }
    fn prefill_chunk(&self) -> usize {
        self.chunk
    }
    fn max_verify(&self) -> usize {
        self.verify_max + 1
    }
    fn max_ctx(&self) -> Option<usize> {
        Some(self.fit.min(self.g.ctx))
    }
    fn cache_fingerprint(&self) -> String {
        "qwen4exp f16-kv nsqwen4-1".into()
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(self.new_session(max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let s = sess_mut(s)?;
        for (a, b) in &s.gdn {
            a.fill(0)?;
            b.fill(0)?;
        }
        s.ple.fill(0)?;
        for c in &s.qsa {
            if let Some(sj) = &c.sj {
                sj.sealed.fill(0)?;
            }
        }
        s.pos = 0;
        s.last_rows = 0;
        s.hist.clear();
        s.spans.clear();
        if let Some(ds) = s.draft.as_mut() {
            if let Some(sj) = ds.cache.as_ref().and_then(|c| c.sj.as_ref()) {
                sj.sealed.fill(0)?;
            }
            ds.pend.fill(0)?;
            ds.of = None;
        }
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let ck = self.save(src)?;
        self.restore(dst, &ck)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], _tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(sess_mut(s)?, tokens, &|_| false)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), _tap: Tap) -> Result<(usize, Vec<f32>)> {
        Qwen4::feed_until(self, sess_mut(s)?, tokens, stop)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], _tap: Tap) -> Result<Vec<f32>> {
        Ok(self.pass(sess_mut(s)?, tokens, 1)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, _tap: Tap) -> Result<Vec<Vec<f32>>> {
        // NS_QW4_ROWS=N (a check): the rows in passes of at most N (1: the decode path's products for every row)
        if let Some(n) = env_usize("NS_QW4_ROWS").filter(|n| *n > 0 && *n < tokens.len()) {
            let s = sess_mut(s)?;
            let mut out = Vec::new();
            for c in tokens.chunks(n) {
                out.extend(self.pass(s, c, c.len())?);
            }
            let keep = n_out.min(tokens.len());
            return Ok(out.split_off(out.len() - keep));
        }
        self.pass(sess_mut(s)?, tokens, n_out)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        self.rollback_in(sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], _tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(sess_mut(s)?, &[*t], 1)?.pop().unwrap_or_default());
        }
        Ok(out)
    }
    /// (a pass a session: 4 sessions decoded "together" made 75 tok/s in all, one at a time with drafts 125)
    fn batches(&self) -> bool {
        false
    }
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(QDecoder { logits: Some(logits), next: None, draft, drafts: Vec::new(), drafted: 0, accepted: 0, cf: CopyFirst::from_env(), ix: echo::Echo::default(), ad: Adaptive::new(self.drafts) })
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(QDecoder { logits: None, next: Some(next), draft, drafts: Vec::new(), drafted: 0, accepted: 0, cf: CopyFirst::from_env(), ix: echo::Echo::default(), ad: Adaptive::new(self.drafts) })
    }
    /// A step: the pending token and its drafts verified in one pass; the tokens sampled while each matches the draft
    /// before it, a rejected draft's rows cut back; then the next drafts after the last token
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, _tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<QDecoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let s = sess_mut(s)?;
        let drafting = d.draft && s.draft.is_some();
        let out = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => vec![smp.sample(&l)],
            (None, Some(x)) => {
                let mut rows = vec![x];
                if drafting {
                    rows.extend(d.drafts.iter().take(s.max_ctx.saturating_sub(s.pos + 1)));
                }
                d.drafts.clear();
                // greedy: the argmax on the GPU; a sampler that allows it (no logprobs): the draws there too, each verify row's
                // logits never copied to the host (~0.3 ms a row); NS_QW4_DEVICE_SAMPLE=0: drawn on the host
                let greedy = smp.greedy();
                let draw = if greedy || !device_sample_on() { None } else { smp.device() };
                let pick = greedy || draw.is_some();
                let t0 = Instant::now();
                // Hold `self.work` across verify pass + rollback so transient arena snapshots (`ds.tmp_snaps`)
                // cannot be overwritten by another concurrent session before rollback finishes.
                let w = self.work.lock().unwrap();
                let (logits, picks) = self.pass_locked(&w, s, &rows, rows.len(), pick, draw)?;
                prof(0, rows.len(), t0);
                let n = if pick { picks.len() } else { logits.len() };
                let mut out = Vec::with_capacity(rows.len());
                for i in 0..n {
                    let y = if pick { picks[i] } else { smp.sample(&logits[i]) };
                    out.push(y);
                    if i + 1 < rows.len() {
                        d.drafted += 1;
                        if y == rows[i + 1] {
                            d.accepted += 1;
                            continue;
                        }
                    }
                    break;
                }
                if out.len() < rows.len() {
                    self.rollback_locked(&w, s, out.len())?;
                } else if let Some(ds) = s.draft.as_mut() {
                    ds.tmp_snaps.clear();
                }
                drop(w);
                if d.cf.n > 0 {
                    d.cf.on_accept(out.len() - 1);
                } else {
                    d.ad.update(rows.len() - 1, out.len() - 1, self.drafts);
                }
                out
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        let tail = *out.last().unwrap();
        d.next = Some(tail);
        if drafting {
            let t0 = Instant::now();
            let room = s.max_ctx.saturating_sub(s.pos + 1);
            let span = if let Some(ep) = self.echo {
                let cap = ep.max.min(self.verify_max).min(room);
                let want = if d.cf.max > 0 { d.cf.want(cap) } else { cap };
                if want > 0 {
                    d.ix.sync(&s.hist);
                    d.ix.chain(tail, ep.min, want, ep.share)
                } else {
                    Vec::new()
                }
            } else {
                let cap = self.verify_max.max(1).min(room);
                let want = d.cf.want(cap);
                if want > 0 { d.cf.propose(&s.hist, tail, want) } else { Vec::new() }
            };
            if span.is_empty() {
                d.drafts = if self.mtp.is_some() { self.draft(s, tail, d.ad.depth(self.drafts))? } else { Vec::new() };
            } else {
                d.cf.n = span.len();
                d.drafts = span;
            }
            prof(1, 0, t0);
        }
        Ok(out)
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let s = sess(s)?;
        let mut bufs = Vec::new();
        for (b, n) in self.live(s, s.pos) {
            let mut v = vec![0u8; n];
            if n > 0 {
                b.read(0, &mut v)?;
            }
            bufs.push(v);
        }
        let bytes = bufs.iter().map(|b| b.len()).sum::<usize>() + s.hist.len() * 4;
        Ok(Checkpoint::new(QCheckpoint { pos: s.pos, hist: s.hist.clone(), bufs, bytes, spans: s.spans.clone() }))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<QCheckpoint>().ok_or_else(|| e("a checkpoint of another engine"))?;
        let s = sess_mut(s)?;
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        let live = self.live(s, ck.pos);
        if live.len() != ck.bufs.len() || live.iter().zip(&ck.bufs).any(|((_, n), b)| *n != b.len()) {
            return Err(e("a checkpoint of another shape"));
        }
        for ((b, n), v) in live.iter().zip(&ck.bufs) {
            if *n > 0 {
                b.write(0, v)?;
            }
        }
        // the records' VRAM scales (not in a checkpoint) again from the records restored
        let ng = (ck.pos.saturating_sub(SJ_S) / SJ_G).min(s.qsa.first().and_then(|c| c.sj.as_ref()).map_or(0, |sj| sj.ngmax));
        for sj in s.qsa.iter().filter_map(|c| c.sj.as_ref()) {
            if let Some(h) = &sj.hdr {
                h.copy_2d(0, SJ_HDR, &sj.rec, SJ_REC - SJ_HDR, SJ_REC, SJ_HDR, ng * self.g.heads_kv)?;
            }
            if let Some(p) = &sj.pool {
                p.clear()?;
            }
        }
        // the drafts' sealed cache: its count follows the position (what it holds is only a draft's guess)
        if let Some(sj) = s.draft.as_ref().and_then(|d| d.cache.as_ref()).and_then(|c| c.sj.as_ref()) {
            let n = (ck.pos.saturating_sub(SJ_S + sj_tail()) / SJ_G).min(sj.ngmax) as i32;
            sj.sealed.write(0, &n.to_le_bytes())?;
        }
        s.pos = ck.pos;
        s.hist = ck.hist.clone();
        s.spans = ck.spans.iter().filter(|sp| sp.start < ck.pos).copied().collect();
        s.last_rows = 0;
        // (the MTP layer's cache is not in a checkpoint: drafts after a restore are poorer until it fills again)
        if let Some(ds) = s.draft.as_mut() {
            ds.pend.fill(0)?;
            ds.of = None;
        }
        Ok(())
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(read_checkpoint(r)?))
    }
    fn sees(&self) -> bool {
        self.vision.is_some()
    }
    fn add_picture(&self, key: u32, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize)> {
        self.add_picture_rgb(key, rgb, w, h)
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        vec![GpuInfo { index: self.gpu.index, name: self.gpu.name.clone(), pci: self.gpu.pci.clone(), total, free, layers: (0, self.g.layers as u64),
                       expert_slots: self.experts.n_vram, host_slots: self.g.layers * self.g.experts - self.experts.n_vram }]
    }
    fn expert_stats(&self) -> ExpertStats {
        let (v, h, _, sw) = self.routed();
        ExpertStats { vram_hits: v, read_direct: h, swapped_in: sw, from_host: sw, ..Default::default() }
    }
    fn save_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        let (_, _, all, _) = self.routed();
        let ne = self.g.experts;
        let mut idx: Vec<usize> = (0..all.len()).filter(|i| all[*i] > 0).collect();
        idx.sort_by(|a, b| all[*b].cmp(&all[*a]).then(a.cmp(b)));
        let ranked: Vec<(usize, usize)> = idx.iter().map(|i| (i / ne, i % ne)).collect();
        // another engine's text profile (the container's shared /cache/expert-profile.txt) is not overwritten: ours beside it
        let path = if path.extension().is_some_and(|x| x == "txt") { path.with_extension("qw4") } else { path.to_path_buf() };
        write_profile(&path, self.g.layers, ne, &ranked)?;
        Ok(ranked.len())
    }
    fn report(&self, _tokens: usize) -> Vec<String> {
        let (v, h, _, sw) = self.routed();
        let all = (v + h).max(1);
        let mut v = vec![format!("qwen4: experts routed since the load: {v} from VRAM, {h} read from host memory ({:.1}%); {sw} copied into VRAM", 100.0 * h as f64 / all as f64)];
        let (dh, dm) = {
            let c = self.experts.cache.lock().unwrap();
            (c.dhits, c.dmisses)
        };
        if dh + dm > 0 {
            v.push(format!("qwen4: decode's routes: {:.1}% in VRAM ({dh} of {})", 100.0 * dh as f64 / (dh + dm) as f64, dh + dm));
        }
        // the arena: its peak, and the buffers that did not fit (each a device allocation, an out-of-memory risk)
        let (pk, sp) = (self.arena.peak.load(std::sync::atomic::Ordering::Relaxed), self.arena.spills.load(std::sync::atomic::Ordering::Relaxed));
        v.push(format!("qwen4: arena peak {} of {} MiB, {sp} buffers past it", pk >> 20, self.arena.len() >> 20));
        v.extend(self.time.lines());
        v
    }
}

/// NS_QW4_KV_BUCKET: the context a kept graph's attention grids are sized for, in steps of this many tokens (a new
/// step: each row count's graph captured again; llamAmpere pads n_kv to 4,096, LLAMA_NK_KV_PAD)
/// the most CUDA graphs kept of each kind (decode/verify passes, draft steps): NS_QW4_GRAPHS_KEPT
/// NS_QW4_SPARSE_MMA (default 1): prompt rows' sparse attention on the tensor cores over a key mask; 0: the gather kernel
fn sparse_mma_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_QW4_SPARSE_MMA").map_or(true, |v| v != "0"))
}

/// the shared expert on the aux stream (NS_QW4_AUX, default on)
fn aux_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_QW4_AUX").map_or(true, |v| v != "0"))
}

fn graph_split() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("NS_QW4_GRAPH_SPLIT").is_ok_and(|v| v == "0"))
}

/// NS_QW4_GDN_SCAN: qwen4's DeltaNet scan for prompt passes of at least this many rows (default 64; 0: never)
fn gdn_scan_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match env_usize("NS_QW4_GDN_SCAN") {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => 64,
    })
}

/// NS_QW4_GDN_CHECK=1: each prompt pass's scan checked against KDA's (both run; slow)
fn gdn_check() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_QW4_GDN_CHECK").is_ok_and(|v| v == "1"))
}

fn graphs_kept() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_QW4_GRAPHS_KEPT").unwrap_or(8).max(1))
}

fn kv_bucket() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| env_usize("NS_QW4_KV_BUCKET").unwrap_or(256).max(64).next_power_of_two())
}

/// NS_QW4_PROF: wall time a step spends in the verify pass (by rows) and in drafting, printed every 64 steps
/// NS_QW4_HOSTPROF: a decode pass's host times (0 before the launch, 1 the n-gram rows' wait, 2 the read back - the GPU's
/// pass in it -, 3 adapt, 4 the pass), their means printed every 256 passes
fn hprof(slot: usize, t0: Instant) {
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static ACC: Mutex<[(f64, u64); 5]> = Mutex::new([(0.0, 0); 5]);
    if !*ON.get_or_init(|| std::env::var("NS_QW4_HOSTPROF").is_ok()) {
        return;
    }
    let mut a = ACC.lock().unwrap();
    a[slot].0 += t0.elapsed().as_secs_f64() * 1e3;
    a[slot].1 += 1;
    if slot == 4 && a[4].1 % 256 == 0 {
        let names = ["before launch", "n-gram wait", "read back", "adapt", "pass"];
        let v: Vec<String> = (0..5).filter(|i| a[*i].1 > 0).map(|i| format!("{} {:.3} ms", names[i], a[i].0 / a[i].1 as f64)).collect();
        eprintln!("[hostprof] {}", v.join(", "));
    }
}

fn prof(kind: usize, rows: usize, t0: Instant) {
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static ACC: Mutex<[(f64, u64); 10]> = Mutex::new([(0.0, 0); 10]);
    if !*ON.get_or_init(|| std::env::var("NS_QW4_PROF").is_ok()) {
        return;
    }
    let mut a = ACC.lock().unwrap();
    // kind 2: a pass's host time before its graph's launch (slot 0)
    let i = if kind == 1 { 9 } else if kind == 2 { 0 } else { rows.min(8).max(1) };
    a[i].0 += t0.elapsed().as_secs_f64() * 1e3;
    a[i].1 += 1;
    if kind == 1 && a[9].1 % 64 == 0 {
        let v: Vec<String> = (0..10).filter(|i| a[*i].1 > 0).map(|i| format!("{}: {:.2} ms x{}", if i == 9 { "draft".to_string() } else if i == 0 { "host".to_string() } else { format!("t={i}") }, a[i].0 / a[i].1 as f64, a[i].1)).collect();
        eprintln!("[prof] {}", v.join(", "));
    }
}
