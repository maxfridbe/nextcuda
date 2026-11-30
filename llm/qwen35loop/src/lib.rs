//! Looped Qwen3.8-27B (`qwen35_loop`; sliderforthewin/Looped-Qwen3.8-27B) behind the runtime's `Engine` contract
//! (`nextcuda-llm`): the frozen Qwen3.8-27B - the foundation's `nextcuda-qwen35` core, loaded from the same GGUF as the
//! qwen35 engine with a looped depth (its layers 24-39 run T times, each pass with its own caches and states) - and
//! the release's gated workspace adapter (`adapter`: the entry gate, the cross-pass mixers, the per-pass LoRAs,
//! LoopCD-Hidden) between and inside the passes. T = 1 is Qwen3.8 bit for bit; the card runs T = 3 (96 layer
//! applications a token). Its own kernels are `kernels/llm/qwen35loop/` (ql.cu: the adapter in float32) and its silo
//! (`kernels/llm/qwen35loop/silo`, dist/silo/libnextcuda-qwen35loop.so: the decode rows' fused LoRAs and mixers).
//!
//! The file's architecture is qwen35: a registry entry names this engine with NS_LLM_ARCH=qwen35_loop (its card does),
//! and NS_QL_ADAPTER the adapter's safetensors (its json beside it).

pub mod adapter;
mod ffi;

use std::any::Any;
use std::sync::Arc;

use nextcuda_gguf::Gguf;
use nextcuda_llm::{At, EngineOption};
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState,
                   Tap};
use nextcuda_qwen35::engine::{self, Depth};

pub const ARCH: &str = "qwen35_loop";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "adapter", env: "NS_QL_ADAPTER", value: "FILE", help: "the loop adapter's safetensors (ckpt_*.safetensors, its ckpt_*.json beside it)", at: At::Load },
    EngineOption { name: "passes", env: "NS_QL_PASSES", value: "N", help: "the loop's passes T (default 3; 1: Qwen3.8 itself; at most 8)", at: At::Load },
    EngineOption { name: "loopcd", env: "NS_QL_LOOPCD", value: "OMEGA", help: "LoopCD-Hidden's omega on the last pass's output (default 0.15 with 3 passes or more, else 0; 0: off)", at: At::Load },
    EngineOption { name: "chunk", env: "NS_Q35_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default 2048 when it fits beside the weights and a session, else 1024 or 512)", at: At::Load },
    EngineOption { name: "mtp", env: "NS_Q35_MTP", value: "FILE", help: "the MTP draft block's GGUF (default: the one in the model's file or an MTP/ folder beside it)", at: At::Load },
    EngineOption { name: "drafts", env: "NS_Q35_DRAFTS", value: "N", help: "tokens drafted a step with MTP (default 2, at most 7; 0: none)", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "Looped Qwen3.8 (the frozen Qwen3.8-27B with its layers 24-39 run T times through a gated workspace adapter)", load,
                 info, kernels: None, chat: nextcuda_tok::qwen38_chat, options: OPTIONS, prepare: None }
}

/// The loop's passes (NS_QL_PASSES, default 3)
fn passes() -> std::result::Result<usize, String> {
    match std::env::var("NS_QL_PASSES") {
        Ok(v) => v.trim().parse::<usize>().ok().filter(|n| (1..=8).contains(n)).ok_or_else(|| format!("NS_QL_PASSES={v}: 1 to 8")),
        Err(_) => Ok(3),
    }
}

/// LoopCD-Hidden's omega (NS_QL_LOOPCD; the release's default profile: 0.15 at T >= 3)
fn omega(passes: usize) -> std::result::Result<f32, String> {
    match std::env::var("NS_QL_LOOPCD") {
        Ok(v) => v.trim().parse::<f32>().ok().filter(|w| w.is_finite()).ok_or_else(|| format!("NS_QL_LOOPCD={v}: a number")),
        Err(_) => Ok(if passes >= 3 { 0.15 } else { 0.0 }),
    }
}

/// The adapter's file (NS_QL_ADAPTER)
fn adapter_path() -> std::result::Result<std::path::PathBuf, String> {
    std::env::var("NS_QL_ADAPTER").map(Into::into)
        .map_err(|_| "NS_QL_ADAPTER: the loop adapter's safetensors (Looped-Qwen3.8-27B's ckpt_*.safetensors; the model card sets it)".to_string())
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = engine::Geometry::read(f)?;
    let t = passes()?;
    let what = match adapter_path().and_then(|p| adapter::Checkpoint::open(&p).map_err(|e| e.0).map(|c| (p, c))) {
        Ok((p, c)) => format!("layers {}-{} run {t} times ({} layer applications a token) through {}", c.cfg.core.0, c.cfg.core.1 - 1,
                              g.layers + (t - 1) * (c.cfg.core.1 - c.cfg.core.0), p.display()),
        Err(x) => format!("no adapter ({x})"),
    };
    Ok(format!("{ARCH}: Qwen3.8's {} layers of {}, {what}; vocabulary {}, context {}", g.layers, g.n_embd, g.vocab, g.ctx))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<nextcuda_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    let e = |x: String| nextcuda_core::Error(x);
    let t = passes().map_err(e)?;
    let w = omega(t).map_err(e)?;
    let path = adapter_path().map_err(e)?;
    let ck = adapter::Checkpoint::open(&path)?;
    let g = engine::Geometry::read(f).map_err(e)?;
    // a prompt row's adapter work: the entry's [norm_s | norm_a], its rank's and its delta; the LoRAs' ranks
    let work = 4 * (3 * g.n_embd + 1024);
    let depth = Depth { core: ck.cfg.core, passes: t, work_per_row: work, adapter_bytes: ck.device_bytes(t) };
    log(format!("qwen35loop: {} with layers {}-{} run {t} times (LoopCD omega {w})", path.display(), ck.cfg.core.0, ck.cfg.core.1 - 1));
    let core = engine::Qwen35::load_looped(f, gpus, o.draft, o.kv, Some(depth), log)?;
    let ad = Arc::new(adapter::Adapter::upload(&core, &ck, t, w, log)?);
    let fp = ad.fingerprint();
    core.set_loop(Some(ad));
    Ok(Box::new(Looped { core, fp }))
}

struct Looped<'g> {
    core: engine::Qwen35<'g>,
    /// the adapter's part of the checkpoints' fingerprint
    fp: String,
}

// The contract's traits are implemented on these newtypes: the core's types and the traits are both foreign here.
struct Sess(engine::Session);
struct Dec(engine::Decoder);
struct Ck(engine::Checkpoint);

impl SessionState for Sess {
    fn pos(&self) -> usize {
        self.0.pos
    }
    fn max_ctx(&self) -> usize {
        self.0.max_ctx
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl DecoderState for Dec {
    fn drafts(&self) -> (u64, u64) {
        (self.0.drafted, self.0.accepted)
    }
    fn pending(&mut self) -> Option<u32> {
        self.0.pending()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl CheckpointState for Ck {
    fn pos(&self) -> usize {
        self.0.pos
    }
    fn bytes(&self) -> usize {
        self.0.bytes
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.0.write_to(w)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn sess(s: &Session) -> Result<&engine::Session> {
    s.get::<Sess>().map(|s| &s.0).ok_or_else(|| nextcuda_core::Error("a session of another engine".into()))
}
fn sess_mut(s: &mut Session) -> Result<&mut engine::Session> {
    s.get_mut::<Sess>().map(|s| &mut s.0).ok_or_else(|| nextcuda_core::Error("a session of another engine".into()))
}

impl Engine for Looped<'_> {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        self.core.load_seconds()
    }
    fn load_bytes(&self) -> u64 {
        self.core.load_bytes()
    }
    fn has_draft(&self) -> bool {
        self.core.has_draft()
    }
    fn prefill_chunk(&self) -> usize {
        self.core.prefill_chunk()
    }
    fn max_verify(&self) -> usize {
        self.core.max_verify()
    }
    fn cache_fingerprint(&self) -> String {
        // a checkpoint holds every pass's caches and states (and the draft block's when it is loaded)
        let kv = format!("{}-kv", self.core.kv_types());
        format!("qwen35_loop {kv} nsq35-3 {}{}", self.fp, if self.has_draft() { " mtp" } else { "" })
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(Sess(self.core.session(max_ctx)?)))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        self.core.reset_session(sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        self.core.copy_session(sess_mut(dst)?, src)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.core.feed_until(sess_mut(s)?, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        self.core.feed_until(sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.core.forward_rows(sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        self.core.forward_rows(sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        self.core.rollback(sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut own: Vec<&mut engine::Session> = Vec::with_capacity(sessions.len());
        for s in sessions.iter_mut() {
            own.push(&mut s.get_mut::<Sess>().ok_or_else(|| nextcuda_core::Error("a session of another engine".into()))?.0);
        }
        self.core.forward_batch(&mut own, tokens, tap)
    }
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(Dec(engine::Decoder::new(logits, draft)))
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(Dec(engine::Decoder::after(next, draft)))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = &mut d.get_mut::<Dec>().ok_or_else(|| nextcuda_core::Error("a decoder of another engine".into()))?.0;
        self.core.step(sess_mut(s)?, d, &mut |l| smp.sample(l), tap)
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        Ok(Checkpoint::new(Ck(self.core.save(sess(s)?)?)))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = &ck.get::<Ck>().ok_or_else(|| nextcuda_core::Error("a checkpoint of another engine".into()))?.0;
        self.core.restore(sess_mut(s)?, ck)
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(Ck(engine::Checkpoint::read_from(r)?)))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        self.core.gpu_info().into_iter()
            .map(|c| GpuInfo { index: c.index, name: c.name, pci: c.pci, total: c.total, free: c.free, layers: c.layers, expert_slots: 0, host_slots: 0 })
            .collect()
    }
    fn sees(&self) -> bool {
        self.core.sees()
    }
    fn add_picture(&self, key: u32, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize)> {
        self.core.add_picture_rgb(key, rgb, w, h)
    }
    fn report(&self, _tokens: usize) -> Vec<String> {
        self.core.profile_lines()
    }
}
