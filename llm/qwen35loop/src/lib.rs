//! Looped Qwen3.8-27B (`qwen35_loop`; sliderforthewin/Looped-Qwen3.8-27B) behind the runtime's `Engine` contract
//! (`nextcuda-llm`): the frozen Qwen3.8-27B - the foundation's `nextcuda-qwen35` core, loaded from the same GGUF as the
//! qwen35 engine with a looped depth (its layers 24-39 run T times, each pass with its own caches and states) - and
//! the release's gated workspace adapter (`adapter`: the entry gate, the cross-pass mixers, the per-pass LoRAs,
//! LoopCD-Hidden on the thinking rows) between and inside the passes; its calibrated MTP head (`mtp`) as the draft
//! block when asked. T = 1 is Qwen3.8 bit for bit; the card runs T = 3 (96 layer applications a token). Its own kernels
//! are `kernels/llm/qwen35loop/` (ql.cu: the adapter in float32) and its silo (`kernels/llm/qwen35loop/silo`,
//! dist/silo/libnextcuda-qwen35loop.so: the decode rows' fused LoRAs and mixers).
//!
//! The file's architecture is qwen35: a registry entry names this engine with NS_LLM_ARCH=qwen35_loop (its card does),
//! and NS_QL_ADAPTER the adapter's safetensors (its json beside it).
//!
//! LoopCD's rows: the release applies it while thinking (its MLX reference and plugin defaults: every row; its vLLM
//! plugin with the thinking ids set: the rows of `<think>` spans, per pass). Here each session carries whether its next
//! row is inside a span, so decode rows inside one get it too (the plugin, stateless, cannot tell for a tagless slice).

pub mod adapter;
mod ffi;
mod mtp;

use std::any::Any;
use std::sync::Arc;

use nextcuda_gguf::Gguf;
use nextcuda_llm::{At, EngineOption};
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState,
                   Tap};
use nextcuda_qwen35::engine::{self, Depth, MtpFrom};

pub const ARCH: &str = "qwen35_loop";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "adapter", env: "NS_QL_ADAPTER", value: "FILE", help: "the loop adapter's safetensors (ckpt_*.safetensors, its ckpt_*.json beside it)", at: At::Load },
    EngineOption { name: "passes", env: "NS_QL_PASSES", value: "N", help: "the loop's passes T (default 3; 1: Qwen3.8 itself; at most 8)", at: At::Load },
    EngineOption { name: "loopcd", env: "NS_QL_LOOPCD", value: "OMEGA", help: "LoopCD-Hidden's omega on the last pass's output (default 0.15 with 3 passes or more, else 0; 0: off)", at: At::Load },
    EngineOption { name: "loopcd-span", env: "NS_QL_LOOPCD_SPAN", value: "think|all", help: "LoopCD's rows: think (default) those of <think> spans - the <think> row in, the </think> row out (the release's thinking-only LoopCD, its vLLM plugin's mask) - or all every row (its MLX reference's default)", at: At::Load },
    EngineOption { name: "mtp-head", env: "NS_QL_MTP", value: "FILE|gguf", help: "the draft block: the release's calibrated MTP head (model-mtp.safetensors; written once beside it as a Q8_0 GGUF, read before the output norm), or gguf (unset): the model's own", at: At::Load },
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

/// The draft block (NS_QL_MTP): the release's calibrated head (`model-mtp.safetensors`), or (unset, `gguf`) the model's own
fn mtp_choice() -> Option<std::path::PathBuf> {
    std::env::var("NS_QL_MTP").ok().filter(|v| !v.is_empty() && v != "gguf").map(Into::into)
}

/// LoopCD's rows (NS_QL_LOOPCD_SPAN): `think` (default) the rows of `<think>` spans, `all` every row
fn span_think() -> std::result::Result<bool, String> {
    match std::env::var("NS_QL_LOOPCD_SPAN").as_deref() {
        Err(_) | Ok("think") => Ok(true),
        Ok("all") => Ok(false),
        Ok(v) => Err(format!("NS_QL_LOOPCD_SPAN={v}: think or all")),
    }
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
    // the draft block: the calibrated head (read before the output norm), or the model's own
    let cal = mtp_choice().filter(|_| o.draft);
    let mtp = match &cal {
        Some(src) => Some(MtpFrom { file: mtp::prepare(src, g.layers, log)?, pre_norm: true }),
        None => None,
    };
    // LoopCD on the thinking rows: the template's <think> and </think>
    let think = if span_think().map_err(e)? {
        let tok = nextcuda_tok::Tokenizer::from_gguf(f).map_err(e)?;
        Some((tok.id("<think>").ok_or_else(|| e("the vocabulary has no <think>".into()))?,
              tok.id("</think>").ok_or_else(|| e("the vocabulary has no </think>".into()))?))
    } else {
        None
    };
    log(format!("qwen35loop: {} with layers {}-{} run {t} times (LoopCD omega {w} on {}); drafts from {}", path.display(), ck.cfg.core.0, ck.cfg.core.1 - 1,
                if think.is_some() { "the <think> spans' rows" } else { "every row" },
                mtp.as_ref().map_or_else(|| "the model's MTP head".to_string(), |m| format!("{} (before the output norm)", m.file.display()))));
    let core = engine::Qwen35::load_looped(f, gpus, o.draft, o.kv, Some(depth), mtp, log)?;
    let ad = Arc::new(adapter::Adapter::upload(&core, &ck, t, w, think, log)?);
    let fp = format!("{}{}{}", ad.fingerprint(), if think.is_some() { " think" } else { "" }, if cal.is_some() && core.has_draft() { " cal-mtp" } else { "" });
    core.set_loop(Some(ad.clone()));
    Ok(Box::new(Looped { core, ad, fp, turn: std::sync::Mutex::new(()) }))
}

struct Looped<'g> {
    core: engine::Qwen35<'g>,
    ad: Arc<adapter::Adapter>,
    /// the adapter's part of the checkpoints' fingerprint
    fp: String,
    /// one pass at a time from setting the span state to the pass's end (the adapter holds one session's at a time)
    turn: std::sync::Mutex<()>,
}

// The contract's traits are implemented on these newtypes: the core's types and the traits are both foreign here.
/// A session: the core's, and whether its next row starts inside a `<think>` span (with the state before its last
/// pass and that pass's tokens, for a rollback)
struct Sess {
    core: engine::Session,
    inside: bool,
    before: bool,
    last: Vec<u32>,
}
/// A decoder: the core's, and the committed token its next step feeds first
struct Dec(engine::Decoder, Option<u32>);
/// A checkpoint: the core's, and the span state at its end
struct Ck(engine::Checkpoint, bool);

impl SessionState for Sess {
    fn pos(&self) -> usize {
        self.core.pos
    }
    fn max_ctx(&self) -> usize {
        self.core.max_ctx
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
        self.1 = None;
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
        self.0.bytes + 1
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.0.write_to(w)?;
        // the span state after the core's checkpoint
        w.write_all(&[self.1 as u8])
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn sess(s: &Session) -> Result<&Sess> {
    s.get::<Sess>().ok_or_else(|| nextcuda_core::Error("a session of another engine".into()))
}
fn sess_mut(s: &mut Session) -> Result<&mut Sess> {
    s.get_mut::<Sess>().ok_or_else(|| nextcuda_core::Error("a session of another engine".into()))
}

impl Looped<'_> {
    /// A pass over `tokens` (feed / forward_rows): the span state handed to the adapter before, moved on over the
    /// rows read after (`run` gives how many it read)
    fn rows<T>(&self, s: &mut Sess, tokens: &[u32], run: impl FnOnce(&mut engine::Session) -> Result<(usize, T)>) -> Result<T> {
        let _t = self.turn.lock().unwrap();
        self.ad.set_start(s.core.pos, s.inside);
        let (done, out) = run(&mut s.core)?;
        s.before = s.inside;
        s.last = tokens[..done.min(tokens.len())].to_vec();
        s.inside = self.ad.advance(s.inside, &s.last);
        Ok(out)
    }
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
        // a checkpoint holds every pass's caches and states (and the draft block's when it is loaded), then the span state
        let kv = format!("{}-kv", self.core.kv_types());
        format!("qwen35_loop {kv} nsq35-3 {}{}", self.fp, if self.has_draft() { " mtp" } else { "" })
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(Sess { core: self.core.session(max_ctx)?, inside: false, before: false, last: Vec::new() }))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let s = sess_mut(s)?;
        (s.inside, s.before) = (false, false);
        s.last.clear();
        self.core.reset_session(&mut s.core)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        let d = sess_mut(dst)?;
        (d.inside, d.before) = (src.inside, src.inside);
        d.last.clear();
        self.core.copy_session(&mut d.core, &src.core)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(s, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let s = sess_mut(s)?;
        self.rows(s, tokens, |c| self.core.feed_until(c, tokens, stop, tap).map(|(n, l)| (n, (n, l))))
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.forward_rows(s, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let s = sess_mut(s)?;
        self.rows(s, tokens, |c| self.core.forward_rows(c, tokens, n_out, tap).map(|l| (tokens.len(), l)))
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let s = sess_mut(s)?;
        self.core.rollback(&mut s.core, keep)?;
        // the state after the kept rows of the last pass
        s.inside = self.ad.advance(s.before, &s.last[..keep.min(s.last.len())]);
        Ok(())
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        // (the core's is a pass a session too: here each with its own span state)
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.forward_rows(s, &[*t], 1, &mut *tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(Dec(engine::Decoder::new(logits, draft), None))
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(Dec(engine::Decoder::after(next, draft), Some(next)))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<Dec>().ok_or_else(|| nextcuda_core::Error("a decoder of another engine".into()))?;
        let s = sess_mut(s)?;
        let _t = self.turn.lock().unwrap();
        self.ad.set_start(s.core.pos, s.inside);
        let out = self.core.step(&mut s.core, &mut d.0, &mut |l| smp.sample(l), tap)?;
        // a pass ran when a token was pending: its rows kept are that token and the drafts taken (out but its last)
        if let Some(first) = d.1 {
            let mut kept = vec![first];
            kept.extend_from_slice(&out[..out.len().saturating_sub(1)]);
            s.before = s.inside;
            s.inside = self.ad.advance(s.inside, &kept);
            s.last = kept;
        }
        d.1 = out.last().copied();
        Ok(out)
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let s = sess(s)?;
        Ok(Checkpoint::new(Ck(self.core.save(&s.core)?, s.inside)))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<Ck>().ok_or_else(|| nextcuda_core::Error("a checkpoint of another engine".into()))?;
        let s = sess_mut(s)?;
        (s.inside, s.before) = (ck.1, ck.1);
        s.last.clear();
        self.core.restore(&mut s.core, &ck.0)
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        let core = engine::Checkpoint::read_from(r)?;
        let mut b = [0u8; 1];
        r.read_exact(&mut b)?;
        Ok(Checkpoint::new(Ck(core, b[0] != 0)))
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
