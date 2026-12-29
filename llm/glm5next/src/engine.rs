//! The engine behind the runtime's `Engine` contract (`nextcuda-llm`): sessions, the decode step with the MTP block's drafts
//! and the context's echoes (`echo`), and checkpoints of a conversation's state in host memory. `kind()` is its registry entry.

use std::any::Any;
use std::sync::{Arc, Mutex};

use nextcuda_core::{At, DevBuf, EngineOption, Gpu, Result};
use nextcuda_gguf::Gguf;
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, ExpertStats, GpuInfo, LoadOptions, Sampler, Session, SessionState, Tap};

use crate::echo::Echo;
use crate::{e, model, Glm, Options, State, VERIFY};

pub const ARCH: &str = "glm5-next";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "reserve-mib", env: "NS_GLM_RESERVE_MIB", value: "MIB", help: "VRAM kept free beside the weights, the caches and the experts (default 300)", at: At::Load },
    EngineOption { name: "keep-free-gib", env: "NS_GLM_KEEP_FREE_GIB", value: "GIB", help: "refuse a load that would leave less of the machine's RAM free than this (default 12)", at: At::Load },
    EngineOption { name: "threads", env: "NS_GLM_THREADS", value: "N", help: "CPU threads for the experts that are not in VRAM (default: the physical cores)", at: At::Load },
    EngineOption { name: "profile", env: "NS_GLM_PROFILE", value: "FILE", help: "the routing counts of earlier runs, read at the start: which experts are held in VRAM (default: glm-5.3-flash.routes beside the model)", at: At::Load },
    EngineOption { name: "group", env: "NS_GLM_GROUP", value: "ROWS", help: "rows of a prompt each layer goes over before the next: an expert crosses to the card once for all of them (512 to 16384, default 8192)", at: At::Load },
    EngineOption { name: "cpu-share", env: "NS_GLM_CPU_SHARE", value: "X", help: "of a prompt's experts, how many the CPU multiplies while the others cross PCIe: 1 as many as should take as long (the default), 0 none", at: At::Load },
    EngineOption { name: "cross", env: "NS_GLM_CROSS", value: "N", help: "experts missing in VRAM that a step copies there and multiplies on the card, at most, a layer (default 1; 0: the CPU multiplies them all and VRAM stays as it is)", at: At::Load },
    EngineOption { name: "cross-cost", env: "NS_GLM_CROSS_COST", value: "X", help: "how many experts the CPU multiplies while one crosses: more of the missing cross only while that many stay behind (default 3)", at: At::Load },
    EngineOption { name: "ahead", env: "NS_GLM_AHEAD", value: "N", help: "experts a step copies to VRAM for the next layer, on what that layer's router says of this one's state (default 0)", at: At::Load },
    EngineOption { name: "warm", env: "NS_GLM_WARM", value: "N", help: "experts the idle cores read into their caches for the next layer, on the same guess (default 2)", at: At::Load },
    EngineOption { name: "line-cost", env: "NS_GLM_LINE_COST", value: "X", help: "in such a verify pass: a missing expert crosses to the card when the row lacks this many for each that does (default 5)", at: At::Load },
    EngineOption { name: "lend", env: "NS_GLM_LEND", value: "0|1", help: "the work memory that only prompts need holds experts while it answers (default 1)", at: At::Load },
    EngineOption { name: "line", env: "NS_GLM_LINE", value: "0|1", help: "the rows of a verify pass one behind the other: the card does one row's dense part while the CPU has the experts of another (default 1; 0: side by side)", at: At::Load },
    EngineOption { name: "line-units", env: "NS_GLM_LINE_UNITS", value: "N", help: "a verify pass of more rows than this goes as this many units of neighbouring rows one behind the other, each unit side by side (its rows share the reads of their experts; each product of the card a row at a time: the same bits). Default 2 (passes of 2 rows: one a row); 0: one unit a row", at: At::Load },
    EngineOption { name: "dense", env: "NS_GLM_DENSE", value: "SPEC", help: "the dense matrices' types on the card: file (as stored, the default), q5k, q4k, or a list such as q4k,attn_=q5k,output=file - faster with room for more experts, other numbers (docs/ports/glm5next.md has what it costs)", at: At::Load },
    EngineOption { name: "mv", env: "NS_GLM_MV", value: "0|1", help: "the card's products of a token's rows through the engine's own kernels: fewer, wider loads of the Q8_0 and Q4_K matrices and the attention heads, a pass's rows in one launch, the same bits (default 0)", at: At::Load },
    EngineOption { name: "line-dense", env: "NS_GLM_LINE_DENSE", value: "0|1", help: "in a verify pass one behind the other, the dense layers before the first of experts once for all its rows (with mv each of their matrices read once), the same bits (default 0)", at: At::Load },
    EngineOption { name: "draft-max", env: "NS_GLM_DRAFT_MAX", value: "N", help: "drafts a verify pass takes at most (default 1, at most 5; 0: none)", at: At::Load },
    EngineOption { name: "draft-floor", env: "NS_GLM_DRAFT_FLOOR", value: "P", help: "a draft is verified when the draft block gives it at least this chance (default 0.3)", at: At::Load },
    EngineOption { name: "draft-all", env: "NS_GLM_DRAFT_ALL", value: "P", help: "and while all of them together are at least this likely to be right (default 0)", at: At::Load },
    EngineOption { name: "echo", env: "NS_GLM_ECHO", value: "0|1", help: "drafts from the conversation itself: where its last tokens stood before, what followed them there (an edit of a file it holds is mostly the file again); checked like the draft block's, the same text (default 0)", at: At::Load },
    EngineOption { name: "echo-min", env: "NS_GLM_ECHO_MIN", value: "N", help: "an echo is drafted when its match is at least this many tokens long (2 to 24, default 12)", at: At::Load },
    EngineOption { name: "echo-max", env: "NS_GLM_ECHO_MAX", value: "N", help: "echoes a verify pass takes at most (1 to 5, default 5)", at: At::Load },
    EngineOption { name: "echo-share", env: "NS_GLM_ECHO_SHARE", value: "P", help: "and when it has at least this share of the votes of the earlier places (default 0.5)", at: At::Load },
    EngineOption { name: "echo-trust", env: "NS_GLM_ECHO_TRUST", value: "P", help: "echoes are drafted while at least this share of those verified lately in the conversation were right (wrong ones weigh half after about 140 tokens; default 0: always)", at: At::Load },
    EngineOption { name: "echo-mode", env: "NS_GLM_ECHO_MODE", value: "0|1", help: "0: echoes take the place of the draft block's drafts, which then is not run (default); 1: the draft block runs, the echoes are taken when its first draft is theirs or it has none", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "GLM-5.3-Flash (Kimi delta attention, sparse latent attention, hyper-connections, 288 experts a layer), one card and the host", load, info, kernels: None,
                 chat: nextcuda_tok::glm_chat, options: OPTIONS, prepare: None }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let m = model::Model::open(f).map_err(|x| x.0)?;
    let g = &m.g;
    let bad = m.check();
    let mut s = format!("{ARCH}: {} layers of {} ({} recurrent, {} latent attention; {} dense, the others {} of {} experts of {} and a shared one) and {} MTP block(s), vocabulary {}\n",
                        g.n_layer, g.n_embd, g.mla.iter().filter(|m| !**m).count(), g.mla.iter().filter(|m| **m).count(), g.n_dense, g.n_expert_used, g.n_expert, g.ffn_expert, g.n_mtp, g.n_vocab);
    for x in &bad {
        s += &format!("  {x}\n");
    }
    Ok(s)
}

fn var<T: std::str::FromStr>(k: &str) -> Option<T> {
    std::env::var(k).ok().filter(|v| !v.is_empty())?.parse().ok()
}

impl Options {
    /// The options of the environment (`--opt-NAME`)
    pub fn of_env() -> Options {
        let d = Options::default();
        Options {
            group: var("NS_GLM_GROUP").unwrap_or(d.group),
            reserve: var::<u64>("NS_GLM_RESERVE_MIB").map_or(d.reserve, |m| m << 20),
            keep_free: var::<u64>("NS_GLM_KEEP_FREE_GIB").map_or(d.keep_free, |m| m << 30),
            threads: var("NS_GLM_THREADS").unwrap_or(0),
            profile: var::<String>("NS_GLM_PROFILE").map(Into::into),
            cpu_share: var("NS_GLM_CPU_SHARE").unwrap_or(d.cpu_share),
            cross: var("NS_GLM_CROSS").unwrap_or(d.cross),
            cross_cost: var("NS_GLM_CROSS_COST").unwrap_or(d.cross_cost),
            ahead: var("NS_GLM_AHEAD").unwrap_or(d.ahead),
            warm: var("NS_GLM_WARM").unwrap_or(d.warm),
            line_cost: var("NS_GLM_LINE_COST").unwrap_or(d.line_cost),
            lend: var("NS_GLM_LEND").map_or(d.lend, |v: usize| v != 0),
            line: var("NS_GLM_LINE").map_or(d.line, |v: usize| v != 0),
            units: var("NS_GLM_LINE_UNITS").unwrap_or(d.units),
            dense: var("NS_GLM_DENSE").unwrap_or_default(),
            mv: var("NS_GLM_MV").map_or(d.mv, |v: usize| v != 0),
            line_dense: var("NS_GLM_LINE_DENSE").map_or(d.line_dense, |v: usize| v != 0),
            ..d
        }
    }
}

/// When to draft
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub max: usize,
    pub floor: f32,
    pub all: f32,
    pub echo: EchoPolicy,
}

/// When the context's echoes are drafted (`echo::Echo::chain`)
#[derive(Clone, Copy, Debug, Default)]
pub struct EchoPolicy {
    /// the shortest match, tokens (0: no echoes)
    pub min: usize,
    pub max: usize,
    pub share: f32,
    /// 0: in place of the draft block's drafts (it is not run); 1: after its first draft when that is theirs, or it has none
    pub mode: u8,
    /// echoes are drafted while at least this share of those verified lately in the conversation was kept (`Echo::record`)
    pub trust: f32,
}

impl EchoPolicy {
    pub fn of_env() -> EchoPolicy {
        if var::<usize>("NS_GLM_ECHO").unwrap_or(0) == 0 {
            return EchoPolicy::default();
        }
        EchoPolicy { min: var("NS_GLM_ECHO_MIN").unwrap_or(12usize).clamp(2, crate::echo::REACH), max: var("NS_GLM_ECHO_MAX").unwrap_or(5usize).clamp(1, VERIFY - 1),
                     share: var("NS_GLM_ECHO_SHARE").unwrap_or(0.5), mode: var("NS_GLM_ECHO_MODE").unwrap_or(0), trust: var("NS_GLM_ECHO_TRUST").unwrap_or(0.0) }
    }
}

impl Policy {
    pub fn of_env() -> Policy {
        Policy { max: var("NS_GLM_DRAFT_MAX").unwrap_or(1).min(VERIFY - 1), floor: var("NS_GLM_DRAFT_FLOOR").unwrap_or(0.3), all: var("NS_GLM_DRAFT_ALL").unwrap_or(0.0), echo: EchoPolicy::of_env() }
    }
}

pub struct Served<'g> {
    m: Glm<'g>,
    pol: Policy,
    work: Mutex<()>,
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    let gpu = gpus.first().ok_or_else(|| e("no GPU"))?;
    let pol = Policy::of_env();
    let mut opt = Options::of_env();
    opt.draft = o.draft && pol.max > 0;
    // (no plan for "as much as fits": a context of 16K then)
    opt.ctx = if o.kv.0 == usize::MAX { 16384 } else { o.kv.0.max(256) };
    opt.sessions = o.kv.1.max(1);
    opt.expert_bytes = o.expert_bytes;
    if opt.profile.is_none() {
        opt.profile = f.paths.first().map(|p| p.with_file_name("glm-5.3-flash.routes"));
    }
    Ok(Box::new(Served { m: Glm::load(f, gpu, &opt, log)?, pol, work: Mutex::new(()) }))
}

impl SessionState for crate::Session {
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

/// Generation from a fed prompt: the logits to draw the next token from, or the committed token not fed yet; the tokens fed,
/// for the echoes
pub struct GlmDecoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    draft: bool,
    counts: (u64, u64),
    echo: Echo,
    echoes: (u64, u64),
}

impl DecoderState for GlmDecoder {
    fn drafts(&self) -> (u64, u64) {
        self.counts
    }
    fn lookup_drafts(&self) -> (u64, u64) {
        self.echoes
    }
    fn set_context(&mut self, tokens: &[u32]) {
        // (the committed token not fed yet may end it)
        let fed = match self.next {
            Some(y) if tokens.last() == Some(&y) => &tokens[..tokens.len() - 1],
            _ => tokens,
        };
        self.echo.clear();
        self.echo.push(fed);
    }
    fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A conversation's state in host memory: each layer's buffers up to its position, the draft block's behind them with the
/// tokens and the rows it has not read
pub struct GlmCheckpoint {
    pos: usize,
    next: Vec<u32>,
    rows: (usize, usize),
    bufs: Vec<Vec<u8>>,
}

const MAGIC: &[u8; 5] = b"NSGLM";

impl CheckpointState for GlmCheckpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.bufs.iter().map(|b| b.len()).sum()
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        for x in [self.pos, self.rows.0, self.rows.1, self.next.len(), self.bufs.len()] {
            w.write_all(&(x as u64).to_le_bytes())?;
        }
        for t in &self.next {
            w.write_all(&t.to_le_bytes())?;
        }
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

fn read_checkpoint(r: &mut dyn std::io::Read) -> std::io::Result<GlmCheckpoint> {
    let bad = |s: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, s.to_string());
    let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b) as usize)
    };
    let mut magic = [0u8; 5];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(bad("not a glm5next checkpoint"));
    }
    let (pos, rows, nt, nb) = (u(r)?, (u(r)?, u(r)?), u(r)?, u(r)?);
    if nt > 1 << 20 || nb > 4096 {
        return Err(bad("a glm5next checkpoint of too many parts"));
    }
    let mut t = vec![0u8; nt * 4];
    r.read_exact(&mut t)?;
    let next = t.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut bufs = Vec::with_capacity(nb);
    for _ in 0..nb {
        let n = u(r)?;
        if n > 1 << 34 {
            return Err(bad("a glm5next checkpoint's buffer is too large"));
        }
        let mut v = vec![0u8; n];
        r.read_exact(&mut v)?;
        bufs.push(v);
    }
    Ok(GlmCheckpoint { pos, next, rows, bufs })
}

fn sess(s: &Session) -> Result<&crate::Session> {
    s.get().ok_or_else(|| e("a session of another engine"))
}

fn sess_mut(s: &mut Session) -> Result<&mut crate::Session> {
    s.get_mut().ok_or_else(|| e("a session of another engine"))
}

impl Glm<'_> {
    /// The buffers that make up a state at `pos`, and the bytes of each that count
    fn parts<'a>(&self, s: &'a crate::Session, pos: usize, waiting: usize) -> Vec<(&'a DevBuf, usize)> {
        let d = self.g.idx_dim as usize * 4;
        let mut v = Vec::new();
        for l in &s.layers {
            match l {
                State::Kda(k) => v.extend([(&k.s[k.si], k.s[k.si].len), (&k.conv[k.ci], k.conv[k.ci].len)]),
                State::Mla(m) => v.extend([(&m.rows, self.latent_bytes(pos)), (&m.idx.ring, m.idx.ring.len), (&m.idx.pooled, pos / 4 * d)]),
            }
        }
        if let Some(m) = &s.mtp {
            let (c, read) = (&m.cache, pos - waiting);
            v.extend([(&c.rows, self.latent_bytes(read)), (&c.idx.ring, c.idx.ring.len), (&c.idx.pooled, read / 4 * d), (&m.hid, waiting * self.g.n_embd as usize * 4)]);
        }
        v
    }

    pub fn save(&self, s: &crate::Session) -> Result<GlmCheckpoint> {
        if s.broken {
            return Err(e("a session between two positions"));
        }
        let (rows, next) = s.mtp.as_ref().map_or(((0, 0), Vec::new()), |m| ((m.rows, m.slot), m.next.clone()));
        let bufs = self.parts(s, s.pos, rows.0).into_iter().map(|(b, n)| {
            let mut v = vec![0u8; n];
            if n > 0 {
                b.read(0, &mut v)?;
            }
            Ok(v)
        }).collect::<Result<Vec<_>>>()?;
        Ok(GlmCheckpoint { pos: s.pos, next, rows, bufs })
    }

    pub fn restore(&self, s: &mut crate::Session, k: &GlmCheckpoint) -> Result<()> {
        if k.pos > s.max_ctx || k.rows.0 > k.pos || k.rows.0 > self.opt.group {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", k.pos, s.max_ctx)));
        }
        {
            let p = self.parts(s, k.pos, k.rows.0);
            if p.len() != k.bufs.len() || p.iter().zip(&k.bufs).any(|(p, b)| p.1 != b.len()) {
                return Err(e("a checkpoint of another shape"));
            }
            for ((d, n), b) in p.iter().zip(&k.bufs) {
                if *n > 0 {
                    d.write(0, b)?;
                }
            }
        }
        if let Some(m) = &mut s.mtp {
            m.clear();
            (m.rows, m.slot, m.next) = (k.rows.0, k.rows.1, k.next.clone());
        }
        (s.pos, s.last, s.broken) = (k.pos, None, false);
        Ok(())
    }

    pub fn copy_session(&self, d: &mut crate::Session, s: &crate::Session) -> Result<()> {
        if s.pos > d.max_ctx || s.broken {
            return Err(e(format!("a session of {} tokens into one of {}", s.pos, d.max_ctx)));
        }
        let w = s.mtp.as_ref().map_or(0, |m| m.rows);
        for ((to, n), (from, _)) in self.parts(d, s.pos, w).into_iter().zip(self.parts(s, s.pos, w)) {
            if n > 0 {
                to.copy_within(0, from, 0, n)?;
            }
        }
        if let (Some(a), Some(b)) = (&mut d.mtp, &s.mtp) {
            a.clear();
            (a.rows, a.slot, a.next) = (b.rows, b.slot, b.next.clone());
        }
        (d.pos, d.last, d.broken) = (s.pos, None, false);
        Ok(())
    }

    /// The tokens after the committed `x`, not fed yet: the drafts that `sample` confirms and the one it draws after them;
    /// and how many drafts there were. `echo`: the tokens fed so far (the kept ones are added), for drafts of the context's
    /// own when `pol.echo` asks for them. Whoever drafted, each row's token is drawn as a pass of its own would draw it.
    pub fn step(&self, s: &mut crate::Session, x: u32, pol: Policy, echo: Option<&mut Echo>, sample: &mut dyn FnMut(&[f32]) -> u32) -> Result<(Vec<u32>, usize)> {
        let room = s.max_ctx.saturating_sub(s.pos + 1).min(VERIFY - 1);
        let said = match &echo {
            Some(e) if pol.echo.min > 0 && room > 0 && e.record() >= pol.echo.trust => e.chain(x, pol.echo.min, pol.echo.max.min(room), pol.echo.share),
            _ => Vec::new(),
        };
        let mut toks = vec![x];
        let echoed = !said.is_empty() && (pol.echo.mode == 0 || {
            let d = self.draft(s, x, pol.max, pol.floor, pol.all)?;
            let agree = d.first().is_none_or(|f| f.0 == said[0]);
            if !agree {
                toks.extend(d.into_iter().map(|d| d.0));
            }
            agree
        });
        if echoed {
            toks.extend(&said);
        } else if said.is_empty() {
            toks.extend(self.draft(s, x, pol.max, pol.floor, pol.all)?.into_iter().map(|d| d.0));
        }
        // (a server ends the reply there: a session that has read on is no start of the next turn's conversation)
        if let Some(i) = toks.iter().position(|t| self.ends.contains(t)) {
            toks.truncate(i + 1);
        }
        let rows = self.pass(s, &toks, toks.len(), &mut |_, _| Ok(()))?;
        let mut out = Vec::with_capacity(toks.len());
        for (i, r) in rows.iter().enumerate() {
            let y = sample(r);
            out.push(y);
            if toks.get(i + 1) != Some(&y) {
                break;
            }
        }
        self.rollback(s, out.len())?;
        if let Some(e) = echo {
            if echoed {
                e.tell(toks.len() - 1, out.len() - 1);
            }
            e.push(&toks[..out.len()]);
        }
        if echoed {
            let mut t = self.times.lock().unwrap_or_else(|x| x.into_inner());
            (t.echo_steps, t.echo_drafts, t.echo_right) = (t.echo_steps + 1, t.echo_drafts + toks.len() as u64 - 1, t.echo_right + out.len() as u64 - 1);
        }
        Ok((out, toks.len() - 1))
    }
}

impl Engine for Served<'_> {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        self.m.load_s
    }
    fn load_bytes(&self) -> u64 {
        self.m.load_bytes
    }
    fn has_draft(&self) -> bool {
        self.m.has_mtp || self.pol.echo.min > 0
    }
    fn prefill_chunk(&self) -> usize {
        self.m.opt.group
    }
    fn max_verify(&self) -> usize {
        VERIFY
    }
    fn cache_fingerprint(&self) -> String {
        format!("glm5next q8-latent nsglm-1{}", if self.m.has_mtp { " mtp" } else { "" })
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(self.m.session(max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let _w = self.work.lock().unwrap();
        self.m.reset(sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let _w = self.work.lock().unwrap();
        self.m.copy_session(sess_mut(dst)?, sess(src)?)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(s, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let _w = self.work.lock().unwrap();
        let (s, mut done, mut out) = (sess_mut(s)?, 0, Vec::new());
        for c in tokens.chunks(self.m.opt.group) {
            if done > 0 && stop(done) {
                break;
            }
            out = self.m.pass(s, c, 1, &mut *tap)?.pop().unwrap_or_default();
            done += c.len();
        }
        Ok((done, out))
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.forward_rows(s, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        self.m.pass(sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let _w = self.work.lock().unwrap();
        self.m.rollback(sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.m.pass(sess_mut(s)?, &[*t], 1, &mut *tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }
    fn batches(&self) -> bool {
        false
    }
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(GlmDecoder { logits: Some(logits), next: None, draft, counts: (0, 0), echo: Echo::default(), echoes: (0, 0) })
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(GlmDecoder { logits: None, next: Some(next), draft, counts: (0, 0), echo: Echo::default(), echoes: (0, 0) })
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, _tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<GlmDecoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let y = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => vec![smp.sample(&l)],
            (None, Some(x)) => {
                let _w = self.work.lock().unwrap();
                let pol = if d.draft { self.pol } else { Policy { max: 0, echo: Default::default(), ..self.pol } };
                let before = self.m.echo_counts();
                let (y, n) = self.m.step(sess_mut(s)?, x, pol, Some(&mut d.echo), &mut |l| smp.sample(l))?;
                let after = self.m.echo_counts();
                d.counts = (d.counts.0 + n as u64, d.counts.1 + y.len() as u64 - 1);
                d.echoes = (d.echoes.0 + after.0 - before.0, d.echoes.1 + after.1 - before.1);
                y
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        d.next = y.last().copied();
        Ok(y)
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let _w = self.work.lock().unwrap();
        Ok(Checkpoint::new(self.m.save(sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let _w = self.work.lock().unwrap();
        self.m.restore(sess_mut(s)?, ck.get::<GlmCheckpoint>().ok_or_else(|| e("a checkpoint of another engine"))?)
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(read_checkpoint(r)?))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let g = self.m.gpu();
        let (total, free) = g.memory().unwrap_or((0, None));
        let st = &self.m.store;
        vec![GpuInfo { index: g.index, name: g.name.clone(), pci: g.pci.clone(), total, free, layers: (0, self.m.g.n_layer), expert_slots: st.places(), host_slots: st.experts * st.layers.iter().flatten().count() }]
    }
    fn expert_stats(&self) -> ExpertStats {
        let t = *self.m.times.lock().unwrap();
        ExpertStats { vram_hits: t.hot, from_host: t.cold, read_direct: t.brought, ..Default::default() }
    }
    fn save_profile(&self, p: &std::path::Path) -> std::io::Result<usize> {
        self.m.store.save_profile(p)
    }
    fn report(&self, tokens: usize) -> Vec<String> {
        vec![format!("glm5next: {tokens} tokens; {:?}", self.m.times.lock().unwrap())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_checkpoint_comes_back_as_written() {
        let k = GlmCheckpoint { pos: 7, next: vec![3, 9], rows: (3, 4), bufs: vec![vec![1, 2, 3], vec![], vec![255; 70]] };
        let mut b = Vec::new();
        k.write_to(&mut b).unwrap();
        let r = read_checkpoint(&mut &b[..]).unwrap();
        assert_eq!((r.pos, &r.next, r.rows, &r.bufs), (k.pos, &k.next, k.rows, &k.bufs));
        assert!(read_checkpoint(&mut &b[..b.len() - 1]).is_err());
        assert!(read_checkpoint(&mut &b"NSERG"[..]).is_err());
    }
}
