//! The registry entry: `nextcuda info` reads and checks the file and prints the memory plan; `nextcuda kernels` runs the engine's kernels against
//! host arithmetic; `load` makes the engine the server and the command line drive.

use std::any::Any;
use std::path::Path;
use std::sync::{Arc, Mutex};

use nextcuda_core::{At, EngineOption, Gpu, Result};
use nextcuda_gguf::Gguf;
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, ExpertStats, GpuInfo, LoadOptions, Sampler, Session, SessionState, Tap};

use crate::dense::Spec;
use crate::forward::{self, Model, Options, Saved, Sess, VERIFY};
use crate::model::{class, Class, Hp, ARCH};
use crate::{card, e};

const GIB: f64 = (1u64 << 30) as f64;

/// What the dense matrices are made into unless told otherwise
const DENSE: &str = "q5k";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "ctx", env: "NS_LING3_CTX", value: "TOKENS", help: "the context `nextcuda info` plans for (default 16384)", at: At::Load },
    EngineOption { name: "dense", env: "NS_LING3_DENSE", value: "SPEC", help: "the dense matrices' types on the card: q5k (default), q4k or file (the file's Q8_0: 15.4 GiB, the layers that do not fit brought over PCIe for each pass), then exceptions by a word of the name (q4k,attn_=q5k,output=file)", at: At::Load },
    EngineOption { name: "group", env: "NS_LING3_GROUP", value: "ROWS", help: "rows of a prompt each layer goes over before the next, 512 to 8192 (default 4096)", at: At::Load },
    EngineOption { name: "profile", env: "NS_LING3_PROFILE", value: "FILE", help: "how often earlier runs used each expert: what RAM and VRAM are filled by at the load (default: NS_EXPERT_PROFILE, which a server writes when it stops; none: some of every layer)", at: At::Load },
    EngineOption { name: "reserve-mib", env: "NS_LING3_RESERVE_MIB", value: "MIB", help: "VRAM kept free beside the weights, the caches and the experts (default 300)", at: At::Load },
    EngineOption { name: "keep-free-gib", env: "NS_LING3_KEEP_FREE_GIB", value: "GIB", help: "RAM left to the machine beside the page-locked experts (default 14)", at: At::Load },
    EngineOption { name: "pin-gib", env: "NS_LING3_PIN_GIB", value: "GIB", help: "page-locked RAM for experts at most (default: what the machine can give)", at: At::Load },
    EngineOption { name: "ram-classes", env: "NS_LING3_RAM_CLASSES", value: "N", help: "sizes of the RAM slots, 1 to 4: more waste less on layers of smaller experts (default 3)", at: At::Load },
    EngineOption { name: "cpu-threads", env: "NS_LING3_CPU_THREADS", value: "N", help: "host threads of the experts the host multiplies (default: every CPU the process may use)", at: At::Load },
    EngineOption { name: "cpu-share", env: "NS_LING3_CPU_SHARE", value: "SHARE", help: "of a prompt's experts, the host's part: 1 (default) as many as take it as long as the others take to cross, 0 none", at: At::Load },
    EngineOption { name: "follow", env: "NS_LING3_FOLLOW", value: "0|1", help: "a decode step copies the experts it wants more than those in VRAM there (default 1; 0: VRAM stays as it is)", at: At::Load },
    EngineOption { name: "prefetch", env: "NS_LING3_PREFETCH", value: "0|1", help: "a decode step reads the experts it guesses the next layer takes (that layer's router on this one's input) while this one computes (default 1)", at: At::Load },
    EngineOption { name: "draft", env: "NS_LING3_DRAFT", value: "FILE", help: "the DSpark drafter: up to 4 drafts a pass, checked by the model: the same text in fewer passes (default none; 3.3 GiB of RAM, ~0.9 of VRAM)", at: At::Load },
    EngineOption { name: "draft-max", env: "NS_LING3_DRAFT_MAX", value: "N", help: "drafts a pass checks at most, 1 to 5 (default 4)", at: At::Load },
    EngineOption { name: "draft-min", env: "NS_LING3_DRAFT_MIN", value: "P", help: "drafts are taken while all of them together are at least this likely (default 0.4)", at: At::Load },
    EngineOption { name: "units", env: "NS_LING3_UNITS", value: "0|1", help: "a pass of drafts in two units of rows one layer apart, the host's and the card's work side by side: the same bits (default 0: more work for the CPU, slower once it is warm)", at: At::Load },
    EngineOption { name: "skip-file", env: "NS_LING3_SKIP_FILE", value: "SHARE", help: "lossy: decode leaves out experts of less than this share of a row's weight that lie only in the file (default 0)", at: At::Load },
    EngineOption { name: "skip-ram", env: "NS_LING3_SKIP_RAM", value: "SHARE", help: "lossy: the same for experts in RAM (default 0)", at: At::Load },
    EngineOption { name: "echo", env: "NS_LING3_ECHO", value: "0|1", help: "drafts taken from the conversation itself where its last tokens stood before (prompt lookup), verified a few rows a pass: the same text, fewer passes on copies; default 1 when a drafter is loaded (0 extra VRAM), else 0 (265 MB of VRAM a session + 87 MB)", at: At::Load },
    EngineOption { name: "echo-min", env: "NS_LING3_ECHO_MIN", value: "N", help: "with echo: tokens the context's end must match there at least, 2 to 24 (default 12)", at: At::Load },
    EngineOption { name: "echo-max", env: "NS_LING3_ECHO_MAX", value: "N", help: "with echo: echoes a step drafts at most, 1 to 5 (default 5)", at: At::Load },
    EngineOption { name: "echo-share", env: "NS_LING3_ECHO_SHARE", value: "P", help: "with echo: the share of the earlier places' votes an echo needs (default 0.5)", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "Ling-3.3-flash (Kimi Delta Attention, compressed sparse attention, 512 experts a layer), one card, the host and the drive", load, info,
                 kernels: Some(kernels), chat: nextcuda_tok::bailing_chat, options: OPTIONS, prepare: None }
}

fn var<T: std::str::FromStr>(k: &str) -> Option<T> {
    std::env::var(k).ok().filter(|v| !v.is_empty())?.parse().ok()
}

fn host_memory() -> (u64, u64) {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let get = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).map_or(0, |kb| kb << 10);
    (get("MemAvailable:"), get("MemTotal:"))
}

/// Page-locked RAM for experts: what is available less what the machine keeps, within the cap
fn pinned(cap: Option<u64>) -> u64 {
    let keep = var::<u64>("NS_LING3_KEEP_FREE_GIB").unwrap_or(14) << 30;
    host_memory().0.saturating_sub(keep).min(cap.unwrap_or(u64::MAX))
}

/// The expert profile: this engine's own setting, else the one every engine with experts takes
fn profile_path() -> Option<std::path::PathBuf> {
    std::env::var_os("NS_LING3_PROFILE").or_else(|| std::env::var_os("NS_EXPERT_PROFILE")).filter(|v| !v.is_empty()).map(Into::into)
}

fn spec() -> std::result::Result<Spec, String> {
    Spec::parse(&std::env::var("NS_LING3_DENSE").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| DENSE.into()))
}

fn group() -> usize {
    var::<usize>("NS_LING3_GROUP").unwrap_or(4096).clamp(512, 8192)
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let hp = Hp::of(f).map_err(|x| x.0)?;
    let mut s = format!("{ARCH}: {} layers of {}, {} heads; {} of {} experts of {} (from {} of {} groups) and one shared, dense layers 0-{}; vocabulary {}; trained context {}\n",
                        hp.n_layer, hp.n_embd, hp.n_head, hp.n_used, hp.n_expert, hp.ffn_expert, hp.groups_used, hp.groups, hp.n_dense - 1, hp.n_vocab, hp.ctx_train);
    s += &format!("  compressed sparse attention on layers {:?} (q rank {}, latent {}, rope {} at base {:.0}, {}; indexer {} heads of {}, the best {} blocks of {}), Kimi Delta Attention on the others\n",
                  (0..hp.n_layer).filter(|&i| hp.csa[i]).collect::<Vec<_>>(), hp.q_lora, hp.kv_lora, hp.rot, hp.rope_base, if hp.halves { "halves" } else { "adjacent pairs" }, hp.idx_heads, hp.idx_dim,
                  hp.idx_top / hp.idx_pool, hp.idx_pool);
    for x in hp.check(f) {
        s += &format!("  {x}\n");
    }
    let sum = |c: Class| f.tensors.iter().filter(|t| class(t) == c).map(|t| t.bytes).sum::<u64>() as f64 / GIB;
    let spec = spec()?;
    let ctx = var("NS_LING3_CTX").unwrap_or(16384);
    let dense: usize = (0..hp.n_layer).map(|il| card::layer_bytes(&hp, f, il, &spec)).sum::<Result<usize>>().map_err(|x| x.0)?;
    let ram = host_memory();
    s += &format!("memory (GiB): experts {:.2} ({} of {:.2} MB mean), dense {:.2} in the file, {:.2} as NS_LING3_DENSE holds them (the head beside: {:.2} in the file), token table {:.2} (read from the file)\n",
                  sum(Class::Experts), (hp.n_layer - hp.n_dense) * hp.n_expert, sum(Class::Experts) * GIB / 1e6 / ((hp.n_layer - hp.n_dense) * hp.n_expert) as f64, sum(Class::Dense), dense as f64 / GIB,
                  f.tensor("output.weight").map_or(0, |t| t.bytes) as f64 / GIB, sum(Class::Embed));
    s += &format!("  a session of {ctx} tokens {:.2}, a prompt pass of {} rows {:.2} (lent to experts between prompts); page-locked RAM for experts {:.1} of {:.1} available",
                  forward::session_bytes(&hp, ctx, false) as f64 / GIB, group(), forward::work_bytes(&hp, group()) as f64 / GIB, pinned(var::<u64>("NS_LING3_PIN_GIB").map(|g| g << 30)) as f64 / GIB,
                  ram.0 as f64 / GIB);
    if let Some(mb) = nextcuda_core::api().ok().and_then(|a| a.device_info(0).ok()).and_then(|d| d.vram_mb) {
        s += &format!("; GPU 0 has {:.1}", mb as f64 / 1024.0);
    }
    Ok(s)
}

/// How the model is loaded: the environment's settings and the caller's
pub fn options(o: &LoadOptions) -> Result<Options> {
    let draft = std::env::var_os("NS_LING3_DRAFT").filter(|v| !v.is_empty() && v != "0").map(std::path::PathBuf::from);
    let echo = EchoPol::of_env(draft.is_some());
    let sessions = o.kv.1.max(1);
    let ctx = if o.kv.0 == usize::MAX { 16384 * sessions } else { o.kv.0.max(256) };
    // (a mirror of 0 - `llm check` on one card - is no answer: the store needs RAM slots under the file's reads)
    let cap = match (o.mirror_bytes.filter(|&b| b > 0), var::<u64>("NS_LING3_PIN_GIB").map(|g| g << 30)) {
        (Some(b), c) => Some(c.map_or(b as u64, |c| c.min(b as u64))),
        (None, c) => c,
    };
    // (with a drafter: a pass of a few rows gains 5-8%, one row alone nothing)
    let push = var::<usize>("NS_LING3_PUSH").unwrap_or(if std::env::var_os("NS_LING3_DRAFT").is_some_and(|v| !v.is_empty()) { 2 } else { 0 }).min(8);
    Ok(Options {
        ctx,
        sessions,
        group: group(),
        reserve: var::<u64>("NS_LING3_RESERVE_MIB").unwrap_or(300) << 20,
        expert_vram: o.expert_bytes.map(|b| b as u64),
        pin: pinned(cap),
        ram_classes: var("NS_LING3_RAM_CLASSES").unwrap_or(3usize).clamp(1, 4),
        dense: spec().map_err(e)?,
        profile: profile_path().and_then(|p| match crate::store::Profile::read(&p) {
            Ok(p) => Some(p),
            Err(x) => {
                if p.exists() {
                    eprintln!("ling3: {x}");
                }
                None
            }
        }),
        threads: var("NS_LING3_CPU_THREADS").unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get())),
        follow: var::<u32>("NS_LING3_FOLLOW").map_or(push == 0, |v| v != 0),
        prefetch: var::<u8>("NS_LING3_PREFETCH").unwrap_or(1) != 0,
        cpu_share: var::<f32>("NS_LING3_CPU_SHARE").unwrap_or(1.0).max(0.0),
        ahead_rows: var::<usize>("NS_LING3_AHEAD_ROWS").unwrap_or(crate::moe::AHEAD_ROWS),
        draft: draft.clone(),
        draft_max: var("NS_LING3_DRAFT_MAX").unwrap_or(4usize).clamp(1, crate::draft::BLOCK),
        draft_min: var("NS_LING3_DRAFT_MIN").unwrap_or(0.4),
        // (the checks' 2-row passes need it too: NS_LING3_VERIFY=1)
        verify: echo.is_some() || draft.is_some() || var::<u8>("NS_LING3_VERIFY").unwrap_or(0) != 0,
        units: var::<u8>("NS_LING3_UNITS").unwrap_or(0) != 0,
        link: var::<f32>("NS_LING3_LINK").unwrap_or(0.0).clamp(0.0, 1.0),
        push,
        skip: ["NS_LING3_SKIP_RAM", "NS_LING3_SKIP_FILE"].map(|k| var(k).unwrap_or(0.0)),
        force: std::env::var_os("NS_LING3_FORCE").map(Into::into),
        stages: var::<u8>("NS_LING3_STAGES").unwrap_or(0) != 0,
    })
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    let g = gpus.first().ok_or_else(|| e("no GPU"))?;
    let has_draft = std::env::var_os("NS_LING3_DRAFT").is_some_and(|v| !v.is_empty() && v != "0");
    let echo = EchoPol::of_env(has_draft);
    if let Some(p) = echo {
        log(format!("ling3 echo: {p:?}"));
    }
    let m = Model::load(f, g, options(o)?, log)?;
    Ok(Box::new(Served { m, work: Mutex::new(()), echo }))
}

fn kernels(model: &Path, gpu: usize) -> std::result::Result<(), String> {
    crate::selftest::run(model, gpu)
}

/// A session's state in host memory (`Engine::save`)
pub struct Ck(Saved);

impl CheckpointState for Ck {
    fn pos(&self) -> usize {
        self.0.pos
    }
    fn bytes(&self) -> usize {
        self.0.bytes()
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.0.write_to(w)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct Served<'g> {
    m: Model<'g>,
    work: Mutex<()>,
    echo: Option<EchoPol>,
}

/// When the conversation's own continuation is drafted: its match at least `min` tokens long with at least `share` of the votes, `max`
/// drafts at most
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EchoPol {
    pub min: usize,
    pub max: usize,
    pub share: f32,
}

impl EchoPol {
    fn of_env(has_draft: bool) -> Option<EchoPol> {
        let on = match var::<u8>("NS_LING3_ECHO") {
            Some(v) => v != 0,
            None => has_draft,
        };
        on.then(|| EchoPol {
            min: var("NS_LING3_ECHO_MIN").unwrap_or(12usize).clamp(2, crate::echo::REACH),
            max: var("NS_LING3_ECHO_MAX").unwrap_or(5usize).clamp(1, VERIFY - 1),
            share: var("NS_LING3_ECHO_SHARE").unwrap_or(0.5),
        })
    }
}

impl SessionState for Sess {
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

/// Generation from a fed prompt: the logits to draw the next token from, or the drawn token not fed yet
struct LingDecoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    echo: Option<EchoPol>,
    /// the conversation's index for echoes (built at the first step from the session's tokens)
    ix: crate::echo::Echo,
    /// echoes verified, accepted
    counts: (u64, u64),
    /// the drafter asked where there is no echo; its drafts verified, accepted
    draft: bool,
    drafts: (u64, u64),
}

impl DecoderState for LingDecoder {
    fn drafts(&self) -> (u64, u64) {
        self.drafts
    }
    fn lookup_drafts(&self) -> (u64, u64) {
        self.counts
    }
    fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn sess_mut(s: &mut Session) -> Result<&mut Sess> {
    s.get_mut().ok_or_else(|| e("a session of another engine"))
}

impl Served<'_> {
    fn decode(&self, logits: Option<Vec<f32>>, next: Option<u32>, draft: bool) -> Decoder {
        Decoder::new(LingDecoder { logits, next, echo: self.echo.filter(|_| draft), ix: Default::default(), counts: (0, 0), draft: draft && self.m.has_drafter(), drafts: (0, 0) })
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
        self.m.dense_bytes.0 as u64
    }
    fn has_draft(&self) -> bool {
        self.echo.is_some() || self.m.has_drafter()
    }
    fn prefill_chunk(&self) -> usize {
        self.m.opt.group
    }
    fn max_verify(&self) -> usize {
        if self.m.opt.verify { VERIFY } else { 1 }
    }
    fn cache_fingerprint(&self) -> String {
        "ling3 f16 nsling31".into()
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(self.m.session(max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let _w = self.work.lock().unwrap_or_else(|x| x.into_inner());
        self.m.reset(sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let _w = self.work.lock().unwrap_or_else(|x| x.into_inner());
        let src: &Sess = src.get().ok_or_else(|| e("a session of another engine"))?;
        self.m.copy_session(sess_mut(dst)?, src)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.forward_rows(s, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let g = self.m.opt.group;
        let mut at = 0;
        while tokens.len() - at > g {
            self.forward_rows(s, &tokens[at..at + g], 0, &mut *tap)?;
            at += g;
            if stop(at) {
                return Ok((at, Vec::new()));
            }
        }
        Ok((tokens.len(), self.feed(s, &tokens[at..], tap)?))
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        self.feed(s, tokens, tap)
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap_or_else(|x| x.into_inner());
        self.m.pass(sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let _w = self.work.lock().unwrap_or_else(|x| x.into_inner());
        self.m.rollback(sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.feed(s, &[*t], &mut *tap)?);
        }
        Ok(out)
    }
    fn batches(&self) -> bool {
        false
    }
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        self.decode(Some(logits), None, draft)
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        self.decode(None, Some(next), draft)
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<LingDecoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let l = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => l,
            (None, Some(x)) => {
                let _w = self.work.lock().unwrap_or_else(|x| x.into_inner());
                let s = sess_mut(s)?;
                let mut rows = vec![x];
                if let Some(p) = d.echo {
                    let room = s.max_ctx.saturating_sub(s.pos + 1);
                    d.ix.sync(&s.toks);
                    rows.extend(d.ix.chain(x, p.min, p.max.min(room), p.share));
                }
                let echoed = rows.len() > 1;
                if d.draft && !echoed {
                    rows.extend(self.m.drafts(s, x, VERIFY - 1)?);
                }
                // (a server ends the reply there: a session that has read on is no start of the next turn's conversation, which is then read anew)
                if let Some(i) = rows.iter().position(|t| self.m.ends.contains(t)) {
                    rows.truncate(i + 1);
                }
                let mut logits = self.m.pass(s, &rows, rows.len(), &mut *tap)?;
                if rows.len() == 1 {
                    logits.pop().unwrap_or_default()
                } else {
                    let p0 = s.pos - rows.len();
                    let mut out = Vec::with_capacity(rows.len());
                    for (i, l) in logits.iter().enumerate() {
                        let y = smp.sample(l);
                        out.push(y);
                        if rows.get(i + 1) != Some(&y) {
                            break;
                        }
                    }
                    if out.len() < rows.len() {
                        self.m.rollback(s, out.len())?;
                    }
                    debug_assert_eq!(s.pos, p0 + out.len());
                    let (tried, kept) = (rows.len() as u64 - 1, out.len() as u64 - 1);
                    if echoed {
                        d.ix.tell(tried as usize, kept as usize);
                        d.counts = (d.counts.0 + tried, d.counts.1 + kept);
                    } else {
                        d.drafts = (d.drafts.0 + tried, d.drafts.1 + kept);
                        self.m.times.lock().unwrap_or_else(|x| x.into_inner()).kept += kept;
                    }
                    d.next = out.last().copied();
                    return Ok(out);
                }
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        let y = smp.sample(&l);
        d.next = Some(y);
        Ok(vec![y])
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let _w = self.work.lock().unwrap_or_else(|x| x.into_inner());
        let s: &Sess = s.get().ok_or_else(|| e("a session of another engine"))?;
        Ok(Checkpoint::new(Ck(self.m.save(s)?)))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let _w = self.work.lock().unwrap_or_else(|x| x.into_inner());
        let k = ck.get::<Ck>().ok_or_else(|| e("a checkpoint of another engine"))?;
        self.m.restore(sess_mut(s)?, &k.0)
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(Ck(Saved::read_from(r)?)))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let g = self.m.gpu();
        let (total, free) = g.memory().unwrap_or((0, None));
        let s = self.m.store.lock().unwrap_or_else(|x| x.into_inner()).slots();
        vec![GpuInfo { index: g.index, name: g.name.clone(), pci: g.pci.clone(), total, free, layers: (0, self.m.hp.n_layer as u64), expert_slots: s.0, host_slots: s.2 }]
    }
    fn expert_stats(&self) -> ExpertStats {
        let s = self.m.store.lock().unwrap_or_else(|x| x.into_inner()).stats;
        ExpertStats { vram_hits: s.vram_hits, swapped_in: s.uploads, from_host: s.host, read_direct: s.demand_reads, prefetched: s.fetched, prefetch_used: s.fetch_used }
    }
    fn save_profile(&self, path: &Path) -> std::io::Result<usize> {
        let (p, n) = {
            let st = self.m.store.lock().unwrap_or_else(|x| x.into_inner());
            (st.profile(), st.experts)
        };
        p.write(path, n)
    }
    fn report(&self, _tokens: usize) -> Vec<String> {
        report(&self.m)
    }
}

/// Where the time went since the load, and what the store did
pub fn report(m: &Model) -> Vec<String> {
    let (s, slots) = {
        let st = m.store.lock().unwrap_or_else(|x| x.into_inner());
        (st.stats, st.slots())
    };
    let t = *m.times.lock().unwrap_or_else(|x| x.into_inner());
    let mut v = Vec::new();
    if t.steps > 0 {
        let (n, ms) = (t.steps as f64, |x: f64| x * 1e3 / t.steps as f64);
        v.push(format!("ling3 decode: {} steps of {:.2} rows, {:.1} ms a step: card before the routing {:.1}, routing {:.1}, store {:.1}, launches {:.1}, host's experts {:.1} (busy {:.1}), head {:.1}", t.steps,
                       t.step_rows as f64 / n, ms(t.step_s), ms(t.wait_s), ms(t.route_s), ms(t.place_s), ms(t.launch_s), ms(t.host_s), ms(t.busy_s), ms(t.head_s)));
        v.push(format!("ling3 experts a step: {:.1} in VRAM, {:.1} the host's, {:.1} copied to the card; {:.2} read on demand, {:.2} ahead ({:.0}% of them used); {:.1} ms waited for reads; {:.1} copied to the card ahead ({:.0}% of them used)", s.vram_hits as f64 / n,
                       s.host as f64 / n, s.uploads as f64 / n, s.demand_reads as f64 / n, s.fetched as f64 / n, 100.0 * s.fetch_used as f64 / s.fetched.max(1) as f64, ms(s.demand_s + t.late_s), s.pushed as f64 / n, 100.0 * s.push_used as f64 / s.pushed.max(1) as f64));
        if m.opt.skip != [0.0; 2] {
            v.push(format!("ling3 left out a step (lossy: NS_LING3_SKIP_*): {:.1} uses of experts in RAM, {:.1} of experts only in the file", t.skipped[0] as f64 / n, t.skipped[1] as f64 / n));
        }
        if m.opt.stages {
            v.push(format!("ling3 stages, the card waited for after each: KDA {:.1} ms, sparse attention {:.1}, dense layers {:.1}, routed layers {:.1}", ms(t.stage_s[0]), ms(t.stage_s[1]), ms(t.stage_s[2]), ms(t.stage_s[3])));
        }
    }
    if t.drafts > 0 {
        let n = t.drafts as f64;
        v.push(format!("ling3 drafts: {} blocks, {:.1} ms each, {:.2} drafts a block; {:.0}% of them kept", t.drafts, t.draft_s * 1e3 / n, t.drafted as f64 / n, 100.0 * t.kept as f64 / t.drafted.max(1) as f64));
    }
    if t.prompts > 0 {
        v.push(format!("ling3 prompts: {} rows in {} passes, {:.1} s ({:.0} tok/s): card before the routing {:.1}, reads {:.1}, experts {:.1} (the host's part {:.1})", t.prompt_rows, t.prompts, t.prompt_s,
                       t.prompt_rows as f64 / t.prompt_s, t.p_wait_s, t.p_scan_s, t.p_experts_s, t.p_host_s));
        v.push(format!("ling3 prompts' experts: {} found in VRAM, {} copied there, {} the host's; {} read before their layer ({:.1} s), {} ahead of it ({:.1} s waited)", s.scan_hits, s.scan_uploads, s.scan_host,
                       s.scan_reads, s.scan_read_s, s.ahead, s.ahead_wait_s));
    }
    v.push(format!("ling3 memory: {} expert slots in VRAM ({} while a prompt is read), {} of {} in RAM; {:.1} GB read ({} reads through the page cache); work memory {:.2} GiB used at most, {} buffers past it", slots.0,
                   slots.1, slots.2, slots.3, s.read_bytes as f64 / 1e9, s.cached_reads, m.work_peak().0 as f64 / GIB, m.work_peak().1));
    v
}
