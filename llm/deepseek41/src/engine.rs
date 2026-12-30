//! The registry entry: `nextcuda info` reads and checks the file and prints the memory plan for the device and the machine;
//! `nextcuda kernels` runs the decoders and products on the file's own matrices; `load` is phase 2's.

use std::any::Any;
use std::ffi::c_int;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nextcuda_core::{At, DevBuf, EngineOption, Gpu, Result};
use nextcuda_gguf::{GType, Gguf};
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, ExpertStats, GpuInfo, LoadOptions, Sampler, Session, SessionState, Tap};

use crate::forward::{HostExperts, Model, Saved, Sess, CHUNK};
use crate::model::{self, Drafter, Hp, ARCH};
use crate::plan::{self, Machine, Want};
use crate::{e, ffi};

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "ctx", env: "NS_DS41_CTX", value: "TOKENS", help: "the context `nextcuda info` plans the compressed rows for (default 65536)", at: At::Load },
    EngineOption { name: "chunk", env: "NS_DS41_CHUNK", value: "ROWS", help: "rows a prompt pass takes at most, and the plan sets work buffers aside for (default 1024; 16 to 2048)", at: At::Load },
    EngineOption { name: "reserve-mib", env: "NS_DS41_RESERVE_MIB", value: "MIB", help: "VRAM kept free beside the weights, the caches and the experts (default 300)", at: At::Load },
    EngineOption { name: "keep-free-gib", env: "NS_DS41_KEEP_FREE_GIB", value: "GIB", help: "RAM left to the machine and its page cache beside the page-locked experts (default 12)", at: At::Load },
    EngineOption { name: "pin-gib", env: "NS_DS41_PIN_GIB", value: "GIB", help: "page-locked RAM for experts at most (default: what the machine can give)", at: At::Load },
    EngineOption { name: "plan-gpu", env: "NS_DS41_PLAN_GPU", value: "N", help: "the GPU whose memory `nextcuda info` plans for (default 0)", at: At::Load },
    EngineOption { name: "drafter", env: "NS_DS41_DRAFTER", value: "FILE", help: "the DSpark drafter (default: the *DSpark*.gguf beside the model; none: no drafts)", at: At::Load },
    EngineOption { name: "draft-max", env: "NS_DS41_DRAFT_MAX", value: "N", help: "rows of a draft block, and drafts a verify pass takes at most (default 3, as llama.cpp; at most the drafter's 5; 0: no drafts)", at: At::Load },
    EngineOption { name: "draft-p-min", env: "NS_DS41_DRAFT_P_MIN", value: "P", help: "a block is cut before its first draft of a confidence below P (default 0: never, as llama.cpp's --spec-draft-p-min)", at: At::Load },
    EngineOption { name: "cpu-threads", env: "NS_DS41_CPU_THREADS", value: "N", help: "host threads of the experts the host multiplies, the drafter's too (default: every CPU the process may use)", at: At::Load },
    EngineOption { name: "cpu-experts", env: "NS_DS41_CPU_EXPERTS", value: "0|1", help: "1 (default): routed experts not in VRAM multiplied by the host where they lie in RAM; 0: every one copied to the card", at: At::Load },
    EngineOption { name: "cpu-rows", env: "NS_DS41_CPU_ROWS", value: "N", help: "an expert more rows of a pass take than this goes to the card (default 8)", at: At::Load },
    EngineOption { name: "prefetch", env: "NS_DS41_PREFETCH", value: "0|1", help: "a decode step reads the experts it guesses the next layer takes (that layer's router on this one's input) while this one computes (default 1)", at: At::Load },
    EngineOption { name: "expert-math", env: "NS_DS41_EXPERT_MATH", value: "q8|f32", help: "q8 (default): the card's expert products the host's int8 ones bit for bit, so that where an expert is multiplied does not change the result; f32: float32 on the card", at: At::Load },
    EngineOption { name: "echo", env: "NS_DS41_ECHO", value: "0|1", help: "drafts taken from the conversation itself where its last tokens stood before (prompt lookup), verified as the drafter's are: the same text, fewer passes on copies (default 0)", at: At::Load },
    EngineOption { name: "echo-min", env: "NS_DS41_ECHO_MIN", value: "N", help: "with echo: tokens the context's end must match there at least, 2 to 24 (default 12)", at: At::Load },
    EngineOption { name: "echo-max", env: "NS_DS41_ECHO_MAX", value: "N", help: "with echo: echoes a step drafts at most, 1 to 7 (default 5)", at: At::Load },
    EngineOption { name: "echo-share", env: "NS_DS41_ECHO_SHARE", value: "P", help: "with echo: the share of the earlier places' votes an echo needs (default 0.5)", at: At::Load },
    EngineOption { name: "echo-seq", env: "NS_DS41_ECHO_SEQ", value: "LIST", help: "a bench's echo setting for each decoder in turn, cycling: 0 (none) or MIN:MAX:SHARE, comma-separated (default: the echo options for all)", at: At::Load },
    EngineOption { name: "rows-silo", env: "NS_DS41_ROWS_SILO", value: "1", help: "a draft's check (a pass of 2 to 8 rows) on the silo's few-row products: the same bits, the weights decoded once for the rows (default off)", at: At::Load },
    EngineOption { name: "upload", env: "NS_DS41_UPLOAD", value: "SHARE", help: "of the experts the host would multiply, the share copied to the card all the same, so that VRAM follows what is used (default 0.15)", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "DeepSeek-V4.1-Flash (compressed sparse attention, hyper-connections, 384 experts a layer, Engram), one card, the host and the drive",
                 load, info, kernels: Some(kernels), chat: nextcuda_tok::deepseek41_chat, options: OPTIONS, prepare: None }
}

fn var<T: std::str::FromStr>(k: &str) -> Option<T> {
    std::env::var(k).ok().filter(|v| !v.is_empty())?.parse().ok()
}

impl Want {
    pub fn of_env() -> Want {
        Want {
            ctx: var("NS_DS41_CTX").unwrap_or(65536),
            sessions: 1,
            chunk: var("NS_DS41_CHUNK").unwrap_or(CHUNK),
            reserve: var::<u64>("NS_DS41_RESERVE_MIB").unwrap_or(300) << 20,
            keep_free: var::<u64>("NS_DS41_KEEP_FREE_GIB").unwrap_or(12) << 30,
            pin_cap: var::<u64>("NS_DS41_PIN_GIB").map(|g| g << 30),
            expert_cap: None,
        }
    }
}

/// The device's memory as it reports it, without opening it (None: no kernel library, no such GPU)
fn device_mib(index: usize) -> Option<u64> {
    nextcuda_core::api().ok()?.device_info(index).ok()?.vram_mb
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let hp = Hp::of(f).map_err(|x| x.0)?;
    let layers = hp.layers(f).map_err(|x| x.0)?;
    let mut s = format!("{ARCH}: {} layers of {}, {} heads of {} (rope on {}), q rank {}, window {}; {} of {} experts of {} and {} shared; vocabulary {}; trained context {}\n",
                        hp.n_layer, hp.n_embd, hp.n_head, hp.head_dim, hp.rope_dims, hp.q_lora, hp.window, hp.n_used, hp.n_expert, hp.ffn_expert, hp.n_shared,
                        hp.n_vocab, hp.ctx_train);
    s += &format!("  hyper-connections {} (Sinkhorn {}, eps {:e}); rms eps {:e}; rope base {} / compressed {} with YaRN x{} from {}\n", hp.hc, hp.hc_iters, hp.hc_eps,
                  hp.eps, hp.rope_base, hp.comp_rope_base, hp.yarn_factor, hp.yarn_orig_ctx);
    s += &format!("  compressed rows written by layers {:?}; indexer ({} heads of {}, top {}) on {:?}, candidates from layer {} ({} blocks of {})\n", hp.kv_sources,
                  hp.idx_heads, hp.idx_dim, hp.idx_top_k, hp.idx_sources, hp.cand_source.map_or("-".into(), |c| c.to_string()), hp.cand_blocks, hp.cand_block);
    for l in &layers {
        let role = [(l.compressor, "compressor"), (l.indexer, "indexer"), (l.cand_source, "candidate source"), (l.use_cand, "inside candidates")]
            .iter().filter(|x| x.0).map(|x| x.1).collect::<Vec<_>>().join(", ");
        s += &format!("  layer {:>2}: ratio {}, rows of {:>2}, top-k of {:>2}{}{}; experts {}/{}\n", l.il, l.ratio, l.kv_src.map_or("-".into(), |x| x.to_string()),
                      l.topk_src.map_or("-".into(), |x| x.to_string()), if role.is_empty() { String::new() } else { format!(" ({role})") },
                      l.engram.map_or(String::new(), |m| format!("; Engram module {m} before it")), l.gate_ty.name(), l.down_ty.name());
    }
    if let Some(g) = &hp.engram {
        s += &format!("  Engram: {}-grams, {} heads each, rows of {}, before layers {:?}; pad {} -> {}\n", g.ngram, g.heads_per_ngram, g.dim, g.layers, g.pad_id,
                      g.token_map.get(g.pad_id as usize).copied().unwrap_or(-1));
    }
    let drafter = model::drafter_path(f).map(|p| Drafter::open(&p));
    match &drafter {
        Some(Ok(d)) => s += &format!("  drafter: {}\n", d.path.display()),
        Some(Err(x)) => s += &format!("  drafter: {}\n", x.0),
        None => s += "  drafter: none beside the model\n",
    }
    for x in model::check(f, &hp, &layers) {
        s += &format!("  {x}\n");
    }
    let (ram_available, ram_total) = Machine::host();
    let gpu: usize = var("NS_DS41_PLAN_GPU").unwrap_or(0);
    let m = Machine { vram: device_mib(gpu).map(|mb| mb << 20), ram_available, ram_total };
    let mut w = Want::of_env();
    let chunk = w.chunk.clamp(16, 2048);
    w.reserve += crate::forward::group_bytes(&hp, &layers, chunk, crate::forward::group_k_env(w.ctx, chunk, matches!(drafter, Some(Ok(_)))));
    let p = plan::plan(f, &hp, &layers, drafter.as_ref().and_then(|d| d.as_ref().ok()), &w, &m);
    s += &format!("for a context of {} on GPU {gpu}, with {:.1} of {:.1} GiB of RAM available:\n{p}", w.ctx, ram_available as f64 / (1u64 << 30) as f64,
                  ram_total as f64 / (1u64 << 30) as f64);
    Ok(s)
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    let g = gpus.first().ok_or_else(|| e("no GPU"))?;
    let hp = Hp::of(f)?;
    let layers = hp.layers(f)?;
    let mut w = Want::of_env();
    w.ctx = if o.kv.0 == usize::MAX { 16384 } else { o.kv.0.max(256) };
    // (NS_DS41_GROUP_CHUNKS' buffers: Model::load adds them to the reserve, knowing the drafter)
    // page-locked RAM for experts: the option, else the plan's share of what the machine has
    let (ram_available, ram_total) = Machine::host();
    let m = Machine { vram: None, ram_available, ram_total };
    // the drafter: when asked for, found and drafting at all
    let dmax: usize = var("NS_DS41_DRAFT_MAX").unwrap_or(3);
    let dpath = model::drafter_path(f).filter(|p| o.draft && dmax > 0 && p.as_os_str() != "none");
    let dmeta = dpath.as_deref().map(Drafter::open).transpose()?;
    // (a mirror of 0 - `llm check` on one card - is no answer: the store needs RAM slots under the file's reads)
    let pin = match (o.mirror_bytes.filter(|&b| b > 0), w.pin_cap) {
        (Some(b), c) => c.map_or(b as u64, |c| c.min(b as u64)),
        (None, Some(c)) => c,
        (None, None) => plan::plan(f, &hp, &layers, dmeta.as_ref(), &w, &m).pinned_experts,
    };
    let threads = var("NS_DS41_CPU_THREADS").unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let hx = HostExperts {
        threads,
        on: var::<u8>("NS_DS41_CPU_EXPERTS").unwrap_or(1) != 0,
        rows: var("NS_DS41_CPU_ROWS").unwrap_or(8),
        upload: var::<f32>("NS_DS41_UPLOAD").unwrap_or(0.15).clamp(0.0, 1.0),
        q8: std::env::var("NS_DS41_EXPERT_MATH").as_deref() != Ok("f32"),
        prefetch: var::<u8>("NS_DS41_PREFETCH").unwrap_or(1) != 0,
    };
    let mut model = Model::load(f, g, o.expert_bytes.map(|b| b as u64), pin, w.reserve, w.ctx, w.chunk, dpath.as_deref(), hx, log)?;
    // NS_DS41_VISION: the projector (opt-in; the card names it)
    if let Some(vp) = f.paths.first().and_then(|p| crate::vision::path_of(p)) {
        let v = crate::vision::Vision::open(&vp, f, model.hp.n_layer, model.hp.n_embd)?;
        log(format!("deepseek41 vision: {} ({} blocks of {}, rows of {}; image biases in {} layers; the tower's weights read when a picture comes)",
                    vp.display(), v.cfg.layers, v.cfg.dim, v.cfg.out, v.biased_layers()));
        model.vision = Some(v);
    }
    let block = model.draft.as_ref().map_or(0, |d| d.block);
    let pol = Policy { max: dmax.min(block), p_min: var("NS_DS41_DRAFT_P_MIN").unwrap_or(0.0) };
    let echo = EchoPol::of_env();
    let echo_seq = std::env::var("NS_DS41_ECHO_SEQ").ok().filter(|v| !v.trim().is_empty()).map(|v| EchoPol::list(&v)).transpose()?.unwrap_or_default();
    if echo.is_some() || !echo_seq.is_empty() {
        log(format!("deepseek41 echo: {echo:?}{}", if echo_seq.is_empty() { String::new() } else { format!(", decoders in turn {echo_seq:?}") }));
    }
    // NS_DS41_ROWS_SEQ: a bench's NS_DS41_ROWS_SILO for each decoder in turn (0 or 1, comma-separated)
    let rows_seq: Vec<u8> = std::env::var("NS_DS41_ROWS_SEQ").ok().map(|v| v.split(',').filter_map(|x| match x.trim() { "0" => Some(1), "1" => Some(2), _ => None }).collect()).unwrap_or_default();
    if !rows_seq.is_empty() {
        log(format!("deepseek41 few-row products: decoders in turn {rows_seq:?} (1 off, 2 on)"));
    }
    // NS_DS41_ROWS_GROUP_SEQ: a bench's NS_DS41_ROWS_GROUP for each decoder in turn (0 or 1, comma-separated)
    let group_seq: Vec<u8> = std::env::var("NS_DS41_ROWS_GROUP_SEQ").ok().map(|v| v.split(',').filter_map(|x| match x.trim() { "0" => Some(1), "1" => Some(2), _ => None }).collect()).unwrap_or_default();
    if !group_seq.is_empty() {
        log(format!("deepseek41 few-row expert groups: decoders in turn {group_seq:?} (1 off, 2 on)"));
    }
    Ok(Box::new(Served { m: model, pol, work: Mutex::new(()), last: Mutex::new(Default::default()), echo, echo_seq, decoders: AtomicUsize::new(0), rows_seq, group_seq }))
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
    pol: Policy,
    work: Mutex<()>,
    /// NS_DS41_TRACE: the counts at the last session's start
    last: Mutex<(crate::forward::Times, crate::store::Stats)>,
    /// NS_DS41_ECHO: drafts from the conversation; NS_DS41_ECHO_SEQ: a setting for each decoder in turn (a bench's)
    echo: Option<EchoPol>,
    echo_seq: Vec<Option<EchoPol>>,
    decoders: AtomicUsize,
    /// NS_DS41_ROWS_SEQ: forward::ROWS_FORCE for each decoder in turn (a bench's)
    rows_seq: Vec<u8>,
    /// NS_DS41_ROWS_GROUP_SEQ: forward::GROUP_FORCE for each decoder in turn (a bench's)
    group_seq: Vec<u8>,
}

/// When the conversation's own continuation is drafted: its match at least `min` tokens long with at least `share` of the
/// votes, `max` drafts at most
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EchoPol {
    pub min: usize,
    pub max: usize,
    pub share: f32,
}

/// A verify pass's rows at most (`Engine::max_verify`)
const VERIFY: usize = 8;

impl EchoPol {
    fn of_env() -> Option<EchoPol> {
        (var::<u8>("NS_DS41_ECHO").unwrap_or(0) != 0).then(|| EchoPol {
            min: var("NS_DS41_ECHO_MIN").unwrap_or(12usize).clamp(2, crate::echo::REACH),
            max: var("NS_DS41_ECHO_MAX").unwrap_or(5usize).clamp(1, VERIFY - 1),
            share: var("NS_DS41_ECHO_SHARE").unwrap_or(0.5),
        })
    }
    /// "0,12:5:0.5,...": none, or MIN:MAX:SHARE
    fn list(v: &str) -> Result<Vec<Option<EchoPol>>> {
        v.split(',').map(|x| {
            let x = x.trim();
            if x == "0" {
                return Ok(None);
            }
            let f: Vec<&str> = x.split(':').collect();
            match f[..] {
                [a, b, c] => match (a.parse::<usize>(), b.parse::<usize>(), c.parse::<f32>()) {
                    (Ok(a), Ok(b), Ok(c)) => Ok(Some(EchoPol { min: a.clamp(2, crate::echo::REACH), max: b.clamp(1, VERIFY - 1), share: c })),
                    _ => Err(e(format!("NS_DS41_ECHO_SEQ: {x:?} is not MIN:MAX:SHARE"))),
                },
                _ => Err(e(format!("NS_DS41_ECHO_SEQ: {x:?} is not 0 or MIN:MAX:SHARE"))),
            }
        }).collect()
    }
}

/// How a block is drafted and cut: `max` rows (0: no drafts), cut before the first draft whose confidence is below `p_min`
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub max: usize,
    pub p_min: f32,
}

impl Policy {
    pub fn cut(&self, block: &[(u32, f32)]) -> usize {
        block.iter().take(self.max).take_while(|x| x.1 >= self.p_min).count()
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
pub struct Ds41Decoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    draft: bool,
    /// drafts verified, accepted
    counts: (u64, u64),
    /// the conversation's index for echoes (built at the first step from the session's tokens), when they are drafted
    echo: Option<EchoPol>,
    ix: crate::echo::Echo,
    /// steps, those with echoes, echoes verified, accepted
    ecount: (u64, u64, u64, u64),
}

impl Ds41Decoder {
    fn new(logits: Option<Vec<f32>>, next: Option<u32>, draft: bool, echo: Option<EchoPol>) -> Ds41Decoder {
        Ds41Decoder { logits, next, draft, counts: (0, 0), echo, ix: Default::default(), ecount: (0, 0, 0, 0) }
    }
}

impl Drop for Ds41Decoder {
    fn drop(&mut self) {
        // NS_DS41_ECHO_STATS=1: a bench's line for each generation
        if self.echo.is_some() && std::env::var("NS_DS41_ECHO_STATS").as_deref() == Ok("1") {
            let (n, k, t, a) = self.ecount;
            eprintln!("[deepseek41 echo {:?}: {n} steps, {k} with echoes ({:.1}%), {a} of {t} echoes accepted]", self.echo.unwrap(), 100.0 * k as f64 / n.max(1) as f64);
        }
    }
}

impl DecoderState for Ds41Decoder {
    fn drafts(&self) -> (u64, u64) {
        self.counts
    }
    fn lookup_drafts(&self) -> (u64, u64) {
        (self.ecount.2, self.ecount.3)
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
    /// A new decoder's echo setting: NS_DS41_ECHO_SEQ's next, else NS_DS41_ECHO's
    fn echo_pol(&self) -> Option<EchoPol> {
        let i = self.decoders.fetch_add(1, Ordering::Relaxed);
        if !self.rows_seq.is_empty() {
            crate::forward::ROWS_FORCE.store(self.rows_seq[i % self.rows_seq.len()], Ordering::Relaxed);
        }
        if !self.group_seq.is_empty() {
            crate::forward::GROUP_FORCE.store(self.group_seq[i % self.group_seq.len()], Ordering::Relaxed);
        }
        if self.echo_seq.is_empty() {
            return self.echo;
        }
        self.echo_seq[i % self.echo_seq.len()]
    }

    /// NS_DS41_TRACE=1: at each new session (a request read from its start), what the engine did since the last one -
    /// the times and the store's counts as differences, the token hashes, the RAM slots held - one line on stderr
    fn trace(&self) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("NS_DS41_TRACE").as_deref() == Ok("1")) {
            return;
        }
        let (st, slots, mut waits) = {
            let mut s = self.m.store.lock().unwrap();
            (s.stats, s.slots(), std::mem::take(&mut s.waits))
        };
        waits.sort_by(f32::total_cmp);
        let p95 = waits.get(waits.len() * 95 / 100).copied().unwrap_or(0.0);
        // NS_DS41_HOST_TIMES: the one-row host pieces since the last line (taken: they start again from zero)
        let pieces = if crate::cpu::piece_times() {
            let p: Vec<String> = crate::cpu::PIECES.iter().map(|a| format!("{:.3}", a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9)).collect();
            format!(" | host-pieces act {} gate-up {} mid {} down {} reorder {}", p[0], p[1], p[2], p[3], p[4])
        } else {
            String::new()
        };
        let mut tm = self.m.times.lock().unwrap();
        let mut last = self.last.lock().unwrap();
        let (t0, s0) = *last;
        // NS_DS41_ENGRAM_TIMES: the Engram reads since the last line, one-row calls then prompt passes
        let eng = if std::env::var("NS_DS41_ENGRAM_TIMES").as_deref() == Ok("1") {
            let f = |k: usize| -> String {
                let x: Vec<f64> = (0..7).map(|i| tm.engram_x[k][i] - t0.engram_x[k][i]).collect();
                format!("calls {} rows {} distinct {} read {:.3} slow {} in {:.3} rest {:.3}", x[0], x[1], x[2], x[3], x[4], x[5], x[6])
            };
            format!(" | engram one-row ({}) prompt ({})", f(0), f(1))
        } else {
            String::new()
        };
        let eng = if crate::forward::decode_times() {
            let mut out = String::from(" | decode-times (bucket: calls, ms a call: next sync wait, host, card upload-wait, products, shared)");
            for b in 0..12 {
                let x: Vec<f64> = (0..6).map(|i| tm.dec[b][i] - t0.dec[b][i]).collect();
                if x[0] > 0.0 {
                    let ms = |v: f64| 1e3 * v / x[0];
                    out += &format!(" c{}u{}: {} {:.3} {:.3} {:.3} {:.3} {:.3};", b / 3, b % 3, x[0], ms(x[1]), ms(x[2]), ms(x[3]), ms(x[4]), ms(x[5]));
                }
            }
            eng + &out
        } else {
            eng
        };
        // NS_DS41_GPU_TIMES: the sampled one-row passes' pieces since the last line (reset), a layer class and context each
        let eng = if crate::forward::gpu_times() {
            use crate::forward::{gdec_at, GCLASSES, GPIECES};
            let mut g = self.m.gdec.lock().unwrap();
            let mut out = String::from(" | gpu-dec (piece class ctx: samples, us a sample: card, cpu submits, exposed in the readback wait, card lag; starved %)");
            for (p, name) in GPIECES.iter().enumerate() {
                for (cl, cn) in GCLASSES.iter().enumerate() {
                    for long in 0..2 {
                        let x = g[gdec_at(p, cl, long)];
                        if x[0] > 0.0 {
                            let us = |v: f64| 1e6 * v / x[0];
                            out += &format!(" {name} {cn} {}: {} {:.1} {:.1} {:.1} {:.1} {:.0}%;", ["short", "long"][long], x[0], us(x[1]), us(x[2]), us(x[3]), us(x[4]), 100.0 * x[5] / x[0]);
                        }
                    }
                }
            }
            g.iter_mut().for_each(|v| *v = [0.0; 6]);
            eng + &out
        } else {
            eng
        };
        let d = |a: f64, b: f64| format!("{:.3}", a - b);
        eprintln!("[ds41 trace: tokens {} passes {} multi {} chunks {} one-row {} last-chunk {} prompt-hash {:016x} fed-hash {:016x} | mv1 {} mv1-many {} attend1 {} | \
                   total {} layers {} ffn {} experts {} host {} card {} place {} tail {} (tiles {} small-copy {} queue {}) gpu (upload-wait {} experts {} shared {}) | vram-hits {} ram-hits {} host-experts {} uploads {} reads {} read-MB {} read {} \
                   cached {} ahead {} ahead-wait {} fetched {} fetch-used {} fetch-wait {} (none {} in {}, part {} in {}, all {} in {}, p95 {:.4}) demand {} in {} | slots vram {} ram {} tail-takes {} in {} tail-hits {} spawns {} readback1 {} wall {:.3} cpu {:.3}{}{}]",
                  tm.tokens - t0.tokens, tm.passes - t0.passes, tm.multi_passes - t0.multi_passes, tm.multi_chunks - t0.multi_chunks, tm.one_row_chunks - t0.one_row_chunks,
                  tm.last_chunk, tm.prompt_hash, tm.fed_hash, tm.mv1 - t0.mv1, tm.mv1_many - t0.mv1_many, tm.attend1 - t0.attend1, d(tm.total_s, t0.total_s),
                  d(tm.layers_s, t0.layers_s), d(tm.ffn_s, t0.ffn_s), d(tm.experts_s, t0.experts_s), d(tm.host_s, t0.host_s), d(tm.card_s, t0.card_s), d(tm.place_s, t0.place_s),
                  d(tm.tail_s, t0.tail_s), d(tm.ex_s[0], t0.ex_s[0]), d(tm.ex_s[1], t0.ex_s[1]), d(tm.ex_s[2], t0.ex_s[2]), d(tm.gpu_s[0], t0.gpu_s[0]), d(tm.gpu_s[1], t0.gpu_s[1]), d(tm.gpu_s[2], t0.gpu_s[2]), st.vram_hits - s0.vram_hits, st.ram_hits - s0.ram_hits, st.host - s0.host, st.uploads - s0.uploads, st.reads - s0.reads,
                  (st.read_bytes - s0.read_bytes) >> 20, d(st.read_s, s0.read_s), st.cached_reads - s0.cached_reads, st.ahead - s0.ahead, d(st.ahead_wait_s, s0.ahead_wait_s),
                  st.fetched - s0.fetched, st.fetch_used - s0.fetch_used, d(st.fetch_wait_s, s0.fetch_wait_s),
                  d(st.fetch_wait_by[0], s0.fetch_wait_by[0]), st.fetch_calls_by[0] - s0.fetch_calls_by[0], d(st.fetch_wait_by[1], s0.fetch_wait_by[1]),
                  st.fetch_calls_by[1] - s0.fetch_calls_by[1], d(st.fetch_wait_by[2], s0.fetch_wait_by[2]), st.fetch_calls_by[2] - s0.fetch_calls_by[2], p95,
                  st.demand_reads - s0.demand_reads, d(st.sync_read_s, s0.sync_read_s), slots.0, slots.1, st.tail_takes - s0.tail_takes, d(st.tail_take_s, s0.tail_take_s), st.tail_hits - s0.tail_hits, {
                      static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                      let n = crate::store::SPAWNS.load(std::sync::atomic::Ordering::Relaxed);
                      n - LAST.swap(n, std::sync::atomic::Ordering::Relaxed)
                  }, tm.rb[0] - t0.rb[0], tm.rb[1] - t0.rb[1], tm.rb[2] - t0.rb[2], pieces, eng);
        tm.prompt_hash = 0;
        tm.fed_hash = 0;
        *last = (*tm, st);
    }
}

impl Engine for Served<'_> {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        0.0
    }
    fn has_draft(&self) -> bool {
        self.m.draft.is_some() && self.pol.max > 0
    }
    fn prefill_chunk(&self) -> usize {
        self.m.chunk
    }
    fn max_verify(&self) -> usize {
        VERIFY
    }
    fn cache_fingerprint(&self) -> String {
        // (the drafter's windows are part of a session: a checkpoint with them fits only an engine with the same drafter)
        match &self.m.draft {
            Some(d) => format!("deepseek41 f32 nsds41-1 drafter {}", d.path.file_name().and_then(|n| n.to_str()).unwrap_or("?")),
            None => "deepseek41 f32 nsds41-1".into(),
        }
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(self.m.session(max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        self.m.reset(sess_mut(s)?);
        if let Some(tr) = crate::forward::place_trace() {
            use std::io::Write;
            let pass = self.m.times.lock().unwrap().passes as u32;
            let mut w = tr.lock().unwrap();
            let _ = w.write_all(&[&pass.to_le_bytes()[..], &[0, 0, 255, 0, 0, 0, 0, 0, 0, 0]].concat());
            let _ = w.flush();
        }
        self.trace();
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let _w = self.work.lock().unwrap();
        let src: &Sess = src.get().ok_or_else(|| e("a session of another engine"))?;
        self.m.copy_session(sess_mut(dst)?, src)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.forward_rows(s, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], _stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        Ok((tokens.len(), self.feed(s, tokens, tap)?))
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        self.feed(s, tokens, tap)
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        self.m.pass(sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let _w = self.work.lock().unwrap();
        self.m.rollback_rows(sess_mut(s)?, keep)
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
        Decoder::new(Ds41Decoder::new(Some(logits), None, draft, self.echo_pol()))
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(Ds41Decoder::new(None, Some(next), draft, self.echo_pol()))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<Ds41Decoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let l = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => l,
            (None, Some(x)) if d.draft && (self.has_draft() || d.echo.is_some()) => {
                let _w = self.work.lock().unwrap();
                let s = sess_mut(s)?;
                let room = s.max_ctx.saturating_sub(s.pos + 1);
                let mut rows = vec![x];
                // the conversation's own continuation when its match is long enough, else the drafter's block: a block of
                // the policy's rows always (its rows see each other), as many of its drafts as are confident and fit
                let mut echoes = 0;
                if let Some(p) = d.echo {
                    d.ix.sync(&s.toks);
                    rows.extend(d.ix.chain(x, p.min, p.max.min(room), p.share));
                    echoes = rows.len() - 1;
                }
                if echoes == 0 && self.has_draft() {
                    let block = self.m.draft(s, x, self.pol.max, &mut *tap)?;
                    let n = self.pol.cut(&block).min(room);
                    rows.extend(block[..n].iter().map(|b| b.0));
                }
                let n = rows.len() - 1;
                let p0 = s.pos;
                let logits = self.m.pass(s, &rows, rows.len(), &mut *tap)?;
                let mut out = Vec::with_capacity(rows.len());
                for (i, l) in logits.iter().enumerate() {
                    let y = smp.sample(l);
                    out.push(y);
                    if rows.get(i + 1) != Some(&y) {
                        break;
                    }
                }
                if out.len() < rows.len() {
                    self.m.rollback(s, p0 + out.len())?;
                }
                d.counts = (d.counts.0 + n as u64, d.counts.1 + out.len() as u64 - 1);
                let ec = &mut d.ecount;
                ec.0 += 1;
                if echoes > 0 {
                    (ec.1, ec.2, ec.3) = (ec.1 + 1, ec.2 + echoes as u64, ec.3 + out.len() as u64 - 1);
                }
                d.next = out.last().copied();
                return Ok(out);
            }
            (None, Some(x)) => self.feed(s, &[x], tap)?,
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        let y = smp.sample(&l);
        d.next = Some(y);
        Ok(vec![y])
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let _w = self.work.lock().unwrap();
        let s: &Sess = s.get().ok_or_else(|| e("a session of another engine"))?;
        Ok(Checkpoint::new(Ck(self.m.save(s)?)))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let _w = self.work.lock().unwrap();
        let k = ck.get::<Ck>().ok_or_else(|| e("a checkpoint of another engine"))?;
        self.m.restore(sess_mut(s)?, &k.0)
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(Ck(Saved::read_from(r)?)))
    }
    fn sees(&self) -> bool {
        self.m.vision.is_some()
    }
    /// A picture's span: (positions, 1), its ids `key | i` for i in the span (crate::vision)
    fn add_picture(&self, key: u32, rgb: &[u8], w: usize, h: usize) -> Result<(usize, usize)> {
        let v = self.m.vision.as_ref().ok_or_else(|| e("this model takes no pictures (NS_DS41_VISION: the projector)"))?;
        Ok((v.add(key, rgb, w, h)?, 1))
    }
    fn picture_marker(&self) -> Option<&'static str> {
        self.m.vision.as_ref().map(|_| crate::vision::MARKER)
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let g = &self.m.g;
        let (total, free) = g.memory().unwrap_or((0, None));
        let (v, h) = self.m.store.lock().unwrap().slots();
        vec![GpuInfo { index: g.index, name: g.name.clone(), pci: g.pci.clone(), total, free, layers: (0, self.m.hp.n_layer as u64), expert_slots: v, host_slots: h }]
    }
    fn expert_stats(&self) -> ExpertStats {
        let s = self.m.store.lock().unwrap().stats;
        ExpertStats { vram_hits: s.vram_hits, from_host: s.ram_hits, read_direct: s.reads, ..Default::default() }
    }
    fn report(&self, _tokens: usize) -> Vec<String> {
        let s = self.m.store.lock().unwrap().stats;
        let tm = *self.m.times.lock().unwrap();
        let mut v = vec![format!("deepseek41: {:?}; experts {:?}", tm, s)];
        // passes of 1 to 8 rows: ms a pass in all and in its parts, the store's work a pass
        for (t, b) in tm.by_rows.iter().enumerate().filter(|(_, b)| b[0] > 0.0) {
            let (n, ms) = (b[0], |i: usize| b[i] * 1e3 / b[0]);
            v.push(format!("deepseek41 rows {t}: {n} passes, {:.1} ms (layers {:.1}, ffn {:.1}, experts {:.1}: place {:.1}, host {:.1}, card {:.1}, ex {:.1}); a pass: {:.2} uploads, {:.2} host products, {:.2} demand reads",
                ms(1), ms(2), ms(3), ms(4), ms(5), ms(6), ms(7), ms(8), b[9] / n, b[10] / n, b[11] / n));
            if b[12..].iter().any(|&x| x > 0.0) {
                v.push(format!("deepseek41 rows {t} stages (ms a pass): mixes {:.2}, projections {:.2}, compressor+indexer {:.2}, core {:.2}, output {:.2}, ffn {:.2}",
                    ms(12), ms(13), ms(14), ms(15), ms(16), ms(17)));
            }
        }
        if self.has_draft() {
            v.push(format!("deepseek41 drafts: {:?}", self.pol));
        }
        if let Some(p) = self.echo {
            v.push(format!("deepseek41 echoes: {p:?}"));
        }
        v
    }
}

/// A fixed pseudo-random input in [-1, 1)
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut st = seed | 1;
    (0..n).map(|_| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }).collect()
}

/// The decoders and products on the file's own matrices: one of each type (an expert stack's middle expert too), 64 rows.
/// The expansion's bits are ggml's (kernels/llm/deepseek41/test checks them against ggml-quants.c); here the products
/// against double sums of the expansion, and the products' forms (columns 1, 3, 8; the experts' pointer form) the same bits.
/// NS_DS41_MV_BENCH=1: a one-row product's time on layer 3's whole dense matrices, the engine's and the silo's (GB/s of
/// weights read)
fn mv_bench(f: &Gguf, g: &Arc<Gpu>, k: &ffi::Api, silo: Option<&ffi::Silo>) -> std::result::Result<(), String> {
    let er = |x: nextcuda_core::Error| x.0;
    {
        // the card's copy rate: bytes read and written a second, for the ceiling
        let n = 256usize << 20;
        let (a, b) = (DevBuf::new(g, n).map_err(er)?, DevBuf::new(g, n).map_err(er)?);
        b.copy_within(0, &a, 0, n).map_err(er)?;
        g.sync().map_err(er)?;
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            b.copy_within(0, &a, 0, n).map_err(er)?;
        }
        g.sync().map_err(er)?;
        println!("a copy on the card: {:.0} GB/s (read + written)", 2.0 * n as f64 * 20.0 / t0.elapsed().as_secs_f64() / 1e9);
    }
    println!("{:<40} {:>6} {:>14} {:>10} {:>10}", "one-row product", "type", "rows x cols", "engine", "silo");
    for t in f.tensors.iter().filter(|t| t.name.starts_with("blk.3.") && t.shape.len() == 2 && !t.name.contains("hc_")) {
        let (ty, cols, rows) = (t.ty, t.shape[1] as usize, t.shape[0] as usize);
        // SAFETY: arithmetic only.
        if unsafe { (k.supported)(ty.code() as c_int, cols as i64) } == 0 {
            continue;
        }
        let raw = f.read(t).map_err(|x| x.0)?;
        let rb = raw.len() / rows;
        let src = DevBuf::new(g, raw.len()).map_err(er)?;
        src.write(0, &raw).map_err(er)?;
        let xd = DevBuf::from_f32(g, &noise(cols, 7)).map_err(er)?;
        let y = DevBuf::f32(g, rows).map_err(er)?;
        let n = 200;
        let time = |f: &dyn Fn() -> c_int| -> std::result::Result<f64, String> {
            ffi::check(f(), "mv").map_err(er)?;
            g.sync().map_err(er)?;
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                ffi::check(f(), "mv").map_err(er)?;
            }
            g.sync().map_err(er)?;
            Ok(raw.len() as f64 * n as f64 / t0.elapsed().as_secs_f64() / 1e9)
        };
        // SAFETY: the matrix, a column of x, rows of y.
        let eng = time(&|| unsafe { (k.mv)(g.raw(), ty.code() as c_int, src.ptr(), xd.fp(), cols as i64, y.fp(), rows as i64, rows as i64, cols as i64, 1) })?;
        let sl = match silo.filter(|s| unsafe { (s.mv1_supported)(ty.code() as c_int, cols as i64) } != 0) {
            // SAFETY: as above.
            Some(s) => format!("{:.0}", time(&|| unsafe { (s.mv1)(g.raw(), ty.code() as c_int, src.ptr(), rb as i64, xd.fp(), y.fp(), rows as i64, cols as i64) })?),
            None => "-".into(),
        };
        println!("{:<40} {:>6} {:>14} {:>10.0} {:>10}", t.name, ty.name(), format!("{rows} x {cols}"), eng, sl);
    }
    if let Some(s) = silo {
        dec_bench(f, g, s)?;
        idx_bench(g, k, s)?;
        qkv_bench(g, k, s)?;
        attend_bench(g, k, s)?;
    }
    Ok(())
}

/// NS_DS41_MV_BENCH: a decode step's attention (64 heads of 512, a window of 128, compressed rows of 640 floats picked by
/// a top-k with some picks masked: -1 or past the visible rows) as the engine's attend and the silo's variants
/// (ns_ds41s_attend_cfg; NS_DS41_ATT_CFGS a hex list to try): whether the outputs are the engine's bits, and the time
fn attend_bench(g: &Arc<Gpu>, k: &ffi::Api, s: &ffi::Silo) -> std::result::Result<(), String> {
    let er = |x: nextcuda_core::Error| x.0;
    let Some(acfg) = s.attend_cfg else { return Ok(()) };
    let Ok(a) = nextcuda_core::api() else { return Ok(()) };
    let cfgs: Vec<i32> = match std::env::var("NS_DS41_ATT_CFGS") {
        Ok(v) => v.split(',').filter_map(|x| i32::from_str_radix(x.trim(), 16).ok()).collect(),
        Err(_) => vec![0, 0x001, 0x101, 0x011, 0x111, 0x002, 0x102, 0x012, 0x112, 0x004, 0x104, 0x114],
    };
    let (h, d, win, cap, cs) = (64usize, 512usize, 128usize, 1152usize, 640usize);
    let scale = 1.0 / (d as f32).sqrt();
    let sinks = DevBuf::from_f32(g, &noise(h, 41)).map_err(er)?;
    println!("{:<34} {:>6} {:>10} {:>6}", "attention (64 x 512)", "cfg", "us", "bits");
    // (name, rows T, pos0, K picks, compressed rows, ratio)
    let cases = [("window only, pos 60", 1usize, 60usize, 0usize, 0usize, 4usize), ("window wraps, pos 5000", 1, 5000, 0, 0, 4),
                 ("comp 64 of 250, pos 1000", 1, 1000, 64, 250, 4), ("index 512 of 2500, pos 10000", 1, 10000, 512, 2500, 4),
                 ("index 512 of 2500, 3 rows (wraps)", 3, 2 * cap - 1, 512, 2500, 4), ("index 300 of 300, pos 1201", 1, 1201, 300, 300, 4)];
    for (name, t, pos0, kk, nrows, ratio) in cases {
        let q = DevBuf::from_f32(g, &noise(t * h * d, 42)).map_err(er)?;
        let ring = DevBuf::from_f32(g, &noise(cap * d, 43)).map_err(er)?;
        let comp = DevBuf::from_f32(g, &noise(nrows.max(1) * cs, 44)).map_err(er)?;
        // picks: a spread of rows, every 37th -1, every 53rd past the visible rows
        let nv = (pos0 + 1) / ratio;
        let sel: Vec<i32> = (0..(t * kk).max(1)).map(|i| if i % 37 == 5 { -1 } else if i % 53 == 7 { (nv + 3) as i32 } else { ((i * 7919) % nrows.max(1).min(nv.max(1))) as i32 }).collect();
        let seld = DevBuf::new(g, sel.len() * 4).map_err(er)?;
        seld.write(0, &sel.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(er)?;
        let (cp, sp) = if kk > 0 { (comp.fp() as *const f32, seld.ptr() as *const i32) } else { (std::ptr::null(), std::ptr::null()) };
        let y0 = DevBuf::f32(g, t * h * d).map_err(er)?;
        // SAFETY: q [T][h][d], the ring of cap rows, the rows and their picks as made above.
        ffi::check(unsafe { (k.attend)(g.raw(), q.fp(), ring.fp(), cap as i64, cp, cs as i64, sp, kk as i64, sinks.fp(), y0.fp(), t as i64, h as i64, d as i64, pos0 as i64,
                                       win as i64, ratio as i64, scale) }, "attend").map_err(er)?;
        g.sync().map_err(er)?;
        let v0 = y0.to_f32().map_err(er)?;
        for &cfg in &cfgs {
            let y = DevBuf::f32(g, t * h * d).map_err(er)?;
            // SAFETY: as above.
            let run = || unsafe { acfg(g.raw(), cfg, q.fp(), ring.fp(), cap as i64, cp, cs as i64, sp, kk as i64, sinks.fp(), y.fp(), t as i64, h as i64, d as i64, pos0 as i64,
                                       win as i64, ratio as i64, scale) };
            if run() != 0 {
                println!("{:<34} {:>6x} {:>10} {:>6}", name, cfg, "-", "-");
                continue;
            }
            g.sync().map_err(er)?;
            let v = y.to_f32().map_err(er)?;
            let same = v.iter().zip(&v0).all(|(x, z)| x.to_bits() == z.to_bits());
            let mut ts = Vec::new();
            for _ in 0..15 {
                let (mut t0, mut t1) = (0i64, 0i64);
                // SAFETY: events on this GPU's stream.
                unsafe { (a.stamp)(g.raw(), &mut t0) };
                for _ in 0..20 {
                    run();
                }
                // SAFETY: as above.
                unsafe { (a.stamp)(g.raw(), &mut t1) };
                let mut ns = 0f64;
                // SAFETY: two stamps of this stream.
                unsafe { (a.elapsed)(g.raw(), t0, t1, &mut ns) };
                ts.push(ns / 20e3);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            ts.sort_by(f64::total_cmp);
            println!("{:<34} {:>6x} {:>10.1} {:>6}", name, cfg, ts[ts.len() / 2], if same { "same" } else { "DIFF" });
        }
        // the inverse rope folded in (ns_ds41s_attend_rope, 1 and 2 heads a block) against the engine's attention and then
        // its rope, both tables
        if let Some(arf) = s.attend_rope {
            for (ri, rp) in [model::Rope::new(64, 10000.0, 1.0, 0.0, 1.0, 65536, 32.0, 1.0),
                             model::Rope::new(64, 160000.0, 1.0 / 16.0, 1.0, 1.0 / (1.0 + 0.1 * 16f32.ln()), 65536, 32.0, 1.0)].iter().enumerate() {
                let yr = DevBuf::f32(g, t * h * d).map_err(er)?;
                yr.copy_within(0, &y0, 0, t * h * d * 4).map_err(er)?;
                // SAFETY: T rows of h heads of d.
                ffi::check(unsafe { (k.rope)(g.raw(), yr.fp(), (h * d) as i64, t as i64, h as i64, d as i64, (d - 64) as i64, rp.n_dims as i64, pos0 as i64, 1, rp.theta_scale,
                                             rp.freq_scale, rp.ext_factor, rp.corr[0], rp.corr[1], rp.mscale, 1) }, "rope").map_err(er)?;
                g.sync().map_err(er)?;
                let vr = yr.to_f32().map_err(er)?;
                for hg in [1, 2] {
                    let y = DevBuf::f32(g, t * h * d).map_err(er)?;
                    // SAFETY: as above.
                    let run = || unsafe { arf(g.raw(), hg, q.fp(), ring.fp(), cap as i64, cp, cs as i64, sp, kk as i64, sinks.fp(), y.fp(), t as i64, h as i64, d as i64, pos0 as i64,
                                              win as i64, ratio as i64, scale, 64, rp.theta_scale, rp.freq_scale, rp.ext_factor, rp.corr[0], rp.corr[1], rp.mscale) };
                    if run() != 0 {
                        continue;
                    }
                    g.sync().map_err(er)?;
                    let v = y.to_f32().map_err(er)?;
                    let same = v.iter().zip(&vr).all(|(x, z)| x.to_bits() == z.to_bits());
                    let mut ts = Vec::new();
                    for _ in 0..15 {
                        let (mut t0, mut t1) = (0i64, 0i64);
                        // SAFETY: events on this GPU's stream.
                        unsafe { (a.stamp)(g.raw(), &mut t0) };
                        for _ in 0..20 {
                            run();
                        }
                        // SAFETY: as above.
                        unsafe { (a.stamp)(g.raw(), &mut t1) };
                        let mut ns = 0f64;
                        // SAFETY: two stamps of this stream.
                        unsafe { (a.elapsed)(g.raw(), t0, t1, &mut ns) };
                        ts.push(ns / 20e3);
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    ts.sort_by(f64::total_cmp);
                    println!("{:<34} {:>6} {:>10.1} {:>6}", name, format!("rope{ri}/{hg}"), ts[ts.len() / 2], if same { "same" } else { "DIFF" });
                }
            }
        }
    }
    Ok(())
}

/// NS_DS41_MV_BENCH: a decode layer's attention small steps (q_a's and kv's norms, q's and kv's ropes, kv into the
/// window's ring) as the engine's five launches and as the silo's two (ns_ds41s_qkv_norm, ns_ds41s_qkv_rope): whether
/// qr, q, kv and the whole ring are the same bits (1 and 3 rows, both ropes, a pass that wraps the ring too), and the time
fn qkv_bench(g: &Arc<Gpu>, k: &ffi::Api, s: &ffi::Silo) -> std::result::Result<(), String> {
    let er = |x: nextcuda_core::Error| x.0;
    let Some((norm, rope)) = s.qkv else { return Ok(()) };
    let Ok(a) = nextcuda_core::api() else { return Ok(()) };
    let (cq, d, h, rd, cap, eps) = (1280usize, 512usize, 64usize, 64usize, 256usize, 1e-6f32);
    let ropes = [model::Rope::new(64, 10000.0, 1.0, 0.0, 1.0, 65536, 32.0, 1.0),
                 model::Rope::new(64, 160000.0, 1.0 / 16.0, 1.0, 1.0 / (1.0 + 0.1 * 16f32.ln()), 65536, 32.0, 1.0)];
    println!("{:<30} {:>10} {:>10} {:>6}", "attention small steps", "engine us", "silo us", "bits");
    let wq = DevBuf::from_f32(g, &noise(cq, 31)).map_err(er)?;
    let wkv = DevBuf::from_f32(g, &noise(d, 32)).map_err(er)?;
    for (ri, rp) in ropes.iter().enumerate() {
        for (t, pos0) in [(1usize, 1000usize), (3, 4 * cap - 2), (3, 70000)] {
            let src = [noise(t * cq, 33), noise(t * h * d, 34), noise(t * d, 35), noise(cap * d, 36)];
            let bufs = |_: ()| -> std::result::Result<Vec<DevBuf>, String> { src.iter().map(|v| DevBuf::from_f32(g, v).map_err(er)).collect() };
            let (b0, b1) = (bufs(())?, bufs(())?);
            let eng = |b: &[DevBuf]| -> std::result::Result<(), String> {
                let (qr, q, kv, ring) = (&b[0], &b[1], &b[2], &b[3]);
                // SAFETY: T rows of cq, of h x d, of d; the ring of cap rows of d.
                unsafe {
                    ffi::check((k.rms_norm)(g.raw(), qr.fp(), cq as i64, wq.fp(), qr.fp(), cq as i64, t as i64, cq as i64, eps), "rms_norm").map_err(er)?;
                    ffi::check((k.rms_norm)(g.raw(), kv.fp(), d as i64, wkv.fp(), kv.fp(), d as i64, t as i64, d as i64, eps), "rms_norm").map_err(er)?;
                    ffi::check((k.rope)(g.raw(), q.fp(), (h * d) as i64, t as i64, h as i64, d as i64, (d - rd) as i64, rp.n_dims as i64, pos0 as i64, 1, rp.theta_scale,
                                        rp.freq_scale, rp.ext_factor, rp.corr[0], rp.corr[1], rp.mscale, 0), "rope").map_err(er)?;
                    ffi::check((k.rope)(g.raw(), kv.fp(), d as i64, t as i64, 1, d as i64, (d - rd) as i64, rp.n_dims as i64, pos0 as i64, 1, rp.theta_scale,
                                        rp.freq_scale, rp.ext_factor, rp.corr[0], rp.corr[1], rp.mscale, 0), "rope").map_err(er)?;
                    ffi::check((k.window_put)(g.raw(), kv.fp(), ring.fp(), cap as i64, pos0 as i64, t as i64, d as i64), "window_put").map_err(er)
                }
            };
            let sl = |b: &[DevBuf]| -> std::result::Result<(), String> {
                let (qr, q, kv, ring) = (&b[0], &b[1], &b[2], &b[3]);
                // SAFETY: as above.
                unsafe {
                    ffi::check(norm(g.raw(), qr.fp(), wq.fp(), cq as i64, kv.fp(), wkv.fp(), d as i64, t as i64, eps), "qkv_norm").map_err(er)?;
                    ffi::check(rope(g.raw(), q.fp(), h as i64, kv.fp(), ring.fp(), cap as i64, t as i64, d as i64, rd as i64, pos0 as i64, rp.theta_scale, rp.freq_scale,
                                    rp.ext_factor, rp.corr[0], rp.corr[1], rp.mscale), "qkv_rope").map_err(er)
                }
            };
            eng(&b0)?;
            sl(&b1)?;
            g.sync().map_err(er)?;
            let mut same = true;
            for (x, y) in b0.iter().zip(&b1) {
                let (vx, vy) = (x.to_f32().map_err(er)?, y.to_f32().map_err(er)?);
                same &= vx.iter().zip(&vy).all(|(p, q)| p.to_bits() == q.to_bits());
            }
            let time = |f: &dyn Fn(&[DevBuf]) -> std::result::Result<(), String>, b: &[DevBuf]| -> std::result::Result<f64, String> {
                let mut v = Vec::new();
                for _ in 0..15 {
                    let (mut t0, mut t1) = (0i64, 0i64);
                    // SAFETY: events on this GPU's stream.
                    unsafe { (a.stamp)(g.raw(), &mut t0) };
                    for _ in 0..20 {
                        f(b)?;
                    }
                    // SAFETY: as above.
                    unsafe { (a.stamp)(g.raw(), &mut t1) };
                    let mut ns = 0f64;
                    // SAFETY: two stamps of this stream.
                    unsafe { (a.elapsed)(g.raw(), t0, t1, &mut ns) };
                    v.push(ns / 20e3);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                v.sort_by(f64::total_cmp);
                Ok(v[v.len() / 2])
            };
            let (te, ts) = (time(&eng, &b0)?, time(&sl, &b1)?);
            println!("{:<30} {:>10.1} {:>10.1} {:>6}", format!("rope {ri}, {t} row(s) at {pos0}{}", if (pos0 % cap) + t > cap { " (wraps)" } else { "" }), te, ts,
                     if same { "same" } else { "DIFF" });
        }
    }
    Ok(())
}

/// NS_DS41_MV_BENCH: the indexer's scores of a decode step (32 heads of 128, keys of 640 floats at 512) at several key
/// counts, with and without candidate blocks (2,048 of 8 keys, some ties), the engine's and the silo's: whether the
/// bits are the same (and a pick of the top 512 the same), and each one's time (stamps, the median of bursts)
fn idx_bench(g: &Arc<Gpu>, k: &ffi::Api, s: &ffi::Silo) -> std::result::Result<(), String> {
    let er = |x: nextcuda_core::Error| x.0;
    let Some((sup, sil)) = s.idx_score else { return Ok(()) };
    let Ok(a) = nextcuda_core::api() else { return Ok(()) };
    let (h, d, ks, koff, ratio, blk) = (32usize, 128usize, 640usize, 512usize, 4usize, 8i64);
    println!("{:<26} {:>10} {:>10} {:>6}", "indexer scores (1 row)", "engine us", "silo us", "bits");
    for n in [640usize, 2500, 5000] {
        for with_cand in [false, true] {
            // (every 50th key a copy of key 0: equal scores, ties for the top-k)
            let mut kv = noise(n * ks, 21);
            for j in (50..n).step_by(50) {
                kv.copy_within(0..ks, j * ks);
            }
            let keys = DevBuf::from_f32(g, &kv).map_err(er)?;
            let q = DevBuf::from_f32(g, &noise(h * d, 22)).map_err(er)?;
            // (weights of both signs, a few heads the same: ties between keys come from equal keys below)
            let w = DevBuf::from_f32(g, &noise(h, 23)).map_err(er)?;
            let nb = n.div_ceil(blk as usize);
            let nc = 2048.min(nb);
            let cl: Vec<i32> = (0..nc).map(|i| ((i * 7919) % nb) as i32).collect();
            let cand = DevBuf::new(g, nc * 4).map_err(er)?;
            cand.write(0, &cl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(er)?;
            let ld = n.next_multiple_of(8);
            let (y0, y1) = (DevBuf::f32(g, ld).map_err(er)?, DevBuf::f32(g, ld).map_err(er)?);
            let cp = if with_cand { cand.ptr() as *const i32 } else { std::ptr::null() };
            // (every key visible: the row at position n * ratio)
            let pos0 = (n * ratio) as i64;
            // SAFETY: arithmetic only.
            if unsafe { sup(1, h as i64, d as i64, if with_cand { blk } else { 1 }) } == 0 {
                continue;
            }
            let eng = |y: &DevBuf| -> std::result::Result<(), String> {
                // SAFETY: q [32][128], w [32], n keys of 640 floats, the score [ld], cand [nc].
                ffi::check(unsafe { (k.idx_score)(g.raw(), q.fp(), w.fp(), keys.fp(), ks as i64, koff as i64, y.fp(), 1, h as i64, d as i64, n as i64, ld as i64, pos0, ratio as i64, cp, nc as i64, blk) }, "idx_score").map_err(er)
            };
            let sl = |y: &DevBuf| -> std::result::Result<(), String> {
                // SAFETY: as above.
                ffi::check(unsafe { sil(g.raw(), q.fp(), w.fp(), keys.fp(), ks as i64, koff as i64, y.fp(), 1, h as i64, d as i64, n as i64, ld as i64, pos0, ratio as i64, cp, nc as i64, blk) }, "silo idx_score").map_err(er)
            };
            eng(&y0)?;
            sl(&y1)?;
            g.sync().map_err(er)?;
            let (v0, v1) = (y0.to_f32().map_err(er)?, y1.to_f32().map_err(er)?);
            let same = v0[..n].iter().zip(&v1[..n]).all(|(a, b)| a.to_bits() == b.to_bits());
            let time = |f: &dyn Fn(&DevBuf) -> std::result::Result<(), String>, y: &DevBuf| -> std::result::Result<f64, String> {
                let mut v = Vec::new();
                for _ in 0..15 {
                    let mut t0 = 0i64;
                    let mut t1 = 0i64;
                    // SAFETY: events on this GPU's stream.
                    unsafe { (a.stamp)(g.raw(), &mut t0) };
                    for _ in 0..20 {
                        f(y)?;
                    }
                    // SAFETY: as above.
                    unsafe { (a.stamp)(g.raw(), &mut t1) };
                    let mut ns = 0f64;
                    // SAFETY: two stamps of this stream.
                    unsafe { (a.elapsed)(g.raw(), t0, t1, &mut ns) };
                    v.push(ns / 20e3);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                v.sort_by(f64::total_cmp);
                Ok(v[v.len() / 2])
            };
            let (te, ts) = (time(&eng, &y0)?, time(&sl, &y1)?);
            println!("{:<26} {:>10.1} {:>10.1} {:>6}", format!("{n} keys{}", if with_cand { ", candidates" } else { "" }), te, ts, if same { "same" } else { "DIFF" });
        }
    }
    Ok(())
}

/// NS_DS41_MV_BENCH: a decode layer's attention products as a one-row pass launches them (layer 3's matrices: q_a and
/// kv in one launch, q_b, o_a's 8 groups in one launch, o_b), in each of the silo's variants (ns_ds41s_mv1_cfg): GB/s
/// of weights read, timed by stamps on the card's stream (NS_PROFILE=gpu) over copies of the matrices enough to miss
/// the L2 each time, and whether each variant's outputs are the default's bits
fn dec_bench(f: &Gguf, g: &Arc<Gpu>, s: &ffi::Silo) -> std::result::Result<(), String> {
    let er = |x: nextcuda_core::Error| x.0;
    let Some(cfgf) = s.mv1_cfg else { return Ok(()) };
    let Ok(a) = nextcuda_core::api() else { return Ok(()) };
    let tensor = |n: &str| f.tensors.iter().find(|t| t.name == format!("blk.3.{n}")).ok_or(format!("no blk.3.{n}"));
    // (name, [(tensor, first row, rows, x's offset)], x's length)
    let cases: [(&str, Vec<(&str, usize, usize, usize)>, usize); 4] = [
        ("q_a + kv", vec![("attn_q_a.weight", 0, 1280, 0), ("attn_kv.weight", 0, 512, 0)], 5120),
        ("q_b", vec![("attn_q_b.weight", 0, 32768, 0)], 1280),
        ("o_a x 8", (0..8).map(|i| ("attn_output_a.weight", i * 1024, 1024, i * 4096)).collect(), 32768),
        ("o_b", vec![("attn_output_b.weight", 0, 5120, 0)], 8192),
    ];
    // (U, R, W) as the silo builds them; cfg = U | R << 4 | W << 8 (| 1 << 12: Q8_0 through shared memory)
    let cfg = |(u, r, w): (i32, i32, i32)| u | r << 4 | w << 8;
    let q5: Vec<i32> = [(1, 1, 4), (2, 1, 4), (4, 1, 4), (1, 2, 4), (2, 2, 4), (4, 2, 4), (1, 4, 4), (2, 4, 4), (1, 1, 8), (2, 1, 8), (4, 1, 8), (1, 2, 8), (2, 2, 8), (1, 1, 2), (2, 1, 2), (4, 1, 2)]
        .into_iter().map(cfg).collect();
    let q8: Vec<i32> = q5.iter().copied().chain([(1, 1, 4), (2, 1, 4), (4, 1, 4), (1, 2, 4), (2, 2, 4), (1, 1, 8), (2, 1, 8)].into_iter().map(|c| cfg(c) | 1 << 12)).collect();
    println!("{:<12} {:>8} {:>8} {:>9} {:>9} {:>6}", "decode", "cfg", "MB", "GB/s med", "p90", "bits");
    for (name, parts, xl) in &cases {
        let t0 = tensor(parts[0].0)?;
        let ty = t0.ty.code() as c_int;
        let cols = t0.shape[1] as usize;
        let mut mats = Vec::new();
        let mut bytes = 0usize;
        for (tn, ..) in parts {
            if !mats.iter().any(|(n, ..): &(&str, usize, Vec<u8>)| n == tn) {
                let t = tensor(tn)?;
                let raw = f.read(t).map_err(|x| x.0)?;
                mats.push((*tn, raw.len() / t.shape[0] as usize, raw));
            }
        }
        for (tn, _, rows, _) in parts {
            bytes += rows * mats.iter().find(|m| m.0 == *tn).unwrap().1;
        }
        // copies to miss the L2 (4 MB here): 64 MB at least
        let copies = (64usize << 20).div_ceil(bytes).max(2);
        let devs: Vec<Vec<(DevBuf, usize)>> = (0..copies).map(|_| mats.iter().map(|(_, rb, raw)| {
            let d = DevBuf::new(g, raw.len()).map_err(er)?;
            d.write(0, raw).map_err(er)?;
            Ok((d, *rb))
        }).collect::<std::result::Result<Vec<_>, String>>()).collect::<std::result::Result<_, _>>()?;
        let xd = DevBuf::from_f32(g, &noise(*xl, 11)).map_err(er)?;
        let ytot: usize = parts.iter().map(|p| p.2).sum();
        let ys = DevBuf::f32(g, ytot).map_err(er)?;
        let args = |c: usize| {
            let mut w = Vec::new();
            let (mut rb, mut x, mut y, mut rows) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut yo = 0;
            for (tn, r0, n, xo) in parts {
                let k = mats.iter().position(|m| m.0 == *tn).unwrap();
                let (d, b) = &devs[c][k];
                // SAFETY: inside the matrix and the buffers.
                unsafe {
                    w.push(d.ptr().cast::<u8>().add(r0 * b) as *const std::ffi::c_void);
                    x.push(xd.fp().add(*xo) as *const f32);
                    y.push(ys.fp().add(yo));
                }
                rb.push(*b as i64);
                rows.push(*n as i64);
                yo += n;
            }
            (w, rb, x, y, rows)
        };
        let run = |cfg: i32, c: usize| -> std::result::Result<(), String> {
            let (w, rb, x, y, rows) = args(c);
            // SAFETY: the matrices, x and y above.
            ffi::check(unsafe { cfgf(g.raw(), cfg, ty, w.len() as c_int, w.as_ptr(), rb.as_ptr(), x.as_ptr(), y.as_ptr(), rows.as_ptr(), cols as i64) }, "mv1_cfg").map_err(er)
        };
        let stamp = || -> std::result::Result<i64, String> {
            let mut t = 0i64;
            // SAFETY: an event on this GPU's stream.
            if unsafe { (a.stamp)(g.raw(), &mut t) } != 0 { return Err("stamp (NS_PROFILE=gpu)".into()) }
            Ok(t)
        };
        run(0, 0)?;
        g.sync().map_err(er)?;
        let want = ys.to_f32().map_err(er)?;
        // NS_DS41_MV_CFGS: the variants to time (hex, comma-separated; default all), in 5 interleaved rounds (the card's
        // clocks drift over a run): the median and the best of the rounds
        let pick: Option<Vec<i32>> = std::env::var("NS_DS41_MV_CFGS").ok().map(|v| v.split(',').filter_map(|c| i32::from_str_radix(c.trim().trim_start_matches("0x"), 16).ok()).collect());
        let all: Vec<i32> = std::iter::once(0).chain(if ty == 8 { q8.clone() } else { q5.clone() }).filter(|c| pick.as_ref().is_none_or(|p| *c == 0 || p.contains(c))).collect();
        let mut same = vec![true; all.len()];
        for (k, &cfg) in all.iter().enumerate() {
            run(cfg, 0)?;
            g.sync().map_err(er)?;
            same[k] = ys.to_f32().map_err(er)?.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
        }
        // short bursts (one launch on each cold copy, a few ms of work: the launches queue behind each other as in a decode
        // step, so no launch latency in them), then the card idle 10 ms (a sustained stream drops this card's clocks)
        let mut rates = vec![Vec::new(); all.len()];
        for round in 0..10 {
            for (k, &cfg) in all.iter().enumerate() {
                let t0 = stamp()?;
                for i in 0..copies {
                    run(cfg, (i + round) % copies)?;
                }
                let t1 = stamp()?;
                let mut ns = 0f64;
                // SAFETY: two stamps of this stream.
                unsafe { (a.elapsed)(g.raw(), t0, t1, &mut ns) };
                rates[k].push(bytes as f64 * copies as f64 / ns);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        for (k, &cfg) in all.iter().enumerate() {
            let mut r = rates[k].clone();
            r.sort_by(f64::total_cmp);
            let us = bytes as f64 / r[r.len() / 2] / 1e3;
            println!("{:<12} {:>8} {:>8.2} {:>9.0} {:>9.0} {:>6} {:>8.1} us", name, format!("{cfg:#x}"), bytes as f64 / 1e6, r[r.len() / 2], r[r.len() * 9 / 10], if same[k] { "same" } else { "DIFF" }, us);
        }
    }
    Ok(())
}

fn kernels(model: &Path, gpu: usize) -> std::result::Result<(), String> {
    let er = |x: nextcuda_core::Error| x.0;
    let f = Gguf::open(model).map_err(|x| x.0)?;
    let g = Gpu::open(gpu).map_err(er)?;
    let k = ffi::api().map_err(er)?;
    println!("gpu: {}", g.name);
    let silo = ffi::silo_on(gpu).map_err(er)?;
    if let Some(sl) = silo {
        println!("silo: {}", sl.path.display());
    }
    // one matrix of each type and form (an expert stack's middle expert too) whose sample is not all zeros: a file being
    // fetched (or a sparse stand-in of one) has holes, and a sample of zeros tests nothing
    let mut done = std::collections::BTreeSet::new();
    let mut bad = 0usize;
    println!("{:<44} {:>8} {:>12} {:>12} {:>10}", "matrix", "type", "rows x cols", "mv rel err", "forms");
    for (t, ex) in f.tensors.iter().filter(|t| t.shape.len() >= 2).flat_map(|t| {
        let mid = if t.shape.len() == 3 { Some(t.shape[0] as usize / 2) } else { None };
        std::iter::once((t, 0)).chain(mid.map(|m| (t, m)))
    }) {
        let name = &t.name;
        let key = (t.ty.code(), t.shape.len(), ex > 0);
        if done.contains(&key) {
            continue;
        }
        let (ty, cols) = (t.ty, t.shape[t.shape.len() - 1] as usize);
        let rows_all = t.shape[t.shape.len() - 2] as usize;
        // SAFETY: arithmetic only.
        if unsafe { (k.supported)(ty.code() as c_int, cols as i64) } == 0 {
            if ty != GType::F32 && ty != GType::I32 {
                println!("{name:<44} {:>8} not a type the kernels take", ty.name());
            }
            done.insert(key);
            continue;
        }
        let rb = ty.bytes(cols as u64).ok_or("row size")? as usize;
        let rows = rows_all.min(64);
        let mut raw = vec![0u8; rows * rb];
        f.read_into(t, (ex * rows_all * rb) as u64, &mut raw).map_err(|x| x.0)?;
        if raw.iter().all(|b| *b == 0) {
            continue;
        }
        done.insert(key);
        let src = DevBuf::new(&g, raw.len()).map_err(er)?;
        src.write(0, &raw).map_err(er)?;
        let deq = DevBuf::f32(&g, rows * cols).map_err(er)?;
        // SAFETY: rows x cols values of the type, the output as long.
        ffi::check(unsafe { (k.dequant)(g.raw(), ty.code() as c_int, src.ptr(), rows as i64, cols as i64, deq.ptr(), 0) }, "dequant").map_err(er)?;
        let w = deq.to_f32().map_err(er)?;
        // the CPU's plain decoder (cpu/blocks.rs, the reference of its products) against the card's, bit for bit
        let cpu = if crate::cpu::blocks::block(ty.code() as i32).is_some() {
            let mut v = vec![0f32; rows * cols];
            crate::cpu::blocks::dequant(ty.code() as i32, &raw, &mut v);
            let diff = v.iter().zip(&w).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            bad += usize::from(diff > 0);
            if diff == 0 { "; CPU decoder the same bits".to_string() } else { format!("; CPU decoder: {diff} values differ  BAD") }
        } else {
            String::new()
        };
        let nc = 20usize;
        let x = noise(nc * cols, 0x2545F4914F6CDD1D ^ ty.code() as u64);
        let xd = DevBuf::from_f32(&g, &x).map_err(er)?;
        let mut outs = Vec::new();
        // (20: a prompt's 16 columns a launch, then 4)
        for c in [1usize, 3, 8, 20] {
            let y = DevBuf::f32(&g, nc * rows).map_err(er)?;
            // SAFETY: x holds c columns of cols, y c of rows.
            ffi::check(unsafe { (k.mv)(g.raw(), ty.code() as c_int, src.ptr(), xd.fp(), cols as i64, y.fp(), rows as i64, rows as i64, cols as i64, c as i64) }, "mv").map_err(er)?;
            outs.push((c, y.to_f32().map_err(er)?));
        }
        // the pointer form: entry i is row block 0 against column i (two entries)
        let ptrs = DevBuf::new(&g, 16).map_err(er)?;
        let p = src.ptr() as u64;
        ptrs.write(0, &[p.to_le_bytes(), p.to_le_bytes()].concat()).map_err(er)?;
        let xr = DevBuf::new(&g, 8).map_err(er)?;
        xr.write(0, &[0i32.to_le_bytes(), 1i32.to_le_bytes()].concat()).map_err(er)?;
        let yp = DevBuf::f32(&g, 2 * rows).map_err(er)?;
        // SAFETY: two entries, each rows of the matrix against a column of x.
        ffi::check(unsafe { (k.mv_ptrs)(g.raw(), ty.code() as c_int, ptrs.ptr(), xr.ptr() as *const i32, xd.fp(), yp.fp(), rows as i64, cols as i64, 2) }, "mv_ptrs").map_err(er)?;
        let yp = yp.to_f32().map_err(er)?;
        let mut rel = 0f64;
        for (c, y) in &outs {
            for col in 0..*c {
                for r in 0..rows {
                    let want: f64 = (0..cols).map(|i| w[r * cols + i] as f64 * x[col * cols + i] as f64).sum();
                    let scale: f64 = (0..cols).map(|i| (w[r * cols + i] as f64 * x[col * cols + i] as f64).abs()).sum::<f64>().max(1e-30);
                    rel = rel.max((y[col * rows + r] as f64 - want).abs() / scale);
                }
            }
        }
        let first = &outs[0].1[..rows];
        let same = outs.iter().filter(|(c, _)| *c <= 8).all(|(c, y)| (0..*c).all(|col| y[col * rows..(col + 1) * rows].iter().zip(&outs[2].1[col * rows..]).all(|(a, b)| a.to_bits() == b.to_bits())))
            && (0..8).all(|col| outs[2].1[col * rows..(col + 1) * rows].iter().zip(&outs[3].1[col * rows..]).all(|(a, b)| a.to_bits() == b.to_bits()))
            && first.iter().zip(&yp[..rows]).all(|(a, b)| a.to_bits() == b.to_bits())
            && outs[2].1[rows..2 * rows].iter().zip(&yp[rows..]).all(|(a, b)| a.to_bits() == b.to_bits());
        let ok = rel < 2e-6 && same;
        bad += usize::from(!ok);
        let label = if ex > 0 { format!("{name}[{ex}]") } else { name.clone() };
        println!("{label:<44} {:>8} {:>12} {rel:>12.1e} {:>10}{}{cpu}", ty.name(), format!("{rows} x {cols}"), if same { "same bits" } else { "DIFFER" }, if ok { "" } else { "  BAD" });
        // the silo's one-row product: the same bits as the one-column product above
        if let Some(sl) = silo.filter(|sl| unsafe { (sl.mv1_supported)(ty.code() as c_int, cols as i64) } != 0) {
            let y = DevBuf::f32(&g, rows).map_err(er)?;
            // SAFETY: x holds a column of cols, y rows.
            ffi::check(unsafe { (sl.mv1)(g.raw(), ty.code() as c_int, src.ptr(), rb as i64, xd.fp(), y.fp(), rows as i64, cols as i64) }, "silo mv1").map_err(er)?;
            let y = y.to_f32().map_err(er)?;
            let diff = y.iter().zip(&outs[0].1[..rows]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            bad += usize::from(diff > 0);
            println!("{:<44} {:>8} {:>12} {:>12} {:>10}", format!("{label}, silo, 1 row"), ty.name(), format!("{rows} x {cols}"), "",
                     if diff == 0 { "same bits".to_string() } else { format!("{diff} differ  BAD") });
        }
        // the silo's prompt product (tensor cores; not the same bits as the products above): 80 rows of x, against the sums
        // in double
        if let Some(sl) = silo.filter(|sl| unsafe { (sl.mm_supported)(ty.code() as c_int, cols as i64) } != 0) {
            let tn = 80usize;
            let x = noise(tn * cols, 0x9E3779B97F4A7C15 ^ ty.code() as u64);
            let xd = DevBuf::from_f32(&g, &x).map_err(er)?;
            let y = DevBuf::f32(&g, tn * rows).map_err(er)?;
            // SAFETY: x holds tn rows of cols, y tn of rows.
            ffi::check(unsafe { (sl.mm)(g.raw(), ty.code() as c_int, src.ptr(), rb as i64, xd.fp(), cols as i64, y.fp(), rows as i64, rows as i64, cols as i64, tn as i64) }, "silo mm").map_err(er)?;
            let y = y.to_f32().map_err(er)?;
            let mut rel = 0f64;
            for col in 0..tn {
                for r in 0..rows {
                    let want: f64 = (0..cols).map(|i| w[r * cols + i] as f64 * x[col * cols + i] as f64).sum();
                    let scale: f64 = (0..cols).map(|i| (w[r * cols + i] as f64 * x[col * cols + i] as f64).abs()).sum::<f64>().max(1e-30);
                    rel = rel.max((y[col * rows + r] as f64 - want).abs() / scale);
                }
            }
            let ok = rel < 4e-6;
            bad += usize::from(!ok);
            println!("{:<44} {:>8} {:>12} {rel:>12.1e} {:>10}{}", format!("{label}, silo, {tn} rows"), ty.name(), format!("{rows} x {cols}"), "", if ok { "" } else { "  BAD" });
        }
    }
    bad += q8_experts_check(&f, &g, k)?;
    bad += attend_check(&f, &g, k)?;
    if std::env::var("NS_DS41_MV_BENCH").as_deref() == Ok("1") {
        mv_bench(&f, &g, k, silo)?;
    }
    if bad > 0 {
        return Err(format!("{bad} matrices failed"));
    }
    println!("all matrices passed");
    Ok(())
}

/// Attention for many rows (8 heads a block) against the same rows one at a time (a head a block), bit for bit: a
/// window of keys and picked compressed rows, as a decode step and a prompt pass see them
fn attend_check(f: &Gguf, g: &Arc<Gpu>, k: &ffi::Api) -> std::result::Result<usize, String> {
    let er = |x: nextcuda_core::Error| x.0;
    let hp = Hp::of(f).map_err(er)?;
    let (h, d, t, cap, nc, kk) = (hp.n_head, hp.head_dim, 24usize, 256usize, 300usize, 64usize);
    let pos0 = 200usize;
    let q = noise(t * h * d, 0x51);
    let ring = noise(cap * d, 0x52);
    let comp = noise(nc * d, 0x53);
    let sinks = noise(h, 0x54);
    let sel: Vec<i32> = (0..t * kk).map(|i| ((i * 7919) % nc) as i32).collect();
    let (qd, rd, cd, sd) = (DevBuf::from_f32(g, &q).map_err(er)?, DevBuf::from_f32(g, &ring).map_err(er)?, DevBuf::from_f32(g, &comp).map_err(er)?, DevBuf::from_f32(g, &sinks).map_err(er)?);
    let seld = DevBuf::new(g, sel.len() * 4).map_err(er)?;
    seld.write(0, &sel.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(er)?;
    let all = DevBuf::f32(g, t * h * d).map_err(er)?;
    let one = DevBuf::f32(g, t * h * d).map_err(er)?;
    let scale = 1.0 / (d as f32).sqrt();
    // SAFETY: t rows of q, sel and the outputs; the ring and the rows as long as asked.
    unsafe {
        ffi::check((k.attend)(g.raw(), qd.fp(), rd.fp(), cap as i64, cd.fp(), d as i64, seld.ptr().cast(), kk as i64, sd.fp(), all.fp(), t as i64, h as i64, d as i64,
                              pos0 as i64, hp.window.min(cap) as i64, 1, scale), "attend").map_err(er)?;
        for r in 0..t {
            ffi::check((k.attend)(g.raw(), qd.fp().add(r * h * d), rd.fp(), cap as i64, cd.fp(), d as i64, (seld.ptr() as *const i32).add(r * kk), kk as i64, sd.fp(),
                                  one.fp().add(r * h * d), 1, h as i64, d as i64, (pos0 + r) as i64, hp.window.min(cap) as i64, 1, scale), "attend").map_err(er)?;
        }
    }
    let (a, b) = (all.to_f32().map_err(er)?, one.to_f32().map_err(er)?);
    let diff = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    println!("{:<44} {:>8} {:>12} {:>12} {}", "attention, 24 rows at once vs one at a time", "f32", format!("{t} rows"), "", if diff == 0 { "same bits".to_string() } else { format!("{diff} values differ  BAD") });
    let mut bad = usize::from(diff > 0);
    // the silo's (rows one at a time, and 5 at once) against the engine's one at a time
    if let Some(sl) = ffi::silo_on(g.index).map_err(er)? {
        let sone = DevBuf::f32(g, t * h * d).map_err(er)?;
        // SAFETY: as above.
        unsafe {
            for r in 0..t {
                ffi::check((sl.attend)(g.raw(), qd.fp().add(r * h * d), rd.fp(), cap as i64, cd.fp(), d as i64, (seld.ptr() as *const i32).add(r * kk), kk as i64, sd.fp(),
                                       sone.fp().add(r * h * d), 1, h as i64, d as i64, (pos0 + r) as i64, hp.window.min(cap) as i64, 1, scale), "silo attend").map_err(er)?;
            }
            ffi::check((sl.attend)(g.raw(), qd.fp(), rd.fp(), cap as i64, cd.fp(), d as i64, seld.ptr().cast(), kk as i64, sd.fp(), sone.fp(), 5, h as i64, d as i64,
                                   pos0 as i64, hp.window.min(cap) as i64, 1, scale), "silo attend").map_err(er)?;
        }
        let c = sone.to_f32().map_err(er)?;
        let diff = c.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        println!("{:<44} {:>8} {:>12} {:>12} {}", "attention, silo, 1 and 5 rows vs the engine's", "f32", format!("{t} rows"), "",
                 if diff == 0 { "same bits".to_string() } else { format!("{diff} values differ  BAD") });
        bad += usize::from(diff > 0);
    }
    Ok(bad)
}

/// The card's int8 expert products (NS_DS41_EXPERT_MATH q8) against the host's (cpu::expert_rows), bit for bit: an expert
/// of each pair of types the file has, three activation rows (one with values far above the others: second parts)
fn q8_experts_check(f: &Gguf, g: &Arc<Gpu>, k: &ffi::Api) -> std::result::Result<usize, String> {
    let er = |x: nextcuda_core::Error| x.0;
    let hp = Hp::of(f).map_err(er)?;
    let (c, ff, t) = (hp.n_embd, hp.ffn_expert, 3usize);
    let pool = crate::cpu::Pool::new(std::thread::available_parallelism().map_or(4, |n| n.get()).min(8));
    let mut seen = std::collections::BTreeSet::new();
    let mut bad = 0;
    for il in 0..hp.n_layer {
        let m = |n: &str| f.tensor(&format!("blk.{il}.ffn_{n}_exps.weight"));
        let (Some(gt), Some(ut), Some(dt)) = (m("gate"), m("up"), m("down")) else { continue };
        if !seen.insert((gt.ty.code(), dt.ty.code())) {
            continue;
        }
        let ex = hp.n_expert / 2;
        let one = |tn: &nextcuda_gguf::Tensor| -> std::result::Result<Vec<u8>, String> {
            let per = (tn.bytes / tn.shape[0]) as usize;
            let mut v = vec![0u8; per];
            f.read_into(tn, (ex * per) as u64, &mut v).map_err(|x| x.0)?;
            Ok(v)
        };
        let (gw, uw, dw) = (one(gt)?, one(ut)?, one(dt)?);
        if gw.iter().all(|b| *b == 0) || dw.iter().all(|b| *b == 0) {
            continue;
        }
        let mut x = noise(t * c, 0x9E3779B97F4A7C15 ^ il as u64);
        x.iter_mut().for_each(|v| *v *= 2.0);
        (0..c).step_by(700).for_each(|i| x[c + i] *= 60.0);
        let lay = crate::cpu::Layout { d: c, n_ff: ff, gu: gt.ty.code() as i32, down: dt.ty.code() as i32, clamp: hp.clamp[il] };
        let jobs: Vec<crate::cpu::Job> = (0..t).map(|r| crate::cpu::Job { gate: gw.as_ptr(), up: uw.as_ptr(), down: dw.as_ptr(), weight: 1.0, row: r }).collect();
        let mut want = vec![0f32; t * c];
        // SAFETY: the expert's whole matrices above.
        unsafe { crate::cpu::expert_rows(&pool, &jobs, &lay, &x, &mut want) };
        let up = |v: &[u8]| -> std::result::Result<DevBuf, String> {
            let b = DevBuf::new(g, v.len()).map_err(er)?;
            b.write(0, v).map_err(er)?;
            Ok(b)
        };
        let (gd, ud, dd) = (up(&gw)?, up(&uw)?, up(&dw)?);
        let ptrs = |b: &DevBuf| up(&(0..t).flat_map(|_| (b.ptr() as u64).to_le_bytes()).collect::<Vec<u8>>());
        let (pg, pu, pd) = (ptrs(&gd)?, ptrs(&ud)?, ptrs(&dd)?);
        let rows = up(&(0..t as i32).flat_map(i32::to_le_bytes).collect::<Vec<u8>>())?;
        // the matrices' rows read once for all three rows (a tile of 3), or once a row (three tiles of 1): the same bits
        let grouped = il % 2 == 0;
        let tl = up(&if grouped { vec![0i32, t as i32] } else { (0..t as i32).flat_map(|r| [r, 1]).collect() }.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let (nt, tm) = if grouped { (1i64, t as i64) } else { (t as i64, 1i64) };
        let xd = DevBuf::from_f32(g, &x).map_err(er)?;
        let (nq, nf) = (c.next_multiple_of(512), ff.next_multiple_of(512));
        let (qx, dx) = (DevBuf::new(g, 2 * t * nq).map_err(er)?, DevBuf::f32(g, 2 * t * nq / 256).map_err(er)?);
        let (gb, ub, hb) = (DevBuf::f32(g, t * ff).map_err(er)?, DevBuf::f32(g, t * ff).map_err(er)?, DevBuf::f32(g, t * ff).map_err(er)?);
        let (qh, dh) = (DevBuf::new(g, 2 * t * nf).map_err(er)?, DevBuf::f32(g, 2 * t * nf / 256).map_err(er)?);
        let y = DevBuf::f32(g, t * c).map_err(er)?;
        let raw = g.raw();
        let (gu, dn) = (gt.ty.code() as c_int, dt.ty.code() as c_int);
        // SAFETY: the buffers above, of the sizes the kernels take.
        unsafe {
            ffi::check((k.q8_act)(raw, xd.fp(), c as i64, t as i64, c as i64, crate::cpu::LOSS, qx.ptr(), dx.fp()), "q8_act").map_err(er)?;
            ffi::check((k.q8_mv)(raw, gu, pg.ptr(), tl.ptr().cast(), nt, tm, rows.ptr().cast(), qx.ptr(), dx.fp(), t as i64, gb.fp(), ff as i64, c as i64), "q8_mv").map_err(er)?;
            ffi::check((k.q8_mv)(raw, gu, pu.ptr(), tl.ptr().cast(), nt, tm, rows.ptr().cast(), qx.ptr(), dx.fp(), t as i64, ub.fp(), ff as i64, c as i64), "q8_mv").map_err(er)?;
            ffi::check((k.q8_middle)(raw, gb.fp(), ub.fp(), hb.fp(), (t * ff) as i64, hp.clamp[il]), "q8_middle").map_err(er)?;
            ffi::check((k.q8_act)(raw, hb.fp(), ff as i64, t as i64, ff as i64, crate::cpu::LOSS_MIDDLE, qh.ptr(), dh.fp()), "q8_act").map_err(er)?;
            ffi::check((k.q8_mv)(raw, dn, pd.ptr(), tl.ptr().cast(), nt, tm, std::ptr::null(), qh.ptr(), dh.fp(), t as i64, y.fp(), c as i64, ff as i64), "q8_mv").map_err(er)?;
        }
        let got = y.to_f32().map_err(er)?;
        let diff = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / top.max(1e-30);
        bad += usize::from(diff > 0);
        println!("{:<44} {:>8} {:>12} {:>12} {}", format!("experts of blk.{il} [{ex}], q8{}, card vs host", if grouped { " tile" } else { "" }), format!("{}/{}", gt.ty.name(), dt.ty.name()),
                 format!("{t} rows"), format!("{worst:.1e}"), if diff == 0 { "same bits".to_string() } else { format!("{diff} of {} values differ  BAD", got.len()) });
    }
    Ok(bad)
}

#[cfg(test)]
mod tests {
    use super::Policy;

    #[test]
    fn a_block_is_cut_before_its_first_unconfident_draft() {
        let b = [(1, 0.9), (2, 0.4), (3, 0.95)];
        assert_eq!(Policy { max: 3, p_min: 0.0 }.cut(&b), 3);
        assert_eq!(Policy { max: 2, p_min: 0.0 }.cut(&b), 2);
        assert_eq!(Policy { max: 3, p_min: 0.5 }.cut(&b), 1);
        assert_eq!(Policy { max: 3, p_min: 0.95 }.cut(&b), 0);
    }
}
