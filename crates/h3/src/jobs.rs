//! What the engine can be asked to do, written once for both ways of asking: the one-shot commands (`h3d bench-blocks
//! ...`, which load, run and exit) and the daemon (`h3d daemon`, which keeps the model loaded between jobs).
//!
//! A job reports through a log callback and looks at a cancel flag between blocks - never inside one: a GPU process
//! stopped in the middle of a kernel can leave the xe driver stuck.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::Ctx as _;
use crate::device::{Device, Tensor};
use crate::dtype::{f32_to_bf16, DType};
use crate::rng::Rng;
use crate::safetensors::Checkpoint;
use crate::denoiser::{self, Conditions, Denoiser, KeyframeIn, Outer, RefIn, Schedule, Shape, TextRefiner};
use crate::vision::{Frames, Piece};
use crate::{dit, reference, Error, Result};
use serde_json::{json, Value};

pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The loaded engine: the GPU, the checkpoint, the denoiser's blocks and the small parts around them on the GPU.
///
/// nextcuda: the blocks are held lazily (`blocks`), and on more than one card they are split over the cards
/// (`dit::Blocks::load_split`). A split engine gives the cards to the text encoder for an encode - the blocks
/// released, the encoder resident over the cards, then freed (`encode_pieces_on`) - so each stage holds a model that
/// fits, and nothing is streamed.
pub struct Engine {
    pub dev: Arc<Device>,
    /// every card the engine may use (`dev` first)
    pub devs: Vec<Arc<Device>>,
    pub ck: Checkpoint,
    pub cfg: dit::Config,
    model: std::sync::Mutex<Option<Arc<dit::Blocks>>>,
    count: Option<usize>,
    pub outer: Outer,
    pub threads: usize,
    /// room kept on each card beside its blocks for a run's buffers (the stream, the scratch, the tables): 2 GiB for a
    /// clip; P-H3-Image sets its own
    pub reserve: u64,
    /// bytes that ride beside each block on its card (a resident LoRA's matrices, `lora::block_bytes`), counted when the
    /// blocks are placed over the cards; empty: none
    pub side: Vec<u64>,
    /// a pi-H3 adapter laid over the checkpoint (`piflow.rs`): its LoRAs, steps and DWD head
    pub pi: Option<crate::piflow::Adapter>,
    /// H3's MoE experts in blocks 15..34 in place of the dense FFN (`moe.rs`), when an experts file was named
    moe: Option<(Arc<crate::moe::ExpertsFile>, MoeOptions)>,
    /// the experts' pinned host copies, kept when the blocks are released and loaded again
    moe_host: std::sync::Mutex<crate::moe::HostCache>,
    /// the pinned copies of the blocks one card has no room for, kept the same way
    stream_host: std::sync::Mutex<crate::stream::HostCache>,
}

/// What runs over a denoiser (`Engine::load_cards_with`): one or the other
#[derive(Default)]
pub struct Extras {
    pub moe: Option<MoeOptions>,
    /// a pi-H3 adapter file, the steps it was distilled for (`None`: its name says), and other steps to try it with
    pub adapter: Option<(std::path::PathBuf, Option<usize>, Option<usize>)>,
}

/// How the experts are run.
#[derive(Clone, Debug, Default)]
pub struct MoeOptions {
    /// the experts file (prebuilt, from the base this denoiser is)
    pub file: std::path::PathBuf,
    /// run them though the file's own base name differs from the denoiser's
    pub force: bool,
    /// at most this many blocks' experts resident on the cards (the rest streamed); `None`: as many as fit
    pub resident: Option<usize>,
}

impl Engine {
    /// Opens the GPU and loads the first `count` blocks (all of them when `None`).
    pub fn load(path: &Path, count: Option<usize>, threads: usize, log: &mut dyn FnMut(String)) -> Result<Engine> {
        Engine::load_on(Device::open()?, path, count, threads, log)
    }

    /// The same, on a GPU already opened.
    pub fn load_on(dev: Arc<Device>, path: &Path, count: Option<usize>, threads: usize, log: &mut dyn FnMut(String)) -> Result<Engine> {
        Engine::load_cards(vec![dev], path, count, threads, log)
    }

    /// On several cards: the blocks split over them, loaded when first needed (one card: loaded now, as before)
    pub fn load_cards(devs: Vec<Arc<Device>>, path: &Path, count: Option<usize>, threads: usize, log: &mut dyn FnMut(String)) -> Result<Engine> {
        Engine::load_cards_with(devs, path, count, threads, Extras::default(), log)
    }

    /// The same with H3's MoE experts: the experts file is opened and checked against the denoiser first (a file for another
    /// base is an error, here, before anything is loaded); blocks 15..34 then load without their dense FFN, and their
    /// experts are placed beside them when the blocks load (`blocks`).
    /// Or with a pi-H3 adapter, laid over the checkpoint before anything of it is read.
    pub fn load_cards_with(devs: Vec<Arc<Device>>, path: &Path, count: Option<usize>, threads: usize, extras: Extras, log: &mut dyn FnMut(String)) -> Result<Engine> {
        let Extras { moe, adapter } = extras;
        if moe.is_some() && adapter.is_some() {
            return Err(Error("the MoE experts and a pi-H3 adapter do not go together: the adapter's LoRAs on the FFN of blocks 15-34 were distilled on the dense FFN the experts replace".into()));
        }
        let dev = devs.first().cloned().ok_or("no card for the engine")?;
        let mut ck = Checkpoint::open(path)?;
        let pi = adapter.map(|(file, steps, tried)| crate::piflow::Adapter::over(&mut ck, &file, steps, tried)).transpose().ctx("the pi-H3 adapter")?;
        if let Some(p) = &pi {
            log(format!("pi-h3  : {}", p.describe()));
        }
        log(format!("device : {}", devs.iter().map(|d| d.name()).collect::<Vec<_>>().join(" + ")));
        let outer = Outer::load(&dev, &ck)?;
        let mut cfg = dit::Config::from_checkpoint(&ck)?;
        cfg.blocks = count.unwrap_or(cfg.blocks).min(cfg.blocks);
        denoiser::check_fits(&cfg, &outer)?;
        let moe = match moe {
            None => None,
            Some(o) => {
                if count.is_some() {
                    return Err(Error("the MoE experts need the whole denoiser (no block count)".into()));
                }
                let f = crate::moe::ExpertsFile::open(&o.file).ctx(format!("the MoE experts {}", o.file.display()))?;
                for note in f.check_base(&cfg, path, o.force).ctx(format!("the MoE experts {}", o.file.display()))? {
                    log(format!("moe    : {note}"));
                }
                log(format!("moe    : {} ({} blocks {}..{}: shared {} + 1 of {} x {} of the FFN's {} neurons a token)", o.file.display(), f.spec.layers().count(), f.spec.first,
                            f.spec.last, f.spec.shared_w, f.spec.experts, f.spec.private_w, cfg.ffn));
                cfg.moe = Some((f.spec.first, f.spec.last));
                Some((Arc::new(f), o))
            }
        };
        let e = Engine { dev, devs, ck, cfg, model: std::sync::Mutex::new(None), count, outer, threads, reserve: 2u64 << 30, side: Vec::new(), pi, moe,
                         moe_host: Default::default(), stream_host: Default::default() };
        if e.devs.len() == 1 {
            let m = e.blocks()?;
            log(format!("blocks : {}, {:.2} GiB in {:.1} s", m.placed(), gib(m.load_bytes), m.load_seconds));
        }
        Ok(e)
    }

    /// The denoiser's blocks, loaded if they are not (split over the cards when there are several)
    pub fn blocks(&self) -> Result<Arc<dit::Blocks>> {
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = m.as_ref() {
            return Ok(b.clone());
        }
        let reserve: Vec<u64> = self.devs.iter().map(|_| self.reserve).collect();
        let mut b = match (&self.moe, self.devs.len() > 1) {
            (_, true) if self.moe.is_none() => dit::Blocks::load_split(&self.devs, &self.ck, &reserve, &self.side, self.threads)?,
            // one card: the blocks that fit beside a run's buffers on it, the rest (an int8 H3 on 16 GB) streamed
            (_, false) if self.may_stream() => {
                let b = Arc::new(self.one_card(self.reserve + self.side.iter().sum::<u64>())?);
                *m = Some(b.clone());
                return Ok(b);
            }
            (None, _) => dit::Blocks::load(&self.dev, &self.ck, self.count, self.threads)?,
            (Some((file, _)), true) => {
                // cards whose links to host memory differ: the blocks that stream experts go to the fast one
                let rates: Vec<f64> = self.devs.iter().map(|d| d.upload_rate().unwrap_or(0.0)).collect();
                eprintln!("moe    : host to card: {}", self.devs.iter().zip(&rates).map(|(d, r)| format!("{} {r:.1} GB/s", d.name())).collect::<Vec<_>>().join(", "));
                let rooms: Vec<u64> = self.devs.iter().map(|d| d.free_or_guess().saturating_sub(self.reserve)).collect();
                let n = self.cfg.blocks;
                let routed: Vec<bool> = (0..n).map(|i| self.cfg.routed("blocks", i)).collect();
                let bytes: Vec<u64> = (0..n).map(|i| dit::Blocks::block_bytes_of(&self.ck, "blocks", i, routed[i]) + self.side.get(i).copied().unwrap_or(0)).collect();
                match crate::moe::place(&rates, &rooms, &bytes, &routed, file.layout.bytes as u64)? {
                    Some(dev_of) => dit::Blocks::load_placed(&self.devs, &self.ck, "blocks", self.cfg, dev_of, self.threads)?,
                    None => dit::Blocks::load_split_cfg(&self.devs, &self.ck, self.cfg, &reserve, &self.side, self.threads)?,
                }
            }
            (Some(_), false) => dit::Blocks::load_from(&self.dev, &self.ck, "blocks", self.cfg, self.threads)?,
        };
        let report = |what: &str, b: &dit::Blocks| {
            for d in &b.devs {
                eprintln!("memory : {what}: {} {:.2} GiB counted of {:.2} (card free {:?})", d.name(), d.mem_used() as f64 / 1073741824.0, d.mem_cap() as f64 / 1073741824.0,
                          d.mem_free().map(|f| f as f64 / 1073741824.0));
            }
        };
        report("dense blocks placed", &b);
        if let Some((file, o)) = &self.moe {
            // each card's room for the experts: what it has free beside the denoiser, less the buffers a run needs and
            // the LoRAs' matrices that will ride beside the blocks
            let room: Vec<u64> = b.devs.iter().enumerate()
                .map(|(d, dev)| {
                    let lora: u64 = self.side.iter().zip(&b.dev_of).filter(|(_, c)| **c == d).map(|(s, _)| *s).sum();
                    dev.free_or_guess().saturating_sub(self.reserve).saturating_sub(lora)
                })
                .collect();
            let mut host = self.moe_host.lock().unwrap_or_else(|e| e.into_inner());
            b = b.with_moe(file, &room, o.resident, self.threads, &mut host, &mut |l| eprintln!("{l}"))?;
            report("experts placed", &b);
        }
        let b = Arc::new(b);
        *m = Some(b.clone());
        Ok(b)
    }

    /// Whether blocks may leave the card: one card, the whole dense denoiser, a kernel library that can feed them
    fn may_stream(&self) -> bool {
        self.devs.len() == 1 && self.count.is_none() && self.dev.can_feed()
    }

    /// The blocks on the one card with `beside` bytes left free there: those that fit, the others streamed. With the MoE
    /// experts, theirs stream through two buffers of their own (`moe-resident` keeps some on the card)
    fn one_card(&self, beside: u64) -> Result<dit::Blocks> {
        let experts = self.moe.as_ref().map(|(f, o)| {
            let n = o.resident.unwrap_or(0).min(f.spec.layers().count());
            (f, n, (n + 2) as u64 * f.layout.bytes as u64)
        });
        let kept = experts.as_ref().map_or(0, |e| e.2);
        let room = self.dev.free_or_guess().saturating_sub(beside + kept);
        let b = {
            let mut host = self.stream_host.lock().unwrap_or_else(|e| e.into_inner());
            dit::Blocks::load_room(&self.dev, &self.ck, self.cfg, room, self.threads, &mut host)?
        };
        match experts {
            None => Ok(b),
            Some((file, n, bytes)) => {
                let mut host = self.moe_host.lock().unwrap_or_else(|e| e.into_inner());
                b.with_moe(file, &[bytes], Some(n), self.threads, &mut host, &mut |l| eprintln!("{l}"))
            }
        }
    }

    /// The blocks with at least `beside` bytes left free on the one card: more of them move to host memory when they are
    /// in the way. They do not come back for a shorter run (a copy costs a step nothing while the blocks between
    /// compute longer); `release` starts over. (Several cards: `blocks`, as they were placed.)
    pub fn blocks_beside(&self, beside: &dyn Fn(Option<&dit::Blocks>) -> u64, log: &mut dyn FnMut(String)) -> Result<Arc<dit::Blocks>> {
        if !self.may_stream() {
            return self.blocks();
        }
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        let b = match m.take().map(Arc::try_unwrap) {
            None => {
                let b = self.one_card(beside(None))?;
                log(format!("blocks : {}, {:.2} GiB in {:.1} s", b.placed(), gib(b.load_bytes), b.load_seconds));
                b
            }
            Some(Ok(mut b)) => {
                let room = (self.dev.free_or_guess() + b.on_card(&self.ck)?).saturating_sub(beside(Some(&b)));
                let mut host = self.stream_host.lock().unwrap_or_else(|e| e.into_inner());
                if b.refit(&self.ck, room, self.threads, &mut host)? {
                    log(format!("blocks : {} (placed again in {:.1} s)", b.placed(), b.load_seconds));
                }
                b
            }
            // held elsewhere: left as it is
            Some(Err(b)) => {
                *m = Some(b.clone());
                return Ok(b);
            }
        };
        let b = Arc::new(b);
        *m = Some(b.clone());
        Ok(b)
    }

    /// Room on the one card for the encoders a run's pictures, clips and sounds go through (the VAE's encoder, then the
    /// vision tower) beside loaded blocks: some of them move to host memory when there is less. Nothing where the blocks
    /// are split over cards, or not loaded.
    pub fn room_to_encode(&self, log: &mut dyn FnMut(String)) -> Result<()> {
        let loaded = self.model.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        if self.may_stream() && loaded && self.dev.free_or_guess() < ENCODERS {
            self.blocks_beside(&|_| ENCODERS, log)?;
        }
        Ok(())
    }

    /// The blocks off the cards (an encode on a split engine needs them); the next `blocks` loads them again
    pub fn release(&self) {
        *self.model.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn inv_freq(&self) -> Result<Vec<f32>> {
        crate::dtype::bytes_to_f32(&self.ck.read("rope.inv_freq")?, self.ck.get("rope.inv_freq")?.dtype)
    }
}

/// What `Engine::room_to_encode` leaves free: the 32B's vision tower is 1.2 GiB and works in as much again, the VAE's
/// encoder less
const ENCODERS: u64 = 5 << 30;

/// How a running job talks back.
pub struct Ctl<'a> {
    pub log: &'a mut dyn FnMut(String),
    pub cancel: &'a AtomicBool,
    /// how far it is: (done, total), e.g. blocks
    pub progress: Option<&'a mut dyn FnMut(usize, usize)>,
}

impl Ctl<'_> {
    fn step(&mut self, done: usize, total: usize) {
        if let Some(p) = self.progress.as_mut() {
            p(done, total)
        }
    }

    fn say(&mut self, s: String) {
        (self.log)(s)
    }
    /// Between blocks: stop here if the job was cancelled. The GPU queue is asynchronous - without a wait, a job
    /// would have queued every block (48 s of work at 47k tokens) long before it looked at the flag - so a block
    /// boundary means: what was queued has run.
    fn check_at(&self, dev: &Device) -> Result<()> {
        dev.wait()?;
        self.check()
    }

    fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            Err(Error("cancelled".into()))
        } else {
            Ok(())
        }
    }
}

/// Random activations as bfloat16: the bytes for the device and the values they stand for.
pub fn activations(rng: &mut Rng, n: usize) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(n * 2);
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        let b = f32_to_bf16(rng.normal() * 0.7);
        bytes.extend_from_slice(&b.to_le_bytes());
        vals.push(crate::dtype::bf16_to_f32(b));
    }
    (bytes, vals)
}

/// Columns [from, from + width) of every `stride`-wide row.
fn columns(v: &[f32], stride: usize, from: usize, width: usize) -> Vec<f32> {
    v.chunks_exact(stride).flat_map(|r| r[from..from + width].iter().copied()).collect()
}

/// The denoiser's blocks against a dump of the reference pipeline (reference/h3x.py, H3X_DUMP_BLOCK): the host-side
/// tables, every stage of block 0, then the stream after later blocks. Fails when the result drifts.
pub fn check_block(e: &Engine, dump_path: &Path, ctl: &mut Ctl) -> Result<Value> {
    let model = e.blocks()?;
    let dump = Checkpoint::open(dump_path)?;
    let mut cfg = e.cfg;
    for (key, eps) in [("norm_eps", &mut cfg.norm_eps), ("qk_eps", &mut cfg.qk_eps)] {
        if let Some(v) = dump.metadata.get(key) {
            *eps = v.parse().map_err(|_| Error(format!("the dump's {key} is not a number: {v}")))?;
        }
    }
    if cfg.norm_eps != e.cfg.norm_eps || cfg.qk_eps != e.cfg.qk_eps {
        return Err(Error("the dump was made with other norm constants than the loaded model".into()));
    }
    let f32s = |name: &str| -> Result<Vec<f32>> { crate::dtype::bytes_to_f32(&dump.read(name)?, dump.get(name)?.dtype) };
    fn report(ctl: &mut Ctl, what: &str, got: &[f32], want: &[f32]) -> (f64, f64) {
        let (rel, cos) = reference::compare(got, want);
        ctl.say(format!("  {what:34} rel err {rel:.2e}  cosine {cos:.6}"));
        (rel, cos)
    }

    let rows: Vec<i32> = dump.read("mod_rows")?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let positions: Vec<f64> = dump.read("position_ids")?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let inv_freq = e.inv_freq()?;
    let t_emb = f32s("t_emb")?;
    let tokens = rows.len();
    ctl.say(format!("dump   : {tokens} tokens, {} timestep rows", t_emb.len() / cfg.t_dim));

    ctl.say("host side, against the reference:".into());
    let tables = model.blocks[0].tables(&cfg, &t_emb);
    let mut worst = 0f64;
    for (t, name) in tables.iter().zip(["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]) {
        worst = worst.max(reference::compare(t, &f32s(&format!("b0.{name}"))?).0);
    }
    ctl.say(format!("  {:34} rel err {worst:.2e}  (worst of six)", "block 0's tables"));
    // the dump's rotation matrices are [S, pairs, 2, 2] = (cos, -sin, sin, cos)
    let cs = dit::rotations(&positions, &inv_freq);
    let want_cs: Vec<f32> = f32s("rope_table")?.chunks_exact(4).flat_map(|m| [m[0], m[2]]).collect();
    report(ctl, "position rotations (cos, sin)", &cs, &want_cs);

    let dev = &e.dev;
    let step = dit::Step::new(dev, &model, &rows, &positions, &inv_freq, &t_emb)?;
    let scratch = dit::Scratch::whole(dev, &cfg, tokens, DType::BF16)?;
    let x_in = dump.read("x_in")?;
    let x = Tensor::from_bytes(dev, DType::BF16, &[tokens, cfg.hidden], &x_in)?;

    ctl.say("block 0, stage by stage (each stage runs on this engine's own previous stage):".into());
    let w = cfg.heads * cfg.head_dim;
    let mut worst_cos = 1f64;
    {
        let mut tap = |name: &str, t: &Tensor| -> Result<()> {
            let got = t.to_f32()?;
            let c = match name {
                "qkv_rotated" => {
                    let (_, cq) = report(ctl, "q after norm + rotation", &columns(&got, 3 * w, 0, w), &f32s("b0.q_rope")?);
                    let (_, ck) = report(ctl, "k after norm + rotation", &columns(&got, 3 * w, w, w), &f32s("b0.k_rope")?);
                    cq.min(ck)
                }
                _ => report(ctl, name, &got, &f32s(&format!("b0.{name}"))?).1,
            };
            worst_cos = worst_cos.min(c);
            Ok(())
        };
        model.block(0, &x, &step, &scratch, None, Some(&mut tap))?;
    }

    ctl.say("the stream after later blocks:".into());
    let last = e.cfg.blocks - 1;
    let mut after = Vec::new();
    for i in 1..=last {
        ctl.check_at(dev)?;
        ctl.step(i, 2 * (last + 1));
        model.block(i, &x, &step, &scratch, None, None)?;
        let key = if dump.metadata.get("last_block").is_some_and(|l| *l == i.to_string()) { "out.last".to_string() } else { format!("out.{i}") };
        if dump.entries.contains_key(&key) {
            let c = report(ctl, &format!("after block {i}"), &x.to_f32()?, &f32s(&key)?).1;
            after.push(json!({"block": i, "cosine": c}));
            worst_cos = worst_cos.min(c);
        }
    }

    // speed: the whole stack again, one wait at the end
    x.buf.write(0, &x_in)?;
    dev.wait()?;
    let t0 = Instant::now();
    for i in 0..=last {
        ctl.check_at(dev)?;
        ctl.step(last + 1 + i, 2 * (last + 1));
        model.block(i, &x, &step, &scratch, None, None)?;
    }
    dev.wait()?;
    let s = t0.elapsed().as_secs_f64();
    ctl.say(format!("speed  : {} blocks on {tokens} tokens in {:.2} s ({:.1} ms per block)", last + 1, s, s * 1e3 / (last + 1) as f64));
    if worst_cos > 0.99 {
        Ok(json!({"tokens": tokens, "worst_cosine": worst_cos, "after": after, "seconds": s}))
    } else {
        Err(Error(format!("the engine's result drifts from the reference (worst cosine {worst_cos:.4})")))
    }
}

/// The block stack on made-up tokens at a chosen sequence length: what one denoiser step costs, and where.
/// `blocks`: run only the first that many (all the loaded ones when `None`).
pub fn bench_blocks(e: &Engine, tokens: usize, blocks: Option<usize>, ctl: &mut Ctl) -> Result<Value> {
    let model = e.blocks()?;
    let cfg = e.cfg;
    let dev = &e.dev;
    let mut rng = Rng::new(0);
    let rows: Vec<i32> = (0..tokens).map(|i| if i < tokens / 20 { 1 } else { 0 }).collect();
    let positions: Vec<f64> = (0..tokens * 3).map(|_| (rng.uniform() * 64.0) as f64).collect();
    let t_emb: Vec<f32> = (0..cfg.t_dim).map(|_| rng.normal()).collect();
    let step = dit::Step::new(dev, &model, &rows, &positions, &e.inv_freq()?, &t_emb)?;
    let scratch = dit::Scratch::new(dev, &cfg, tokens, DType::BF16)?;
    // made-up input: a million random values repeated (drawing all 250 million at 47k tokens took the slow host
    // half a minute, during which a cancel could not get through)
    let (pattern, _) = activations(&mut rng, 1 << 20);
    let xb: Vec<u8> = pattern.iter().copied().cycle().take(tokens * cfg.hidden * 2).collect();
    ctl.check()?;
    let x = Tensor::from_bytes(dev, DType::BF16, &[tokens, cfg.hidden], &xb)?;
    let mut n = blocks.unwrap_or(e.cfg.blocks).min(e.cfg.blocks);
    // the stream and scratch here are on the first card: a model split over cards is timed on the blocks that sit there
    // (the denoiser itself moves the stream between cards)
    let on_first = model.dev_of.iter().take_while(|d| **d == 0).count();
    if on_first < n {
        ctl.say(format!("note   : the blocks are split over {} cards; timing the first {on_first} (the ones on the first card)", model.devs.len()));
        n = on_first;
    }

    // warm-up: the first call of each kernel shape compiles it
    model.block(0, &x, &step, &scratch, None, None)?;
    dev.wait()?;
    x.buf.write(0, &xb)?;
    let t0 = Instant::now();
    for i in 0..n {
        ctl.check_at(dev)?;
        ctl.step(i, 2 * n);
        model.block(i, &x, &step, &scratch, None, None)?;
    }
    dev.wait()?;
    let total = t0.elapsed().as_secs_f64();
    ctl.say(format!(
        "speed  : {n} blocks on {tokens} tokens in {total:.2} s ({:.1} ms per block), {:.1} of {:.1} GiB in use",
        total * 1e3 / n as f64,
        gib(dev.mem_used()),
        gib(dev.mem_cap())
    ));

    // where it goes: the same again, waiting for the device after every stage
    x.buf.write(0, &xb)?;
    let mut stages: Vec<(String, f64)> = Vec::new();
    let mut mark = Instant::now();
    {
        let mut tap = |name: &str, t: &Tensor| -> Result<()> {
            t.buf.device().wait()?;
            let dt = mark.elapsed().as_secs_f64();
            match stages.iter_mut().find(|(n, _)| n == name) {
                Some(s) => s.1 += dt,
                None => stages.push((name.to_string(), dt)),
            }
            mark = Instant::now();
            Ok(())
        };
        for i in 0..n {
            ctl.check_at(dev)?;
            if let Some(p) = ctl.progress.as_mut() {
                p(n + i, 2 * n);
            }
            model.block(i, &x, &step, &scratch, None, Some(&mut tap))?;
        }
    }
    let sum: f64 = stages.iter().map(|s| s.1).sum();
    let label = |n: &str| match n {
        "h1" | "h2" => "norm + scale/shift",
        "qkv" => "linear: q, k, v",
        "qkv_rotated" => "per-head norm + rotation (q, k)",
        "att" => "attention",
        "attn_out" => "linear: attention out",
        "x1" | "x2" => "gated add",
        "fc1" => "linear: MLP in",
        "mlp" => "gated activation + linear: MLP out",
        _ => "other",
    };
    let mut merged: Vec<(&str, f64)> = Vec::new();
    for (n, s) in &stages {
        match merged.iter_mut().find(|(l, _)| *l == label(n)) {
            Some(m) => m.1 += s,
            None => merged.push((label(n), *s)),
        }
    }
    merged.sort_by(|a, b| b.1.total_cmp(&a.1));
    ctl.say("stages (a wait after each, so the sum is a little above the run without):".into());
    let mut out = serde_json::Map::new();
    for (l, s) in merged {
        ctl.say(format!("  {l:36} {:7.1} ms per block  {:4.1}%", s * 1e3 / n as f64, s / sum * 100.0));
        out.insert(l.to_string(), json!(s * 1e3 / n as f64));
    }
    Ok(json!({"tokens": tokens, "blocks": n, "seconds": total, "ms_per_block": total * 1e3 / n as f64,
              "gib_in_use": gib(dev.mem_used()), "stages_ms_per_block": out}))
}

/// The silo against the shared kernels in one process: every kernel of block 0 on the same inputs (how far apart the
/// results are), then the blocks' times, the two taking turns `runs` times; the medians of each.
pub fn bench_silo(e: &Engine, tokens: usize, blocks: Option<usize>, runs: usize, ctl: &mut Ctl) -> Result<Value> {
    let cfg = e.cfg;
    // the tensors compared whole up to 8,192 tokens; longer, a run's own chunked buffers and the times alone
    let whole = tokens <= 8192;
    let model = if whole { e.blocks()? } else { e.blocks_beside(&|b| denoiser::clip_room(&cfg, tokens, b), ctl.log)? };
    let dev = &e.dev;
    if !dev.has_silo() {
        return Err(Error("bench-silo: no silo on this card (dist/silo/libnextcuda-h3.so, NS_SILO=0?)".into()));
    }
    let n = blocks.unwrap_or(cfg.blocks).min(model.dev_of.iter().take_while(|d| **d == 0).count()).max(1);
    let mut rng = Rng::new(0);
    let rows: Vec<i32> = (0..tokens).map(|i| if i < tokens / 20 { 1 } else { 0 }).collect();
    let positions: Vec<f64> = (0..tokens * 3).map(|_| (rng.uniform() * 64.0) as f64).collect();
    let t_emb: Vec<f32> = (0..cfg.t_dim).map(|_| rng.normal()).collect();
    let step = dit::Step::new(dev, &model, &rows, &positions, &e.inv_freq()?, &t_emb)?;
    let scratch = if whole { dit::Scratch::whole(dev, &cfg, tokens, DType::BF16)? } else { dit::Scratch::new(dev, &cfg, tokens, DType::BF16)? };
    let (pattern, _) = activations(&mut rng, 1 << 20);
    let xb: Vec<u8> = pattern.iter().copied().cycle().take(tokens * cfg.hidden * 2).collect();
    let x = Tensor::from_bytes(dev, DType::BF16, &[tokens, cfg.hidden], &xb)?;
    let mut apart = serde_json::Map::new();
    if whole {
        ctl.say(format!("apart  : block 0 on {tokens} tokens, each kernel on the same inputs (over the result's RMS)"));
    }
    for (name, rms, most, same) in if whole { model.silo_apart(0, &x, &step, &scratch)? } else { Vec::new() } {
        ctl.say(format!("  {name:14} rms {rms:.2e}  max {most:.2e}{}", if same { "  (every bit equal)" } else { "" }));
        apart.insert(name, json!({"rms": rms, "max": most, "equal": same}));
    }
    // [shared, silo]: a name's times, one a run
    let mut times: [BTreeMap<String, Vec<f64>>; 2] = Default::default();
    let r = (|| -> Result<()> {
        for run in 0..=runs.max(1) {
            for (side, t) in times.iter_mut().enumerate() {
                ctl.check()?;
                dev.use_silo(side == 1);
                let mut note = |k: &str, ms: f64| {
                    // the first round launches each kernel for the first time
                    if run > 0 {
                        t.entry(k.to_string()).or_default().push(ms);
                    }
                };
                note("expand the four matrices", model.expand_seconds(0, 10)? * 100.0);
                x.buf.write(0, &xb)?;
                let t0 = Instant::now();
                for i in 0..n {
                    model.block(i, &x, &step, &scratch, None, None)?;
                }
                dev.wait()?;
                note("block", t0.elapsed().as_secs_f64() * 1e3 / n as f64);
                x.buf.write(0, &xb)?;
                let mut mark = Instant::now();
                let mut parts: BTreeMap<String, f64> = BTreeMap::new();
                let mut tap = |name: &str, t: &Tensor| -> Result<()> {
                    t.buf.device().wait()?;
                    *parts.entry(name.to_string()).or_default() += mark.elapsed().as_secs_f64() * 1e3 / n as f64;
                    mark = Instant::now();
                    Ok(())
                };
                for i in 0..n {
                    model.block(i, &x, &step, &scratch, None, Some(&mut tap))?;
                }
                parts.iter().for_each(|(k, v)| note(&format!("  {k}"), *v));
            }
        }
        Ok(())
    })();
    dev.use_silo(true);
    r?;
    let median = |v: &[f64]| { let mut v = v.to_vec(); v.sort_by(f64::total_cmp); v.get(v.len() / 2).copied().unwrap_or(0.0) };
    ctl.say(format!("ms a block ({n} blocks, {tokens} tokens, the median of {} alternating runs): shared, silo", runs.max(1)));
    let mut out = serde_json::Map::new();
    let names: std::collections::BTreeSet<&String> = times[0].keys().chain(times[1].keys()).collect();
    for k in names {
        let (a, b) = (times[0].get(k).map_or(0.0, |v| median(v)), times[1].get(k).map_or(0.0, |v| median(v)));
        ctl.say(format!("  {k:28} {a:8.3} {b:8.3}  x{:.2}", a / b.max(1e-9)));
        out.insert(k.trim().to_string(), json!([a, b]));
    }
    Ok(json!({"tokens": tokens, "blocks": n, "apart": apart, "ms_per_block": out}))
}

/// A whole sampling run against a run dump of the reference pipeline (reference/h3x.py, H3X_DUMP_RUN): the same
/// text conditioning, starting noise and schedule; every step's denoised estimate compared with the reference's,
/// then the finished latents. `out`: where to write the latents (for the reference's decoders).
pub fn denoise(e: &Engine, dump_path: &Path, out: Option<&Path>, ctl: &mut Ctl) -> Result<Value> {
    let model = e.blocks()?;
    let t_all = Instant::now();
    let dump = Checkpoint::open(dump_path)?;
    let f32s = |name: &str| -> Result<Vec<f32>> { crate::dtype::bytes_to_f32(&dump.read(name)?, dump.get(name)?.dtype) };
    let meta = |k: &str, d: f32| -> f32 { dump.metadata.get(k).and_then(|v| v.parse().ok()).unwrap_or(d) };
    let schedule = Schedule { shift_video: meta("shift", 12.0), shift_audio: meta("audio_shift", 3.0), audio_scale: meta("audio_scale", 4.0) };
    if e.cfg.blocks != e.cfg.blocks {
        return Err(Error("denoise needs every block loaded".into()));
    }
    let vs = &dump.get("noise.video")?.shape; // [1, C, T, H, W]
    let as_ = &dump.get("noise.audio")?.shape; // [1, C, 2, T]
    let shape = Shape { t: vs[2], h: vs[3], w: vs[4], audio_t: as_[3] };
    let cs = &dump.get("context")?.shape; // [1, L, text_dim]
    let (l, text_dim) = (cs[1], cs[2]);
    let tags: Option<Vec<i32>> = match dump.entries.contains_key("token_tags") {
        true => Some(dump.read("token_tags")?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        false => None,
    };
    let sigmas = f32s("sigmas")?;
    let own = denoiser::sigmas(sigmas.len() - 1, schedule.shift_video);
    let worst_sigma = own.iter().zip(&sigmas).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    ctl.say(format!("dump   : {l} text tokens, video latent {}x{}x{}, audio {} frames, {} steps (schedule differs by {worst_sigma:.1e})",
                    shape.t, shape.h, shape.w, shape.audio_t, sigmas.len() - 1));

    // the text: projection + refiner, loaded for this and dropped
    let t0 = Instant::now();
    let text = {
        let refiner = TextRefiner::load(&e.dev, &e.ck, e.threads)?;
        let ctx = Tensor::from_bytes(&e.dev, DType::BF16, &[l, text_dim], &denoiser::bf16_bytes(&f32s("context")?))?;
        let t = refiner.run(&e.cfg, &ctx, None)?;
        e.dev.wait()?;
        t
    };
    ctl.say(format!("text   : refined in {:.1} s (refiner loaded and freed)", t0.elapsed().as_secs_f64()));
    ctl.check()?;

    // the starting noise: drawn here as PyTorch draws it (same seed), checked against the dump's
    let seed: u64 = dump.metadata.get("seed").and_then(|v| v.parse().ok()).unwrap_or(0);
    let (want_v, want_a) = (f32s("noise.video")?, f32s("noise.audio")?);
    let (noise_v, noise_a) = crate::noise::clip_noise(seed, want_v.len(), want_a.len());
    let worst_noise = noise_v.iter().zip(&want_v).chain(noise_a.iter().zip(&want_a)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    ctl.say(format!("noise  : seed {seed}, drawn by the engine; differs from the reference's by {worst_noise:.1e} at most"));
    if worst_noise > 1e-4 {
        return Err(Error("the engine's starting noise is not the reference's".into()));
    }

    // keyframes, as the reference's denoiser received them
    let mut cond = Conditions { seed, ..Conditions::default() };
    if let Some(v) = dump.metadata.get("visual_cond_noise_aug").and_then(|v| v.parse().ok()) {
        cond.visual_aug = v;
    }
    if let Some(v) = dump.metadata.get("audio_cond_noise_aug").and_then(|v| v.parse().ok()) {
        cond.audio_aug = v;
    }
    if let Some(list) = dump.metadata.get("keyframe_list") {
        let list: Value = serde_json::from_str(list).map_err(|e| Error(format!("keyframe_list: {e}")))?;
        for (i, k) in list.as_array().ok_or("keyframe_list is not a list")?.iter().enumerate() {
            let index = k["index"].as_u64().ok_or("a keyframe without an index")? as usize;
            let video = match k.get("video").is_some() {
                true => Some((f32s(&format!("kf.{i}.video"))?, dump.get(&format!("kf.{i}.video"))?.shape[2])),
                false => None,
            };
            let audio = match k.get("audio").is_some() {
                true => Some((f32s(&format!("kf.{i}.audio"))?, dump.get(&format!("kf.{i}.audio"))?.shape[3])),
                false => None,
            };
            ctl.say(format!("keyframe {i}: frame {index}{}{}", video.as_ref().map_or(String::new(), |v| format!(", video {} latent frames", v.1)),
                            audio.as_ref().map_or(String::new(), |a| format!(", audio {} latent frames", a.1))));
            cond.keyframes.push(KeyframeIn { frame_index: index, video, audio });
        }
    }
    if let Some(list) = dump.metadata.get("ref_list") {
        let list: Value = serde_json::from_str(list).map_err(|e| Error(format!("ref_list: {e}")))?;
        for (i, r) in list.as_array().ok_or("ref_list is not a list")?.iter().enumerate() {
            let audio = |i: usize| -> Result<Option<(Vec<f32>, usize)>> {
                let k = format!("ref.{i}.audio");
                if !dump.entries.contains_key(&k) {
                    return Ok(None);
                }
                Ok(Some((f32s(&k)?, dump.get(&k)?.shape[3])))
            };
            let video = |i: usize| -> Result<(Vec<f32>, [usize; 3])> {
                let k = format!("ref.{i}.video");
                let sh = &dump.get(&k)?.shape; // [1, 24, t, h, w]
                Ok((f32s(&k)?, [sh[2], sh[3], sh[4]]))
            };
            let r = match r["kind"].as_str() {
                Some("audio") => {
                    let (latent, t) = audio(i)?.ok_or("an audio reference without its latent")?;
                    RefIn::Audio { latent, t }
                }
                Some("image") => {
                    let (latent, [_, h, w]) = video(i)?;
                    RefIn::Image { latent, h, w }
                }
                Some("video" | "video_audio") => {
                    let (latent, [t, h, w]) = video(i)?;
                    RefIn::Video { latent, t, h, w, audio: audio(i)? }
                }
                other => return Err(Error(format!("reference {i}: a {other:?} reference?"))),
            };
            ctl.say(format!("ref {i}  : {}", match &r {
                RefIn::Audio { t, .. } => format!("audio, {t} latent frames"),
                RefIn::Image { h, w, .. } => format!("picture, {w}x{h} latent"),
                RefIn::Video { t, h, w, audio, .. } => format!("clip, {t} x {w}x{h} latent{}", audio.as_ref().map_or(String::new(), |a| format!(" + {} audio frames", a.1))),
            }));
            cond.refs.push(r);
        }
    }
    let mut d = Denoiser::new(&model, &e.outer, text, tags, shape, schedule, &cond)?;
    let steps = sigmas.len() - 1;
    let nblocks = e.cfg.blocks;
    ctl.say(format!("tokens : {}", d.tokens()));
    let mut per_step = Vec::new();
    let mut worst = 1f64;
    let mut t_step = Instant::now();
    let (v, a) = {
        let dev = e.dev.clone();
        let cancel = ctl.cancel;
        let mut progress = ctl.progress.take();
        let mut lines: Vec<String> = Vec::new();
        let r = denoiser::sample(
            &mut d,
            &noise_v,
            &noise_a,
            &sigmas,
            &mut |i, dv, da| {
                let secs = t_step.elapsed().as_secs_f64();
                t_step = Instant::now();
                let key = format!("x0.{:02}", i + 1);
                let (mut cv, mut ca) = (f64::NAN, f64::NAN);
                if dump.entries.contains_key(&format!("{key}.video")) {
                    cv = reference::compare(dv, &f32s(&format!("{key}.video"))?).1;
                    ca = reference::compare(da, &f32s(&format!("{key}.audio"))?).1;
                    worst = worst.min(cv).min(ca);
                }
                lines.push(format!("  step {}/{steps}  sigma {:.4}  {secs:6.2} s   cosine to the reference: video {cv:.5}  audio {ca:.5}", i + 1, sigmas[i]));
                per_step.push(json!({"step": i + 1, "seconds": secs, "cosine_video": cv, "cosine_audio": ca}));
                Ok(())
            },
            &mut |i, b| {
                if b == 0 || b == nblocks / 2 {
                    dev.wait()?;
                    if cancel.load(Ordering::Relaxed) {
                        return Err(Error("cancelled".into()));
                    }
                }
                if let Some(p) = progress.as_mut() {
                    p(i * nblocks + b, steps * nblocks);
                }
                Ok(())
            },
        );
        ctl.progress = progress;
        for s in lines {
            ctl.say(s);
        }
        r?
    };
    let cv = reference::compare(&v, &f32s("samples.video")?);
    let ca = reference::compare(&a, &f32s("samples.audio")?);
    ctl.say(format!("latents: video rel err {:.2e} cosine {:.5}; audio rel err {:.2e} cosine {:.5}", cv.0, cv.1, ca.0, ca.1));
    if let Some(p) = out {
        let mut t = BTreeMap::new();
        t.insert("samples.video".to_string(), (dump.get("samples.video")?.shape.clone(), v));
        t.insert("samples.audio".to_string(), (dump.get("samples.audio")?.shape.clone(), a));
        crate::safetensors::write_f32(p, &t, &dump.metadata)?;
        ctl.say(format!("written: {}", p.display()));
    }
    let secs = t_all.elapsed().as_secs_f64();
    ctl.say(format!("total  : {secs:.1} s"));
    Ok(json!({"tokens": d.tokens(), "steps": per_step, "cosine_video": cv.1, "cosine_audio": ca.1, "worst_step_cosine": worst, "seconds": secs}))
}

/// The decoders' checkpoints: video, and audio (optional: a silent clip without it).
pub struct Vaes<'a> {
    pub video: &'a Path,
    pub audio: Option<&'a Path>,
    /// the latent upscaler and its factor (the video latents are upscaled before the video decoder)
    pub upscale: Option<(&'a Path, f32)>,
    /// instead: the pixel upscaler (an ESRGAN-type network, esrgan.rs) and the factor - the clip is decoded at its
    /// sampled size and the frames enlarged to the size the latent upscaler would give
    pub pixel: Option<(&'a Path, f32)>,
}

/// Latents -> a clip: the video decoder (and the audio decoder) on the latents in `latents` (a `.safetensors` with
/// `samples.video` / `samples.audio`, as `denoise` writes it, or `latents.*`), written to `out` (.mp4). `check`: a
/// decode dump of the reference (h3x.py H3X_DUMP_DECODE) to compare the frames and the sound with.
pub fn decode(dev: &Arc<Device>, threads: usize, latents: &Path, vaes: &Vaes, out: Option<&Path>, check: Option<&Path>, ctl: &mut Ctl) -> Result<Value> {
    let lat = Checkpoint::open(latents)?;
    let key = ["samples.video", "latents.video"].into_iter().find(|k| lat.entries.contains_key(*k)).ok_or("the latents file has no samples.video")?;
    let shape = lat.get(key)?.shape.clone(); // [1, 24, T, H, W]
    let video = crate::dtype::bytes_to_f32(&lat.read(key)?, lat.get(key)?.dtype)?;
    let audio = match ["samples.audio", "latents.audio"].into_iter().find(|k| lat.entries.contains_key(*k)) {
        Some(k) => Some((crate::dtype::bytes_to_f32(&lat.read(k)?, lat.get(k)?.dtype)?, lat.get(k)?.shape[3])), // [1, 32, 2, T]
        None => None,
    };
    decode_latents(dev, threads, Latents { video, t: shape[2], h: shape[3], w: shape[4], audio, dwd: None, paste: None }, vaes, out, check, ctl)
}

/// A clip's finished latents: video [24, t, h, w], and audio [32, 2, T] with its T.
pub struct Latents {
    pub video: Vec<f32>,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub audio: Option<(Vec<f32>, usize)>,
    /// the frames already made (a DWD head's: [3, frames, H, W] in [0, 1], their count, the seconds it took): no video
    /// decoder then
    pub dwd: Option<(Vec<f32>, usize, f64)>,
    /// MPEG-Diffusion's paste (mpeg.rs): the half-res track decoded too, enlarged and pasted under the full-res frames
    /// outside the region
    pub paste: Option<crate::mpeg::Paste>,
}

/// Latents in memory -> frames and sound (and an .mp4); see `decode`.
pub fn decode_latents(dev: &Arc<Device>, threads: usize, lat: Latents, vaes: &Vaes, out: Option<&Path>, check: Option<&Path>, ctl: &mut Ctl) -> Result<Value> {
    decode_latents_chain(dev, threads, lat, vaes, out, check, None, ctl)
}

/// The same; `chain`: also write the next clip's anchors beside it - `<base>.last.png` (the last frame, lossless)
/// and `<base>.lastaud.safetensors` (the last 2 s of sound at the model's own level).
#[allow(clippy::too_many_arguments)]
pub fn decode_latents_chain(dev: &Arc<Device>, threads: usize, lat: Latents, vaes: &Vaes, out: Option<&Path>, check: Option<&Path>, chain: Option<&Path>, ctl: &mut Ctl) -> Result<Value> {
    let vae = vaes.video;
    let t_all = Instant::now();
    let (t, mut h, mut w) = (lat.t, lat.h, lat.w);
    let mut z = lat.video;
    let mut report = json!({});
    let latent_up = if vaes.pixel.is_some() || lat.dwd.is_some() { None } else { vaes.upscale };
    if lat.dwd.is_some() && vaes.upscale.is_some() && vaes.pixel.is_none() {
        ctl.say("upscale: the DWD head made the frames, there are no latents to enlarge before a decode: skipped (pixel_upscaler enlarges frames)".to_string());
    }
    if let Some((up, s)) = latent_up {
        let t0 = Instant::now();
        let u = crate::upscale::Upscaler::load(dev, &Checkpoint::open(up)?)?;
        let cancel = ctl.cancel;
        let (z2, ho, wo) = u.upscale(&z, t, h, w, s, &mut || {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error("cancelled".into()));
            }
            Ok(())
        })?;
        let secs = t0.elapsed().as_secs_f64();
        ctl.say(format!("upscale: latents {w}x{h} -> {wo}x{ho} (x{s}) in {secs:.1} s"));
        report["upscale_seconds"] = json!(secs);
        if let Some(c) = check {
            let d = Checkpoint::open(c)?;
            let want = crate::dtype::bytes_to_f32(&d.read("latents.video")?, d.get("latents.video")?.dtype)?;
            if want.len() == z2.len() {
                let (rel, cos) = reference::compare(&z2, &want);
                ctl.say(format!("check  : against the reference's upscaled latents: rel err {rel:.2e}, cosine {cos:.6}"));
                report["upscale_cosine"] = json!(cos);
            } else {
                ctl.say(format!("check  : the reference's latents have {} values ({:?}), ours {}", want.len(), d.get("latents.video")?.shape, z2.len()));
            }
        }
        drop(u);
        (z, h, w) = (z2, ho, wo);
    }
    let (mut fh, mut fw) = (h * 16, w * 16);
    let mut tiles = 0usize;
    let (mut px, frames, secs) = match lat.dwd {
        Some(made) => made,
        None => {
            let ck = Checkpoint::open(vae)?;
            let dec = crate::vae::VideoDecoder::load(dev, &ck, threads)?;
            ctl.say(format!("vae    : {} loaded, {:.2} GiB in {:.1} s", vae.display(), gib(dec.load_bytes), dec.load_seconds));
            ctl.say(format!("latents: video {t}x{h}x{w}"));
            let t0 = Instant::now();
            let cancel = ctl.cancel;
            let (px, frames) = dec.decode(&z, t, h, w, &mut || {
                tiles += 1;
                dev.wait()?;
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error("cancelled".into()));
                }
                Ok(())
            })?;
            let secs = t0.elapsed().as_secs_f64();
            ctl.say(format!("decoded: {frames} frames of {fw}x{fh} in {secs:.1} s ({tiles} batches of tiles)"));
            let mut px = px;
            if let Some(p) = &lat.paste {
                // MPEG-Diffusion: the half-res track decoded at its own size, its pixels enlarged x2 (bicubic) and pasted
                // under the full-res frames with the region's ramp
                let t0 = Instant::now();
                let (lp, lf) = dec.decode(&p.lr, t, p.lr_h, p.lr_w, &mut || {
                    dev.wait()?;
                    ctl.check()
                })?;
                if lf != frames || 2 * 16 * p.lr_h != fh || 2 * 16 * p.lr_w != fw {
                    return Err(Error(format!("the half-res track decoded to {lf} frames of {}x{}, the clip {frames} of {fw}x{fh}", 16 * p.lr_w, 16 * p.lr_h)));
                }
                let up = crate::mpeg::bicubic2x(&lp, 3 * lf, 16 * p.lr_h, 16 * p.lr_w, 0.0, 1.0);
                drop(lp);
                crate::mpeg::paste(&mut px, &up, &p.weight, t, frames, fh, fw);
                let secs = t0.elapsed().as_secs_f64();
                ctl.say(format!("mpeg   : half-res track decoded ({}x{}), enlarged and pasted in {secs:.1} s", 16 * p.lr_w, 16 * p.lr_h));
                report["paste_seconds"] = json!(secs);
            }
            (px, frames, secs)
        }
    };
    if let Some((pp, s)) = vaes.pixel {
        // the size the latent upscaler would have given: its latent size, in pixels
        let (ho, wo) = (((h as f32 * s).round() as usize) * 16, ((w as f32 * s).round() as usize) * 16);
        let t0 = Instant::now();
        let u = crate::esrgan::PixelUpscaler::load(dev, &Checkpoint::open(pp)?)?;
        px = u.upscale(&px, frames, fh, fw, ho, wo, &mut || ctl.check())?;
        let secs = t0.elapsed().as_secs_f64();
        ctl.say(format!("pixels : {fw}x{fh} -> {wo}x{ho} (x{s}, network x{} then area) by {} in {secs:.1} s", u.scale, pp.display()));
        report["pixel_upscale_seconds"] = json!(secs);
        (fh, fw) = (ho, wo);
    }
    for (k, v) in [("frames", json!(frames)), ("width", json!(fw)), ("height", json!(fh)), ("seconds", json!(secs)), ("tiles", json!(tiles))] {
        report[k] = v;
    }
    if let Some(c) = check {
        let d = Checkpoint::open(c)?;
        let want = crate::dtype::bytes_to_f32(&d.read("images")?, d.get("images")?.dtype)?; // [.., F, H, W, 3]
        if want.len() != px.len() {
            return Err(Error(format!("the reference decoded {} values ({:?}), this engine {}", want.len(), d.get("images")?.shape, px.len())));
        }
        let plane = fh * fw;
        // ours planar [3, F, H, W] -> the reference's [F, H, W, 3]
        let mut ours = vec![0f32; px.len()];
        for c in 0..3 {
            for fi in 0..frames {
                for i in 0..plane {
                    ours[(fi * plane + i) * 3 + c] = px[(c * frames + fi) * plane + i];
                }
            }
        }
        let (rel, cos) = reference::compare(&ours, &want);
        let mse = ours.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / ours.len() as f64;
        let psnr = 10.0 * (1.0 / mse.max(1e-20)).log10();
        ctl.say(format!("check  : against the reference's frames: rel err {rel:.2e}, cosine {cos:.6}, PSNR {psnr:.1} dB"));
        report["psnr"] = json!(psnr);
        report["cosine"] = json!(cos);
    }
    // the sound
    let mut sound = None;
    if let Some(ap) = vaes.audio {
        let (za, at) = lat.audio.as_ref().ok_or("the latents have no audio")?;
        let (za, at) = (za, *at);
        let t0 = Instant::now();
        let ad = crate::audio::AudioDecoder::load(dev, &Checkpoint::open(ap)?)?;
        let ch = ad.decode(za, at, &mut || ctl.check())?;
        let secs = t0.elapsed().as_secs_f64();
        ctl.say(format!("audio  : {at} latent frames -> {} samples x 2 in {secs:.1} s", ch[0].len()));
        report["audio_seconds"] = json!(secs);
        if let Some(c) = check {
            let d = Checkpoint::open(c)?;
            if d.entries.contains_key("waveform") {
                let want = crate::dtype::bytes_to_f32(&d.read("waveform")?, d.get("waveform")?.dtype)?; // [1, L, 2]
                let ours: Vec<f32> = (0..ch[0].len()).flat_map(|i| [ch[0][i], ch[1][i]]).collect();
                if want.len() == ours.len() {
                    let (rel, cos) = reference::compare(&ours, &want);
                    ctl.say(format!("check  : against the reference's sound: rel err {rel:.2e}, cosine {cos:.6}"));
                    report["audio_cosine"] = json!(cos);
                } else {
                    ctl.say(format!("check  : the reference's sound has {} values, ours {}", want.len(), ours.len()));
                }
            }
        }
        sound = Some(crate::media::Audio { channels: ch, sample_rate: crate::audio::SAMPLE_RATE });
    }
    if let Some(base) = chain {
        let plane = fh * fw;
        let last: Vec<f32> = (0..plane).flat_map(|i| (0..3).map(move |c| (c, i))).map(|(c, i)| px[(c * frames + frames - 1) * plane + i]).collect();
        let png = base.with_extension("last.png");
        crate::media::write_png(&png, &last, fw, fh)?;
        let mut written = vec![png.display().to_string()];
        if let Some(snd) = &sound {
            let keep = (2 * snd.sample_rate as usize).min(snd.channels[0].len());
            let n = snd.channels[0].len();
            let wav: Vec<f32> = snd.channels.iter().flat_map(|c| c[n - keep..].to_vec()).collect();
            let p = base.with_extension("lastaud.safetensors");
            crate::safetensors::write_f32(&p, &BTreeMap::from([("waveform".to_string(), (vec![1, 2, keep], wav))]),
                                            &BTreeMap::from([("sr".to_string(), snd.sample_rate.to_string())]))?;
            written.push(p.display().to_string());
        }
        ctl.say(format!("chain  : {}", written.join(", ")));
    }
    if let Some(o) = out {
        crate::media::write_mp4(o, &crate::media::Frames { px: &px, count: frames, height: fh, width: fw, fps: 24 }, sound.as_ref(), ctl.log)?;
        ctl.say(format!("written: {}", o.display()));
    }
    ctl.say(format!("total  : {:.1} s", t_all.elapsed().as_secs_f64()));
    Ok(report)
}

/// The encoders against a reference encoder dump (h3x.py encdump): the video encoder on a picture and on a clip's
/// last frames, the audio encoder on a stretch of sound - the same inputs, the latents compared.
pub fn check_encoders(dev: &Arc<Device>, vae: &Path, audio_vae: &Path, dump_path: &Path, ctl: &mut Ctl) -> Result<Value> {
    let d = Checkpoint::open(dump_path)?;
    let f = |k: &str| -> Result<Vec<f32>> { crate::dtype::bytes_to_f32(&d.read(k)?, d.get(k)?.dtype) };
    let mut report = serde_json::Map::new();
    let venc = crate::venc::VideoEncoder::load(dev, &Checkpoint::open(vae)?)?;
    for which in ["image", "clip"] {
        let key = format!("{which}.pixels");
        if !d.entries.contains_key(&key) {
            continue;
        }
        let sh = d.get(&key)?.shape.clone(); // [F, H, W, 3]
        let t0 = Instant::now();
        let (z, t) = venc.encode(&f(&key)?, sh[0], sh[1], sh[2], &mut || ctl.check())?;
        let secs = t0.elapsed().as_secs_f64();
        let want = f(&format!("{which}.latent"))?;
        let ws = d.get(&format!("{which}.latent"))?.shape.clone();
        if want.len() != z.len() {
            ctl.say(format!("{which:6}: {} frames -> {t} latent frames, the reference {:?}: sizes differ", sh[0], ws));
            continue;
        }
        let (rel, cos) = reference::compare(&z, &want);
        ctl.say(format!("{which:6}: {} frames {}x{} -> {t} latent frames in {secs:.2} s; against the reference: rel err {rel:.2e}, cosine {cos:.6}", sh[0], sh[2], sh[1]));
        report.insert(which.into(), json!({"cosine": cos, "seconds": secs}));
    }
    drop(venc);
    if d.entries.contains_key("audio.waveform") {
        let aenc = crate::audio::AudioEncoder::load(dev, &Checkpoint::open(audio_vae)?)?;
        let sh = d.get("audio.waveform")?.shape.clone(); // [1, C, L]
        let w = f("audio.waveform")?;
        let chans: Vec<Vec<f32>> = (0..2).map(|c| w[(c.min(sh[1] - 1)) * sh[2]..][..sh[2]].to_vec()).collect();
        let t0 = Instant::now();
        let (z, t) = aenc.encode(&chans)?;
        let secs = t0.elapsed().as_secs_f64();
        let want = f("audio.latent")?;
        if want.len() == z.len() {
            let (rel, cos) = reference::compare(&z, &want);
            ctl.say(format!("audio : {} samples -> {t} latent frames in {secs:.2} s; against the reference: rel err {rel:.2e}, cosine {cos:.6}", sh[2]));
            report.insert("audio".into(), json!({"cosine": cos, "seconds": secs}));
        } else {
            ctl.say(format!("audio : {t} latent frames, the reference {:?}: sizes differ", d.get("audio.latent")?.shape));
        }
    }
    Ok(Value::Object(report))
}

/// The text encoder's files: its GGUF weights, the tokenizer's directory, and its vision tower (pictures and clips in
/// the prompt need it).
pub struct TeFiles<'a> {
    pub te: &'a Path,
    pub tokenizer: &'a Path,
    pub visual: Option<&'a Path>,
    /// where `embedding:NAME` finds its rows (the effect embeddings)
    pub embeddings: Option<&'a Path>,
    /// a smaller model in the 32B's place, through its key (`standin`); a prompt that shows the encoder pictures or
    /// effect embeddings still takes the 32B
    pub standin: Option<crate::standin::StandIn<'a>>,
}

/// A presentation the stand-in can read: no pictures or clips, no `embedding:NAME` (rows made for the 32B alone)
fn text_only(pieces: &[Piece]) -> bool {
    pieces.iter().all(|p| matches!(p, Piece::Text(t) if !t.contains("embedding:")))
}

/// The stand-in's files from a job's keys: `te_standin` (the donor's GGUF), `te_key` (a key file, or `ridge` / `lora`
/// for the model's `te_key_ridge` / `te_key_lora`), `te_sink` (the 32B's token-0 row). None without both a donor and a
/// key, or with `te_key: native`.
pub fn standin_of(spec: &Value) -> Result<Option<crate::standin::StandIn<'_>>> {
    let s = |k: &str| spec.get(k).and_then(|d| d.as_str()).filter(|v| !v.is_empty());
    let key = match s("te_key") {
        None | Some("native") | Some("32b") => return Ok(None),
        Some("ridge") => s("te_key_ridge").ok_or("te_key ridge: the model names no te_key_ridge file")?,
        Some("lora") => s("te_key_lora").ok_or("te_key lora: the model names no te_key_lora file")?,
        Some(p) => p,
    };
    let donor = s("te_standin").ok_or("te_key needs te_standin: the stand-in encoder's GGUF (Qwen3.5)")?;
    Ok(Some(crate::standin::StandIn { donor: Path::new(donor), key: Path::new(key), sink: s("te_sink").map(Path::new) }))
}

/// The stand-in's conditioning when the files name one and the presentation is text alone: (conditioning, what it
/// stands for: the rows' ids, no vision; seconds). None: the 32B's turn (no stand-in, or pictures / embeddings it
/// cannot read - said in the log).
fn standin_pieces(dev: &Arc<Device>, pieces: &[Piece], files: &TeFiles, ctl: &mut Ctl)
                  -> Result<Option<(Vec<f32>, crate::vision::Presented, usize, f64)>> {
    let Some(si) = files.standin.as_ref() else { return Ok(None) };
    if !text_only(pieces) {
        ctl.say("te     : the stand-in reads text alone; this prompt shows pictures or effect embeddings - the 32B encodes it".to_string());
        return Ok(None);
    }
    let text: String = pieces.iter().filter_map(|p| match p {
        Piece::Text(t) => Some(t.as_str()),
        _ => None,
    }).collect();
    // the prompt cache: the stand-in's files and the text
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (si.identity(), &text).hash(&mut h);
    let dir = std::env::var("H3_PROMPT_CACHE").map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join(".cache/nextcuda/h3-prompts"));
    let file = dir.join(format!("{:016x}.standin.f32", h.finish()));
    let ids_file = file.with_extension("ids");
    if let (Ok(b), Ok(ib)) = (std::fs::read(&file), std::fs::read(&ids_file)) {
        let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if !ids.is_empty() && b.len() == ids.len() * crate::standin::TARGET * 4 {
            ctl.say(format!("encoded: {} x {} by the stand-in, from the prompt cache ({})", ids.len(), crate::standin::TARGET, file.display()));
            let ctx = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let tags = vec![1; ids.len()];
            return Ok(Some((ctx, crate::vision::Presented { ids, tags, seen: Vec::new(), embeds: Vec::new() }, crate::standin::TARGET, 0.0)));
        }
    }
    let cancel = ctl.cancel;
    let (ctx, ids, secs) = crate::standin::encode(dev, si, &text, files.tokenizer, &|| cancel.load(Ordering::Relaxed), &mut |l| ctl.say(l))?;
    if std::fs::create_dir_all(&dir).is_ok() {
        let _ = std::fs::write(&file, ctx.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let _ = std::fs::write(&ids_file, ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    }
    let tags = vec![1; ids.len()];
    Ok(Some((ctx, crate::vision::Presented { ids, tags, seen: Vec::new(), embeds: Vec::new() }, crate::standin::TARGET, secs)))
}

/// A prompt -> the denoiser's text conditioning: the tokenizer and the text encoder, streamed layer by layer.
/// `check`: a run dump whose `context` is the reference's conditioning for the same prompt. `out`: a `.safetensors`
/// with `context` [1, L, 5120] and `token_tags`.
pub fn encode(dev: &Arc<Device>, threads: usize, prompt: &str, files: &TeFiles, out: Option<&Path>, check: Option<&Path>, ctl: &mut Ctl) -> Result<Value> {
    encode_with(dev, threads, &[], prompt, files, out, check, ctl)
}

/// The same with pictures ahead of the prompt (`<Picture i>: ` and each picture at its own size, sides rounded to 32),
/// as the image-to-video presentation shows its keyframes
#[allow(clippy::too_many_arguments)]
pub fn encode_with(dev: &Arc<Device>, threads: usize, pictures: &[&Path], prompt: &str, files: &TeFiles, out: Option<&Path>, check: Option<&Path>,
                   ctl: &mut Ctl) -> Result<Value> {
    let t_all = Instant::now();
    let mut pieces = Vec::new();
    for (i, p) in pictures.iter().enumerate() {
        let (pw, ph) = crate::media::size(p)?;
        let (w, h) = (round32(pw as f64), round32(ph as f64));
        let (px, _) = crate::media::read_frames_tail(p, 1, w, h, crate::media::Fit::Stretch)?;
        pieces.push(Piece::Text(format!("<Picture {}>: ", i + 1)));
        pieces.push(Piece::Vision(Frames { frames: vec![px], w, h }));
    }
    pieces.push(Piece::Text(prompt.to_string()));
    let (ctx, presented, hidden, secs) = encode_pieces(dev, threads, &pieces, files, ctl)?;
    let ids = presented.ids.clone();
    let mut report = json!({"tokens": ids.len(), "seconds": secs});
    if let Some(c) = check {
        let d = Checkpoint::open(c)?;
        let want = crate::dtype::bytes_to_f32(&d.read("context")?, d.get("context")?.dtype)?;
        if want.len() == ctx.len() {
            let (rel, cos) = reference::compare(&ctx, &want);
            ctl.say(format!("check  : against the reference's conditioning: rel err {rel:.2e}, cosine {cos:.6}"));
            // per token, the worst
            let worst = ctx.chunks(hidden).zip(want.chunks(hidden)).map(|(a, b)| reference::compare(a, b).1).fold(1f64, f64::min);
            ctl.say(format!("check  : the worst token's cosine {worst:.6}"));
            report["cosine"] = json!(cos);
            report["worst_token_cosine"] = json!(worst);
        } else {
            ctl.say(format!("check  : the reference's conditioning has {} values ({:?}), ours {}", want.len(), d.get("context")?.shape, ctx.len()));
        }
    }
    if let Some(o) = out {
        let mut t = BTreeMap::new();
        t.insert("context".to_string(), (vec![1, ids.len(), hidden], ctx));
        t.insert("token_tags".to_string(), (vec![ids.len()], presented.tags.iter().map(|t| *t as f32).collect()));
        crate::safetensors::write_f32(o, &t, &BTreeMap::from([("prompt".to_string(), prompt.to_string())]))?;
        ctl.say(format!("written: {}", o.display()));
    }
    ctl.say(format!("total  : {:.1} s", t_all.elapsed().as_secs_f64()));
    Ok(report)
}

/// The tokenizer and the streamed text encoder: (conditioning [L, hidden], token ids, hidden, seconds).
pub fn encode_prompt(dev: &Arc<Device>, threads: usize, prompt: &str, files: &TeFiles, ctl: &mut Ctl) -> Result<(Vec<f32>, Vec<u32>, usize, f64)> {
    encode_presentation(dev, threads, &[], prompt, files, ctl)
}

/// The same with labels ahead of the prompt (`<Audio 1>: ` per reference audio): the reference tokenizes every
/// piece of the presentation on its own and joins the ids.
pub fn encode_presentation(dev: &Arc<Device>, threads: usize, labels: &[String], prompt: &str, files: &TeFiles, ctl: &mut Ctl) -> Result<(Vec<f32>, Vec<u32>, usize, f64)> {
    let mut pieces: Vec<Piece> = labels.iter().map(|l| Piece::Text(l.clone())).collect();
    pieces.push(Piece::Text(prompt.to_string()));
    let (ctx, p, hidden, secs) = encode_pieces(dev, threads, &pieces, files, ctl)?;
    Ok((ctx, p.ids, hidden, secs))
}

/// The presentation's pieces - text, and pictures through the vision tower - to the conditioning: (conditioning
/// [L, hidden], what was presented: ids, modality tags, vision blocks; hidden, seconds)
pub fn encode_pieces(dev: &Arc<Device>, threads: usize, pieces: &[Piece], files: &TeFiles, ctl: &mut Ctl) -> Result<(Vec<f32>, crate::vision::Presented, usize, f64)> {
    let (te, tokenizer) = (files.te, files.tokenizer);
    let tok = crate::tokenizer::Tokenizer::load(tokenizer)?;
    let presented = crate::vision::present(pieces, &tok, files.visual, files.embeddings, dev.index, &mut |l| ctl.say(l))?;
    if let Some(r) = standin_pieces(dev, pieces, files, ctl)? {
        return Ok(r);
    }
    let ids = &presented.ids;
    ctl.say(format!("prompt : {} tokens{}", ids.len(), if presented.has_vision() {
        format!(" ({} in {} vision blocks)", presented.seen.iter().map(|s| s.grid.0 * s.grid.1 + 2).sum::<usize>(), presented.seen.len())
    } else {
        String::new()
    }));
    let enc = crate::te::TextEncoder::open(te)?;
    ctl.say(format!("te     : {} layers, hidden {}, {} query / {} key-value heads ({})", enc.layers, enc.hidden, enc.heads, enc.kv_heads, te.display()));
    let t0 = Instant::now();
    let cancel = ctl.cancel;
    let layers = enc.layers;
    let mut progress = ctl.progress.take();
    let r = enc.encode(dev, ids, &presented.seen, &presented.embeds, threads, &mut |i| {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error("cancelled".into()));
        }
        if let Some(p) = progress.as_mut() {
            p(i, layers);
        }
        Ok(())
    });
    ctl.progress = progress;
    let ctx = r?;
    let secs = t0.elapsed().as_secs_f64();
    ctl.say(format!("encoded: {} x {} in {secs:.1} s (layers from {})", ids.len(), enc.hidden, enc.source.lock().map(|s| s.clone()).unwrap_or_default()));
    Ok((ctx, presented, enc.hidden, secs))
}

/// `encode_pieces` for an engine: on one card, as it is; split over cards, the prompt's conditioning from the cache
/// of earlier encodes when it has it (the same tokens, pictures and embeddings, the same text encoder file), else the
/// blocks released and the text encoder resident over the cards for this encode (nextcuda: nothing streamed).
pub fn encode_pieces_on(e: &Engine, pieces: &[Piece], files: &TeFiles, ctl: &mut Ctl) -> Result<(Vec<f32>, crate::vision::Presented, usize, f64)> {
    if let Some(si) = files.standin.as_ref().filter(|_| text_only(pieces)) {
        // the stand-in on the card with the most room, the blocks released first when the donor would not fit beside
        // them (they come back for the denoise, as after the 32B)
        let need = std::fs::metadata(si.donor).map(|m| m.len()).unwrap_or(0) + e.reserve;
        let roomiest = |devs: &[Arc<Device>]| devs.iter().max_by_key(|d| d.free_or_guess()).cloned().unwrap_or_else(|| e.dev.clone());
        let mut dev = roomiest(&e.devs);
        if dev.free_or_guess() < need {
            e.release();
            dev = roomiest(&e.devs);
        }
        if let Some(r) = standin_pieces(&dev, pieces, files, ctl)? {
            return Ok(r);
        }
    } else if files.standin.is_some() {
        ctl.say("te     : the stand-in reads text alone; this prompt shows pictures or effect embeddings - the 32B encodes it".to_string());
    }
    let files = &TeFiles { standin: None, ..*files };
    if e.devs.len() < 2 {
        return encode_pieces(&e.dev, e.threads, pieces, files, ctl);
    }
    let tok = crate::tokenizer::Tokenizer::load(files.tokenizer)?;
    let presented = crate::vision::present(pieces, &tok, files.visual, files.embeddings, e.dev.index, &mut |l| ctl.say(l))?;
    ctl.say(format!("prompt : {} tokens", presented.ids.len()));
    // the cache key: the encoder file (path, size, mtime) and everything the encoder reads
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let meta = std::fs::metadata(files.te)?;
    (files.te, meta.len(), meta.modified().ok()).hash(&mut h);
    presented.ids.hash(&mut h);
    for s in &presented.seen {
        (s.at, s.grid, s.tokens.len()).hash(&mut h);
        s.tokens.iter().for_each(|v| v.to_bits().hash(&mut h));
        s.deep.iter().flatten().for_each(|v| v.to_bits().hash(&mut h));
    }
    for (at, rows) in &presented.embeds {
        at.hash(&mut h);
        rows.iter().for_each(|v| v.to_bits().hash(&mut h));
    }
    let dir = std::env::var("H3_PROMPT_CACHE").map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join(".cache/nextcuda/h3-prompts"));
    let file = dir.join(format!("{:016x}.f32", h.finish()));
    let enc = crate::te::TextEncoder::open(files.te)?;
    if let Ok(b) = std::fs::read(&file) {
        if b.len() == presented.ids.len() * enc.hidden * 4 {
            ctl.say(format!("encoded: {} x {} from the prompt cache ({})", presented.ids.len(), enc.hidden, file.display()));
            let ctx = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            return Ok((ctx, presented, enc.hidden, 0.0));
        }
    }
    let t0 = Instant::now();
    e.release();
    let r = enc.load_resident(&e.devs, e.threads)?;
    let place: Vec<String> = r.placement().iter().filter(|p| p.1 > 0).map(|(n, l, b)| format!("{l} layers ({:.1} GiB) on {n}", gib(*b))).collect();
    ctl.say(format!("te     : {} layers, hidden {}, resident: {} in {:.1} s", enc.layers, enc.hidden, place.join(", "), t0.elapsed().as_secs_f64()));
    let cancel = ctl.cancel;
    let layers = enc.layers;
    let mut progress = ctl.progress.take();
    let out = enc.encode_resident(&r, &presented.ids, &presented.seen, &presented.embeds, &mut |i| {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error("cancelled".into()));
        }
        if let Some(p) = progress.as_mut() {
            p(i, layers);
        }
        Ok(())
    });
    ctl.progress = progress;
    drop(r); // the cards back for the blocks
    let ctx = out?;
    let secs = t0.elapsed().as_secs_f64();
    ctl.say(format!("encoded: {} x {} in {secs:.1} s (resident over the cards)", presented.ids.len(), enc.hidden));
    if std::fs::create_dir_all(&dir).is_ok() {
        let _ = std::fs::write(&file, ctx.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    }
    Ok((ctx, presented, enc.hidden, secs))
}

/// What a `generate` job makes: the prompt, the canvas, the length, the sampling, the files it reads.
pub struct ClipSpec<'a> {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub seconds: f64,
    pub seed: u64,
    pub steps: usize,
    /// the sampler and the schedule (Euler on H3's own shifted schedule by default; the others are ComfyUI's)
    pub sampler: nextcuda_diffusion::Sampler,
    pub schedule: nextcuda_diffusion::Schedule,
    /// the noise levels of a distilled model's own schedule, as timesteps out of 1000 from 1000 down to 0 (Pika H3 Flex:
    /// 1000, 750, 500, 250, 100, 40, 0): each goes through the video shift, and the run takes one step between two
    /// (empty: `steps` on `schedule`)
    pub knots: Vec<f32>,
    pub te: TeFiles<'a>,
    pub vaes: Vaes<'a>,
    /// LoRAs and their strengths (they stack)
    pub lora: Vec<(&'a Path, f32)>,
    pub inputs: ClipInputs<'a>,
    /// a file for the first call's stages of some blocks (`denoiser::Trace`), and which blocks
    pub trace: Option<(std::path::PathBuf, Vec<usize>)>,
    /// MPEG-Diffusion's two-track sampler (mpeg.rs) instead of the clip at full resolution all through
    pub mpeg: Option<crate::mpeg::Spec<'a>>,
}

/// What a clip is anchored to, as the reference's options name them (reference/h3x.py gen --help).
#[derive(Default)]
pub struct ClipInputs<'a> {
    /// a previous clip's `.lastlat.safetensors`: its last latent frame pinned at frame 0 (no decode, no codec)
    pub first_latent: Option<&'a Path>,
    /// a picture (or a video's last frame) pinned at frame 0 / at the last frame
    pub first_frame: Option<&'a Path>,
    pub last_frame: Option<&'a Path>,
    /// a picture whose exposure the keyframe pictures are matched to (a chain's drift fix)
    pub frame_ref: Option<&'a Path>,
    /// motion guides: the last N frames of a clip anchored as one moving keyframe at a frame (negative: from the end)
    pub guides: Vec<(&'a Path, usize, i64)>,
    /// the last seconds of a sound (`.lastaud.safetensors` or any media file) pinned at frame 0
    pub first_audio: Option<(&'a Path, f64)>,
    /// a driving soundtrack: the clip's length of a sound file from a start second, laid under the whole clip and
    /// never denoised - the picture is generated to it (a singer's mouth to the singing); the clip's .mp4 carries
    /// the file's own sound. Not with `first_audio` or `source`.
    pub soundtrack: Option<Soundtrack<'a>>,
    /// how much to trust the video keyframes (0.999 by default; lower = trust a degraded anchor less)
    pub cond_noise_aug: Option<f32>,
    /// the flow shifts (12 and 3 by default)
    pub shift: Option<(f32, f32)>,
    /// reference audio, a voice to speak in: `<Audio 1>`, `<Audio 2>` ... in the prompt (up to 3)
    pub ref_audio: Vec<&'a Path>,
    /// reference pictures (identity, a look): `<Picture 1>` ... in the prompt (up to 9) - with references the clip is
    /// ref2va (the ref2va denoiser is the one trained for it)
    pub ref_images: Vec<&'a Path>,
    /// reference pictures at the reference pipeline's 2048-pixel short side instead of the clip's area (closer
    /// likeness, several times the tokens)
    pub ref_image_max: bool,
    /// reference clips (motion, a performance): `<Video 1>` ... (up to 3), 24 fps, their own sound as `<Audio j>`
    /// unless `ref_video_sound` is off
    pub ref_videos: Vec<&'a Path>,
    pub ref_video_sound: bool,
    /// the keyframe pictures also shown to the text encoder as `<Picture i>` (as ComfyUI's image-to-video node does;
    /// off: the latents alone, as before)
    pub te_pictures: bool,
    /// the Fun ControlNet-Union patch, and what it steers by: a control video (canny / depth / HED / MLSD / pose
    /// frames), and/or a mask video (white: regenerate) over a source video; its strength and the stretch of the
    /// schedule it acts on (start, end as fractions: 0, 1 = all of it)
    pub controlnet: Option<&'a Path>,
    pub control_video: Option<&'a Path>,
    pub control_mask: Option<&'a Path>,
    pub control_source: Option<&'a Path>,
    pub control_strength: f32,
    pub control_range: (f32, f32),
    /// the patch masks pixels after normalizing them (its `inpaint_masked_pixel_mode`)
    pub control_post_norm: bool,
    /// a masked run: a previous clip's `.latents.safetensors`; the parts not regenerated are kept from it (a source
    /// shorter than the clip is extended)
    pub source: Option<&'a Path>,
    /// the stretch to regenerate, in seconds [from, to)
    pub regen: Option<(f64, f64)>,
    /// and only inside this box, in pixels (x0, y0, x1, y1)
    pub regen_box: Option<(usize, usize, usize, usize)>,
}

impl ClipInputs<'_> {
    /// Whether anything goes through the encoders before the prompt does
    fn encodes(&self) -> bool {
        self.first_latent.is_some() || self.first_frame.is_some() || self.last_frame.is_some() || self.frame_ref.is_some() || self.first_audio.is_some() || self.soundtrack.is_some()
            || !(self.guides.is_empty() && self.ref_audio.is_empty() && self.ref_images.is_empty() && self.ref_videos.is_empty())
    }
}

/// A clip's driving soundtrack (`ClipInputs::soundtrack`).
#[derive(Clone, Copy)]
pub struct Soundtrack<'a> {
    pub path: &'a Path,
    /// where in the file the clip's first frame is, in seconds
    pub start: f64,
    pub hold: SoundHold,
}

/// How a soundtrack is held in the clip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SoundHold {
    /// the clip's own sound rows are the soundtrack, kept clean at every step while the picture is generated (a
    /// masked run over the sound alone: the picture's tokens attend to it where they are)
    Keep,
    /// the soundtrack as an audio keyframe at frame 0 (conditioning rows beside the clip's own; the clip's sound is
    /// generated beside them)
    Keyframe,
}

impl SoundHold {
    pub fn parse(s: &str) -> Option<SoundHold> {
        match s {
            "keep" => Some(SoundHold::Keep),
            "keyframe" => Some(SoundHold::Keyframe),
            _ => None,
        }
    }
}

/// The soundtrack's stretch under a clip of `frames` frames, encoded and fitted to the clip's `at` audio latent
/// frames (cut, or the last frame repeated: the encoder rounds the length up to whole 800-sample hops)
fn soundtrack_latents(dev: &Arc<Device>, st: &Soundtrack, vaes: &Vaes, frames: usize, at: usize, ctl: &mut Ctl) -> Result<Vec<f32>> {
    let rate = crate::audio::SAMPLE_RATE;
    let secs = frames as f64 / 24.0;
    let chans = crate::media::read_audio_span(st.path, st.start, secs, rate)?;
    let t0 = Instant::now();
    let aenc = crate::audio::AudioEncoder::load(dev, &Checkpoint::open(vaes.audio.ok_or("a soundtrack needs the audio decoder's checkpoint (audio_vae)")?)?)?;
    let (z, rt) = aenc.encode(&chans)?;
    drop(aenc);
    let mut out = vec![0f32; 32 * 2 * at];
    for c in 0..64 {
        for i in 0..at {
            out[c * at + i] = z[c * rt + i.min(rt - 1)];
        }
    }
    ctl.say(format!("sound  : soundtrack {} from {:.2} s, {secs:.2} s ({rt} latent frames for the clip's {at}) held {:?}, encoded in {:.1} s",
                    st.path.display(), st.start, st.hold, t0.elapsed().as_secs_f64()));
    Ok(out)
}

/// The masks of a masked run from the source latents and the stretch / box to regenerate.
fn clip_inpaint(inp: &ClipInputs, shape: Shape) -> Result<Option<denoiser::Inpaint>> {
    let Some(src) = inp.source else { return Ok(None) };
    let ck = Checkpoint::open(src)?;
    let (ev, ea) = (ck.get("samples.video")?.clone(), ck.get("samples.audio")?.clone());
    let (st, sh_, sw) = (ev.shape[2], ev.shape[3], ev.shape[4]);
    let sat = ea.shape[3];
    if sh_ != shape.h || sw != shape.w {
        return Err(Error(format!("{}: a {}x{} latent for a {}x{} clip", src.display(), sw, sh_, shape.w, shape.h)));
    }
    let v = crate::dtype::bytes_to_f32(&ck.read("samples.video")?, ev.dtype)?;
    let a = crate::dtype::bytes_to_f32(&ck.read("samples.audio")?, ea.dtype)?;
    let (t, n, at) = (shape.t, shape.h * shape.w, shape.audio_t);
    // the source fitted to the clip (cut, or padded with zeros where the clip extends it)
    let mut source_v = vec![0f32; 24 * t * n];
    for c in 0..24 {
        for ti in 0..t.min(st) {
            source_v[(c * t + ti) * n..][..n].copy_from_slice(&v[(c * st + ti) * n..][..n]);
        }
    }
    let mut source_a = vec![0f32; 32 * 2 * at];
    for c in 0..64 {
        let k = at.min(sat);
        source_a[c * at..c * at + k].copy_from_slice(&a[c * sat..c * sat + k]);
    }
    // 1 = generate: where the source ends, and the stretch / box asked for
    let mut mask_v: Vec<f32> = (0..t * n).map(|i| if i / n >= st { 1.0 } else { 0.0 }).collect();
    let mut mask_a: Vec<f32> = (0..at).map(|i| if i >= sat { 1.0 } else { 0.0 }).collect();
    if let Some((from, to)) = inp.regen {
        let (f0, f1) = (from * 24.0, to * 24.0);
        let (bx0, by0, bx1, by1) = inp.regen_box.map(|(x0, y0, x1, y1)| (x0 / 16, y0 / 16, x1.div_ceil(16), y1.div_ceil(16))).unwrap_or((0, 0, shape.w, shape.h));
        for ti in 0..t {
            // the pixel frames latent frame ti covers: frame 0 alone, then four each
            let (p0, p1) = if ti == 0 { (0.0, 1.0) } else { ((1 + 4 * (ti - 1)) as f64, (1 + 4 * ti) as f64) };
            if p1 <= f0 || p0 >= f1 {
                continue;
            }
            for y in by0..by1.min(shape.h) {
                for x in bx0..bx1.min(shape.w) {
                    mask_v[ti * n + y * shape.w + x] = 1.0;
                }
            }
        }
        for (j, m) in mask_a.iter_mut().enumerate() {
            let (s0, s1) = (j as f64 / 40.0, (j + 1) as f64 / 40.0);
            if s1 > from && s0 < to {
                *m = 1.0;
            }
        }
    }
    if mask_v.iter().all(|m| *m == 0.0) && mask_a.iter().all(|m| *m == 0.0) {
        return Err(Error("a source and nothing to regenerate: give regen (seconds) or a longer clip than the source".into()));
    }
    Ok(Some(denoiser::Inpaint { source_v, source_a, mask_v, mask_a }))
}

/// The video keyframes and audio keyframe of a clip, encoded (the encoders loaded only when a picture or sound
/// needs them). `video_only`: the pictures and guides alone (MPEG-Diffusion's half-size encodings; the sound is the
/// same at any size).
fn clip_keyframes(dev: &Arc<Device>, inp: &ClipInputs, vaes: &Vaes, (w, h, frames): (usize, usize, usize), video_only: bool, ctl: &mut Ctl) -> Result<(Vec<KeyframeIn>, Vec<Frames>)> {
    let mut kfs: Vec<KeyframeIn> = Vec::new();
    let pictures = std::cell::RefCell::new(Vec::new());
    let needs_venc = inp.first_frame.is_some() || inp.last_frame.is_some() || !inp.guides.is_empty();
    let venc = match needs_venc {
        true => Some(crate::venc::VideoEncoder::load(dev, &Checkpoint::open(vaes.video)?)?),
        false => None,
    };
    let reference_luma = match inp.frame_ref {
        Some(p) => Some(crate::media::luma(&crate::media::read_frames_tail(p, 1, w, h, crate::media::Fit::Stretch)?.0)),
        None => None,
    };
    let picture = |path: &Path, index: usize, what: &str, ctl: &mut Ctl| -> Result<KeyframeIn> {
        let (mut px, _) = crate::media::read_frames_tail(path, 1, w, h, crate::media::Fit::Stretch)?;
        if let Some(rl) = reference_luma {
            let l = crate::media::luma(&px);
            if l > 1e-4 {
                // correct the drift, never re-grade the shot
                let g = (rl / l).clamp(0.75, 1.35);
                px.iter_mut().for_each(|v| *v = (*v * g).clamp(0.0, 1.0));
                ctl.say(format!("exposure: {what} Y {:.1} -> {:.1}, gain {g:.3}", l * 255.0, rl * 255.0));
            }
        }
        let (z, vt) = venc.as_ref().expect("encoder loaded").encode(&px, 1, h, w, &mut || Ok(()))?;
        ctl.say(format!("keyframe: {what} {} at frame {index}", path.display()));
        pictures.borrow_mut().push(Frames { frames: vec![px], w, h });
        Ok(KeyframeIn { frame_index: index, video: Some((z, vt)), audio: None })
    };
    if let Some(p) = inp.first_latent {
        let ck = Checkpoint::open(p)?;
        let e = ck.get("latent")?; // [1, 24, 1, H, W]
        if e.shape[3] != h / 16 || e.shape[4] != w / 16 {
            return Err(Error(format!("{}: a {:?} latent for a {w}x{h} clip", p.display(), e.shape)));
        }
        let z = crate::dtype::bytes_to_f32(&ck.read("latent")?, e.dtype)?;
        ctl.say(format!("keyframe: last latent of {} at frame 0", p.display()));
        kfs.push(KeyframeIn { frame_index: 0, video: Some((z, e.shape[2])), audio: None });
    } else if let Some(p) = inp.first_frame {
        kfs.push(picture(p, 0, "first frame", ctl)?);
    }
    if let Some(p) = inp.last_frame {
        kfs.push(picture(p, frames - 1, "last frame", ctl)?);
    }
    for (p, n, idx) in &inp.guides {
        let (px, mut got) = crate::media::read_frames_tail(p, *n, w, h, crate::media::Fit::Cover)?;
        // guide clips run 5, 22, 39 ... frames (17k + 5); fewer than 5: the first picture alone
        let fsz = w * h * 3;
        let mut start = 0;
        if got < 5 {
            got = 1;
        } else {
            while got % 17 != 5 {
                got -= 1;
                start += 1;
            }
        }
        let index = if *idx >= 0 { *idx as usize } else { (frames as i64 + idx).max(0) as usize };
        if index + got > frames {
            return Err(Error(format!("a {got}-frame guide at frame {idx} does not fit in the clip's {frames} frames")));
        }
        let (z, vt) = venc.as_ref().expect("encoder loaded").encode(&px[start * fsz..(start + got) * fsz], got, h, w, &mut || ctl.check())?;
        ctl.say(format!("keyframe: motion guide, last {got} frames of {} ({vt} latent frames) at frame {index}", p.display()));
        kfs.push(KeyframeIn { frame_index: index, video: Some((z, vt)), audio: None });
    }
    drop(venc);
    if let Some((p, secs)) = inp.first_audio.filter(|_| !video_only) {
        // the audio encoder needs ~0.6 s at least (0.5 s fails in its convolutions); H3 held it to 1 s, which with a
        // 22-frame (0.917 s) motion guide carries 2 frames more sound than picture - so the floor is 0.75 s
        let secs = secs.max(0.75);
        let rate = crate::audio::SAMPLE_RATE;
        let chans: Vec<Vec<f32>> = if p.extension().is_some_and(|e| e == "safetensors") {
            let ck = Checkpoint::open(p)?;
            let e = ck.get("waveform")?; // [1, C, L]
            let w = crate::dtype::bytes_to_f32(&ck.read("waveform")?, e.dtype)?;
            let (c, l) = (e.shape[1], e.shape[2]);
            let keep = ((secs * rate as f64) as usize).min(l);
            (0..2).map(|ch| w[ch.min(c - 1) * l + l - keep..ch.min(c - 1) * l + l].to_vec()).collect()
        } else {
            crate::media::read_audio_tail(p, secs, rate)?
        };
        let aenc = crate::audio::AudioEncoder::load(dev, &Checkpoint::open(vaes.audio.ok_or("an audio keyframe needs the audio decoder's checkpoint (audio_vae)")?)?)?;
        let (z, rt) = aenc.encode(&chans)?;
        ctl.say(format!("keyframe: last {secs:.2} s of the sound of {} ({rt} latent frames) at frame 0", p.display()));
        // shares the frame-0 entry with a picture anchor, as the reference does
        match kfs.iter_mut().find(|k| k.frame_index == 0 && k.audio.is_none()) {
            Some(k) => k.audio = Some((z, rt)),
            None => kfs.push(KeyframeIn { frame_index: 0, video: None, audio: Some((z, rt)) }),
        }
    }
    Ok((kfs, pictures.into_inner()))
}

/// A video's frames at the model's 24 fps fitted to `n` (the last repeated when it is shorter), at the clip's size
fn frames_for(p: &Path, (w, h, n): (usize, usize, usize)) -> Result<Vec<f32>> {
    let (px, got) = crate::media::read_frames_at(p, w, h, crate::media::Fit::Cover, Some((24.0, n)))?;
    if got == 0 {
        return Err(Error(format!("{}: no frames", p.display())));
    }
    let f = w * h * 3;
    Ok((0..n).flat_map(|i| px[i.min(got - 1) * f..(i.min(got - 1) + 1) * f].to_vec()).collect())
}

/// The ControlNet's hint on the clip's latent grid, [channels, T, H, W]: the control video's latent (24 channels);
/// with a mask, also the visibility (1) and the source with the masked part blacked out (24) - zeros for what is not
/// given (ComfyUI's MiniMaxH3FunControlPatch.prepare_control_latent)
fn clip_control_hint(dev: &Arc<Device>, inp: &ClipInputs, vaes: &Vaes, (w, h, frames): (usize, usize, usize), shape: Shape, ctl: &mut Ctl)
                     -> Result<Option<(Vec<f32>, usize)>> {
    if inp.control_video.is_none() && inp.control_mask.is_none() {
        return Ok(None);
    }
    let venc = crate::venc::VideoEncoder::load(dev, &Checkpoint::open(vaes.video)?)?;
    let n_lat = 24 * shape.t * shape.h * shape.w;
    let encode = |px: &[f32], what: &str, ctl: &mut Ctl| -> Result<Vec<f32>> {
        let (z, vt) = venc.encode(px, frames, h, w, &mut || ctl.check())?;
        if vt != shape.t || z.len() != n_lat {
            return Err(Error(format!("the {what}'s latent is {vt} frames, the clip's {}", shape.t)));
        }
        Ok(z)
    };
    let control = match inp.control_video {
        Some(p) => {
            ctl.say(format!("control: {} as the control video", p.display()));
            Some(encode(&frames_for(p, (w, h, frames))?, "control video", ctl)?)
        }
        None => None,
    };
    let Some(mp) = inp.control_mask else {
        return Ok(control.map(|z| (z, 24)));
    };
    // the mask: white (above half) regenerates; per pixel, every frame
    let m = frames_for(mp, (w, h, frames))?;
    let vis: Vec<f32> = m.chunks_exact(3).map(|p| if (p[0] + p[1] + p[2]) / 3.0 > 0.5 { 0.0 } else { 1.0 }).collect();
    let mut source = match inp.control_source {
        Some(p) => frames_for(p, (w, h, frames))?,
        None => vec![0f32; frames * w * h * 3],
    };
    // the masked pixels: zero after the [-1, 1] normalization - mid grey - for a patch that says "post_norm" (the 2.0
    // file); black as ComfyUI's node does otherwise
    let fill = if inp.control_post_norm { 0.5 } else { 0.0 };
    source.iter_mut().enumerate().for_each(|(i, v)| *v = *v * vis[i / 3] + fill * (1.0 - vis[i / 3]));
    let kept = (vis.iter().map(|v| *v as f64).sum::<f64>() / vis.len() as f64) as f32;
    ctl.say(format!("control: mask {} over {} (regenerating {:.0}% of the pixels)", mp.display(),
                    inp.control_source.map_or("nothing (black)".into(), |p| p.display().to_string()), (1.0 - kept) * 100.0));
    let masked = encode(&source, "masked source", ctl)?;
    let vis_lat = crate::control::trilinear(&vis, (frames, h, w), (shape.t, shape.h, shape.w));
    let mut hint = control.unwrap_or_else(|| vec![0f32; n_lat]);
    hint.extend(vis_lat);
    hint.extend(masked);
    Ok(Some((hint, 49)))
}

const CANVAS_MULTIPLE: usize = 32;

fn round32(x: f64) -> usize {
    ((x / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE).max(CANVAS_MULTIPLE)
}

/// A reference clip's canvas: a 768 short side within 768 x 1344 pixels, each side to a multiple of 32 (ComfyUI's
/// adapt_canvas); a smaller clip keeps its own size
fn ref_clip_canvas(vw: usize, vh: usize) -> (usize, usize) {
    let ratio = vw as f64 / vh as f64;
    let (mut w, mut h) = if ratio >= 1.0 { (768.0 * ratio, 768.0) } else { (768.0, 768.0 / ratio) };
    let max = 768.0 * 1344.0;
    if w * h > max {
        let s = (max / (w * h)).sqrt();
        (w, h) = (w * s, h * s);
    }
    let (cw, ch) = (round32(w), round32(h));
    if vw * vh < cw * ch {
        (round32(vw as f64), round32(vh as f64))
    } else {
        (cw, ch)
    }
}

/// The references (ref2va, ComfyUI's MiniMaxH3ReferenceToVideo): their pieces of the presentation - pictures first,
/// then clips (a clip's sound labelled `<Audio j>` right before its `<Video k>`), then sounds - and their latents in
/// the same order
fn clip_refs(dev: &Arc<Device>, inp: &ClipInputs, vaes: &Vaes, (w, h, frames): (usize, usize, usize), ctl: &mut Ctl) -> Result<(Vec<Piece>, Vec<RefIn>)> {
    let (mut pieces, mut refs) = (Vec::new(), Vec::new());
    if inp.ref_images.is_empty() && inp.ref_videos.is_empty() && inp.ref_audio.is_empty() {
        return Ok((pieces, refs));
    }
    let venc = match inp.ref_images.is_empty() && inp.ref_videos.is_empty() {
        true => None,
        false => Some(crate::venc::VideoEncoder::load(dev, &Checkpoint::open(vaes.video)?)?),
    };
    let aenc = std::cell::OnceCell::new();
    let audio_enc = || -> Result<&crate::audio::AudioEncoder> {
        if aenc.get().is_none() {
            let ck = Checkpoint::open(vaes.audio.ok_or("reference sound needs the audio decoder's checkpoint (audio_vae)")?)?;
            let _ = aenc.set(crate::audio::AudioEncoder::load(dev, &ck)?);
        }
        Ok(aenc.get().expect("set above"))
    };
    let rate = crate::audio::SAMPLE_RATE;
    let (mut n_audio, mut n_video) = (0, 0);
    for (i, p) in inp.ref_images.iter().enumerate() {
        let (pw, ph) = crate::media::size(p)?;
        let scale = if inp.ref_image_max { (2048.0 / pw.min(ph) as f64).min(1.0) } else { ((w * h) as f64 / (pw * ph) as f64).sqrt().min(1.0) };
        let (tw, th) = (round32(pw as f64 * scale), round32(ph as f64 * scale));
        let (px, _) = crate::media::read_frames_tail(p, 1, tw, th, crate::media::Fit::Stretch)?;
        let (z, _) = venc.as_ref().expect("loaded for pictures").encode(&px, 1, th, tw, &mut || ctl.check())?;
        ctl.say(format!("ref    : <Picture {}> = {} ({tw}x{th})", i + 1, p.display()));
        pieces.push(Piece::Text(format!("<Picture {}>: ", i + 1)));
        pieces.push(Piece::Vision(Frames { frames: vec![px], w: tw, h: th }));
        refs.push(RefIn::Image { latent: z, h: th / 16, w: tw / 16 });
    }
    for p in &inp.ref_videos {
        let (vw, vh) = crate::media::size(p)?;
        let (cw, ch) = ref_clip_canvas(vw, vh);
        let (px, got) = crate::media::read_frames_at(p, cw, ch, crate::media::Fit::Stretch, Some((24.0, frames)))?;
        if got < 5 {
            return Err(Error(format!("{}: a reference clip needs 5 frames at least (~0.2 s at 24 fps)", p.display())));
        }
        let mut n = got;
        while n % 17 != 5 {
            n -= 1;
        }
        let fsz = cw * ch * 3;
        let sound = if inp.ref_video_sound { crate::media::read_audio_tail(p, 0.0, rate).ok().filter(|c| !c[0].is_empty()) } else { None };
        let audio = match sound {
            Some(chans) => {
                n_audio += 1;
                pieces.push(Piece::Text(format!("<Audio {n_audio}>: ")));
                Some(audio_enc()?.encode(&chans)?)
            }
            None => None,
        };
        n_video += 1;
        pieces.push(Piece::Text(format!("<Video {n_video}>: ")));
        // the encoder sees it at 2 fps, two frames a block (an odd last one repeated), each block labelled with its
        // middle time
        let picks: Vec<usize> = (0..n).step_by(12).collect();
        for (j, pair) in picks.chunks(2).enumerate() {
            let (a, b) = (pair[0], *pair.last().expect("non-empty"));
            let t = if pair.len() == 2 { (2 * j) as f64 / 2.0 + 0.25 } else { (2 * j) as f64 / 2.0 };
            pieces.push(Piece::Text(format!("<{t:.1} seconds>")));
            pieces.push(Piece::Vision(Frames { frames: vec![px[a * fsz..(a + 1) * fsz].to_vec(), px[b * fsz..(b + 1) * fsz].to_vec()], w: cw, h: ch }));
        }
        let (z, vt) = venc.as_ref().expect("loaded for clips").encode(&px[..n * fsz], n, ch, cw, &mut || ctl.check())?;
        ctl.say(format!("ref    : <Video {n_video}> = {} ({cw}x{ch}, {n} frames{})", p.display(),
                        audio.as_ref().map_or(String::new(), |a| format!(", its sound as <Audio {n_audio}>: {} latent frames", a.1))));
        refs.push(RefIn::Video { latent: z, t: vt, h: ch / 16, w: cw / 16, audio });
    }
    for p in &inp.ref_audio {
        let chans = crate::media::read_audio_tail(p, 0.0, rate)?;
        let (z, t) = audio_enc()?.encode(&chans)?;
        n_audio += 1;
        ctl.say(format!("ref    : <Audio {n_audio}> = {} ({:.1} s, {t} latent frames)", p.display(), chans[0].len() as f64 / rate as f64));
        pieces.push(Piece::Text(format!("<Audio {n_audio}>: ")));
        refs.push(RefIn::Audio { latent: z, t });
    }
    Ok((pieces, refs))
}

/// The model's frame grid: frames at 24 fps snapped up to 17k + 5; (frames, video latent frames, audio latent frames).
pub fn temporal_shape(seconds: f64) -> (usize, usize, usize) {
    let mut n = ((seconds * 24.0).round() as usize).max(5);
    while n % 17 != 5 {
        n += 1;
    }
    let lt = if n <= 5 { 2 } else { (n - 5) / 17 * 5 + 2 };
    (n, lt, (n as f64 / 24.0 * 40.0).round() as usize)
}

/// Whether MPEG-Diffusion takes this clip: text, keyframes, guides and sound at a canvas of multiples of 64, Euler on
/// H3's own schedule
fn mpeg_takes(e: &Engine, c: &ClipSpec) -> Result<()> {
    let i = &c.inputs;
    let no = |what: &str| Err(Error(format!("MPEG-Diffusion {what}")));
    if !c.width.is_multiple_of(64) || !c.height.is_multiple_of(64) {
        return Err(Error(format!("MPEG-Diffusion: the canvas must be a multiple of 64 on both sides, got {}x{}", c.width, c.height)));
    }
    if e.pi.is_some() || e.cfg.moe.is_some() {
        return no("runs on the FL2VA denoiser as it is: not with pi-H3's adapter or the MoE experts");
    }
    if e.devs.len() > 1 {
        return no("runs on one card");
    }
    if c.knots.len() >= 2 || c.sampler != nextcuda_diffusion::Sampler::Euler || c.schedule != nextcuda_diffusion::Schedule::Shift {
        return no("runs Euler on H3's own schedule: no knots, other samplers or schedules");
    }
    if !i.ref_images.is_empty() || !i.ref_videos.is_empty() || !i.ref_audio.is_empty() {
        return no("takes no references (pictures, clips, voices): the Ref2VA model does");
    }
    if i.first_latent.is_some() {
        return no("takes a first picture, not a latent (first_latent is at full resolution only): give first_frame");
    }
    if i.control_video.is_some() || i.control_mask.is_some() || i.source.is_some() || i.soundtrack.is_some_and(|s| s.hold == SoundHold::Keep) {
        return no("takes no ControlNet, mask, source or kept soundtrack (masked runs): the full-res model does");
    }
    if c.vaes.upscale.is_some() && c.vaes.pixel.is_none() {
        return no("pastes decoded pixels: no latent upscaler (a pixel_upscaler works)");
    }
    Ok(())
}

/// A whole clip in the engine: the prompt through the text encoder, the sampler on the loaded denoiser, the
/// (upscaler and) decoders, an .mp4.
pub fn generate(e: &Engine, c: &ClipSpec, out: &Path, ctl: &mut Ctl) -> Result<Value> {
    let t_all = Instant::now();
    if !c.width.is_multiple_of(32) || !c.height.is_multiple_of(32) {
        return Err(Error(format!("the canvas must be a multiple of 32 on both sides, got {}x{}", c.width, c.height)));
    }
    let (frames, lt, at) = temporal_shape(c.seconds);
    let shape = Shape { t: lt, h: c.height / 16, w: c.width / 16, audio_t: at };
    // pi-H3: the adapter's own steps, LakonLab's schedule from the noise itself, Euler, and the frames from the last
    // step's hidden states; it is the FL2VA model distilled (text, a first and a last frame)
    let pi = e.pi.as_ref();
    if let Some(p) = pi {
        if !c.inputs.ref_images.is_empty() || !c.inputs.ref_videos.is_empty() || !c.inputs.ref_audio.is_empty() {
            return Err(Error("pi-H3 is H3's FL2VA model distilled: a prompt, a first frame, a last frame - no reference pictures, clips or voices (the Ref2VA model takes those)".into()));
        }
        if c.inputs.source.is_some() || c.inputs.controlnet.is_some() && (c.inputs.control_video.is_some() || c.inputs.control_mask.is_some()) {
            return Err(Error("pi-H3 takes no masked regeneration or ControlNet (not what it was distilled for)".into()));
        }
        if c.steps != p.steps || c.knots.len() >= 2 || c.sampler != nextcuda_diffusion::Sampler::Euler || c.schedule != nextcuda_diffusion::Schedule::Shift || c.inputs.shift.is_some() {
            ctl.say(format!("pi-h3  : its own {} steps, sampler and schedule run, whatever else was asked", p.steps));
        }
    }
    // MPEG-Diffusion: the denoiser runs at half resolution, the full-res rows join it after the switch (mpeg.rs)
    if c.mpeg.is_some() {
        mpeg_takes(e, c)?;
    }
    let run_shape = if c.mpeg.is_some() { Shape { h: shape.h / 2, w: shape.w / 2, ..shape } } else { shape };
    ctl.say(format!("clip   : {}x{}, {frames} frames ({:.2} s), {} steps, seed {}", c.width, c.height, frames as f64 / 24.0, pi.map_or(c.steps, |p| p.steps), c.seed));
    // the keyframes and the references first (their pictures are part of the prompt's presentation)
    let mut cond = Conditions { seed: c.seed, ..Conditions::default() };
    if let Some(a) = c.inputs.cond_noise_aug {
        cond.visual_aug = a;
    }
    if c.inputs.encodes() {
        e.room_to_encode(ctl.log)?;
    }
    let (keyframes, kf_pictures) = clip_keyframes(&e.dev, &c.inputs, &c.vaes, (c.width, c.height, frames), false, ctl)?;
    cond.keyframes = keyframes;
    // a driving soundtrack: its stretch encoded once, then held as the clip's own sound or as a keyframe
    let soundtrack = match c.inputs.soundtrack {
        Some(st) => {
            if c.inputs.first_audio.is_some() || c.inputs.source.is_some() {
                return Err(Error("a soundtrack is the clip's whole sound: not with first_audio or a source".into()));
            }
            Some((st, soundtrack_latents(&e.dev, &st, &c.vaes, frames, at, ctl)?))
        }
        None => None,
    };
    if let Some((st, z)) = soundtrack.as_ref().filter(|(st, _)| st.hold == SoundHold::Keyframe) {
        let _ = st;
        match cond.keyframes.iter_mut().find(|k| k.frame_index == 0 && k.audio.is_none()) {
            Some(k) => k.audio = Some((z.clone(), at)),
            None => cond.keyframes.push(KeyframeIn { frame_index: 0, video: None, audio: Some((z.clone(), at)) }),
        }
    }
    // MPEG-Diffusion: the denoiser (the half-res track) gets the pictures and guides encoded at half size, as H3 at half
    // resolution would; the full-res encodings wait for the switch (mpeg::cond_rows); the sound is the same latent
    let mut mpeg_kfs = crate::mpeg::Keyframes { visual_aug: cond.visual_aug, seed: c.seed, frames, ..Default::default() };
    if c.mpeg.is_some() {
        let full = std::mem::take(&mut cond.keyframes);
        let mut small = match full.iter().any(|k| k.video.is_some()) {
            true => {
                ctl.say(format!("mpeg   : the keyframes again at half size ({}x{}) for the half-res track", c.width / 2, c.height / 2));
                clip_keyframes(&e.dev, &c.inputs, &c.vaes, (c.width / 2, c.height / 2, frames), true, ctl)?.0.into_iter().filter_map(|k| k.video).collect()
            }
            false => Vec::new(),
        }.into_iter();
        for k in full {
            let v = match &k.video {
                Some((_, vt)) => Some(small.next().filter(|h| h.1 == *vt).ok_or("the half-size keyframes do not match the full-size ones")?),
                None => None,
            };
            mpeg_kfs.list.push(crate::layout::Keyframe { frame_index: k.frame_index as f64, video_latent_t: v.as_ref().map(|v| v.1), audio_latent_t: k.audio.as_ref().map(|a| a.1) });
            mpeg_kfs.video_hr.push(k.video.map(|v| v.0));
            cond.keyframes.push(KeyframeIn { frame_index: k.frame_index, video: v, audio: k.audio });
        }
    }
    let (mut pieces, refs) = clip_refs(&e.dev, &c.inputs, &c.vaes, (c.width, c.height, frames), ctl)?;
    cond.refs = refs;
    if pieces.is_empty() && c.inputs.te_pictures && !kf_pictures.is_empty() {
        if c.te.visual.is_some() {
            for (i, f) in kf_pictures.into_iter().enumerate() {
                pieces.push(Piece::Text(format!("<Picture {}>: ", i + 1)));
                pieces.push(Piece::Vision(f));
            }
        } else {
            ctl.say("vision : no vision tower file (te_visual): the keyframes' pictures reach the denoiser only".to_string());
        }
    }
    pieces.push(Piece::Text(c.prompt.clone()));
    let (ctx, presented, hidden, te_secs) = encode_pieces_on(e, &pieces, &c.te, ctl)?;
    let ids = &presented.ids;
    ctl.check()?;
    // on one card: as many of the blocks on it as leave the clip its buffers (and the LoRAs, the ControlNet theirs)
    let layout = denoiser::layout_of(ids.len(), run_shape, &cond)?;
    let tokens = layout.tokens();
    let files: u64 = c.lora.iter().map(|l| l.0).chain(c.inputs.controlnet).filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum::<u64>() + pi.map_or(0, |p| p.lora_bytes);
    let refiner = denoiser::refiner_room(&e.ck, &e.cfg, ids.len());
    let mut model = e.blocks_beside(&|b| files + refiner.max(denoiser::clip_room(&e.cfg, tokens, b)), ctl.log)?;
    let mut lora: Option<crate::lora::LoraSet> = None;
    let own = pi.map(|p| (p.path.as_path(), 1.0));
    for (p, strength) in own.iter().copied().chain(c.lora.iter().map(|(p, s)| (&**p, *s))) {
        let l = crate::lora::LoraSet::load_placed(&model.devs, &|i| model.card_of(i), &Checkpoint::open(p)?, strength, e.cfg.blocks, 2)?;
        if l.max_rank > crate::dit::MAX_LORA_RANK {
            return Err(Error(format!("LoRA rank {} is over {}", l.max_rank, crate::dit::MAX_LORA_RANK)));
        }
        ctl.say(format!("lora   : {} @ {strength} ({} layers, rank {})", p.display(), l.layers, l.max_rank));
        if let Some((a, z)) = model.cfg.moe {
            // the dense FFN a LoRA patches is not run in the MoE blocks
            let dead: usize = (a..=z).filter_map(|i| l.blocks.get(i)).map(|b| b[2].len() + b[3].len()).sum();
            if dead > 0 {
                ctl.say(format!("lora   : {dead} of its FFN layers are in blocks {a}..{z}, which run the MoE experts: they do not apply"));
            }
        }
        match lora.as_mut() {
            Some(set) => set.stack(l),
            None => lora = Some(l),
        }
    }
    let t0 = Instant::now();
    let text = {
        let refiner = TextRefiner::load(&e.dev, &e.ck, e.threads)?;
        let t = Tensor::from_bytes(&e.dev, DType::BF16, &[ids.len(), hidden], &denoiser::bf16_bytes(&ctx))?;
        let r = refiner.run(&e.cfg, &t, lora.as_ref().map(|l| l.refiner.as_slice()))?;
        e.dev.wait()?;
        r
    };
    ctl.say(format!("text   : refined in {:.1} s", t0.elapsed().as_secs_f64()));
    let mut schedule = Schedule::default();
    if let Some((sv, sa)) = c.inputs.shift.filter(|_| pi.is_none()) {
        schedule.shift_video = sv;
        schedule.shift_audio = sa;
    }
    let inpaint = match soundtrack.as_ref().filter(|(st, _)| st.hold == SoundHold::Keep) {
        // the picture generated whole, the sound kept: the soundtrack is the clip's sound from the first step
        Some((_, z)) => Some(denoiser::Inpaint {
            source_v: vec![0f32; 24 * shape.t * shape.h * shape.w],
            source_a: z.clone(),
            mask_v: vec![1f32; shape.t * shape.h * shape.w],
            mask_a: vec![0f32; shape.audio_t],
        }),
        None => clip_inpaint(&c.inputs, shape)?,
    };
    // the ControlNet: its hint, and its blocks beside the denoiser's
    let hint = clip_control_hint(&e.dev, &c.inputs, &c.vaes, (c.width, c.height, frames), shape, ctl)?;
    let control = match (&hint, c.inputs.controlnet) {
        (None, _) => None,
        (Some(_), None) => return Err(Error("a control video or mask needs the ControlNet patch (\"controlnet\": its file)".into())),
        (Some(_), Some(p)) => {
            let t0 = Instant::now();
            // a fraction of the schedule -> a noise level on the video's shifted schedule (ComfyUI percent_to_sigma)
            let at = |f: f32| -> f32 {
                let s = schedule.shift_video;
                match f {
                    f if f <= 0.0 => 1.0,
                    f if f >= 1.0 => 0.0,
                    f => s * (1.0 - f) / (1.0 + (s - 1.0) * (1.0 - f)),
                }
            };
            let ck = Checkpoint::open(p)?;
            // over the denoiser's cards: each control block beside the layer it follows while that card keeps a
            // clip's room (a split Q4_K_M leaves neither card the room for all 4.2 GiB of them)
            let places = crate::control::Control::places(&ck, &e.cfg)?;
            let devs = model.devs.clone();
            let bytes: Vec<u64> = (0..places.len()).map(|k| crate::dit::Blocks::block_bytes(&ck, "control_blocks", k) + (64 << 20)).collect();
            let home: Vec<usize> = places.iter().map(|l| model.card_of(*l)).collect();
            let free: Vec<u64> = devs.iter().map(|d| d.mem_cap().saturating_sub(d.mem_used())).collect();
            let keep: Vec<u64> = devs.iter().map(|_| e.reserve).collect();
            let dev_of = crate::control::placement(&bytes, &home, &free, &keep).ok_or_else(|| Error(format!(
                "the ControlNet's blocks ({:.1} GiB) do not fit beside the denoiser on {} ({} GiB free, {:.1} GiB kept on each for the clip): a smaller canvas or fewer seconds, or a smaller denoiser",
                bytes.iter().sum::<u64>() as f64 / 1073741824.0, devs.iter().map(|d| d.name()).collect::<Vec<_>>().join(" + "),
                free.iter().map(|f| format!("{:.1}", *f as f64 / 1073741824.0)).collect::<Vec<_>>().join(" + "), e.reserve as f64 / 1073741824.0)))?;
            let net = crate::control::Control::load_placed(&devs, dev_of, &ck, e.cfg, c.inputs.control_strength,
                                                           (at(c.inputs.control_range.0), at(c.inputs.control_range.1)), e.threads)?;
            let on: Vec<String> = devs.iter().enumerate().map(|(d, dv)| format!("{} on {}", net.dev_of.iter().filter(|x| **x == d).count(), dv.name()))
                .filter(|t| !t.starts_with("0 ")).collect();
            ctl.say(format!("control: {} blocks after layers {:?} ({}), strength {}, loaded in {:.1} s", net.at.len(), net.at, on.join(", "),
                            c.inputs.control_strength, t0.elapsed().as_secs_f64()));
            Some(net)
        }
    };
    // vision blocks run on the video tables (tag 0), the rest on the text ones
    let tags = presented.has_vision().then(|| presented.tags.clone());
    // (the two-track run makes its denoiser twice)
    let again = if c.mpeg.is_some() { Some((text.to_bytes()?, text.shape.clone(), tags.clone())) } else { None };
    let mut d = Denoiser::new(&model, &e.outer, text, tags, run_shape, schedule, &cond)?;
    d.lora = lora.as_ref();
    d.trace = c.trace.as_ref().map(|(_, blocks)| denoiser::Trace { blocks: blocks.clone(), ..Default::default() });
    if let (Some(net), Some((h, ch))) = (control.as_ref(), hint.as_ref()) {
        d.set_control(net, h, *ch)?;
    }
    if let Some(p) = &inpaint {
        let gen_v = p.mask_v.iter().filter(|m| **m > 0.0).count() as f64 / p.mask_v.len() as f64;
        let gen_a = p.mask_a.iter().filter(|m| **m > 0.0).count() as f64 / p.mask_a.len() as f64;
        ctl.say(format!("masked : regenerating {:.0}% of the video, {:.0}% of the sound; the rest kept from the source", gen_v * 100.0, gen_a * 100.0));
        d.masks = Some(denoiser::RowMasks::new(p, shape));
    }
    let n_v = 24 * shape.t * shape.h * shape.w;
    let (noise_v, noise_a) = crate::noise::clip_noise(c.seed, n_v, 32 * 2 * shape.audio_t);
    // H3's own schedule (the video shift), or one of ComfyUI's at that shift
    let sigmas = if let Some(p) = pi {
        p.sigmas()
    } else if c.knots.len() >= 2 {
        c.knots.iter().map(|k| denoiser::shifted(k / 1000.0, schedule.shift_video)).collect()
    } else if c.schedule == nextcuda_diffusion::Schedule::Shift {
        denoiser::sigmas(c.steps, schedule.shift_video)
    } else {
        nextcuda_diffusion::samplers::sigmas_for(c.sampler, c.schedule, c.steps as u32, schedule.shift_video)
    };
    if pi.is_some() {
        d.pure_noise = true;
        d.dwd = Some(denoiser::DwdCapture { at: sigmas[sigmas.len() - 2], ..Default::default() });
        ctl.say(format!("sampler: euler from the noise itself at {sigmas:?}"));
    } else if c.knots.len() >= 2 {
        ctl.say(format!("sampler: {} on the knots {:?} ({} steps, shift {})", c.sampler.name(), c.knots, sigmas.len() - 1, schedule.shift_video));
    } else if c.sampler != nextcuda_diffusion::Sampler::Euler || c.schedule != nextcuda_diffusion::Schedule::Shift {
        ctl.say(format!("sampler: {} on the {} schedule ({} levels)", c.sampler.name(), c.schedule.name(), sigmas.len()));
    }
    ctl.say(format!("tokens : {} in the denoiser", d.tokens()));
    let nblocks = e.cfg.blocks;
    let steps = sigmas.len() - 1;
    let t0 = Instant::now();
    let mut mpeg_report = None;
    let mut paste = None;
    let (v, a) = if let (Some(m), Some((text, text_shape, tags))) = (&c.mpeg, again) {
        // the network calls: the half-res steps, then the tail's (the settings as this run's step count has them)
        let st = m.settings.for_steps(steps);
        let calls = st.switch + st.tail(&sigmas).len() - 1;
        let dev = e.dev.clone();
        let cancel = ctl.cancel;
        let mut progress = ctl.progress.take();
        let times = std::cell::RefCell::new(Vec::new());
        let t_step = std::cell::Cell::new(Instant::now());
        let mut between = |i: usize, b: usize| -> Result<()> {
            if b.is_multiple_of(5) {
                dev.wait()?;
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error("cancelled".into()));
                }
            }
            if let Some(p) = progress.as_mut() {
                p(i * nblocks + b, calls * nblocks);
            }
            Ok(())
        };
        let mut on_step = |_: usize| -> Result<()> {
            times.borrow_mut().push(t_step.get().elapsed().as_secs_f64());
            t_step.set(Instant::now());
            Ok(())
        };
        let mut h = crate::mpeg::half(&mut d, m, &sigmas, c.seed, &mut *ctl.log, &mut between, &mut on_step)?;
        // the switch: the region's box through the video VAE, with the blocks out of its way
        drop(d);
        drop(model);
        let vae_room = (std::fs::metadata(c.vaes.video).map_or(0, |m| m.len()) + (4u64 << 30)).max(ENCODERS);
        model = e.blocks_beside(&|_| vae_room, ctl.log)?;
        let start = crate::mpeg::switch(&e.dev, &mut h, run_shape, &sigmas, c.vaes.video, e.threads, c.seed, &mut *ctl.log)?;
        // then as many of them as leave both tracks their buffers
        drop(model);
        let prefix = layout.segment(crate::layout::Kind::Video).map_or(0, |s| s.start);
        let more = match start.plan.hr_count() {
            0 => 0,
            _ => crate::mpeg::TwoTrack::bytes(&e.cfg, &start.plan, prefix, &crate::mpeg::tracks(&start.plan, &mpeg_kfs, &layout, run_shape, e.outer.video_c)?.1) as u64,
        };
        model = e.blocks_beside(&|b| more + denoiser::clip_room(&e.cfg, tokens, b), ctl.log)?;
        d = Denoiser::new(&model, &e.outer, Tensor::from_bytes(&e.dev, DType::BF16, &text_shape, &text)?, tags, run_shape, schedule, &cond)?;
        d.lora = lora.as_ref();
        let switched = t_step.get().elapsed().as_secs_f64();
        t_step.set(Instant::now());
        let r = crate::mpeg::rest(&mut d, h, start, m, &mpeg_kfs, &sigmas, &mut *ctl.log, &mut between, &mut on_step)?;
        ctl.progress = progress;
        let times = times.into_inner();
        ctl.say(format!("sampled: {} steps ({} half-res, {} two-track, the switch {switched:.1} s between them) in {:.1} s ({})", r.calls.0 + r.calls.1, r.calls.0, r.calls.1,
                        t0.elapsed().as_secs_f64(), times.iter().map(|s| format!("{s:.2}")).collect::<Vec<_>>().join(" ")));
        let mut rep = r.report;
        rep["step_seconds"] = json!(times);
        rep["switch_seconds"] = json!(switched);
        mpeg_report = Some(rep);
        paste = Some(r.paste);
        (r.video, r.audio)
    } else {
        let dev = e.dev.clone();
        let cancel = ctl.cancel;
        let mut progress = ctl.progress.take();
        let mut times = Vec::new();
        let mut t_step = Instant::now();
        let preview = out.with_extension("preview.png");
        let r = denoiser::sample_with(&mut d, if pi.is_some() { nextcuda_diffusion::Sampler::Euler } else { c.sampler }, &noise_v, &noise_a, &sigmas, inpaint.as_ref(), c.seed, &mut |_, dv, _| {
            times.push(t_step.elapsed().as_secs_f64());
            t_step = Instant::now();
            // the shot so far: the denoised estimate's middle frame (a failed write costs the preview only)
            let _ = write_preview(&preview, dv, shape);
            Ok(())
        }, &mut |i, b| {
            // every 5 blocks (a tenth of a step): twice a step left a cancel waiting ~10 s on a big clip
            if b % 5 == 0 {
                dev.wait()?;
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error("cancelled".into()));
                }
            }
            if let Some(p) = progress.as_mut() {
                p(i * nblocks + b, steps * nblocks);
            }
            Ok(())
        });
        ctl.progress = progress;
        let (v, a) = r?;
        ctl.say(format!("sampled: {steps} steps in {:.1} s ({})", t0.elapsed().as_secs_f64(), times.iter().map(|s| format!("{s:.2}")).collect::<Vec<_>>().join(" ")));
        (v, a)
    };
    let sample_secs = t0.elapsed().as_secs_f64();
    let hidden_states = d.dwd.take();
    if let (Some(t), Some(p)) = (d.trace.take(), &c.trace) {
        crate::safetensors::write_f32(&p.0, &t.kept, &BTreeMap::new())?;
    }
    drop(d);
    drop(lora);
    // split over the cards, the blocks make way for the decoders (5 GiB for the video's): the next clip loads them
    // again (nextcuda: each stage holds a model that fits). On one card too when the decoder and its work would not
    // fit beside them (a 16 GB card holding Q4_K_M's 10.6 GiB)
    let decoder_room = match pi {
        Some(p) => p.dwd.need_bytes(shape.t, shape.h, shape.w),
        None => std::fs::metadata(c.vaes.video).map_or(0, |m| m.len()) + (4u64 << 30),
    };
    if e.devs.len() > 1 || e.dev.mem_cap().saturating_sub(e.dev.mem_used()) < decoder_room {
        if e.devs.len() == 1 {
            ctl.say(format!("blocks : released for the decoders ({:.1} GiB free of the card's {:.1}, they want {:.1})",
                            gib(e.dev.mem_cap().saturating_sub(e.dev.mem_used())), gib(e.dev.mem_cap()), gib(decoder_room)));
        }
        drop(model);
        e.release();
    }
    // the next clip's latent anchor: the last latent frame, before any upscaling
    {
        let n = shape.h * shape.w;
        let last: Vec<f32> = (0..24).flat_map(|ch| v[(ch * shape.t + shape.t - 1) * n..][..n].to_vec()).collect();
        let p = out.with_extension("lastlat.safetensors");
        crate::safetensors::write_f32(&p, &BTreeMap::from([("latent".to_string(), (vec![1, 24, 1, shape.h, shape.w], last))]), &BTreeMap::new())?;
        // and the whole clip's latents: a later masked run regenerates part of it or extends it
        let p = out.with_extension("latents.safetensors");
        let mut t = BTreeMap::from([
            ("samples.video".to_string(), (vec![1, 24, shape.t, shape.h, shape.w], v.clone())),
            ("samples.audio".to_string(), (vec![1, 32, 2, shape.audio_t], a.clone())),
        ]);
        // MPEG-Diffusion: its half-res track too
        if let Some(p) = &paste {
            t.insert("mpeg.half_res_video".to_string(), (vec![1, 24, shape.t, p.lr_h, p.lr_w], p.lr.clone()));
        }
        crate::safetensors::write_f32(&p, &t, &BTreeMap::new())?;
    }
    let dwd = match (pi, hidden_states) {
        (Some(p), Some(hs)) => {
            let t0 = Instant::now();
            let cancel = ctl.cancel;
            let dev = e.dev.clone();
            let (px, n) = p.dwd.decode(&e.dev, &hs.hidden, &hs.temb, shape.t, shape.h / 2, shape.w / 2, e.threads, &mut || {
                dev.wait()?;
                if cancel.load(Ordering::Relaxed) { Err(Error("cancelled".into())) } else { Ok(()) }
            })?;
            let secs = t0.elapsed().as_secs_f64();
            ctl.say(format!("decoded: {n} frames of {}x{} in {secs:.1} s (the DWD head on the last step's hidden states)", shape.w * 16, shape.h * 16));
            if let Some((p, _)) = &c.trace {
                let (tokens, hw) = (hs.hidden.len() / 2 / e.cfg.hidden, shape.h * shape.w * 256);
                crate::safetensors::write_f32(&p.with_extension("dwd.safetensors"), &BTreeMap::from([
                    ("hidden".to_string(), (vec![tokens, e.cfg.hidden], crate::dtype::bytes_to_f32(&hs.hidden, DType::BF16)?)),
                    ("temb".to_string(), (vec![hs.temb.len()], hs.temb.clone())),
                    ("frames".to_string(), (vec![3, n, shape.h * 16, shape.w * 16], px[..3 * n * hw].to_vec())),
                ]), &BTreeMap::new())?;
            }
            Some((px, n, secs))
        }
        _ => None,
    };
    let mut rep = decode_latents_chain(&e.dev, e.threads, Latents { video: v, t: shape.t, h: shape.h, w: shape.w, audio: Some((a, shape.audio_t)), dwd, paste }, &c.vaes, Some(out), None, Some(out), ctl)?;
    if let Some((st, _)) = &soundtrack {
        // the song itself under the picture, not the decoder's rendering of its latents
        crate::media::mux_sound(out, st.path, st.start, frames as f64 / 24.0)?;
        ctl.say(format!("sound  : {} from {:.2} s laid under the clip", st.path.display(), st.start));
        rep["soundtrack"] = json!({"path": st.path, "start": st.start, "seconds": frames as f64 / 24.0, "hold": format!("{:?}", st.hold).to_lowercase()});
    }
    let total = t_all.elapsed().as_secs_f64();
    rep["text_encoder_seconds"] = json!(te_secs);
    rep["sample_seconds"] = json!(sample_secs);
    rep["total_seconds"] = json!(total);
    if let Some(m) = mpeg_report {
        rep["mpeg"] = m;
    }
    ctl.say(format!("clip   : {} in {total:.1} s", out.display()));
    Ok(rep)
}

/// Latent channel -> RGB in [0, 1] (24 rows, then the offset): a least-squares fit of the clips' latents to their
/// decoded frames (held-out clip: r = 0.98, mean error 0.036) - a preview's colours, not the decoder's
const LATENT_RGB: [[f32; 3]; 25] = [
    [-0.0245, -0.05739, -0.05477], [0.03135, 0.05228, 0.02513], [0.1308, 0.07397, 0.01471], [0.09719, 0.0271, -0.07798],
    [0.05887, 0.07277, 0.01016], [0.08445, 0.06948, 0.03474], [0.02325, 0.02233, 0.03108], [0.0367, 0.0421, 0.04121],
    [0.01797, 0.0246, 0.03111], [0.14978, 0.12763, 0.14073], [-0.04545, -0.04475, -0.03529], [-0.03017, -0.02193, -0.00413],
    [0.0132, 0.01396, 0.02623], [-0.00713, 0.00399, 0.00554], [-0.00159, 0.01, 0.02435], [0.00283, -0.00604, -0.02108],
    [-0.00492, -0.0108, -0.01629], [-0.02036, -0.02123, -0.01064], [0.00093, -0.0006, -0.00354], [0.03749, 0.03516, 0.0389],
    [-0.00247, -0.0058, -0.00564], [-0.00975, -0.00785, -0.01178], [-0.00824, -0.00214, 0.0038], [7e-05, 0.00242, 0.00835],
    [0.49103, 0.45144, 0.42555],
];

/// The middle latent frame of `v` ([24, T, H, W]) as a picture [H, W, 3] by `LATENT_RGB`
pub fn latent_rgb(v: &[f32], shape: Shape) -> Vec<f32> {
    let n = shape.h * shape.w;
    let t = shape.t / 2;
    let mut px = vec![0.0f32; n * 3];
    for (i, p) in px.chunks_exact_mut(3).enumerate() {
        p.copy_from_slice(&LATENT_RGB[24]);
        for (ch, row) in LATENT_RGB[..24].iter().enumerate() {
            let x = v[(ch * shape.t + t) * n + i];
            p.iter_mut().zip(row).for_each(|(o, k)| *o += k * x);
        }
    }
    px
}

/// The preview beside the clip (written whole, then moved in: a reader never sees half of one)
fn write_preview(path: &Path, v: &[f32], shape: Shape) -> Result<()> {
    // four times the latent grid (a latent is 16 pixels): smooth enough to look at
    const UP: usize = 4;
    let (w, h) = (shape.w * UP, shape.h * UP);
    let small = latent_rgb(v, shape);
    let at = |x: usize, y: usize, c: usize| small[(y.min(shape.h - 1) * shape.w + x.min(shape.w - 1)) * 3 + c];
    let mut px = vec![0.0f32; w * h * 3];
    for y in 0..h {
        let fy = ((y as f32 + 0.5) / UP as f32 - 0.5).max(0.0);
        let (y0, ty) = (fy as usize, fy.fract());
        for x in 0..w {
            let fx = ((x as f32 + 0.5) / UP as f32 - 0.5).max(0.0);
            let (x0, tx) = (fx as usize, fx.fract());
            for c in 0..3 {
                let top = at(x0, y0, c) * (1.0 - tx) + at(x0 + 1, y0, c) * tx;
                let bot = at(x0, y0 + 1, c) * (1.0 - tx) + at(x0 + 1, y0 + 1, c) * tx;
                px[(y * w + x) * 3 + c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    let tmp = path.with_extension("tmp.png");
    crate::media::write_png(&tmp, &px, w, h)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// One job, as the daemon receives it: `{"kind": "bench-blocks", "tokens": 47173}` and so on.
pub fn run(e: &Engine, spec: &Value, ctl: &mut Ctl) -> Result<Value> {
    let kind = spec.get("kind").and_then(|k| k.as_str()).ok_or("a job needs a \"kind\"")?;
    // a whole number: the CLI writes every number it can parse as a float ("--tokens 2048" arrives as 2048.0, which as_u64 refuses -
    // bench-blocks then ran its default 16,500 tokens whatever was asked)
    let num = |k: &str| spec.get(k).and_then(|v| v.as_u64().or_else(|| v.as_f64().filter(|f| *f >= 0.0 && f.fract() == 0.0).map(|f| f as u64))).map(|v| v as usize);
    match kind {
        "bench-blocks" => bench_blocks(e, num("tokens").unwrap_or(16500), num("blocks"), ctl),
        "bench-silo" => bench_silo(e, num("tokens").unwrap_or(2048), num("blocks"), num("runs").unwrap_or(3), ctl),
        "check-block" => {
            let dump = spec.get("dump").and_then(|d| d.as_str()).ok_or("check-block needs \"dump\": a path the engine can read")?;
            check_block(e, Path::new(dump), ctl)
        }
        "denoise" => {
            let dump = spec.get("dump").and_then(|d| d.as_str()).ok_or("denoise needs \"dump\": a run dump the engine can read")?;
            let out = spec.get("out").and_then(|d| d.as_str()).map(Path::new);
            denoise(e, Path::new(dump), out, ctl)
        }
        "decode" => {
            let s = |k: &str| spec.get(k).and_then(|d| d.as_str()).map(Path::new);
            let latents = s("latents").ok_or("decode needs \"latents\": a latents file the engine can read")?;
            let video = s("vae").ok_or("decode needs \"vae\": the video decoder's checkpoint")?;
            let upscale = s("upscaler").map(|p| (p, spec.get("upscale").and_then(|v| v.as_f64()).unwrap_or(2.0) as f32));
            let factor = spec.get("upscale").and_then(|v| v.as_f64()).unwrap_or(2.0) as f32;
            let pixel = s("pixel_upscaler").map(|p| (p, factor));
            decode(&e.dev, e.threads, latents, &Vaes { video, audio: s("audio_vae"), upscale, pixel }, s("out"), s("check"), ctl)
        }
        "generate" => {
            let s = |k: &str| spec.get(k).and_then(|d| d.as_str());
            let n = |k: &str| spec.get(k).and_then(|d| d.as_f64());
            let prompt = match (s("prompt"), s("prompt_file")) {
                (Some(p), _) => p.to_string(),
                (None, Some(f)) => std::fs::read_to_string(f).map_err(|e| Error(format!("{f}: {e}")))?.trim().to_string(),
                _ => return Err(Error("generate needs \"prompt\" or \"prompt_file\"".into())),
            };
            let out = s("out").ok_or("generate needs \"out\": where to write the .mp4")?;
            let upscale = n("upscale").filter(|u| *u > 1.0);
            let c = ClipSpec {
                prompt,
                width: n("width").unwrap_or(384.0) as usize,
                height: n("height").unwrap_or(288.0) as usize,
                seconds: n("seconds").unwrap_or(2.0),
                seed: n("seed").unwrap_or(0.0) as u64,
                steps: n("steps").unwrap_or(8.0) as usize,
                sampler: match s("sampler") {
                    Some(x) => nextcuda_diffusion::Sampler::parse(x).ok_or_else(|| Error(format!("sampler {x}? ({})", nextcuda_diffusion::samplers::NAMES.join(", "))))?,
                    None => nextcuda_diffusion::Sampler::Euler,
                },
                schedule: match s("schedule") {
                    Some(x) => nextcuda_diffusion::Schedule::parse(x).ok_or_else(|| Error(format!("schedule {x}?")))?,
                    None => nextcuda_diffusion::Schedule::Shift,
                },
                knots: s("knots").map(|k| k.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default(),
                te: TeFiles {
                    te: Path::new(s("te").unwrap_or("/models/teacher/qwen3vl_32b_minimax_h3-Q4_K_M.gguf")),
                    tokenizer: Path::new(s("tokenizer").unwrap_or("/app/tokenizer")),
                    visual: s("te_visual").map(Path::new).filter(|p| p.exists()),
                    embeddings: s("embeddings").map(Path::new).filter(|p| p.is_dir()),
                    standin: standin_of(spec)?,
                },
                vaes: Vaes {
                    video: Path::new(s("vae").unwrap_or("/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors")),
                    audio: Some(Path::new(s("audio_vae").unwrap_or("/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"))),
                    upscale: upscale.map(|u| (Path::new(s("upscaler").unwrap_or("/models/upscaler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors")), u as f32)),
                    // "pixel_upscaler": an ESRGAN-type network's checkpoint - the frames enlarged instead of the latents
                    // (missing weights: a note in the log and the latent upscaler instead of a failed clip)
                    pixel: upscale.and_then(|u| s("pixel_upscaler").map(|p| (Path::new(p), u as f32))).filter(|(p, _)| {
                        let there = p.exists();
                        if !there {
                            ctl.say(format!("pixels : {} is not there - the latent upscaler instead", p.display()));
                        }
                        there
                    }),
                },
                lora: Vec::new(),
                inputs: ClipInputs {
                    first_latent: s("first_latent").map(Path::new),
                    first_frame: s("first_frame").map(Path::new),
                    last_frame: s("last_frame").map(Path::new),
                    frame_ref: s("first_frame_ref").map(Path::new),
                    guides: match s("guide_clip") {
                        Some(g) => guide_list(g),
                        None => Vec::new(),
                    },
                    first_audio: s("first_audio").map(|p| (Path::new(p), n("first_audio_s").unwrap_or(1.0))),
                    soundtrack: match s("soundtrack") {
                        Some(p) => Some(Soundtrack {
                            path: Path::new(p),
                            start: n("soundtrack_start").unwrap_or(0.0),
                            hold: match s("soundtrack_hold") {
                                Some(h) => SoundHold::parse(h).ok_or_else(|| Error(format!("soundtrack_hold {h}? (keep, keyframe)")))?,
                                None => SoundHold::Keyframe,
                            },
                        }),
                        None => None,
                    },
                    cond_noise_aug: n("cond_noise_aug").map(|v| v as f32),
                    shift: match (n("shift_video"), n("shift_audio")) {
                        (None, None) => None,
                        (v, a) => Some((v.unwrap_or(12.0) as f32, a.unwrap_or(3.0) as f32)),
                    },
                    ref_audio: s("ref_audio").map(|r| r.split(',').map(Path::new).take(3).collect()).unwrap_or_default(),
                    ref_images: s("ref_images").map(|r| r.split(',').filter(|x| !x.is_empty()).map(Path::new).take(9).collect()).unwrap_or_default(),
                    ref_image_max: s("ref_image_size") == Some("max"),
                    ref_videos: s("ref_videos").map(|r| r.split(',').filter(|x| !x.is_empty()).map(Path::new).take(3).collect()).unwrap_or_default(),
                    ref_video_sound: spec.get("ref_video_sound").and_then(Value::as_bool).unwrap_or(true),
                    te_pictures: spec.get("te_pictures").and_then(Value::as_bool).unwrap_or(true),
                    controlnet: s("controlnet").map(Path::new),
                    control_video: s("control_video").map(Path::new),
                    control_mask: s("control_mask").map(Path::new),
                    control_source: s("control_source").map(Path::new),
                    control_strength: n("control_strength").unwrap_or(1.0) as f32,
                    control_range: (n("control_start").unwrap_or(0.0) as f32, n("control_end").unwrap_or(1.0) as f32),
                    control_post_norm: s("controlnet").and_then(|p| Checkpoint::open(Path::new(p)).ok())
                        .is_some_and(|ck| ck.metadata.get("inpaint_masked_pixel_mode").is_some_and(|m| m == "post_norm")),
                    source: s("source").map(Path::new),
                    regen: s("regen").and_then(|r| {
                        let (a, b) = r.split_once('-')?;
                        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
                    }),
                    regen_box: s("regen_box").and_then(|r| {
                        let v: Vec<usize> = r.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                        (v.len() == 4).then(|| (v[0], v[1], v[2], v[3]))
                    }),
                },
                trace: s("trace").map(|f| (f.into(), s("trace_blocks").map(|b| b.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default())),
                // MPEG-Diffusion (the model card's H3_MPEG: the engine adds "mpeg" and the card's files)
                mpeg: match spec.get("mpeg").and_then(Value::as_bool).unwrap_or(false) {
                    false => None,
                    true => Some(crate::mpeg::Spec {
                        maps: Path::new(s("mpeg_maps").ok_or("mpeg needs \"mpeg_maps\": the fitted K/V maps (up_maps_tt.safetensors)")?),
                        head: Path::new(s("region_head").ok_or("mpeg needs \"region_head\": the region head (region_head_tt.safetensors)")?),
                        dump: s("mpeg_dump").map(Path::new),
                        cond_dump: s("cond_dump").map(Path::new),
                        settings: crate::mpeg::Settings::from_env(&|k: &str| {
                            // a job's own key (mpeg_switch ...) over the variable (H3_MPEG_SWITCH ...)
                            let key = k.trim_start_matches("H3_").to_lowercase();
                            spec.get(&key).map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string)).or_else(|| std::env::var(k).ok())
                        }),
                    }),
                },
            };
            // "PATH[:STRENGTH][,PATH[:STRENGTH]...]"
            let lora: Vec<(&Path, f32)> = s("lora")
                .map(|l| {
                    l.split(',')
                        .filter(|x| !x.trim().is_empty())
                        .map(|x| {
                            let x = x.trim();
                            let (p, st) = x.rsplit_once(':').filter(|(_, st)| st.parse::<f32>().is_ok()).unwrap_or((x, "1"));
                            (Path::new(p), st.parse::<f32>().unwrap_or(1.0))
                        })
                        .collect()
                })
                .unwrap_or_default();
            let c = ClipSpec { lora, ..c };
            generate(e, &c, Path::new(out), ctl)
        }
        "encode" => {
            let s = |k: &str| spec.get(k).and_then(|d| d.as_str());
            let prompt = match (s("prompt"), s("prompt_file")) {
                (Some(p), _) => p.to_string(),
                (None, Some(f)) => std::fs::read_to_string(f).map_err(|e| Error(format!("{f}: {e}")))?.trim().to_string(),
                _ => return Err(Error("encode needs \"prompt\" or \"prompt_file\"".into())),
            };
            let te = s("te").ok_or("encode needs \"te\": the text encoder's GGUF file")?;
            let tokenizer = s("tokenizer").unwrap_or("/app/tokenizer");
            let pictures: Vec<&Path> = s("pictures").map(|r| r.split(',').filter(|x| !x.is_empty()).map(Path::new).collect()).unwrap_or_default();
            let files = TeFiles { te: Path::new(te), tokenizer: Path::new(tokenizer), visual: s("te_visual").map(Path::new), embeddings: s("embeddings").map(Path::new),
                                  standin: standin_of(spec)? };
            // an encode needs no blocks: the card is the encoder's (the 32B's two layers in flight, or a stand-in whole)
            e.release();
            encode_with(&e.dev, e.threads, &pictures, &prompt, &files, s("out").map(Path::new), s("check").map(Path::new), ctl)
        }
        other => Err(Error(format!("unknown job kind {other:?} (known: bench-blocks, check-block, denoise, decode, encode, generate)"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soundtrack_holds() {
        assert_eq!(SoundHold::parse("keyframe"), Some(SoundHold::Keyframe));
        assert_eq!(SoundHold::parse("keep"), Some(SoundHold::Keep));
        assert_eq!(SoundHold::parse("pinned"), None);
        // a clip's sound latents: 40 a second over the clip's frames (the soundtrack is fitted to these)
        let (frames, _, at) = temporal_shape(10.125);
        assert_eq!((frames, at), (243, 405));
    }
}


/// `guide_clip`: one or several guides, comma-separated, each `<file>[:frames[:at]]`. frames is 22 for a clip and 1 for
/// a picture (a one-frame keyframe: the pose, no motion) unless given; `at` is the frame it is anchored at (default 0;
/// negative: from the end).
pub fn guide_list(g: &str) -> Vec<(&Path, usize, i64)> {
    let picture = |p: &str| {
        let p = p.to_lowercase();
        [".png", ".jpg", ".jpeg", ".webp"].iter().any(|e| p.ends_with(e))
    };
    g.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|one| {
            let mut it = one.split(':');
            let p = it.next().unwrap_or(one);
            let n = it.next().and_then(|v| v.parse().ok()).unwrap_or(if picture(p) { 1 } else { 22 });
            let i = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            (Path::new(p), n, i)
        })
        .collect()
}

#[cfg(test)]
mod guide_tests {
    use super::guide_list;
    use std::path::Path;

    #[test]
    fn several_guides_each_with_its_own_frames_and_frame() {
        assert_eq!(guide_list("/o/a.mp4:22:0,/o/anchor.png:1:120"), vec![(Path::new("/o/a.mp4"), 22, 0), (Path::new("/o/anchor.png"), 1, 120)]);
        assert_eq!(guide_list("/o/a.mp4"), vec![(Path::new("/o/a.mp4"), 22, 0)], "one guide, as before");
        assert_eq!(guide_list("/o/p.PNG:1:-8"), vec![(Path::new("/o/p.PNG"), 1, -8)], "a picture is one frame; at counts from the end when negative");
        assert_eq!(guide_list("/o/p.webp,/o/q.mp4:5"), vec![(Path::new("/o/p.webp"), 1, 0), (Path::new("/o/q.mp4"), 5, 0)]);
        assert!(guide_list("").is_empty());
    }
}
