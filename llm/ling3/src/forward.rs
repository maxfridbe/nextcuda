//! The forward pass (docs/ports/ling33.md). A pass takes up to `group` rows layer by layer, so that a prompt's experts come to the card once a
//! layer and a group; a layer's attention takes `CHUNK` of them at a time. A pass of up to SMALL rows gives each row the bits it would have
//! alone.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{DevBuf, Gpu, HostBuf, Result};
use nextcuda_gguf::{Gguf, Tensor, Value};

use crate::card::{self, run, Card, Layer, Mat, SMALL};
use crate::dense::Spec;
use crate::model::Hp;
use crate::moe::{HostWork, Opened, Unit};
use crate::store::Store;
use crate::{cpu, e, ffi};

/// Rows of a prompt a layer's attention takes at a time
pub const CHUNK: usize = 512;
/// Rows a pass whose rows may be taken back has at most: the indexer's ring of 8 positions must still hold the unfinished block (up to 3)
/// after the rows that were not kept
pub const VERIFY: usize = 6;
/// Work memory of a pass of up to SMALL rows
const SMALL_WORK: usize = 72 << 20;

pub type Tap<'a> = &'a mut dyn FnMut(&str, &DevBuf) -> Result<()>;

#[derive(Clone, Debug)]
pub struct Options {
    /// tokens of context planned for (all sessions together), sessions
    pub ctx: usize,
    pub sessions: usize,
    /// rows of a prompt each layer goes over before the next
    pub group: usize,
    /// VRAM kept free beside everything, bytes
    pub reserve: u64,
    /// VRAM for experts at most (None: what is left)
    pub expert_vram: Option<u64>,
    /// page-locked RAM for experts, the staging slabs included
    pub pin: u64,
    pub ram_classes: usize,
    pub dense: Spec,
    /// earlier runs' uses of the experts: what RAM and VRAM are filled by
    pub profile: Option<crate::store::Profile>,
    pub threads: usize,
    /// a decode step's experts copied to the card when they are wanted more than what is there
    pub follow: bool,
    pub prefetch: bool,
    /// a prompt's experts for the host: 1 as many as should take as long as the others' copies, 0 none
    pub cpu_share: f32,
    /// a prompt's pass of this many rows on reads all of the next layer's uncached experts ahead (fewer rows want too few of them)
    pub ahead_rows: usize,
    /// passes of 2 to VERIFY rows can be taken back
    pub verify: bool,
    /// such a pass goes through the layers as two units of rows, one layer apart (`Model::staggered`)
    pub units: bool,
    /// ... in which this share of the host's experts crosses to the card instead
    pub link: f32,
    /// a decode step copies this many of the next layer's likeliest experts to the card once the host is through with this one's
    pub push: usize,
    /// lossy, 0 by default: a decode step leaves out experts of less than this share of a row's weight that lie in RAM, or only in the file
    pub skip: [f32; 2],
    /// the drafter's file (DSpark), the most drafts a pass checks, and how likely all of them must be to be kept
    pub draft: Option<PathBuf>,
    pub draft_max: usize,
    pub draft_min: f32,
    /// teacher forcing, for checks: a directory of the reference's l_out-N.f32
    pub force: Option<PathBuf>,
    /// the card waited for at each stage, for `Times`' stages
    pub stages: bool,
}

/// A recurrent layer's state: S (twice when rows can be taken back), the convolutions' last inputs in a ring of buffers (a unit of rows reads one and
/// writes the next: two, or three when rows can be taken back)
struct Kda {
    s: Vec<DevBuf>,
    conv: Vec<DevBuf>,
    si: usize,
    ci: usize,
}

/// A sparse layer's cache: latent | rotated key a position, the blocks' keys, the last 8 positions' raw keys and gates
struct Csa {
    rows: DevBuf,
    keys: DevBuf,
    ring: DevBuf,
}

enum State {
    Kda(Kda),
    Csa(Csa),
}

/// A conversation's state on the card
pub struct Sess {
    pub pos: usize,
    pub max_ctx: usize,
    pub toks: Vec<u32>,
    layers: Vec<State>,
    /// what the drafter has of the text
    draft: Option<crate::draft::Context>,
    /// the last pass, when its rows can be taken back
    last: Option<Last>,
    /// a pass that failed half way left the state between two positions
    broken: bool,
}

/// A pass whose rows can be taken back: its first position, the rows of its units (the second may have none), its number
#[derive(Clone, Copy)]
struct Last {
    pos: usize,
    units: [usize; 2],
    id: u64,
}

/// Where a pass that may be taken back leaves a unit's rows of a recurrent layer; `second`: the unit follows another of its pass
struct Kept {
    room: DevBuf,
    second: bool,
}

/// A session's state in host memory
pub struct Saved {
    pub pos: usize,
    pub toks: Vec<u32>,
    bufs: Vec<Vec<u8>>,
}

const SAVED: &[u8; 8] = b"nsling31";

impl Saved {
    pub fn bytes(&self) -> usize {
        self.bufs.iter().map(Vec::len).sum::<usize>() + self.toks.len() * 4
    }
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(SAVED)?;
        for n in [self.pos, self.toks.len(), self.bufs.len()] {
            w.write_all(&(n as u64).to_le_bytes())?;
        }
        w.write_all(card::bytes(&self.toks))?;
        for b in &self.bufs {
            w.write_all(&(b.len() as u64).to_le_bytes())?;
            w.write_all(b)?;
        }
        Ok(())
    }
    pub fn read_from(r: &mut dyn std::io::Read) -> std::io::Result<Saved> {
        let bad = |s: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("a ling3 checkpoint: {s}"));
        let mut m = [0u8; 8];
        r.read_exact(&mut m)?;
        if &m != SAVED {
            return Err(bad("another format"));
        }
        let num = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let (pos, nt, nb) = (num(r)?, num(r)?, num(r)?);
        if nt > 1 << 24 || nb > 4096 || nt != pos {
            return Err(bad("sizes that cannot be"));
        }
        let mut t = vec![0u8; nt * 4];
        r.read_exact(&mut t)?;
        let toks = t.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut bufs = Vec::with_capacity(nb);
        for _ in 0..nb {
            let n = num(r)?;
            if n > 1 << 36 {
                return Err(bad("a buffer that cannot be"));
            }
            let mut b = Vec::new();
            std::io::Read::read_to_end(&mut std::io::Read::take(&mut *r, n as u64), &mut b)?;
            if b.len() != n {
                return Err(bad("it ends early"));
            }
            bufs.push(b);
        }
        Ok(Saved { pos, toks, bufs })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    /// decode steps (passes of up to SMALL rows): passes, rows, seconds in all
    pub steps: u64,
    pub step_rows: u64,
    pub step_s: f64,
    /// of them: waiting for the card before a layer's routing; routing; the store (reads, copies started); launching the card's share;
    /// the host's products; the head
    pub wait_s: f64,
    pub route_s: f64,
    pub place_s: f64,
    pub launch_s: f64,
    pub host_s: f64,
    /// of the host's: waiting for the drive
    pub late_s: f64,
    /// what the host was busy with them (with two units mostly beside the card, `host_s` is what is left to wait for)
    pub busy_s: f64,
    /// uses left out (`Options::skip`): of experts in RAM, in the file
    pub skipped: [u64; 2],
    pub head_s: f64,
    /// the drafter's blocks, their drafts, seconds; the drafts the model kept
    pub drafts: u64,
    pub drafted: u64,
    pub draft_s: f64,
    pub kept: u64,
    /// prompt passes: passes, rows, seconds in all; waiting for the card before the routing, the store's reads, the experts' part, the
    /// host's share of it
    pub prompts: u64,
    pub prompt_rows: u64,
    pub prompt_s: f64,
    pub p_wait_s: f64,
    pub p_scan_s: f64,
    pub p_experts_s: f64,
    pub p_host_s: f64,
    /// with `stages`: decode steps' KDA, sparse attention, dense layers, the routed half
    pub stage_s: [f64; 4],
}

pub struct Model<'g> {
    pub hp: Hp,
    pub f: &'g Gguf,
    pub opt: Options,
    pub(crate) card: Card,
    /// the tuned kernels, when they are there
    pub(crate) silo: Option<&'static ffi::Silo>,
    /// the work memory of small passes (the arena takes the store's tail for others)
    small: DevBuf,
    pub(crate) layers: Vec<Layer>,
    /// the layers that stay in RAM are brought into these in turn, each with the last copy into it
    _stage: Vec<DevBuf>,
    pub(crate) bias: Vec<Vec<f32>>,
    /// layer types of the experts: gate (= up), down
    pub(crate) types: Vec<(i32, i32)>,
    embd: Tensor,
    out_norm: DevBuf,
    pub(crate) output: Mat,
    pub(crate) drafter: Option<crate::draft::Drafter>,
    /// the tokens that end a turn or a text (the file's eos, eot, eom): no draft goes past one
    pub(crate) ends: Vec<u32>,
    /// 0, 1, 2 ...: the activation row of each (row, head)
    ident: DevBuf,
    pub store: Mutex<Store>,
    /// (after the store in the drop's order: its workers read the store's slabs only inside a call)
    pub(crate) pool: cpu::Pool,
    pub(crate) back: Mutex<HostBuf>,
    /// what a pass of 2 to VERIFY rows leaves of each recurrent layer, to go over the kept rows again: proj [3][t][D] | q, k, v [t][D] each |
    /// decay [t][D] | beta [t][H]; and that pass's number
    undo: Vec<Option<DevBuf>>,
    serial: Mutex<(u64, u64)>,
    pub times: Mutex<Times>,
    /// the taps get the routers' choices too
    pub listen: std::sync::atomic::AtomicBool,
    pub load_s: f64,
    /// (bytes of dense weights on the card, in RAM)
    pub dense_bytes: (usize, usize),
}

/// Bytes of VRAM a session of `ctx` tokens takes
pub fn session_bytes(hp: &Hp, ctx: usize, verify: bool) -> usize {
    let kda = hp.n_head * hp.kda_dim * hp.kda_dim * 4 * (1 + usize::from(verify)) + (2 + usize::from(verify)) * 3 * (hp.kda_conv - 1) * hp.kw() * 4;
    let csa = (ctx + 8) * 2 * (hp.kv_lora + hp.rot) + (ctx / 4 + 2) * hp.idx_dim * 4 + 16 * hp.idx_dim * 4;
    hp.csa.iter().map(|&c| if c { csa } else { kda } + 512).sum()
}

/// Bytes of work memory a prompt pass of `t` rows takes: the rows' streams, scores and sums, then the larger of an attention chunk's and a round of
/// experts' buffers
pub fn work_bytes(hp: &Hp, t: usize) -> usize {
    let (c, kw, h) = (hp.n_embd, hp.kw(), hp.n_head);
    let rows = t * (3 * c + hp.n_expert) * 4;
    let n = t.min(CHUNK);
    let half = kw * c * 2;
    let kda = n * (11 * kw + h + 3 * c) * 4 + half;
    let (q, lat) = (h * (hp.nope + hp.rot), hp.kv_lora);
    let csa = n * (2 * c + hp.q_lora * 2 + q + h * (2 * (lat + hp.rot) + lat + hp.v_dim) + hp.idx_heads * (hp.idx_dim + 1) + 3 * hp.idx_dim + 600) * 4 + n * h * lat * 2
        + h * lat * hp.nope * 2 + half + (32 << 20);
    let ffn = n * (2 * hp.ffn_dense + 2 * c) * 4 + hp.ffn_dense * c * 2;
    let moe = t * c * 8 + t * c.next_multiple_of(512) * 2 + crate::moe::BATCH * (3 * hp.ffn_expert * 4 + 2 * hp.ffn_expert.next_multiple_of(512) + c * 4 + 256) + (16 << 20);
    rows + kda.max(csa).max(ffn).max(moe) + (16 << 20)
}

impl<'g> Model<'g> {
    pub fn load(f: &'g Gguf, g: &Arc<Gpu>, opt: Options, log: &mut dyn FnMut(String)) -> Result<Model<'g>> {
        let t0 = Instant::now();
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let hp = Hp::of(f)?;
        if let Some(x) = hp.check(f).first() {
            return Err(e(x.clone()));
        }
        let small = DevBuf::new(g, SMALL_WORK)?;
        let card = Card::new(g, small.view(0, SMALL_WORK)?)?;
        let silo = ffi::silo_on(g.index)?;
        if let Some(s) = silo {
            log(format!("silo: {}", s.path.display()));
        }
        let mut raw = Vec::new();
        let output = card.single(f, "output.weight", &opt.dense, &mut raw)?;
        let out_norm = card.single(f, "output_norm.weight", &opt.dense, &mut raw)?.w;
        let drafter = match &opt.draft {
            Some(p) => {
                let d = crate::draft::Drafter::load(&card, &Gguf::open(p).map_err(|x| e(format!("{}: {}", p.display(), x.0)))?, &hp)?;
                log(format!("drafter: {} ({:.2} GiB of experts in RAM; up to {} drafts a pass while all are {:.0}% likely)", p.display(), gib(d.ram), opt.draft_max, 100.0 * opt.draft_min));
                Some(d)
            }
            None => None,
        };
        let undo: Vec<Option<DevBuf>> = hp.csa.iter().map(|&c| if c || !opt.verify { Ok(None) } else { DevBuf::f32(g, VERIFY * (7 * hp.kw() + hp.n_head)).map(Some) }).collect::<Result<_>>()?;
        let ident = DevBuf::new(g, SMALL * hp.n_head * 4)?;
        ident.write(0, card::bytes(&(0..(SMALL * hp.n_head) as i32).collect::<Vec<_>>()))?;
        // what the card holds beside the layers: the sessions, the reserve, the prompt's work memory (lent to experts between prompts) and a
        // few experts at least. The layers that do not fit stay in RAM and are brought for each pass
        let sizes: Vec<usize> = (0..hp.n_layer).map(|il| card::layer_bytes(&hp, f, il, &opt.dense)).collect::<Result<_>>()?;
        let free = g.memory()?.1.ok_or_else(|| e("the card's free memory is not known"))?;
        let sess = opt.sessions * (session_bytes(&hp, opt.ctx / opt.sessions.max(1), opt.verify) + if drafter.is_some() { crate::draft::CONTEXT } else { 0 });
        let work = work_bytes(&hp, opt.group) + if drafter.is_some() { opt.group * hp.n_embd * 4 } else { 0 };
        let least = 160 * 5_200_000;
        let room = (free as usize).saturating_sub(sess + opt.reserve as usize + work + least);
        let all: usize = sizes.iter().sum();
        let largest = sizes.iter().copied().max().unwrap_or(0);
        let mut resident = hp.n_layer;
        if all > room {
            let mut left = room.saturating_sub(2 * largest);
            resident = sizes.iter().take_while(|s| { let ok = **s <= left; left = left.saturating_sub(**s); ok }).count();
        }
        let stage: Vec<DevBuf> = if resident < hp.n_layer { (0..2).map(|_| DevBuf::new(g, largest)).collect::<Result<_>>()? } else { Vec::new() };
        // the experts' RAM is filled from the file while the dense weights are read and made (dense layers that stay in RAM are page-locked too)
        let pin = opt.pin.saturating_sub((sizes[resident..].iter().sum::<usize>() + drafter.as_ref().map_or(0, |d| d.ram)) as u64);
        let mut store = Store::open(f, g, hp.n_dense, hp.n_layer, pin, opt.ram_classes, opt.profile.clone())?;
        let (mut layers, mut bias, mut types) = (Vec::new(), Vec::new(), Vec::new());
        for il in 0..hp.n_layer {
            let st = (il >= resident).then(|| &stage[il % 2]);
            layers.push(card.layer(&hp, f, il, &opt.dense, st, &mut raw)?);
            if hp.moe(il) {
                let t = f.tensor(&format!("blk.{il}.exp_probs_b.bias")).ok_or_else(|| e("a router's bias is missing"))?;
                bias.push(f.read(t).map_err(|x| e(x.0))?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
                let (gu, dn) = hp.expert_types(f, il)?;
                types.push((gu.code() as i32, dn.code() as i32));
            } else {
                bias.push(Vec::new());
                types.push((0, 0));
            }
            if il % 12 == 11 {
                log(format!("dense weights: {} of {} layers", il + 1, hp.n_layer));
            }
        }
        drop(raw);
        let on_card: usize = sizes[..resident].iter().sum::<usize>() + output.w.len;
        if resident < hp.n_layer {
            log(format!("{} of {} layers' dense weights stay in RAM ({:.2} GiB) and cross for each pass: exact, and slow (NS_LING3_DENSE=q5k or q4k fits the card)", hp.n_layer - resident,
                        hp.n_layer, gib(sizes[resident..].iter().sum())));
        }
        let free = g.memory()?.1.ok_or_else(|| e("the card's free memory is not known"))?;
        let left = free.saturating_sub(sess as u64 + opt.reserve + work as u64);
        let vram = opt.expert_vram.map_or(left, |v| v.min(left));
        store.card(vram, work)?;
        let (nv, nm, _, nh) = store.slots();
        let embd = f.tensor("token_embd.weight").ok_or_else(|| e("token_embd.weight is missing"))?.clone();
        let ends = ["eos", "eot", "eom"].iter().filter_map(|k| f.meta(&format!("tokenizer.ggml.{k}_token_id")).and_then(Value::as_u64)).map(|v| v as u32).collect();
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("loaded in {load_s:.1} s: dense {:.2} GiB on the card, {nv} expert slots in VRAM ({nm} while a prompt is read), {nh} in {:.1} GiB of page-locked RAM (the \
                     host's: {} threads, {})", gib(on_card), pin as f64 / (1u64 << 30) as f64, opt.threads, cpu::path()));
        let back = HostBuf::new(g, SMALL * (hp.n_embd + 2 * hp.n_expert) * 4)?;
        Ok(Model { pool: cpu::Pool::new(opt.threads.max(1)), hp, f, card, silo, small, layers, _stage: stage, bias, types, embd, out_norm, output, drafter, ends, ident, store: Mutex::new(store), back: Mutex::new(back),
                   undo, serial: Mutex::new((0, 0)), times: Mutex::new(Times::default()), listen: false.into(), load_s, dense_bytes: (on_card, sizes[resident..].iter().sum()), opt })
    }

    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.card.gpu
    }

    /// The work memory: bytes used at most so far, how often something did not fit
    pub fn work_peak(&self) -> (usize, usize) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.card.arena.peak.load(Relaxed), self.card.arena.spills.load(Relaxed))
    }

    pub fn session(&self, max_ctx: usize) -> Result<Sess> {
        let (hp, g) = (&self.hp, &self.card.gpu);
        let zeros = |n: usize| -> Result<DevBuf> {
            let b = DevBuf::new(g, n)?;
            b.fill(0)?;
            Ok(b)
        };
        let layers = hp.csa.iter().map(|&c| Ok(if c {
            State::Csa(Csa { rows: zeros((max_ctx + 8) * self.row_bytes())?, keys: zeros((max_ctx / 4 + 2) * hp.idx_dim * 4)?, ring: zeros(16 * hp.idx_dim * 4)? })
        } else {
            let conv = 3 * (hp.kda_conv - 1) * hp.kw() * 4;
            State::Kda(Kda { s: (0..1 + usize::from(self.opt.verify)).map(|_| zeros(hp.n_head * hp.kda_dim * hp.kda_dim * 4)).collect::<Result<_>>()?, conv: (0..2 + usize::from(self.opt.verify)).map(|_| zeros(conv)).collect::<Result<_>>()?, si: 0, ci: 0 })
        })).collect::<Result<_>>()?;
        Ok(Sess { pos: 0, max_ctx, toks: Vec::new(), layers, draft: self.drafter.as_ref().map(|d| d.context(self)).transpose()?, last: None, broken: false })
    }

    pub fn reset(&self, s: &mut Sess) -> Result<()> {
        for l in &mut s.layers {
            match l {
                State::Kda(k) => {
                    (k.si, k.ci) = (0, 0);
                    k.s[0].fill(0)?;
                    k.conv[0].fill(0)?;
                }
                State::Csa(c) => c.ring.fill(0)?,
            }
        }
        if let Some(d) = &mut s.draft {
            d.reset(0);
        }
        (s.pos, s.last, s.broken) = (0, None, false);
        s.toks.clear();
        Ok(())
    }

    fn row_bytes(&self) -> usize {
        2 * (self.hp.kv_lora + self.hp.rot)
    }

    /// The buffers that make up a session's state at `pos`, and the bytes of each that count
    fn parts<'a>(&self, s: &'a Sess, pos: usize) -> Vec<(&'a DevBuf, usize)> {
        s.layers.iter().flat_map(|l| match l {
            State::Kda(k) => vec![(&k.s[k.si], k.s[k.si].len), (&k.conv[k.ci], k.conv[k.ci].len)],
            State::Csa(c) => vec![(&c.rows, pos * self.row_bytes()), (&c.keys, pos / 4 * self.hp.idx_dim * 4), (&c.ring, c.ring.len)],
        }).collect()
    }

    pub fn save(&self, s: &Sess) -> Result<Saved> {
        if s.broken {
            return Err(e("a pass of this session failed half way: it must be reset"));
        }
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
            return Err(e("a checkpoint of another shape"));
        }
        for ((d, n), b) in p.iter().zip(&k.bufs) {
            if *n > 0 {
                d.write(0, b)?;
            }
        }
        // (a checkpoint has nothing of the drafter's: its window fills again as the text goes on)
        if let Some(d) = &mut s.draft {
            d.reset(k.pos);
        }
        (s.pos, s.last, s.broken) = (k.pos, None, false);
        s.toks.clone_from(&k.toks);
        Ok(())
    }

    /// d = src (d at least as long)
    pub fn copy_session(&self, d: &mut Sess, src: &Sess) -> Result<()> {
        if src.pos > d.max_ctx || src.broken {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, d.max_ctx)));
        }
        for ((to, n), (from, _)) in self.parts(d, src.pos).into_iter().zip(self.parts(src, src.pos)) {
            if n > 0 {
                to.copy_within(0, from, 0, n)?;
            }
        }
        if let (Some(a), Some(b)) = (&mut d.draft, &src.draft) {
            a.copy(b)?;
        }
        (d.pos, d.last, d.broken) = (src.pos, None, false);
        d.toks.clone_from(&src.toks);
        Ok(())
    }

    /// Keeps the first `keep` rows of the session's last pass (one of 2 to VERIFY rows)
    pub fn rollback(&self, s: &mut Sess, keep: usize) -> Result<()> {
        let Some((Last { pos, units, id }, t)) = s.last.map(|l| (l, l.units[0] + l.units[1])).filter(|l| keep <= l.1) else { return Err(e(format!("no pass of which {keep} rows could be kept"))) };
        if keep == t {
            return Ok(());
        }
        if self.serial.lock().unwrap_or_else(|x| x.into_inner()).1 != id {
            return Err(e("another pass has run since the one to take back"));
        }
        let (c, kw, h) = (&self.card, self.hp.kw(), self.hp.n_head as i64);
        for (l, st) in s.layers.iter_mut().enumerate() {
            let State::Kda(k) = st else { continue };
            // the convolutions' inputs before the pass, then again over the rows that stay, unit by unit
            let n = k.conv.len();
            k.ci = (k.ci + n - 1 - usize::from(units[1] > 0)) % n;
            if keep == 0 {
                k.si = 1 - k.si;
                continue;
            }
            let u = self.undo[l].as_ref().ok_or_else(|| e("nothing kept of a recurrent layer"))?;
            let w = self.layers[l].vec("ssm_conv1d_q.weight")?;
            let mut first = 0;
            for (i, &m) in units.iter().enumerate() {
                let stay = keep.saturating_sub(first).min(m);
                if stay == 0 {
                    break;
                }
                let at = |i: usize| u.fp().wrapping_add(first * (7 * kw + self.hp.n_head) + i * m * kw);
                run!(c, conv(at(0), m as i64, k.conv[k.ci].fp(), w.fp(), std::ptr::null_mut(), k.conv[(k.ci + 1) % n].fp(), stay as i64, kw as i64, self.hp.kda_conv as i32))?;
                run!(c, kda_scan(at(3), at(4), at(5), at(6), at(7), k.s[if i == 0 { 1 - k.si } else { k.si }].fp(), k.s[k.si].fp(), std::ptr::null_mut(), stay as i64, h))?;
                k.ci = (k.ci + 1) % n;
                first += m;
            }
        }
        s.toks.truncate(pos + keep);
        (s.pos, s.last) = (pos + keep, None);
        Ok(())
    }

    /// For A/B runs: another number of host workers, and how long they stay awake after a layer (us)
    pub fn workers(&mut self, threads: usize, spin: u64) {
        if threads != self.pool.threads() {
            self.pool = cpu::Pool::new(threads.max(1));
        }
        cpu::set_down_spin(spin);
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    /// What the drafter says follows `x`, the session's next token: at most `max` tokens (and the options' most)
    pub fn drafts(&self, s: &Sess, x: u32, max: usize) -> Result<Vec<u32>> {
        let max = max.min(self.opt.draft_max).min(s.max_ctx.saturating_sub(s.pos + 1));
        let (Some(d), Some(k)) = (&self.drafter, &s.draft) else { return Ok(Vec::new()) };
        if max == 0 || s.broken {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        self.begin(crate::draft::BLOCK)?;
        let v = d.draft(self, k, x, s.pos, max, self.opt.draft_min)?;
        let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
        tm.draft_s += t0.elapsed().as_secs_f64();
        tm.drafts += 1;
        tm.drafted += v.len() as u64;
        Ok(v)
    }

    /// The session's next `toks`: the logits of the last `n_out`
    pub fn pass(&self, s: &mut Sess, toks: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        if toks.is_empty() || n_out > toks.len() {
            return Err(e(format!("a pass of {} rows with {n_out} outputs", toks.len())));
        }
        if s.pos + toks.len() > s.max_ctx {
            return Err(e(format!("{} tokens past a session of {}", s.pos + toks.len(), s.max_ctx)));
        }
        if s.broken {
            return Err(e("a pass of this session failed half way: it must be reset"));
        }
        let first_out = toks.len() - n_out;
        let mut out = Vec::with_capacity(n_out);
        s.broken = true;
        for at in (0..toks.len()).step_by(self.opt.group) {
            let end = (at + self.opt.group).min(toks.len());
            match self.group(s, &toks[at..end], end - first_out.clamp(at, end), tap) {
                Ok(v) => out.extend(v),
                Err(x) => {
                    // (copies and products under way end before anything they use is given out again)
                    let _ = self.store.lock().unwrap_or_else(|x| x.into_inner()).drain();
                    return Err(x);
                }
            }
        }
        s.broken = false;
        Ok(out)
    }

    /// The work memory for a pass of `t` rows, empty
    fn begin(&self, t: usize) -> Result<()> {
        let mut st = self.store.lock().unwrap_or_else(|x| x.into_inner());
        let c = &self.card;
        if t > SMALL {
            c.arena.set(st.take_tail()?);
        } else {
            // (what the card still does with the tail is queued before any copy into it: `Store::place` waits for the queue)
            c.arena.set(self.small.view(0, self.small.len)?);
            st.lend_tail();
        }
        Ok(())
    }

    /// Layer `l`'s weights where its products find them
    fn bring(&self, l: usize) -> Result<()> {
        let Some(h) = &self.layers[l].host else { return Ok(()) };
        let w = &self._stage[l % 2];
        // (one layer behind the other: a check's mode, not a fast one)
        w.write_pinned(0, h, h.len)
    }

    pub(crate) fn embed(&self, toks: &[u32]) -> Result<DevBuf> {
        let d = self.hp.n_embd;
        let rb = self.embd.bytes as usize / self.hp.n_vocab;
        let mut b = vec![0u8; toks.len() * rb];
        for (tok, r) in toks.iter().zip(b.chunks_exact_mut(rb)) {
            if *tok as usize >= self.hp.n_vocab {
                return Err(e(format!("token {tok} is outside the vocabulary of {}", self.hp.n_vocab)));
            }
            self.f.read_into(&self.embd, *tok as u64 * rb as u64, r).map_err(|x| e(x.0))?;
        }
        let y = self.card.arena.f32(toks.len() * d)?;
        let mark = self.card.arena.mark();
        let raw = self.card.up(&b)?;
        run!(self.card, dequant_f32(self.embd.ty.code() as i32, raw.ptr(), (toks.len() * d) as i64, y.fp()))?;
        self.card.arena.rewind(mark);
        Ok(y)
    }

    /// For checks: the reference's l_out of layer `l`, rows pos .. pos + t, over x
    fn forced(&self, l: usize, pos: usize, t: usize, x: &DevBuf) -> Result<()> {
        let Some(d) = &self.opt.force else { return Ok(()) };
        let p = d.join(format!("l_out-{l}.f32"));
        let n = self.hp.n_embd * 4;
        let b = std::fs::read(&p).map_err(|x| e(format!("{}: {x}", p.display())))?;
        let b = b.get(pos * n..(pos + t) * n).ok_or_else(|| e(format!("{}: fewer than {} rows", p.display(), pos + t)))?;
        x.write(0, b)
    }

    fn group(&self, s: &mut Sess, toks: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let (hp, c, t0) = (&self.hp, &self.card, Instant::now());
        let (t, d, pos, eps) = (toks.len(), hp.n_embd, s.pos, hp.eps);
        let small = t <= SMALL;
        let back = self.opt.verify && (2..=VERIFY).contains(&t);
        let row = d * 4;
        if back && self.opt.units && self.opt.force.is_none() && self.layers.iter().all(|l| l.host.is_none()) {
            return self.staggered(s, toks, n_out, tap);
        }
        self.begin(t)?;
        let id = {
            let mut n = self.serial.lock().unwrap_or_else(|x| x.into_inner());
            n.0 += 1;
            if back {
                n.1 = n.0;
            }
            n.0
        };
        let x = self.embed(toks)?;
        // the routed half's rows and their scores (and what the next layer's router says of these rows) lie together: one copy brings them
        let fx = c.arena.f32(t * (d + hp.n_expert * if small { 2 } else { 1 }))?;
        let feat = match &self.drafter {
            Some(_) => {
                let b = c.arena.f32(t * d)?;
                b.fill(0)?;
                Some(b)
            }
            None => None,
        };
        let m0 = c.arena.mark();
        let mut stage = Instant::now();
        let mut lap = |i: usize| -> Result<()> {
            if self.opt.stages && small {
                c.gpu.sync()?;
                self.times.lock().unwrap_or_else(|x| x.into_inner()).stage_s[i] += stage.elapsed().as_secs_f64();
                stage = Instant::now();
            }
            Ok(())
        };
        for l in 0..hp.n_layer {
            let w = &self.layers[l];
            self.bring(l)?;
            if l > 0 {
                self.forced(l - 1, pos, t, &x)?;
            }
            let chunk = if small { SMALL } else { CHUNK };
            for r in (0..t).step_by(chunk) {
                let n = chunk.min(t - r);
                c.arena.rewind(m0);
                let xr = x.view(r * row, n * row)?;
                let xn = c.rms(&xr, w.vec("attn_norm.weight")?, n, d, eps)?;
                tap(&format!("attn_norm-{l}"), &xn)?;
                let y = match &mut s.layers[l] {
                    State::Kda(k) => self.kda(l, &xn, n, k, self.kept(l, back, 0, n)?, tap)?,
                    State::Csa(k) => self.csa(l, &xn, n, k, pos + r, tap)?,
                };
                run!(c, add(xr.fp(), y.fp(), (n * d) as i64))?;
            }
            c.arena.rewind(m0);
            lap(usize::from(hp.csa[l]))?;
            let fr = fx.view(0, t * row)?;
            c.rms_to(&x, w.vec("ffn_norm.weight")?, &fr, t, d, eps)?;
            tap(&format!("ffn_norm-{l}"), &fr)?;
            if hp.moe(l) {
                let y = c.arena.f32(t * d)?;
                if small {
                    self.moe_few(l, &Unit { first: 0, t, beside: false, x: x.view(0, t * row)?, fx: fx.view(0, fx.len)?, y: y.view(0, t * row)?, out: c.arena.f32(t * hp.n_used * d)? }, tap)?;
                } else {
                    self.moe_many(l, &fx, t, &y, tap)?;
                }
                run!(c, add(x.fp(), y.fp(), (t * d) as i64))?;
            } else {
                for r in (0..t).step_by(chunk) {
                    let n = chunk.min(t - r);
                    c.arena.rewind(m0);
                    let y = c.arena.f32(n * d)?;
                    self.gated(w, ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"], f32::INFINITY, &fr.view(r * row, n * row)?, &y, n)?;
                    run!(c, add(x.fp().wrapping_add(r * d), y.fp(), (n * d) as i64))?;
                }
            }
            tap(&format!("l_out-{l}"), &x)?;
            c.arena.rewind(m0);
            if let (Some(f), Some(dr)) = (&feat, &self.drafter) {
                if let Some(k) = dr.taps.iter().position(|&n| n == l + 1) {
                    for r in (0..t).step_by(chunk) {
                        let n = chunk.min(t - r);
                        dr.take(c, k, &x.view(r * row, n * row)?, &f.view(r * row, n * row)?, n)?;
                    }
                }
            }
            lap(if hp.moe(l) { 3 } else { 2 })?;
        }
        self.forced(hp.n_layer - 1, pos, t, &x)?;
        if let (Some(f), Some(dr), Some(k)) = (&feat, &self.drafter, &mut s.draft) {
            dr.put(self, k, f, pos, t)?;
            c.arena.rewind(m0);
        }
        let t1 = Instant::now();
        let out = self.head(&x, t, n_out, tap)?;
        if back {
            s.layers.iter_mut().for_each(|l| if let State::Kda(k) = l { k.si = 1 - k.si; });
        }
        s.toks.extend_from_slice(toks);
        s.pos += t;
        s.last = back.then_some(Last { pos, units: [t, 0], id });
        let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
        let all = t0.elapsed().as_secs_f64();
        if small {
            tm.steps += 1;
            tm.step_rows += t as u64;
            tm.step_s += all;
            tm.head_s += t1.elapsed().as_secs_f64();
        } else {
            tm.prompts += 1;
            tm.prompt_rows += t as u64;
            tm.prompt_s += all;
        }
        Ok(out)
    }

    /// The logits of the last `n_out` of the rows x [t][C]; the card is done with the pass then
    fn head(&self, x: &DevBuf, t: usize, n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let (hp, c, row, m0) = (&self.hp, &self.card, self.hp.n_embd * 4, self.card.arena.mark());
        let mut out = Vec::with_capacity(n_out);
        for r in (t - n_out..t).step_by(SMALL) {
            let n = SMALL.min(t - r);
            c.arena.rewind(m0);
            let h = c.rms(&x.view(r * row, n * row)?, &self.out_norm, n, hp.n_embd, hp.eps)?;
            tap("result_norm", &h)?;
            let y = c.mm(&self.output, &h, None, n)?;
            tap("result_output", &y)?;
            out.extend(y.to_f32()?.chunks_exact(hp.n_vocab).map(<[f32]>::to_vec));
        }
        if n_out == 0 {
            c.gpu.sync()?;
        }
        Ok(out)
    }

    /// Where rows `first` .. `first + n` of a pass that may be taken back (`back`) leave what layer `l` needs to go over them again
    fn kept(&self, l: usize, back: bool, first: usize, n: usize) -> Result<Option<Kept>> {
        let each = (7 * self.hp.kw() + self.hp.n_head) * 4;
        self.undo[l].as_ref().filter(|_| back).map(|u| Ok(Kept { room: u.view(first * each, n * each)?, second: first > 0 })).transpose()
    }

    /// A pass of 2 to VERIFY rows as two units of them, the second a layer behind the first: while the host multiplies one unit's experts the card is at the
    /// other's attention, so that the shorter of the two costs (nearly) nothing. Each row has the bits it has alone, as in one unit. (The
    /// idea is bloomery's verify, github.com/midagedev/bloomery 27da4ae2, crates/gpu-ling33/src/draft/pass.rs: two units one layer apart; the code
    /// is this engine's.)
    fn staggered(&self, s: &mut Sess, toks: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        use std::sync::mpsc::channel;
        let (hp, c, t0) = (&self.hp, &self.card, Instant::now());
        let (t, d, pos, eps) = (toks.len(), hp.n_embd, s.pos, hp.eps);
        let row = d * 4;
        self.begin(t)?;
        let id = {
            let mut n = self.serial.lock().unwrap_or_else(|x| x.into_inner());
            n.0 += 1;
            n.1 = n.0;
            n.0
        };
        let x = self.embed(toks)?;
        let feat = self.drafter.as_ref().map(|_| c.arena.f32(t * d)).transpose()?;
        if let Some(f) = &feat {
            f.fill(0)?;
        }
        // the second unit takes the odd row: the first's are the likelier to stay
        let sizes = [t / 2, t - t / 2];
        let units: Vec<Unit> = [0, 1].iter().map(|&i| {
            let (first, n) = (i * sizes[0], sizes[i]);
            Ok(Unit { first, t: n, beside: true, x: x.view(first * row, n * row)?, fx: c.arena.f32(n * (d + 2 * hp.n_expert))?, y: c.arena.f32(n * d)?, out: c.arena.f32(n * hp.n_used * d)? })
        }).collect::<Result<_>>()?;
        let m0 = c.arena.mark();
        // a unit leaves layer l: the drafter's share of its rows
        let leave = |l: usize, u: &Unit| -> Result<()> {
            if let (Some(f), Some(dr)) = (&feat, &self.drafter) {
                if let Some(k) = dr.taps.iter().position(|&n| n == l + 1) {
                    c.arena.rewind(m0);
                    dr.take(c, k, &u.x, &f.view(u.first * row, u.t * row)?, u.t)?;
                }
            }
            Ok(())
        };
        let mut host_s = 0.0;
        std::thread::scope(|sc| -> Result<()> {
            let ((give, work), (done, got)) = (channel::<HostWork>(), channel::<Result<Vec<f32>>>());
            // (it ends when `give` goes, at the latest with an error below)
            sc.spawn(move || {
                for w in work {
                    if done.send(self.moe_host(&w)).is_err() {
                        break;
                    }
                }
            });
            let give = give;
            // each unit's routed half under way: its layer, what is left to do, whether the host has part of it
            let mut open: [Option<(usize, Opened, bool)>; 2] = [None, None];
            let mut close = |o: &mut Option<(usize, Opened, bool)>, u: &Unit| -> Result<()> {
                let Some((l, w, host)) = o.take() else { return Ok(()) };
                let t = Instant::now();
                // (the host's answers come in the order of the work)
                let h = if host { Some(got.recv().map_err(|_| e("the host's experts panicked"))??) } else { None };
                host_s += t.elapsed().as_secs_f64();
                c.arena.rewind(m0);
                self.moe_close(u, &w, h.as_deref())?;
                run!(c, add(u.x.fp(), u.y.fp(), (u.t * d) as i64))?;
                leave(l, u)
            };
            for l in 0..hp.n_layer {
                let w = &self.layers[l];
                for (i, u) in units.iter().enumerate() {
                    close(&mut open[i], u)?;
                    c.arena.rewind(m0);
                    let xn = c.rms(&u.x, w.vec("attn_norm.weight")?, u.t, d, eps)?;
                    let y = match &mut s.layers[l] {
                        State::Kda(k) => self.kda(l, &xn, u.t, k, self.kept(l, true, u.first, u.t)?, tap)?,
                        State::Csa(k) => self.csa(l, &xn, u.t, k, pos + u.first, tap)?,
                    };
                    run!(c, add(u.x.fp(), y.fp(), (u.t * d) as i64))?;
                    c.arena.rewind(m0);
                    let fr = u.fx.view(0, u.t * row)?;
                    c.rms_to(&u.x, w.vec("ffn_norm.weight")?, &fr, u.t, d, eps)?;
                    if hp.moe(l) {
                        let mut o = self.moe_open(l, u, tap)?;
                        let work = o.host.take();
                        let host = work.is_some();
                        if let Some(k) = work {
                            give.send(k).map_err(|_| e("the host's experts panicked"))?;
                        }
                        open[i] = Some((l, o, host));
                    } else {
                        self.gated(w, ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"], f32::INFINITY, &fr, &u.y, u.t)?;
                        run!(c, add(u.x.fp(), u.y.fp(), (u.t * d) as i64))?;
                        leave(l, u)?;
                    }
                }
            }
            for (o, u) in open.iter_mut().zip(&units) {
                close(o, u)?;
            }
            Ok(())
        })?;
        c.arena.rewind(m0);
        if let (Some(f), Some(dr), Some(k)) = (&feat, &self.drafter, &mut s.draft) {
            dr.put(self, k, f, pos, t)?;
            c.arena.rewind(m0);
        }
        let t1 = Instant::now();
        let out = self.head(&x, t, n_out, tap)?;
        s.layers.iter_mut().for_each(|l| if let State::Kda(k) = l { k.si = 1 - k.si; });
        s.toks.extend_from_slice(toks);
        s.pos += t;
        s.last = Some(Last { pos, units: sizes, id });
        let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
        tm.steps += 1;
        tm.step_rows += t as u64;
        tm.step_s += t0.elapsed().as_secs_f64();
        tm.host_s += host_s;
        tm.head_s += t1.elapsed().as_secs_f64();
        Ok(out)
    }

    /// y = down . (min(silu(gate x), c) * clamp(up x, -c, c)): a dense layer's, or the shared expert's
    pub(crate) fn gated(&self, w: &Layer, n: [&str; 3], bound: f32, x: &DevBuf, y: &DevBuf, t: usize) -> Result<()> {
        let c = &self.card;
        let (gm, um, dm) = (w.mat(n[0])?, w.mat(n[1])?, w.mat(n[2])?);
        let a = c.act(x, t, gm.cols)?;
        let (gt, up) = (c.mm(gm, x, Some(&a), t)?, c.mm(um, x, Some(&a), t)?);
        run!(c, swiglu(gt.fp(), up.fp(), gt.fp(), (t * gm.rows) as i64, bound))?;
        c.mul(dm, &gt, None, y, t)
    }

    /// The recurrent half-layer on x [t][C] at the state's position. `undo`: where a pass that may be taken back leaves its rows (the state after
    /// it goes beside the one before, which stays)
    fn kda(&self, l: usize, x: &DevBuf, t: usize, st: &mut Kda, undo: Option<Kept>, tap: Tap) -> Result<DevBuf> {
        let (hp, c, b) = (&self.hp, &self.card, &self.layers[l]);
        let (h, d, kw, n) = (hp.n_head as i64, hp.kda_dim as i64, hp.kw(), t as i64);
        let out = c.arena.f32(t * hp.n_embd)?;
        let own;
        let room = match &undo {
            Some(u) => &u.room,
            None => {
                own = c.arena.f32(t * (7 * kw + hp.n_head))?;
                &own
            }
        };
        let part = |i: usize, k: usize| room.view(i * t * kw * 4, k * t * kw * 4);
        let (pj, qkv, gate) = (part(0, 3)?, part(3, 3)?, part(6, 1)?);
        let beta = room.view(7 * t * kw * 4, t * hp.n_head * 4)?;
        // one form of the activations serves every product of the layer
        let a = c.act(x, t, hp.n_embd)?;
        for (i, m) in ["attn_q.weight", "attn_k.weight", "attn_v.weight"].iter().enumerate() {
            c.mul(b.mat(m)?, x, Some(&a), &pj.view(i * t * kw * 4, t * kw * 4)?, t)?;
        }
        c.mul(b.mat("ssm_f_a.weight")?, x, Some(&a), &gate, t)?;
        c.mul(b.mat("ssm_beta.weight")?, x, Some(&a), &beta, t)?;
        // (the three convolutions' weights lie on end)
        run!(c, conv(pj.fp(), n, st.conv[st.ci].fp(), b.vec("ssm_conv1d_q.weight")?.fp(), qkv.fp(), st.conv[(st.ci + 1) % st.conv.len()].fp(), n, kw as i64, hp.kda_conv as i32))?;
        st.ci = (st.ci + 1) % st.conv.len();
        run!(c, l2_norm(qkv.fp(), 2 * n * h, d, hp.eps))?;
        run!(c, kda_gate(gate.fp(), b.vec("ssm_dt.bias")?.fp(), b.vec("ssm_a")?.fp(), beta.fp(), n, h, d, hp.kda_low))?;
        let o = c.arena.f32(t * kw)?;
        let at = |i: usize| qkv.fp().wrapping_add(i * t * kw);
        let (from, to) = match &undo {
            Some(u) => (&st.s[if u.second { 1 - st.si } else { st.si }], &st.s[1 - st.si]),
            None => (&st.s[st.si], &st.s[st.si]),
        };
        run!(c, kda_scan(at(0), at(1), at(2), gate.fp(), beta.fp(), from.fp(), to.fp(), o.fp(), n, h))?;
        let g2 = c.mm(b.mat("ssm_g_a.weight")?, x, Some(&a), t)?;
        run!(c, kda_out(o.fp(), g2.fp(), b.vec("ssm_norm.weight")?.fp(), o.fp(), n, h, d, hp.eps))?;
        c.mul(b.mat("attn_output.weight")?, &o, None, &out, t)?;
        tap(&format!("kda_out-{l}"), &out)?;
        Ok(out)
    }

    /// Per (row, head) y [t][H][n_out] = W[h] . x [t][H][n_in]
    pub(crate) fn heads(&self, m: &Mat, table: &DevBuf, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let (c, h) = (&self.card, self.hp.n_head);
        let (n_in, n_out) = (m.cols, m.rows / h);
        let y = c.arena.f32(t * h * n_out)?;
        let mark = c.arena.mark();
        if t > SMALL {
            let w = c.arena.bytes(m.rows * n_in * 2)?;
            run!(c, dequant_f16(m.ty, m.w.ptr(), (m.rows * n_in) as i64, w.ptr()))?;
            let xh = c.arena.bytes(t * h * n_in * 2)?;
            run!(c, to_half(x.fp(), xh.ptr(), (t * h * n_in) as i64))?;
            run!(c, heads(w.ptr(), xh.ptr(), y.fp(), t as i64, h as i64, n_out as i64, n_in as i64))?;
        } else {
            // SAFETY: a size, from two numbers.
            let xq = c.arena.bytes(unsafe { (c.k.q8_1_bytes)(n_in as i64, (t * h) as i64) })?;
            run!(c, quantize(x.fp(), (t * h) as i64, n_in as i64, xq.ptr()))?;
            run!(c, mv_ptrs(m.ty, table.ptr(), self.ident.ptr().cast(), xq.ptr(), y.fp(), n_in as i64, n_out as i64, (t * h) as i64))?;
        }
        // (the queue is in order: what takes these places next runs after the product)
        c.arena.rewind(mark);
        Ok(y)
    }

    /// The sparse attention half-layer on x [t][C] at positions pos ..: its rows into the cache, then each row over what the indexer picks of all
    /// before it
    fn csa(&self, l: usize, x: &DevBuf, t: usize, st: &Csa, pos: usize, tap: Tap) -> Result<DevBuf> {
        let (hp, c, b) = (&self.hp, &self.card, &self.layers[l]);
        let (h, n, base, halves) = (hp.n_head, t as i64, hp.rope_base, i32::from(hp.halves));
        let out = c.arena.f32(t * hp.n_embd)?;
        let a = c.act(x, t, hp.n_embd)?;
        let qa = c.mm(b.mat("attn_q_a.weight")?, x, Some(&a), t)?;
        let qr = c.rms(&qa, b.vec("attn_q_a_norm.weight")?, t, hp.q_lora, hp.eps)?;
        let kv = c.mm(b.mat("attn_kv_a_mqa.weight")?, x, Some(&a), t)?;
        let rows = st.rows.view(pos * self.row_bytes(), t * self.row_bytes())?;
        run!(c, cache_put(kv.fp(), b.vec("attn_kv_a_norm.weight")?.fp(), rows.ptr(), n, pos as i64, hp.eps, base, halves))?;
        let gate = c.mm(b.mat("attn_gate.weight")?, x, Some(&a), t)?;
        let qra = c.act(&qr, t, hp.q_lora)?;
        let sel = self.select(l, x, &a, &qr, &qra, t, st, pos, tap)?;
        let q = c.mm(b.mat("attn_q_b.weight")?, &qr, Some(&qra), t)?;
        let (kt, vt) = b.heads.as_ref().ok_or_else(|| e("no attention heads"))?;
        // per (row, head): k_b[h] . the query's plain part (packed: the heads' products take rows of 128)
        let qn = c.arena.f32(t * h * hp.nope)?;
        qn.copy_2d(0, hp.nope * 4, &q, 0, (hp.nope + hp.rot) * 4, hp.nope * 4, t * h)?;
        let kq = self.heads(b.mat("attn_k_b.weight")?, kt, &qn, t)?;
        let qt = c.arena.f32(t * h * (hp.kv_lora + hp.rot))?;
        run!(c, query(q.fp(), kq.fp(), qt.fp(), n, h as i64, pos as i64, base, halves))?;
        let u = c.arena.f32(t * h * hp.kv_lora)?;
        let scale = 1.0 / ((hp.nope + hp.rot) as f32).sqrt();
        let (sp, cp) = sel.as_ref().map_or((std::ptr::null(), std::ptr::null()), |(s, c)| (s.ptr().cast_const().cast(), c.ptr().cast_const().cast()));
        let k = (hp.idx_top / hp.idx_pool) as i64;
        // SAFETY: arithmetic only.
        match self.silo.filter(|s| t > SMALL && unsafe { (s.attend_supported)(n, h as i64) } != 0) {
            // SAFETY: the buffers are the sizes the plain kernel takes, alive until the stream is done.
            Some(s) => ffi::check(unsafe { (s.attend)(c.gpu.raw(), qt.fp(), st.rows.ptr(), u.fp(), n, h as i64, pos as i64, scale, sp, cp, k) }, "silo attend")?,
            None => run!(c, attend(qt.fp(), st.rows.ptr(), u.fp(), n, h as i64, pos as i64, scale, sp, cp, k))?,
        }
        let o = self.heads(b.mat("attn_v_b.weight")?, vt, &u, t)?;
        run!(c, head_gate(o.fp(), gate.fp(), n, h as i64, hp.v_dim as i64))?;
        c.mul(b.mat("attn_output.weight")?, &o, None, &out, t)?;
        tap(&format!("mla_out-{l}"), &out)?;
        Ok(out)
    }

    /// The indexer: the keys of the blocks these rows finish, then - once a row sees more than the best it may take - each row's best and how
    /// many (-1: all it sees)
    #[allow(clippy::too_many_arguments)]
    fn select(&self, l: usize, x: &DevBuf, xa: &DevBuf, qr: &DevBuf, qra: &DevBuf, t: usize, st: &Csa, pos: usize, tap: Tap) -> Result<Option<(DevBuf, DevBuf)>> {
        let (hp, c, b) = (&self.hp, &self.card, &self.layers[l]);
        let (d, h, n, k) = (hp.idx_dim, hp.idx_heads, t as i64, hp.idx_top / hp.idx_pool);
        let ik = c.mm(b.mat("indexer.attn_k.weight")?, x, Some(xa), t)?;
        let ig = c.mm(b.mat("indexer_compressor_gate.weight")?, x, Some(xa), t)?;
        run!(c, blocks(st.ring.fp(), ik.fp(), ig.fp(), b.vec("indexer_compressor_ape.weight")?.fp(), b.vec("indexer.k_norm.weight")?.fp(), b.vec("indexer.k_norm.bias")?.fp(), st.keys.fp(),
                       pos as i64, n, d as i64, hp.rot as i64, hp.ln_eps, hp.rope_base))?;
        let blocks = (pos + t) / 4;
        if blocks <= k {
            return Ok(None);
        }
        let iq = c.mm(b.mat("indexer.attn_q_b.weight")?, qr, Some(qra), t)?;
        run!(c, rope(iq.fp(), n, h as i64, d as i64, hp.rot as i64, pos as i64, hp.rope_base, 0))?;
        let w = c.mm(b.mat("indexer.proj.weight")?, x, Some(xa), t)?;
        let sel = c.arena.bytes(t * k * 4)?;
        // (at 64K tokens a chunk's scores for every block are 32 MB)
        let rows = ((32 << 20) / 4 / blocks).clamp(1, t);
        let score = c.arena.f32(rows * blocks)?;
        for r in (0..t).step_by(rows) {
            let m = rows.min(t - r) as i64;
            run!(c, idx_score(iq.fp().wrapping_add(r * h * d), w.fp().wrapping_add(r * h), st.keys.fp(), score.fp(), m, h as i64, d as i64, blocks as i64, blocks as i64, (pos + r) as i64))?;
            run!(c, topk(score.fp(), sel.view(r * k * 4, m as usize * k * 4)?.ptr().cast(), m, blocks as i64, blocks as i64, k as i64))?;
            if rows >= t {
                tap(&format!("indexer_score-{l}"), &score)?;
            }
        }
        let cnt: Vec<i32> = (0..t).map(|r| if (pos + r + 1) / 4 > k { k as i32 } else { -1 }).collect();
        Ok(Some((sel, c.up(&cnt)?)))
    }
}
