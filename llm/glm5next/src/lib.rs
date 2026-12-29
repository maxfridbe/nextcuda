//! GLM-5.3-Flash (`glm5-next`) on one card and the host (docs/ports/glm5next.md): recurrent (KDA) and latent-attention (MLA)
//! layers between hyper-connections on the card; the routed experts all in page-locked RAM (`store`), the most used also in
//! VRAM. A step's experts are multiplied where they are: those in VRAM by the card, the others by the CPU (`cpu`) at the same
//! time. A prompt brings each expert to the card once a layer for all its rows.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::{DevBuf, Gpu, HostBuf};
use nextcuda_gguf::{GType, Gguf, Value};

mod card;
pub mod cpu;
pub mod dense;
pub mod echo;
pub mod engine;
mod ffi;
mod line;
pub mod model;
mod moe;
pub mod mtp;
pub mod store;

use card::{run, Card, Form, Mat, SMALL};
use model::{Model, Role};
use store::Store;

pub use engine::kind;
pub use nextcuda_core::Error;
pub type ModelResult<T> = std::result::Result<T, Error>;
use nextcuda_core::Result;

fn e(s: impl Into<String>) -> Error {
    Error(s.into())
}

/// Rows of a prompt a layer's attention half takes at a time
const CHUNK: usize = 512;
/// Rows a verify pass takes at most: the indexer's ring of 8 positions must still hold the unfinished pool (up to 3) after
/// the rows that were not kept
pub const VERIFY: usize = 6;
/// Bytes of work memory that passes of so few rows take (more is got when it must be)
const DECODE_WORK: usize = 64 << 20;

#[derive(Clone, Debug)]
pub struct Options {
    /// rows of a prompt each layer goes over before the next
    pub group: usize,
    /// VRAM kept free beside everything the engine has, bytes
    pub reserve: u64,
    /// RAM to stay free beside the experts, bytes
    pub keep_free: u64,
    /// VRAM for experts at most
    pub expert_bytes: Option<usize>,
    pub threads: usize,
    pub pinned: bool,
    /// with the MTP block
    pub draft: bool,
    pub profile: Option<std::path::PathBuf>,
    /// the sessions the caches are planned for: positions, sessions
    pub ctx: usize,
    pub sessions: usize,
    /// of a prompt's experts, how many the CPU takes while the others cross PCIe: 1 as many as should take as long, 0 none
    pub cpu_share: f32,
    /// missing experts of a step that cross to the card at most, and what one costs in experts of the CPU's
    pub cross: usize,
    pub cross_cost: f32,
    /// copies a layer starts for the next on its router's guess
    pub ahead: usize,
    /// experts the idle cores read into their caches for the next layer, on the same guess
    pub warm: usize,
    /// the work memory holds experts while there is no prompt to read
    pub lend: bool,
    /// `cross_cost` in such a pass, where the next row waits for the copy too
    pub line_cost: f32,
    /// the rows of a verify pass one behind the other (line.rs), not side by side
    pub line: bool,
    /// such a pass of more rows as this many units of neighbouring rows, each side by side within itself (0: one a row)
    pub units: usize,
    /// the dense matrices' types on the card (`dense::Spec`; empty: as the file has them)
    pub dense: String,
    /// the decode products of Q8_0 and Q4_K matrices through glm's own kernels (`Card::mv`): the same bits, fewer loads
    pub mv: bool,
    /// in a verify pass one behind the other, the dense layers before the first of experts once for all its rows (line.rs)
    pub line_dense: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options { group: 8192, reserve: 300 << 20, keep_free: 12 << 30, expert_bytes: None, threads: 0, pinned: true, draft: true, profile: None, ctx: 8192, sessions: 1, cpu_share: 1.0, cross: 1, cross_cost: 3.0, ahead: 0, warm: 2, line: true, units: 2, line_cost: 5.0, lend: true, dense: String::new(), mv: false, line_dense: false }
    }
}

/// A block's weights on the card
struct Block {
    mats: HashMap<Role, Mat>,
    vecs: HashMap<Role, DevBuf>,
    /// MLA: the addresses of each (row, head)'s k_b and v_b
    heads: Option<(DevBuf, DevBuf)>,
    /// KDA: the three convolutions' weights on end
    conv: Option<DevBuf>,
}

impl Block {
    fn mat(&self, r: Role) -> Result<&Mat> {
        self.mats.get(&r).ok_or_else(|| e(format!("{r:?} is not loaded")))
    }
    fn vec(&self, r: Role) -> Result<&DevBuf> {
        self.vecs.get(&r).ok_or_else(|| e(format!("{r:?} is not loaded")))
    }
}

/// The indexer's state: the last 8 positions' keys and gates, the pooled keys
pub(crate) struct Idx {
    ring: DevBuf,
    pooled: DevBuf,
}

pub(crate) struct Latent {
    rows: DevBuf,
    idx: Idx,
}

/// A recurrent layer's state twice: a pass reads one and writes the other, so that its rows can be taken back
struct Kda {
    s: [DevBuf; 2],
    conv: [DevBuf; 2],
    si: usize,
    ci: usize,
}

enum State {
    Kda(Kda),
    Mla(Latent),
}

/// A conversation's state
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    layers: Vec<State>,
    pub(crate) mtp: Option<mtp::Pending>,
    /// the last pass: its first position, its rows, and its number, when its rows can be taken back
    last: Option<(usize, usize, u64)>,
    /// a pass that failed half way left the state between two positions
    broken: bool,
}

/// What a short pass leaves of each recurrent layer, to go over the kept rows again: proj [3][t][D] | q, k, v [t][D] each |
/// decay [t][D] | beta [t][H]
struct Undo {
    of: u64,
    rows: Vec<Option<DevBuf>>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub passes: u64,
    pub rows: u64,
    /// waiting for the card before a layer's routing, the CPU's products, all of a pass, reading the head
    pub wait: f64,
    pub cpu: f64,
    /// of `cpu`: the products alone
    pub mult: f64,
    /// of `wait`: until everything up to the router was launched
    pub launch: f64,
    /// experts copied on a guess, and those of them the next layer asked for
    pub early: u64,
    pub early_used: u64,
    pub pass: f64,
    pub head: f64,
    pub draft: f64,
    pub hot: u64,
    pub cold: u64,
    /// missing experts that crossed and stayed
    pub crossed: u64,
    /// experts brought to the card by prompts
    pub brought: u64,
    /// prompts: the routed experts' part, the CPU's share of them meanwhile and how many it took
    pub read_experts: f64,
    pub read_cpu: f64,
    pub read_cpu_n: u64,
    /// steps that verified the context's echoes, the echoes and how many were kept
    pub echo_steps: u64,
    pub echo_drafts: u64,
    pub echo_right: u64,
}

pub struct Glm<'g> {
    pub g: model::Geometry,
    file: &'g Gguf,
    /// all of the work memory; a pass has its first part, as far as it needs, the rest holds experts then
    work: Option<DevBuf>,
    embd: nextcuda_gguf::Tensor,
    card: Card,
    blocks: Vec<Block>,
    out_norm: DevBuf,
    output: Mat,
    /// 0, 1, 2 ...: the activation row of each (row, head)
    ident: DevBuf,
    /// (before the store: its workers end before the experts they read go)
    pool: cpu::Pool,
    lead: cpu::Lead,
    pub store: Store,
    back: Mutex<HostBuf>,
    undo: Mutex<Undo>,
    stage: Mutex<moe::Stage>,
    /// a prompt pass's rows for the CPU and its sums of them
    wide: Mutex<Option<HostBuf>>,
    serial: AtomicU64,
    pub opt: Options,
    pub has_mtp: bool,
    /// the tokens that end a turn or a text (the file's eos, eot, eom): no draft goes past one
    pub(crate) ends: Vec<u32>,
    pub load_s: f64,
    pub load_bytes: u64,
    pub times: Mutex<Times>,
    /// the taps get the routers' choices too
    pub listen: std::sync::atomic::AtomicBool,
}

/// Which matrices are products' (the others are vectors, held as floats)
fn matrix(r: Role) -> bool {
    use Role::*;
    matches!(r, HcAttnFn | HcFfnFn | KdaQ | KdaK | KdaV | KdaFA | KdaFB | KdaBeta | KdaGA | KdaGB | KdaOut | MlaQA | MlaQB | MlaKvA | MlaKB | MlaVB | MlaOut | IdxQB | IdxK
        | IdxProj | IdxPoolApe | IdxPoolGate | FfnGate | FfnUp | FfnDown | Router | ShGate | ShUp | ShDown | MtpEhProj | Output)
}

fn plain(t: GType) -> bool {
    matches!(t.code(), 0 | 1 | 30)
}

impl<'g> Glm<'g> {
    fn floats(c: &Card, m: &Model, l: u64, r: Role, to: &DevBuf) -> Result<()> {
        let t = m.tensor(l, r).ok_or_else(|| e(format!("block {l}: {r:?} is missing")))?;
        let raw = DevBuf::new(&c.gpu, t.bytes as usize)?;
        raw.write(0, &m.file.read(t).map_err(|x| e(x.to_string()))?)?;
        to.bounds(0, t.elements() as usize * 4)?;
        run!(c, dequant_f32(t.ty.code() as i32, raw.ptr(), t.elements() as i64, to.fp()))
    }

    fn matrix(c: &Card, m: &Model, l: u64, r: Role) -> Result<Mat> {
        let t = m.tensor(l, r).ok_or_else(|| e(format!("block {l}: {r:?} is missing")))?;
        let cols = *t.shape.last().unwrap_or(&1) as usize;
        let n = t.elements() as usize;
        let (w, form) = if !plain(t.ty) {
            let w = DevBuf::new(&c.gpu, t.bytes as usize)?;
            w.write(0, &m.file.read(t).map_err(|x| e(x.to_string()))?)?;
            match c.dense.of(t) {
                Some(ty) => {
                    let to = DevBuf::new(&c.gpu, ty.bytes(t.elements()).ok_or_else(|| e("a type without a size"))? as usize)?;
                    run!(c, requant(t.ty.code() as i32, w.ptr(), std::ptr::null(), (n / cols) as i64, cols as i64, ty.code() as i32, to.ptr()))?;
                    c.gpu.sync()?;
                    (to, Form::Blocks(ty.code() as i32))
                }
                None => (w, Form::Blocks(t.ty.code() as i32)),
            }
        } else {
            let f = DevBuf::f32(&c.gpu, n)?;
            Glm::floats(c, m, l, r, &f)?;
            if r == Role::Router {
                (f, Form::Float)
            } else {
                let h = DevBuf::new(&c.gpu, n * 2)?;
                run!(c, to_half(f.fp(), h.ptr(), n as i64))?;
                (h, Form::Half)
            }
        };
        Ok(Mat { w, form, rows: n / cols, cols })
    }

    fn block(c: &Card, m: &Model, l: u64) -> Result<Block> {
        let g = &m.g;
        let (mut mats, mut vecs) = (HashMap::new(), HashMap::new());
        for r in m.roles(l) {
            if matches!(r, Role::ExpGate | Role::ExpUp | Role::ExpDown | Role::KdaQConv | Role::KdaKConv | Role::KdaVConv | Role::RouterBias) {
                continue;
            }
            if matrix(r) {
                mats.insert(r, Glm::matrix(c, m, l, r)?);
                continue;
            }
            let t = m.tensor(l, r).ok_or_else(|| e(format!("block {l}: {r:?} is missing")))?;
            let v = DevBuf::f32(&c.gpu, t.elements() as usize)?;
            Glm::floats(c, m, l, r, &v)?;
            if r == Role::KdaA {
                let a: Vec<f32> = v.to_f32()?.into_iter().map(|x| m.scheme.a_form().to_a(x)).collect();
                v.write(0, card::bytes(&a))?;
            }
            vecs.insert(r, v);
        }
        let conv = if mats.contains_key(&Role::KdaQ) {
            let n = (g.kda_heads * g.kda_dim * g.kda_conv) as usize;
            let w = DevBuf::f32(&c.gpu, 3 * n)?;
            for (i, r) in [Role::KdaQConv, Role::KdaKConv, Role::KdaVConv].into_iter().enumerate() {
                Glm::floats(c, m, l, r, &w.view(i * n * 4, n * 4)?)?;
            }
            Some(w)
        } else {
            None
        };
        let heads = match (mats.get(&Role::MlaKB), mats.get(&Role::MlaVB)) {
            (Some(k), Some(v)) => {
                let table = |m: &Mat| -> Result<DevBuf> {
                    let Form::Blocks(_) = m.form else { return Err(e("k_b and v_b must be of a block type")) };
                    let (h, one) = (g.n_head as usize, m.w.len / g.n_head as usize);
                    let at: Vec<u64> = (0..SMALL * h).map(|i| m.w.ptr() as u64 + (i % h * one) as u64).collect();
                    let b = DevBuf::new(&c.gpu, at.len() * 8)?;
                    b.write(0, card::bytes(&at))?;
                    Ok(b)
                };
                Some((table(k)?, table(v)?))
            }
            _ => None,
        };
        Ok(Block { mats, vecs, heads, conv })
    }

    pub fn load(file: &'g Gguf, gpu: &Arc<Gpu>, opt: &Options, log: &mut dyn FnMut(String)) -> Result<Glm<'g>> {
        let t0 = Instant::now();
        let m = Model::open(file)?;
        let bad = m.check();
        // (a file's leftovers do no harm)
        if let Some(x) = bad.iter().find(|x| !x.contains("not a role")) {
            return Err(e(format!("{} problems with this file, the first: {x}", bad.len())));
        }
        let g = m.g.clone();
        if (g.kda_heads, g.kda_dim, g.kda_conv, g.hc, g.kv_lora, g.idx_pool) != (64, 128, 4, 4, 512, 4) {
            return Err(e("this file's geometry is not the one the kernels are written for"));
        }
        let mut opt = opt.clone();
        opt.group = opt.group.clamp(CHUNK, 16384);
        let has_mtp = opt.draft && g.n_mtp > 0;
        let ends = ["eos", "eot", "eom"].iter().filter_map(|k| file.meta(&format!("tokenizer.ggml.{k}_token_id")).and_then(Value::as_u64)).map(|v| v as u32).collect();
        let blocks = g.n_layer + has_mtp as u64;
        // the RAM first: it is what is refused most often
        let mut store = Store::load(&m, gpu, blocks, opt.keep_free, opt.pinned)?;
        let ram: u64 = store.layers.iter().flatten().map(|x| (x.at.2 * store.experts) as u64).sum();
        log(format!("glm5next: {:.1} GiB of experts in RAM after {:.1} s", ram as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64()));
        if let Some(p) = opt.profile.as_ref().filter(|p| p.exists()) {
            if let Err(x) = store.read_profile(p) {
                log(format!("glm5next: {x}"));
            }
        }
        let d = g.n_embd as usize;
        let t = opt.group;
        let mut card = Card::new(gpu, g.work(t))?;
        card.dense = dense::Spec::parse(&opt.dense).map_err(e)?;
        card.mv.store(opt.mv, std::sync::atomic::Ordering::Relaxed);
        let mut bl = Vec::new();
        for l in 0..blocks {
            bl.push(Glm::block(&card, &m, l)?);
        }
        let out_norm = DevBuf::f32(gpu, d)?;
        Glm::floats(&card, &m, 0, Role::OutputNorm, &out_norm)?;
        let output = Glm::matrix(&card, &m, 0, Role::Output)?;
        let n = SMALL * g.n_head as usize;
        let ident = DevBuf::new(gpu, n * 4)?;
        ident.write(0, card::bytes(&(0..n as i32).collect::<Vec<_>>()))?;
        let kw = (g.kda_heads * g.kda_dim) as usize;
        let undo = (0..g.n_layer).map(|l| if g.is_mla(l) { Ok(None) } else { DevBuf::f32(gpu, VERIFY * (7 * kw + g.kda_heads as usize)).map(Some) }).collect::<Result<Vec<_>>>()?;
        let stage = moe::Stage::new(gpu, store.room())?;
        let wide = if opt.cpu_share > 0.0 { Some(HostBuf::new(gpu, 2 * opt.group * d * 4)?) } else { None };
        let embd = m.tensor(0, Role::TokenEmbd).ok_or_else(|| e("token_embd is missing"))?.clone();
        let back = HostBuf::new(gpu, (SMALL * (2 * d + 2 * g.n_expert as usize) + g.n_vocab as usize * SMALL) * 4)?;
        let biases = (0..blocks).map(|l| match m.tensor(l, Role::RouterBias) {
            None => Ok(Vec::new()),
            Some(t) => {
                let v = DevBuf::f32(gpu, t.elements() as usize)?;
                Glm::floats(&card, &m, l, Role::RouterBias, &v)?;
                v.to_f32()
            }
        }).collect::<Result<Vec<_>>>()?;
        gpu.sync()?;
        let threads = if opt.threads > 0 { opt.threads } else { physical_cores() };
        let mut s = Glm { g, file, work: None, embd, card, blocks: bl, out_norm, output, ident, store, pool: cpu::Pool::new(threads), lead: cpu::Lead::new(), back: Mutex::new(back), undo: Mutex::new(Undo { of: 0, rows: undo }),
                          stage: Mutex::new(stage), wide: Mutex::new(wide), serial: AtomicU64::new(1), opt, has_mtp, ends, load_s: 0.0, load_bytes: 0, times: Mutex::new(Times::default()), listen: false.into() };
        s.stage.get_mut().unwrap_or_else(|x| x.into_inner()).bias = biases;
        let free = gpu.memory()?.1.unwrap_or(0);
        let state = s.session_bytes(s.opt.ctx) * s.opt.sessions.max(1) as u64;
        let hot = free.saturating_sub(s.opt.reserve + state) as usize;
        let hot = s.store.warm(gpu, hot.min(s.opt.expert_bytes.unwrap_or(usize::MAX)))?;
        let lent = if s.opt.lend && hot > 0 {
            let all = s.card.arena.swap(DevBuf::new(gpu, 256)?);
            let n = s.store.more(all.view(DECODE_WORK, all.len - DECODE_WORK)?);
            drop(s.card.arena.swap(all.view(0, all.len)?));
            s.work = Some(all);
            n
        } else {
            0
        };
        s.load_bytes = file.total_bytes();
        s.load_s = t0.elapsed().as_secs_f64();
        log(format!("glm5next: loaded in {:.1} s; {hot} of {} experts also in VRAM ({lent} more while it answers), {:.2} GiB a session of {}, {} CPU threads ({})", s.load_s, s.store.experts * s.store.layers.iter().flatten().count(),
                    s.session_bytes(s.opt.ctx) as f64 / (1u64 << 30) as f64, s.opt.ctx, threads, cpu::path()));
        Ok(s)
    }

    fn listening(&self) -> bool {
        self.listen.load(Relaxed)
    }

    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.card.gpu
    }

    fn kw(&self) -> usize {
        (self.g.kda_heads * self.g.kda_dim) as usize
    }

    fn latent_bytes(&self, ctx: usize) -> usize {
        ctx * 544
    }

    pub fn session_bytes(&self, ctx: usize) -> u64 {
        let g = &self.g;
        let mla = g.mla.iter().filter(|m| **m).count();
        let kda = g.mla.len() - mla;
        let d = g.idx_dim as usize;
        let lat = self.latent_bytes(ctx) + 16 * d * 4 + (ctx / 4 + 1) * d * 4;
        let mut b = kda * 2 * (self.kw() * g.kda_dim as usize * 4 + 9 * self.kw() * 4) + mla * lat;
        if self.has_mtp {
            b += lat + (self.opt.group + 1) * g.n_embd as usize * 4;
        }
        b as u64
    }

    fn latent(&self, ctx: usize) -> Result<Latent> {
        let (gpu, d) = (self.gpu(), self.g.idx_dim as usize);
        Ok(Latent { rows: DevBuf::new(gpu, self.latent_bytes(ctx))?, idx: Idx { ring: DevBuf::f32(gpu, 16 * d)?, pooled: DevBuf::f32(gpu, (ctx / 4 + 1) * d)? } })
    }

    pub fn session(&self, ctx: usize) -> Result<Session> {
        let (gpu, kw, kd) = (self.gpu(), self.kw(), self.g.kda_dim as usize);
        let layers = (0..self.g.n_layer).map(|l| {
            if self.g.is_mla(l) {
                return Ok(State::Mla(self.latent(ctx)?));
            }
            let two = |n: usize| -> Result<[DevBuf; 2]> { Ok([DevBuf::f32(gpu, n)?, DevBuf::f32(gpu, n)?]) };
            Ok(State::Kda(Kda { s: two(kw * kd)?, conv: two(9 * kw)?, si: 0, ci: 0 }))
        }).collect::<Result<Vec<_>>>()?;
        let mtp = if self.has_mtp { Some(mtp::Pending::new(self, ctx)?) } else { None };
        let mut s = Session { pos: 0, max_ctx: ctx, layers, mtp, last: None, broken: false };
        self.reset(&mut s)?;
        Ok(s)
    }

    pub fn reset(&self, s: &mut Session) -> Result<()> {
        for l in &mut s.layers {
            if let State::Kda(k) = l {
                k.s[k.si].fill(0)?;
                k.conv[k.ci].fill(0)?;
            }
        }
        if let Some(m) = &mut s.mtp {
            m.clear();
        }
        (s.pos, s.last, s.broken) = (0, None, false);
        Ok(())
    }

    /// The token rows [t][n_embd] as floats
    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let d = self.g.n_embd as usize;
        let rb = self.embd.bytes as usize / self.g.n_vocab as usize;
        let mut b = vec![0u8; tokens.len() * rb];
        for (tok, r) in tokens.iter().zip(b.chunks_exact_mut(rb)) {
            if *tok as u64 >= self.g.n_vocab {
                return Err(e(format!("token {tok} is outside the vocabulary of {}", self.g.n_vocab)));
            }
            self.file.read_into(&self.embd, *tok as u64 * rb as u64, r).map_err(|x| e(x.to_string()))?;
        }
        let y = self.card.arena.f32(tokens.len() * d)?;
        let raw = self.card.up(&b)?;
        run!(self.card, dequant_f32(self.embd.ty.code() as i32, raw.ptr(), (tokens.len() * d) as i64, y.fp()))?;
        Ok(y)
    }

    /// The recurrent half-layer on x [t][n_embd] at the state's position. `undo`: where a short pass leaves what it can be taken back with, its
    /// rows and the first of these among them (rows after the first one go on from the state the one before has left)
    fn kda(&self, l: usize, x: &DevBuf, t: usize, st: &Kda, whole: bool, undo: Option<(&DevBuf, usize, usize)>, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let (g, c, b) = (&self.g, &self.card, &self.blocks[l]);
        let (h, d, kw, n) = (g.kda_heads as i64, g.kda_dim as i64, self.kw(), t as i64);
        let own;
        let (room, all, r0) = match undo {
            Some(u) => u,
            None => {
                own = c.arena.f32(t * (7 * kw + h as usize))?;
                (&own, t, 0)
            }
        };
        let (a0, later) = (all as i64, r0 > 0);
        // row r0 of matrix i, and as far behind it as rows of `k` matrices reach
        let part = |i: usize, k: usize| room.view((i * all + r0) * kw * 4, ((k - 1) * all + t) * kw * 4);
        let (pj, qkv, gate) = (part(0, 3)?, part(3, 3)?, part(6, 1)?);
        let beta = room.view((7 * all * kw + r0 * h as usize) * 4, t * h as usize * 4)?;
        // one form of the activations serves every product of the same kind
        let a = c.act(b.mat(Role::KdaQ)?.form, x, t, g.n_embd as usize)?;
        for (i, r) in [Role::KdaQ, Role::KdaK, Role::KdaV].into_iter().enumerate() {
            c.mul(b.mat(r)?, x, &a, &pj.view(i * all * kw * 4, t * kw * 4)?, t)?;
        }
        let take = |r: Role, y: &DevBuf| c.mul(b.mat(r)?, x, &a, y, t);
        let (fa, ga) = (c.arena.f32(t * g.kda_rank as usize)?, c.arena.f32(t * g.kda_rank as usize)?);
        take(Role::KdaFA, &fa)?;
        take(Role::KdaGA, &ga)?;
        take(Role::KdaBeta, &beta)?;
        c.section("kda: products in")?;
        let w = b.conv.as_ref().ok_or_else(|| e("no convolutions"))?;
        let from = if later { &st.conv[1 - st.ci] } else { &st.conv[st.ci] };
        run!(c, conv(pj.fp(), a0, from.fp(), w.fp(), qkv.fp(), st.conv[1 - st.ci].fp(), n, kw as i64, g.kda_conv as i32))?;
        tap(&format!("kda_q_conv-{l}"), &qkv.view(0, t * kw * 4)?)?;
        if all == t {
            run!(c, l2_norm(qkv.fp(), 2 * n * h, d, 1e-6))?;
        } else {
            for i in 0..2 {
                run!(c, l2_norm(qkv.fp().wrapping_add(i * all * kw), n * h, d, 1e-6))?;
            }
        }
        let m = b.mat(Role::KdaFB)?;
        c.mul(m, &fa, &c.act(m.form, &fa, t, m.cols)?, &gate, t)?;
        run!(c, kda_gate(gate.fp(), b.vec(Role::KdaDtBias)?.fp(), b.vec(Role::KdaA)?.fp(), beta.fp(), n, h, d, g.kda_gate_low as f32))?;
        tap(&format!("kda_beta-{l}"), &beta)?;
        c.section("kda: convolutions, gates")?;
        let o = c.arena.f32(t * kw)?;
        let at = |i: usize| qkv.fp().wrapping_add(i * all * kw);
        let to = if whole { &st.s[st.si] } else { &st.s[1 - st.si] };
        let from = if later { to } else { &st.s[st.si] };
        run!(c, kda_scan(at(0), at(1), at(2), gate.fp(), beta.fp(), from.fp(), to.fp(), o.fp(), n, h))?;
        tap(&format!("kda_scan_out-{l}"), &o)?;
        c.section("kda: scan")?;
        let g2 = c.mm(b.mat(Role::KdaGB)?, &ga, t)?;
        let y = c.arena.f32(t * kw)?;
        run!(c, kda_out(o.fp(), g2.fp(), b.vec(Role::KdaONorm)?.fp(), y.fp(), n, h, d, g.rms_eps as f32))?;
        let out = c.mm(b.mat(Role::KdaOut)?, &y, t)?;
        tap(&format!("kda_out-{l}"), &out)?;
        c.section("kda: products out")?;
        Ok(out)
    }

    /// The latent attention half-layer on x [t][n_embd] at positions pos ..: its rows into the cache, then each row over all
    /// before it, or over what the indexer picks
    pub(crate) fn mla(&self, l: usize, x: &DevBuf, t: usize, st: &Latent, pos: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let (g, c, b) = (&self.g, &self.card, &self.blocks[l]);
        let (h, hd, lat, ql, n, d) = (g.n_head as usize, g.head_dim as usize, g.kv_lora as usize, g.q_lora as usize, t as i64, g.n_embd as usize);
        let eps = g.rms_eps as f32;
        let u = c.arena.f32(t * h * lat)?;
        let m0 = c.arena.mark();
        let mq = b.mat(Role::MlaQA)?;
        let a = c.act(mq.form, x, t, d)?;
        let (qa, kv) = (c.arena.f32(t * ql)?, c.arena.f32(t * lat)?);
        c.mul(mq, x, &a, &qa, t)?;
        c.mul(b.mat(Role::MlaKvA)?, x, &a, &kv, t)?;
        let qr = c.rms(&qa, b.vec(Role::MlaQANorm)?, t, ql, eps)?;
        tap(&format!("q_resid-{l}"), &qr)?;
        let q = c.mm(b.mat(Role::MlaQB)?, &qr, t)?;
        let z = c.rms(&kv, b.vec(Role::MlaKvANorm)?, t, lat, eps)?;
        tap(&format!("kv_cmpr-{l}"), &z)?;
        st.rows.bounds(pos * 544, t * 544)?;
        run!(c, latent_put(z.fp(), st.rows.view(pos * 544, t * 544)?.ptr(), n))?;
        // per (row, head): q~ = k_b[h] . q
        let (kt, vt) = b.heads.as_ref().ok_or_else(|| e("no attention heads"))?;
        let heads = |m: &Mat, table: &DevBuf, x: &DevBuf, n_in: usize, n_out: usize| -> Result<DevBuf> {
            let Form::Blocks(ty) = m.form else { return Err(e("k_b and v_b must be of a block type")) };
            let y = c.arena.f32(t * h * n_out)?;
            if t > SMALL {
                let mark = c.arena.mark();
                let w = c.arena.bytes(h * n_out * n_in * 2)?;
                run!(c, dequant_f16(ty, m.w.ptr(), (h * n_out * n_in) as i64, w.ptr()))?;
                let xh = c.arena.bytes(t * h * n_in * 2)?;
                run!(c, to_half(x.fp(), xh.ptr(), (t * h * n_in) as i64))?;
                run!(c, heads(w.ptr(), xh.ptr(), y.fp(), n, h as i64, n_out as i64, n_in as i64))?;
                // (the queue is in order: what takes this place next runs after the product)
                c.arena.rewind(mark);
                return Ok(y);
            }
            let xq = c.quantized(x, t * h, n_in)?;
            if c.mv.load(std::sync::atomic::Ordering::Relaxed) {
                run!(c, mv_ptrs(ty, table.ptr(), self.ident.ptr().cast(), xq.ptr(), y.fp(), n_in as i64, n_out as i64, (t * h) as i64))?;
            } else {
                run!(c, mmvq_ptrs(ty, table.ptr(), self.ident.ptr().cast(), xq.ptr(), y.fp(), n_in as i64, n_out as i64, (t * h) as i64))?;
            }
            Ok(y)
        };
        let qt = heads(b.mat(Role::MlaKB)?, kt, &q, hd, lat)?;
        let k = (g.idx_top_k / g.idx_pool) as usize;
        c.section("mla: products in")?;
        let sel = self.select(l, x, &qr, t, &st.idx, pos, k, tap)?;
        c.section("mla: indexer")?;
        let (sp, cp) = sel.as_ref().map_or((std::ptr::null(), std::ptr::null()), |(s, c)| (s.ptr().cast_const().cast(), c.ptr().cast_const().cast()));
        let scale = 1.0 / (hd as f32).sqrt();
        if t > SMALL {
            run!(c, attend_many(qt.fp(), st.rows.ptr(), u.fp(), n, h as i64, pos as i64, scale, sp, cp, k as i64))?;
        } else {
            run!(c, attend(qt.fp(), st.rows.ptr(), u.fp(), n, h as i64, pos as i64, scale, sp, cp, k as i64))?;
        }
        // (the queue is in order: what takes the places of all but u next runs after the attention)
        c.arena.rewind(m0);
        c.section("mla: attention")?;
        let o = heads(b.mat(Role::MlaVB)?, vt, &u, lat, hd)?;
        tap(&format!("kqv_out-{l}"), &o)?;
        let out = c.mm(b.mat(Role::MlaOut)?, &o, t)?;
        tap(&format!("attn_out-{l}"), &out)?;
        c.section("mla: products out")?;
        Ok(out)
    }

    /// The indexer: the pools these rows finish, then - once a row sees more than `k` - each row's best `k` and how many
    /// (-1: all it sees)
    #[allow(clippy::too_many_arguments)]
    fn select(&self, l: usize, x: &DevBuf, qr: &DevBuf, t: usize, st: &Idx, pos: usize, k: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Option<(DevBuf, DevBuf)>> {
        let (g, c, b) = (&self.g, &self.card, &self.blocks[l]);
        let (d, h, n) = (g.idx_dim as usize, g.idx_heads as usize, t as i64);
        let raw = c.mm(b.mat(Role::IdxK)?, x, t)?;
        let ik = c.arena.f32(t * d)?;
        run!(c, layer_norm(raw.fp(), b.vec(Role::IdxKNorm)?.fp(), b.vec(Role::IdxKNormBias)?.fp(), ik.fp(), n, d as i64, g.ln_eps as f32))?;
        let ig = c.mm(b.mat(Role::IdxPoolGate)?, x, t)?;
        run!(c, idx_pool(st.ring.fp(), ik.fp(), ig.fp(), b.mat(Role::IdxPoolApe)?.w.ptr(), st.pooled.fp(), pos as i64, n, d as i64))?;
        let pools = (pos + t) / 4;
        if pools <= k {
            return Ok(None);
        }
        let iq = c.mm(b.mat(Role::IdxQB)?, qr, t)?;
        let w = c.mm(b.mat(Role::IdxProj)?, x, t)?;
        let sel = c.arena.bytes(t * k * 4)?;
        // (at 64K tokens a chunk's scores for every pool are 32 MB)
        let rows = ((32 << 20) / 4 / pools).clamp(1, t);
        let score = c.arena.f32(rows * pools)?;
        for r in (0..t).step_by(rows) {
            let m = rows.min(t - r) as i64;
            run!(c, idx_score(iq.fp().wrapping_add(r * h * d), w.fp().wrapping_add(r * h), st.pooled.fp(), score.fp(), m, h as i64, d as i64, pools as i64, pools as i64, (pos + r) as i64))?;
            run!(c, topk(score.fp(), sel.view(r * k * 4, m as usize * k * 4)?.ptr().cast(), m, pools as i64, pools as i64, k as i64))?;
            if rows >= t {
                tap(&format!("indexer_score-{l}"), &score)?;
            }
        }
        let cnt: Vec<i32> = (0..t).map(|r| if (pos + r + 1) / 4 > k { k as i32 } else { -1 }).collect();
        Ok(Some((sel, c.up(&cnt)?)))
    }

    /// The session's next `tokens` (at most a group): the logits of the last `n_out`
    pub fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() || tokens.len() > self.opt.group || n_out > tokens.len() {
            return Err(e(format!("a pass of {} rows with {n_out} outputs; it takes 1 to {}", tokens.len(), self.opt.group)));
        }
        if s.pos + tokens.len() > s.max_ctx {
            return Err(e(format!("the context is full ({} of {})", s.pos + tokens.len(), s.max_ctx)));
        }
        if s.broken {
            return Err(e("a pass of this session failed half way: it must be reset"));
        }
        // the rows the draft block has not read yet: the token after them is known now
        if s.mtp.as_ref().is_some_and(|m| m.waiting()) {
            self.mtp_catch_up(s, tokens[0])?;
        }
        s.broken = true;
        let lined = self.opt.line && tokens.len() > 1 && tokens.len() <= VERIFY && !self.listening();
        let r = if lined { self.line(s, tokens, n_out) } else { self.layers(s, tokens, n_out, tap) };
        s.broken = r.is_err();
        r
    }

    fn layers(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Vec<Vec<f32>>> {
        let (g, c) = (&self.g, &self.card);
        let (t, d, pos, t0) = (tokens.len(), g.n_embd as usize, s.pos, Instant::now());
        let small = t <= VERIFY;
        let (eps, he, it) = (g.rms_eps as f32, g.hc_eps as f32, g.hc_iters as i32);
        self.begin(t)?;
        self.store.tick(t);
        let row = d * 4;
        let streams = [c.arena.f32(t * 4 * d)?, c.arena.f32(t * 4 * d)?];
        // the routed half's rows and their scores lie together: one copy brings both to the host
        let ne = g.n_expert as usize;
        let normed = c.arena.f32(t * (d + 2 * ne))?;
        let (post, comb, part) = (c.arena.f32(t * 4)?, c.arena.f32(t * 16)?, c.arena.f32(t * 800)?);
        let m0 = c.arena.mark();
        let x0 = self.embed(tokens)?;
        for i in 0..4 {
            streams[0].copy_2d(i * row, 4 * row, &x0, 0, row, row, t)?;
        }
        let mut undo = self.undo.lock().unwrap_or_else(|x| x.into_inner());
        let id = self.serial.fetch_add(1, Relaxed);
        undo.of = if small { id } else { 0 };
        let pre = |b: &Block, f: Role, sc: Role, ba: Role, nw: Role, x: &DevBuf, r: usize, n: usize| -> Result<()> {
            run!(c, hc_pre(x.view(r * 4 * row, n * 4 * row)?.fp(), b.mat(f)?.w.ptr(), b.vec(sc)?.fp(), b.vec(ba)?.fp(), b.vec(nw)?.fp(), normed.view(r * row, n * row)?.fp(),
                           post.view(r * 16, n * 16)?.fp(), comb.view(r * 64, n * 64)?.fp(), part.fp(), n as i64, d as i64, eps, he, it))
        };
        for l in 0..g.n_layer as usize {
            let b = &self.blocks[l];
            let (x, x1) = (&streams[0], &streams[1]);
            for r in (0..t).step_by(CHUNK) {
                let n = CHUNK.min(t - r);
                c.arena.rewind(m0);
                pre(b, Role::HcAttnFn, Role::HcAttnScale, Role::HcAttnBase, Role::AttnNorm, x, r, n)?;
                let xn = normed.view(r * row, n * row)?;
                tap(&format!("attn_norm-{l}"), &xn)?;
                c.section("hyper-connections")?;
                let y = match &mut s.layers[l] {
                    State::Kda(k) => {
                        let y = self.kda(l, &xn, n, k, !small, undo.rows[l].as_ref().filter(|_| small).map(|u| (u, t, 0)), tap)?;
                        if !small {
                            k.ci = 1 - k.ci;
                        }
                        y
                    }
                    State::Mla(m) => self.mla(l, &xn, n, m, pos + r, tap)?,
                };
                run!(c, hc_post(y.fp(), x.view(r * 4 * row, n * 4 * row)?.fp(), post.view(r * 16, n * 16)?.fp(), comb.view(r * 64, n * 64)?.fp(), x1.view(r * 4 * row, n * 4 * row)?.fp(), n as i64, d as i64))?;
            }
            c.arena.rewind(m0);
            for r in (0..t).step_by(CHUNK) {
                pre(b, Role::HcFfnFn, Role::HcFfnScale, Role::HcFfnBase, Role::FfnNorm, x1, r, CHUNK.min(t - r))?;
            }
            tap(&format!("ffn_norm-{l}"), &normed.view(0, t * row)?)?;
            c.section("hyper-connections")?;
            let y = c.arena.f32(t * d)?;
            if self.store.layers[l].is_some() {
                // the next layer's router on these streams, for what to fetch early
                let ahead = small && self.opt.ahead + self.opt.warm > 0 && self.store.layers.get(l + 1).is_some_and(|m| m.is_some()) && l + 1 < g.n_layer as usize;
                let guess = || {
                    let nb = &self.blocks[l + 1];
                    let (n2, p2, c2) = (c.arena.f32(t * d)?, c.arena.f32(t * 4)?, c.arena.f32(t * 16)?);
                    run!(c, hc_pre(x1.fp(), nb.mat(Role::HcFfnFn)?.w.ptr(), nb.vec(Role::HcFfnScale)?.fp(), nb.vec(Role::HcFfnBase)?.fp(), nb.vec(Role::FfnNorm)?.fp(), n2.fp(), p2.fp(), c2.fp(),
                                   part.fp(), t as i64, d as i64, eps, he, it))?;
                    c.mul(nb.mat(Role::Router)?, &n2, &None, &normed.view(t * (d + ne) * 4, t * ne * 4)?, t)
                };
                self.moe(l, &normed, t, &y, if ahead { Some(&guess) } else { None }, tap)?;
            } else {
                for r in (0..t).step_by(CHUNK) {
                    let n = CHUNK.min(t - r);
                    let mark = c.arena.mark();
                    self.gated(b, [Role::FfnGate, Role::FfnUp, Role::FfnDown], &normed.view(r * row, n * row)?, &y.view(r * row, n * row)?, n)?;
                    c.arena.rewind(mark);
                }
            }
            tap(&format!("ffn_out-{l}"), &y)?;
            c.section(if self.store.layers[l].is_some() { "routed experts" } else { "dense layers" })?;
            run!(c, hc_post(y.fp(), x1.fp(), post.fp(), comb.fp(), x.fp(), t as i64, d as i64))?;
            tap(&format!("l_out-{l}"), &x.view(0, t * 4 * row)?)?;
        }
        drop(undo);
        c.arena.rewind(m0);
        self.head(s, tokens, &streams[0], n_out, small.then_some(id), t0, tap)
    }

    /// The work memory for a pass of `t` rows, empty: as much as they need, experts in the rest
    fn begin(&self, t: usize) -> Result<()> {
        let c = &self.card;
        if let Some(w) = &self.work {
            let need = if t <= SMALL { DECODE_WORK } else { self.g.work(t).clamp(DECODE_WORK, w.len) };
            if self.store.lend(need - DECODE_WORK) {
                // (what the card still does may use this memory one way, copies under way the other)
                c.gpu.sync()?;
                if let Some(k) = self.store.last_copy() {
                    c.gpu.wait_ticket(k)?;
                }
                drop(c.arena.swap(w.view(0, need)?));
            }
        }
        c.arena.reset();
        Ok(())
    }

    /// The end of a pass whose streams are x [t][4][d]: the last `n_out` rows' logits. `id`: a short pass's, which left its recurrent
    /// states beside the old ones
    #[allow(clippy::too_many_arguments)]
    fn head(&self, s: &mut Session, tokens: &[u32], x: &DevBuf, n_out: usize, id: Option<u64>, t0: Instant, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Vec<Vec<f32>>> {
        let (g, c) = (&self.g, &self.card);
        let (t, d, pos, eps) = (tokens.len(), g.n_embd as usize, s.pos, g.rms_eps as f32);
        let row = d * 4;
        if id.is_some() {
            for l in &mut s.layers {
                if let State::Kda(k) = l {
                    (k.si, k.ci) = (1 - k.si, 1 - k.ci);
                }
            }
        }
        let mean = c.arena.f32(t * d)?;
        run!(c, hc_mean(x.fp(), mean.fp(), t as i64, d as i64))?;
        if let Some(m) = &mut s.mtp {
            m.leave(&mean, pos, tokens)?;
        }
        let t1 = Instant::now();
        let v = g.n_vocab as usize;
        let mut out = Vec::with_capacity(n_out);
        let mut back = self.back.lock().unwrap_or_else(|x| x.into_inner());
        for r in (t - n_out..t).step_by(SMALL) {
            let n = SMALL.min(t - r);
            let mark = c.arena.mark();
            let h = c.rms(&mean.view(r * row, n * row)?, &self.out_norm, n, d, eps)?;
            tap("result_norm", &h)?;
            let y = c.mm(&self.output, &h, n)?;
            let b = &mut back.as_mut_slice()[..n * v * 4];
            y.read(0, b)?;
            out.extend(b.chunks_exact(v * 4).map(|r| r.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect::<Vec<f32>>()));
            c.arena.rewind(mark);
        }
        if n_out == 0 {
            c.gpu.sync()?;
        }
        s.pos += t;
        s.last = id.map(|id| (pos, t, id));
        let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
        tm.passes += 1;
        tm.rows += t as u64;
        tm.head += t1.elapsed().as_secs_f64();
        tm.pass += t0.elapsed().as_secs_f64();
        Ok(out)
    }

    /// y = down . (silu(min(gate x, c)) * clamp(up x, -c, c)): a dense layer's, or the shared expert's
    fn gated(&self, b: &Block, r: [Role; 3], x: &DevBuf, y: &DevBuf, t: usize) -> Result<()> {
        let c = &self.card;
        let (gm, um, dm) = (b.mat(r[0])?, b.mat(r[1])?, b.mat(r[2])?);
        let a = c.act(gm.form, x, t, gm.cols)?;
        let (gt, up) = (c.arena.f32(t * gm.rows)?, c.arena.f32(t * gm.rows)?);
        c.mul(gm, x, &a, &gt, t)?;
        c.mul(um, x, &a, &up, t)?;
        run!(c, swiglu(gt.fp(), up.fp(), gt.fp(), (t * gm.rows) as i64, self.g.swiglu_limit as f32))?;
        c.mul(dm, &gt, &c.act(dm.form, &gt, t, dm.cols)?, y, t)
    }

    /// For measuring: from now on the card's time by section; what there was so far
    pub fn sections(&self, on: bool) -> Vec<(&'static str, f64)> {
        std::mem::replace(&mut *self.card.sections.lock().unwrap_or_else(|x| x.into_inner()), on.then(Vec::new)).unwrap_or_default()
    }

    /// Bytes of dense matrices a token reads on the card, the draft block's apart
    pub fn dense_bytes(&self) -> (usize, usize) {
        let of = |b: &Block| b.mats.values().map(|m| m.w.len).sum::<usize>();
        let n = self.g.n_layer as usize;
        (self.blocks[..n].iter().map(of).sum::<usize>() + self.output.w.len, self.blocks[n..].iter().map(of).sum())
    }

    /// The work memory: bytes used at most so far, all there are, and how often something did not fit
    pub fn work(&self) -> (usize, usize, usize) {
        (self.card.arena.peak.load(Relaxed), self.card.arena.len(), self.card.arena.spills.load(Relaxed))
    }

    /// The context's echoes verified so far, and kept
    pub fn echo_counts(&self) -> (u64, u64) {
        let t = self.times.lock().unwrap_or_else(|x| x.into_inner());
        (t.echo_drafts, t.echo_right)
    }

    /// The decode products through the engine's own kernels or nemotronh's (`Options::mv`), from now on
    pub fn mv(&self, on: bool) {
        self.card.mv.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// For checks: each row's products apart from the others', so that its bits do not depend on how many there are
    pub fn by_row(&self, on: bool) {
        self.card.by_row.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Keeps the first `keep` rows of the session's last pass
    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let Some((pos, t, id)) = s.last.filter(|l| keep <= l.1) else { return Err(e(format!("no pass of which {keep} rows could be kept"))) };
        if keep == t {
            return Ok(());
        }
        let undo = self.undo.lock().unwrap_or_else(|x| x.into_inner());
        if undo.of != id {
            return Err(e("another pass has run since the one to take back"));
        }
        let (c, kw, h) = (&self.card, self.kw(), self.g.kda_heads as i64);
        for (l, st) in s.layers.iter_mut().enumerate() {
            let State::Kda(k) = st else { continue };
            if keep == 0 {
                (k.si, k.ci) = (1 - k.si, 1 - k.ci);
                continue;
            }
            let u = undo.rows[l].as_ref().ok_or_else(|| e("nothing kept of a recurrent layer"))?;
            let at = |i: usize| u.fp().wrapping_add(i * t * kw);
            let w = self.blocks[l].conv.as_ref().ok_or_else(|| e("no convolutions"))?;
            run!(c, conv(at(0), t as i64, k.conv[1 - k.ci].fp(), w.fp(), std::ptr::null_mut(), k.conv[k.ci].fp(), keep as i64, kw as i64, self.g.kda_conv as i32))?;
            run!(c, kda_scan(at(3), at(4), at(5), at(6), at(7), k.s[1 - k.si].fp(), k.s[k.si].fp(), std::ptr::null_mut(), keep as i64, h))?;
        }
        if let Some(m) = &mut s.mtp {
            m.keep(keep);
        }
        s.pos = pos + keep;
        s.last = None;
        Ok(())
    }
}

/// The physical cores that are online
pub fn physical_cores() -> usize {
    let mut seen = std::collections::HashSet::new();
    for c in 0..1024 {
        let d = format!("/sys/devices/system/cpu/cpu{c}");
        if !Path::new(&d).exists() {
            break;
        }
        if let Ok(s) = std::fs::read_to_string(format!("{d}/topology/thread_siblings_list")) {
            seen.insert(s.trim().to_string());
        }
    }
    if seen.is_empty() { std::thread::available_parallelism().map_or(4, |n| n.get()) } else { seen.len() }
}
