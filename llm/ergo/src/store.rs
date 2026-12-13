//! Where the routed experts are. The file holds far more than the machine's memory, so the RAM is a cache of them:
//! an expert a pass routes to is read into a slot (O_DIRECT, in pieces, many at once) in place of the least wanted
//! one (`heat`). VRAM is a smaller cache over it: it starts with the hottest of earlier runs (the saved `Profile`), and an
//! expert that crosses to the card for a pass anyway may stay there (`Guard::keep`) in place of a colder one. Its RAM
//! copy stays too: leaving VRAM costs no read.
//!
//! - A slot keeps its matrices at the file's offset modulo a page, so the drive writes straight into it: no copy, and
//!   nothing in the page cache. The CPU kernels take the file's bytes as they are, at any alignment.
//! - `ensure` starts the reads a layer needs and returns at once; the caller computes what is there and takes the
//!   others as they come (`Guard::next`). The experts stay put while the guard lives.
//! - `prefetch` reads early what the routers of the next layers name on this layer's state: behind every read a pass
//!   waits for, few at a time, and dropped when the real router decides otherwise. A guess never changes a result.
//!   (The shape of it - demand first, guesses cancelled - is llamAmpere's router look-ahead.)
//! - After `open` the rest of the RAM fills in the background with the profile's hottest experts.
//!
//! The RAM is page-locked by default (`Plan::pinned`): the GPU then copies a layer's few experts out of it at the link's
//! full speed beside the CPU's work, which is what makes sharing a layer between the two pay. It cannot be swapped out, so
//! `keep_free` is a promise to the rest of the machine: with 10 GiB left of 124 the kernel did nothing but look for pages
//! to free. The cache stops growing at the first slab the driver refuses, and pauses while the machine shows strain: a load
//! waits a little, then starts with what it has, and `Grower` gets the rest when the machine is calm.

use nextcuda_core::{DevBuf, Error, Gpu, HostBuf, Result};
use nextcuda_gguf::{GType, Gguf};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

pub mod heat;
mod io;
mod profile;
#[cfg(test)]
mod tests;

pub use heat::Policy;
pub use profile::Profile;

fn e(s: impl Into<String>) -> Error {
    Error(s.into())
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

pub struct Plan {
    /// RAM for experts; never more than `share` of the machine's, nor than leaves `keep_free` of what is available
    pub ram_bytes: u64,
    /// page-locked memory is out of the kernel's reach, and what it then calls available is not enough to run on: 111 GiB of
    /// 124 stalled the machine with 10 "available"
    pub share: f64,
    pub keep_free: u64,
    /// VRAM for experts
    pub vram_bytes: u64,
    /// the routing counts of earlier runs (read here; `save_profile` writes them)
    pub profile: Option<PathBuf>,
    pub policy: Policy,
    /// fill the RAM in the background after `open`
    pub fill: bool,
    /// page-locked RAM: the GPU reads and copies the slots at full speed
    pub pinned: bool,
    /// reads in flight, and the bytes of each
    pub readers: usize,
    pub piece: usize,
    /// why the cache should not grow now, if it should not (`strain`)
    pub strain: fn(u64) -> Option<String>,
    /// how long a load waits for that to pass before it starts with a smaller cache
    pub patience: Duration,
    /// bytes of RAM got at a time
    pub slab: usize,
    /// the routing written as it is counted: records of u16 (layer, n, n ids), little-endian
    pub trace: Option<PathBuf>,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan { ram_bytes: u64::MAX, share: 0.706, keep_free: 26 << 30, vram_bytes: 0, profile: None, policy: Policy::default(), fill: true, pinned: true, readers: 24, piece: 2 << 20, strain, patience: Duration::from_secs(30), slab: 1 << 30, trace: None }
    }
}

/// One matrix of a layer's experts
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat {
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
    /// bytes an expert
    pub stride: usize,
    shard: usize,
    offset: u64,
}

impl Mat {
    fn read(f: &Gguf, name: &str) -> Result<Option<(Mat, usize)>> {
        let Some(t) = f.tensor(name) else { return Ok(None) };
        let &[n, rows, cols] = &t.shape[..] else { return Err(e(format!("{name}: {} dimensions, want 3", t.shape.len()))) };
        if n == 0 || t.bytes % n != 0 {
            return Err(e(format!("{name}: {} bytes for {n} experts", t.bytes)));
        }
        Ok(Some((Mat { ty: t.ty, rows: rows as usize, cols: cols as usize, stride: (t.bytes / n) as usize, shard: t.shard, offset: t.offset }, n as usize)))
    }
    /// Where expert `x` starts inside its first page
    fn skew(&self, x: usize) -> usize {
        ((self.offset + (x * self.stride) as u64) % io::PAGE as u64) as usize
    }
    /// What a slot sets aside for it
    fn room(&self) -> usize {
        self.stride.next_multiple_of(io::PAGE) + io::PAGE
    }
}

/// A MoE layer's experts as the file has them
#[derive(Clone, Copy, Debug)]
pub struct Moe {
    pub experts: usize,
    pub up: Mat,
    pub down: Mat,
    /// its first expert's index over all layers
    first: usize,
}

impl Moe {
    fn fits(&self, room: (usize, usize)) -> bool {
        self.up.stride <= room.0 && self.down.stride <= room.1
    }
    pub fn bytes(&self) -> u64 {
        (self.up.stride + self.down.stride) as u64
    }
    fn room(&self) -> (usize, usize) {
        (self.up.room(), self.down.room())
    }
}

/// An expert's two matrices, where they can be used: device addresses in VRAM, host addresses in RAM
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    Vram { up: *const u8, down: *const u8 },
    Ram { up: *const u8, down: *const u8 },
}

// SAFETY: addresses of memory the store owns; what reads through them is the caller's `unsafe`.
unsafe impl Send for Place {}
unsafe impl Sync for Place {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tier {
    Vram,
    Ram,
    File,
}

/// Counters since the load. Uses are distinct experts a layer's pass, as `ensure` is asked.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub vram: u64,
    /// experts that crossed to the card and stayed
    pub kept: u64,
    pub ram: u64,
    /// of `ram`: read early, first used now; and of those, still on their way
    pub early_used: u64,
    pub early_late: u64,
    /// read because a pass needed them
    pub missed: u64,
    /// read early, evicted or dropped unused
    pub early_wasted: u64,
    pub read_bytes: u64,
    /// pieces read through the page cache because a direct read was refused (should stay 0)
    pub cached_reads: u64,
    /// time the callers spent waiting for reads
    pub wait_s: f64,
}

#[derive(Default)]
struct Counters {
    vram: AtomicU64,
    kept: AtomicU64,
    ram: AtomicU64,
    early_used: AtomicU64,
    early_late: AtomicU64,
    missed: AtomicU64,
    early_wasted: AtomicU64,
    read_bytes: AtomicU64,
    wait_ns: AtomicU64,
}

const NONE: u32 = u32::MAX;

/// The most of the machine's RAM a cache in ordinary memory takes: 77 of 124 GiB ran well, 88 stalled it 27% of the time
/// (the kernel may move these pages, and tries)
const PAGEABLE: f64 = 0.6;
/// How long a load waits at least for the RAM a prompt needs, and the time between two looks at the machine's memory
const MUST: Duration = Duration::from_secs(90);
const PAUSE: Duration = Duration::from_millis(500);
/// What the cache grows by after the load, bytes: little, as the driver's other work waits while pages are locked
const PIECE: usize = 256 << 20;

/// VRAM holds about a third of a token's experts, so its memory is shorter than the RAM's. On the 285 GB file's routing of
/// six texts 141 slots served 16.2% of the lookups with a half-life of 8 tokens, 15.7% with 2, 15.2% with 32; a fixed
/// choice by profile 2.2%, perfect foresight 25% (`ergo-store vram`)
const VRAM_HALF_LIFE: f64 = 8.0;

/// A pass that wants more of a layer's experts than this is a prompt's: the layers after it want most of theirs too
const PROMPT: usize = 64;

struct Slot {
    /// page-aligned rooms for the two matrices
    up: usize,
    down: usize,
    owner: u32,
    pins: u32,
    /// read early and not used yet
    early: bool,
    read: Arc<io::Pending>,
}

/// A place in VRAM for one expert
struct Hot {
    up: usize,
    down: usize,
    owner: u32,
    pins: u32,
}

/// Slots of one size: for the layers whose matrices have these rooms
struct Class {
    room: (usize, usize),
    slots: std::ops::Range<usize>,
}

struct Cache {
    slots: Vec<Slot>,
    /// an expert's slot, or NONE
    at: Vec<u32>,
    heat: heat::Heat,
    /// the same for VRAM; an expert is in `hot_at` once its bytes are there
    hot: Vec<Hot>,
    hot_at: Vec<u32>,
    hot_heat: heat::Heat,
    profile: Profile,
}

pub struct Store {
    layers: Vec<Option<Moe>>,
    layer_of: Vec<u32>,
    class_of: Vec<usize>,
    classes: Vec<Class>,
    /// the two matrices' bytes a place in VRAM has
    hot_room: (usize, usize),
    cache: Mutex<Cache>,
    c: Counters,
    trace: Option<Mutex<std::io::BufWriter<std::fs::File>>>,
    pinned: bool,
    fill: bool,
    grower: Grower,
    // in this order: the readers stop before the memory they write goes
    io: io::Io,
    _hot: Option<DevBuf>,
    slabs: Mutex<Vec<HostBuf>>,
}

/// Slots `slot`.. whose memory is still to come
struct Piece {
    slot: usize,
    slots: usize,
    size: usize,
    down: usize,
}

/// Gets the memory a load had to do without, piece by piece, whenever the machine has it to give: after a program that left
/// the RAM full of its files' pages, a load stalls for seconds, and the cache would stay small for good. The store takes
/// the pieces in at its next pass (`Store::grown`)
struct Grower {
    come: Arc<(Mutex<Vec<(Piece, HostBuf)>>, AtomicUsize, AtomicBool)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Grower {
    fn start(gpu: &Arc<Gpu>, plan: &Plan, pieces: Vec<Piece>) -> Grower {
        let come = Arc::new((Mutex::new(Vec::new()), AtomicUsize::new(0), AtomicBool::new(false)));
        if pieces.is_empty() {
            return Grower { come, thread: None };
        }
        let (to, gpu, keep_free, pinned, strain) = (come.clone(), gpu.clone(), plan.keep_free, plan.pinned, plan.strain);
        let thread = std::thread::spawn(move || {
            for p in pieces {
                let len = p.slots * p.size + (2 << 20);
                // calm for a while, not for a moment, and all that is to stay free still free after it
                let mut calm = 0;
                while calm < 4 {
                    if to.2.load(Relaxed) {
                        return;
                    }
                    let room = keep_free == 0 || available_ram().is_some_and(|a| a >= keep_free + len as u64);
                    calm = if room && strain(keep_free).is_none() { calm + 1 } else { 0 };
                    std::thread::sleep(PAUSE / 5);
                }
                // (refused by the driver: the cache stays as it is)
                let Ok(b) = slab(&gpu, pinned, len) else { return };
                to.0.lock().unwrap_or_else(|x| x.into_inner()).push((p, b));
                to.1.fetch_add(1, Relaxed);
            }
        });
        Grower { come, thread: Some(thread) }
    }
}

impl Drop for Grower {
    fn drop(&mut self) {
        self.come.2.store(true, Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn slab(gpu: &Arc<Gpu>, pinned: bool, len: usize) -> std::result::Result<HostBuf, String> {
    if pinned { HostBuf::new(gpu, len).map_err(|x| x.0) } else { Ok(HostBuf::pageable(gpu, len)) }
}

/// What the machine can still give, from /proc/meminfo (MemAvailable)
pub fn available_ram() -> Option<u64> {
    meminfo("MemAvailable:")
}

fn meminfo(what: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with(what))?;
    l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|k| k << 10)
}

/// Why the cache should not grow now: under half of what is to stay free is left, or tasks stand still for memory
/// (/proc/pressure/memory: the share of the last 10 seconds). Nothing is watched for a plan that keeps nothing free.
pub fn strain(keep_free: u64) -> Option<String> {
    if keep_free == 0 {
        return None;
    }
    if let Some(a) = available_ram().filter(|a| *a < keep_free / 2) {
        return Some(format!("only {:.1} GiB of the machine's memory is left", gib(a)));
    }
    let s = std::fs::read_to_string("/proc/pressure/memory").ok()?;
    let full = s.lines().find(|l| l.starts_with("full"))?.split_whitespace().find_map(|w| w.strip_prefix("avg10="))?.parse::<f64>().ok()?;
    (full > 5.0).then(|| format!("the machine is short of memory (stalled {full:.0}% of the time)"))
}

/// The file's MoE layers, and each expert's layer
fn experts(f: &Gguf) -> Result<(Vec<Option<Moe>>, Vec<u32>)> {
    let blocks = f.arch_meta("block_count").and_then(|v| v.as_u64()).ok_or_else(|| e("no block_count"))? as usize;
    let mut layers = Vec::with_capacity(blocks);
    let mut layer_of = Vec::new();
    for l in 0..blocks {
        let up = Mat::read(f, &format!("blk.{l}.ffn_up_exps.weight"))?;
        let down = Mat::read(f, &format!("blk.{l}.ffn_down_exps.weight"))?;
        layers.push(match (up, down) {
            (None, None) => None,
            (Some((up, n)), Some((down, m))) if n == m => {
                let first = layer_of.len();
                layer_of.extend(std::iter::repeat_n(l as u32, n));
                Some(Moe { experts: n, up, down, first })
            }
            _ => return Err(e(format!("layer {l}: its up and down experts do not match"))),
        });
    }
    Ok((layers, layer_of))
}

impl Store {
    pub fn open(f: &Gguf, gpu: &Arc<Gpu>, plan: Plan, log: &mut dyn FnMut(String)) -> Result<Store> {
        let t0 = Instant::now();
        let (layers, layer_of) = experts(f)?;
        let total = layer_of.len();
        let moe = |x: usize| layers[layer_of[x] as usize].as_ref().expect("an expert's layer");
        let profile = match &plan.profile {
            Some(p) if p.exists() => Profile::load(p, &layers).unwrap_or_else(|x| {
                log(format!("ergo: the routing profile is not used: {x}"));
                Profile::new(&layers)
            }),
            _ => Profile::new(&layers),
        };
        let rates = profile.rates();
        // the hottest first; without a profile the layers' first experts, then their second...
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_by(|&a, &b| rates[b].total_cmp(&rates[a]).then((a - moe(a).first).cmp(&(b - moe(b).first))).then(a.cmp(&b)));
        let io = io::Io::new(f, plan.readers, plan.piece).map_err(e)?;

        // VRAM: without a profile there is nothing to choose by, but a place is a place
        let align = |n: usize| n.next_multiple_of(256);
        // places of the commonest size; the few layers with bigger experts stay out
        let mut hot_room = (0, 0);
        let mut most_of = 0;
        for m in layers.iter().flatten() {
            let n = layers.iter().flatten().filter(|o| (o.up.stride, o.down.stride) == (m.up.stride, m.down.stride)).count();
            if n > most_of {
                (hot_room, most_of) = ((m.up.stride, m.down.stride), n);
            }
        }
        let place = align(hot_room.0) + align(hot_room.1);
        let first_in: Vec<usize> = order.iter().copied().filter(|x| moe(*x).fits(hot_room)).take((plan.vram_bytes / place.max(1) as u64) as usize).collect();
        let used = first_in.len() * place;
        let hot_buf = if first_in.is_empty() { None } else { Some(DevBuf::new(gpu, used)?) };
        let (mut hot, mut hot_at) = (Vec::new(), vec![NONE; total]);
        let mut waits = Vec::new();
        if let Some(b) = &hot_buf {
            for (k, &x) in first_in.iter().enumerate() {
                let m = moe(x);
                let (u, d) = (k * place, k * place + align(hot_room.0));
                let views = vec![(&m.up, x - m.first, io::To::Device(b.view(u, m.up.stride)?)), (&m.down, x - m.first, io::To::Device(b.view(d, m.down.stride)?))];
                waits.push(io.read(x, views, io::Rank::Fill));
                hot.push(Hot { up: b.ptr() as usize + u, down: b.ptr() as usize + d, owner: x as u32, pins: 0 });
                hot_at[x] = k as u32;
            }
        }
        // all of them waited for, whatever fails: the readers hold the views
        let bad = waits.iter().filter_map(|w| w.wait().err()).last();
        if let Some(x) = bad {
            return Err(e(format!("loading the VRAM's experts: {x}")));
        }

        // RAM: the budget shared by the sizes of expert in proportion to their bytes
        let most = meminfo("MemTotal:").map_or(u64::MAX, |t| (t as f64 * if plan.pinned { plan.share } else { plan.share.min(PAGEABLE) }) as u64);
        let budget = plan.ram_bytes.min(most).min(available_ram().map_or(u64::MAX, |a| a.saturating_sub(plan.keep_free)));
        let mut rooms: Vec<(usize, usize)> = layers.iter().flatten().map(Moe::room).collect();
        rooms.sort_unstable();
        rooms.dedup();
        let class_of: Vec<usize> = layers.iter().map(|m| m.as_ref().map_or(0, |m| rooms.binary_search(&m.room()).unwrap_or(0))).collect();
        let out: Vec<usize> = (0..rooms.len()).map(|c| (0..total).filter(|x| class_of[layer_of[*x] as usize] == c).count()).collect();
        let size = |c: usize| (rooms[c].0 + rooms[c].1) as u64;
        // a pass may want a whole layer's experts at once (a prompt)
        let least: Vec<usize> = (0..rooms.len()).map(|c| layers.iter().zip(&class_of).filter(|(_, k)| **k == c).filter_map(|(m, _)| m.as_ref().map(|m| m.experts)).max().unwrap_or(0).min(out[c])).collect();
        let floor: u64 = (0..rooms.len()).map(|c| least[c] as u64 * size(c)).sum();
        if budget < floor {
            return Err(e(format!("{:.1} GiB of RAM for experts is too little: a prompt needs a whole layer's, {:.1} GiB", gib(budget), gib(floor))));
        }
        let more: u64 = (0..rooms.len()).map(|c| (out[c] - least[c]) as u64 * size(c)).sum();
        let share = if more > 0 { ((budget - floor) as f64 / more as f64).min(1.0) } else { 0.0 };
        // strain that a run before this one left behind passes within seconds (the figure is an average over 10)
        // - as does what locking the pages itself makes, while the kernel clears the file cache out of the way: the cache
        // waits for both, then starts with what it has and grows later
        let mut waited = Duration::ZERO;
        let mut calm = |most: Duration| loop {
            let why = (plan.strain)(plan.keep_free)?;
            if waited >= most {
                return Some(why);
            }
            std::thread::sleep(PAUSE);
            waited += PAUSE;
        };
        let mut slots = Vec::new();
        let mut slabs = Vec::new();
        let mut classes: Vec<Option<Class>> = rooms.iter().map(|_| None).collect();
        // the sizes with the fewest slots first: if the memory ends early, it is the big one that gets less
        let want: Vec<usize> = (0..rooms.len()).map(|c| least[c] + ((out[c] - least[c]) as f64 * share) as usize).collect();
        let mut turn: Vec<usize> = (0..rooms.len()).collect();
        turn.sort_by_key(|c| want[*c]);
        let mut full = None;
        let mut refused = false;
        let mut pieces = Vec::new();
        for c in turn {
            let (room, n, first) = (rooms[c], want[c], slots.len());
            let per = (plan.slab / size(c) as usize).max(1);
            while slots.len() - first < n && (full.is_none() || slots.len() - first < least[c] && !refused) {
                let k = (n - (slots.len() - first)).min(per);
                let len = k * size(c) as usize + (2 << 20);
                let slab = match calm(if slots.len() - first < least[c] { MUST.max(plan.patience) } else { plan.patience }) {
                    Some(why) => Err(why),
                    None => slab(gpu, plan.pinned, len).inspect_err(|_| refused = true),
                };
                let mut b = match slab {
                    Ok(b) => b,
                    Err(x) => {
                        log(format!("ergo: the expert cache stops at {} slots: {x}", slots.len()));
                        full = Some(x);
                        break;
                    }
                };
                let at = huge(b.as_mut_slice());
                slabs.push(b);
                for i in 0..k {
                    let up = at + i * size(c) as usize;
                    slots.push(Slot { up, down: up + room.0, owner: NONE, pins: 0, early: false, read: Default::default() });
                }
            }
            if slots.len() - first < least[c] {
                return Err(e(format!("no RAM for one layer's experts ({} slots of {} needed): {}", slots.len() - first, least[c], full.unwrap_or_default())));
            }
            // the slots still without memory are pinned, so that no expert is read into them, until the grower's pieces come
            let per = (PIECE.min(plan.slab) / size(c) as usize).max(1);
            while !refused && slots.len() - first < n {
                let k = (n - (slots.len() - first)).min(per);
                pieces.push(Piece { slot: slots.len(), slots: k, size: size(c) as usize, down: room.0 });
                slots.extend((0..k).map(|_| Slot { up: 0, down: 0, owner: NONE, pins: 1, early: false, read: Default::default() }));
            }
            classes[c] = Some(Class { room, slots: first..slots.len() });
        }
        let classes: Vec<Class> = classes.into_iter().flatten().collect();
        let later: u64 = pieces.iter().map(|p| (p.slots * p.size) as u64).sum();
        let cap = classes.iter().map(|c| c.slots.len() as u64 * (c.room.0 + c.room.1) as u64).sum::<u64>() - later;
        log(format!("ergo: {total} experts of {:.1} GiB: {} in VRAM ({:.1} GiB), RAM for {} ({:.1} GiB), the rest read as needed{}",
                    gib((0..total).map(|x| moe(x).bytes()).sum()), hot.len(), gib(used as u64), slots.len() - pieces.iter().map(|p| p.slots).sum::<usize>(), gib(cap),
                    if profile.tokens > 0.0 { format!("; a profile of {:.0} tokens", profile.tokens) } else { "; no routing profile yet".into() }));
        if later > 0 {
            log(format!("ergo: {:.1} GiB more for experts as soon as the machine's memory is calm", gib(later)));
        }
        let trace = match &plan.trace {
            Some(p) => Some(Mutex::new(std::io::BufWriter::new(std::fs::File::create(p).map_err(|x| e(format!("{}: {x}", p.display())))?))),
            None => None,
        };
        let heat = heat::Heat::new(plan.policy, layer_of.clone(), &rates);
        let hot_heat = heat::Heat::new(Policy { half_life: VRAM_HALF_LIFE, ..plan.policy }, layer_of.clone(), &rates);
        let s = Store { layers, layer_of, class_of, classes, hot_room, cache: Mutex::new(Cache { slots, at: vec![NONE; total], heat, hot, hot_at, hot_heat, profile }), c: Counters::default(), trace, pinned: plan.pinned, fill: plan.fill, grower: Grower::start(gpu, &plan, pieces), io, _hot: hot_buf, slabs: Mutex::new(slabs) };
        if plan.fill {
            let mut c = s.lock();
            let mut free: Vec<_> = s.classes.iter().map(|k| k.slots.clone().filter(|k| c.slots[*k].pins == 0).collect::<Vec<_>>().into_iter()).collect();
            for x in order {
                if let Some(k) = free[s.class_of[s.layer_of[x] as usize]].next() {
                    s.start(&mut c, k, x, io::Rank::Fill);
                }
            }
        }
        log(format!("ergo: the expert store is open after {:.1} s", t0.elapsed().as_secs_f64()));
        Ok(s)
    }

    fn lock(&self) -> MutexGuard<'_, Cache> {
        self.cache.lock().unwrap_or_else(|x| x.into_inner())
    }

    /// The memory the grower has got since: its slots are open from here on, and filled with the most wanted experts
    /// that are nowhere yet
    fn grown(&self, c: &mut Cache) {
        if self.grower.come.1.swap(0, Relaxed) == 0 {
            return;
        }
        let come = std::mem::take(&mut *self.grower.come.0.lock().unwrap_or_else(|x| x.into_inner()));
        for (p, mut b) in come {
            let at = huge(b.as_mut_slice());
            self.slabs.lock().unwrap_or_else(|x| x.into_inner()).push(b);
            for i in 0..p.slots {
                let s = &mut c.slots[p.slot + i];
                (s.up, s.down, s.pins) = (at + i * p.size, at + i * p.size + p.down, 0);
            }
            if !self.fill {
                continue;
            }
            let class = self.classes.iter().position(|k| k.slots.contains(&p.slot));
            let mut out: Vec<(usize, f64)> = (0..c.at.len()).filter(|x| Some(self.class_of[self.layer_of[*x] as usize]) == class && c.at[*x] == NONE && c.hot_at[*x] == NONE).map(|x| (x, c.heat.of(x))).collect();
            out.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (i, (x, _)) in out.into_iter().take(p.slots).enumerate() {
                self.start(c, p.slot + i, x, io::Rank::Fill);
            }
        }
    }

    /// The slots that have memory, and all the cache is to have
    pub fn slots(&self) -> (usize, usize) {
        let mut c = self.lock();
        self.grown(&mut c);
        (c.slots.iter().filter(|s| s.up != 0).count(), c.slots.len())
    }

    /// The layer's experts (None: a dense layer)
    pub fn layer(&self, l: usize) -> Option<&Moe> {
        self.layers.get(l)?.as_ref()
    }

    /// Whether every `Place::Ram` address is page-locked: a kernel may read it over PCIe, a copy from it runs beside the CPU
    pub fn gpu_readable(&self) -> bool {
        self.pinned
    }

    fn index(&self, layer: usize, x: usize) -> Result<usize> {
        match self.layer(layer) {
            Some(m) if x < m.experts => Ok(m.first + x),
            Some(m) => Err(e(format!("layer {layer} has {} experts, not {x}", m.experts))),
            None => Err(e(format!("layer {layer} has no experts"))),
        }
    }

    /// Where an expert is at this moment (a read on its way counts as RAM)
    pub fn tier(&self, layer: usize, x: usize) -> Tier {
        let Ok(i) = self.index(layer, x) else { return Tier::File };
        let c = self.lock();
        if c.hot_at[i] != NONE {
            Tier::Vram
        } else if c.at[i] != NONE {
            Tier::Ram
        } else {
            Tier::File
        }
    }

    /// Expert `i` into slot `k`, which nobody uses: its old expert is gone from here on
    fn start(&self, c: &mut Cache, k: usize, i: usize, rank: io::Rank) {
        let m = self.layers[self.layer_of[i] as usize].as_ref().expect("an expert's layer");
        let s = &mut c.slots[k];
        if s.owner != NONE {
            c.at[s.owner as usize] = NONE;
            if s.early {
                self.c.early_wasted.fetch_add(1, Relaxed);
            }
        }
        let x = i - m.first;
        s.owner = i as u32;
        s.early = rank == io::Rank::Early;
        s.read = self.io.read(i, vec![(&m.up, x, io::To::Pages(s.up)), (&m.down, x, io::To::Pages(s.down))], rank);
        c.at[i] = k as u32;
        self.c.read_bytes.fetch_add(m.bytes(), Relaxed);
    }

    /// The slot to give up for an expert of `layer`: an empty one, else the least wanted that no pass holds, as long as
    /// it is less wanted than `worth`. Its own read may still be queued (taken back here) but not under way. A prompt's
    /// pass takes from the layers behind it while it can: those ahead are about to be used by this same pass.
    fn victim(&self, c: &Cache, layer: usize, worth: f64, prompt: bool) -> Option<usize> {
        let mut under_way: Vec<usize> = Vec::new();
        loop {
            let mut best: Option<(usize, f64)> = None;
            for k in self.classes[self.class_of[layer]].slots.clone() {
                let s = &c.slots[k];
                if s.pins > 0 {
                    continue;
                }
                if s.owner == NONE {
                    return Some(k);
                }
                let ahead = prompt && self.layer_of[s.owner as usize] as usize > layer;
                // (heat is at most 1: every expert ahead comes after every one behind)
                let h = c.heat.of(s.owner as usize) + if ahead { 2.0 } else { 0.0 };
                if best.is_none_or(|b| h < b.1) && !under_way.contains(&k) {
                    best = Some((k, h));
                }
            }
            let (k, h) = best?;
            if h >= worth {
                return None;
            }
            if c.slots[k].read.ready() || self.io.cancel(&c.slots[k].read) {
                return Some(k);
            }
            under_way.push(k);
        }
    }

    /// The layer's experts `ids`, to be used while the guard lives. Returns at once: the reads of those not in memory
    /// have started, and `Guard::next` / `Guard::place` wait for them.
    pub fn ensure(&self, layer: usize, ids: &[usize]) -> Result<Guard<'_>> {
        let mut g = Guard { store: self, layer, held: Vec::with_capacity(ids.len()), coming: Vec::new() };
        let mut missing = Vec::new();
        let mut c = self.lock();
        self.grown(&mut c);
        // what is here is held first, so that a miss cannot push it out
        for &x in ids {
            let i = self.index(layer, x)?;
            if g.held.iter().any(|h| h.x == x) || missing.contains(&(x, i)) {
                continue;
            }
            let k = c.hot_at[i];
            if k != NONE {
                self.c.vram.fetch_add(1, Relaxed);
                let h = &mut c.hot[k as usize];
                h.pins += 1;
                g.held.push(Held { x, slot: k, place: Place::Vram { up: h.up as *const u8, down: h.down as *const u8 }, read: None, taken: false });
                continue;
            }
            let k = c.at[i];
            if k == NONE || c.slots[k as usize].read.failed() {
                missing.push((x, i));
                continue;
            }
            self.c.ram.fetch_add(1, Relaxed);
            let s = &mut c.slots[k as usize];
            let late = !s.read.ready();
            if late {
                self.io.hurry(&s.read);
            }
            if std::mem::take(&mut s.early) {
                self.c.early_used.fetch_add(1, Relaxed);
                self.c.early_late.fetch_add(late as u64, Relaxed);
            }
            self.hold(&mut g, s, layer, x, k);
        }
        // the guesses for this layer that its router has not confirmed
        let held = g.held.iter().map(|h| h.x).chain(missing.iter().map(|m| m.0)).collect::<Vec<_>>();
        let first = self.index(layer, 0)?;
        self.forget(&mut c, |i| self.layer_of[i] as usize == layer && !held.contains(&(i - first)));
        for (x, i) in missing {
            self.c.missed.fetch_add(1, Relaxed);
            let k = loop {
                let old = c.at[i];
                if old != NONE {
                    // a read that failed, or that another caller started while this one waited
                    if !c.slots[old as usize].read.failed() {
                        break old as usize;
                    }
                    if c.slots[old as usize].pins > 0 {
                        return Err(e(format!("layer {layer}, expert {x}: its read failed and another pass still holds it")));
                    }
                    self.start(&mut c, old as usize, i, io::Rank::Now);
                    break old as usize;
                }
                if let Some(k) = self.victim(&c, layer, f64::INFINITY, held.len() > PROMPT) {
                    self.start(&mut c, k, i, io::Rank::Now);
                    break k;
                }
                let class = &self.classes[self.class_of[layer]];
                if c.slots[class.slots.clone()].iter().all(|s| s.pins > 0) {
                    return Err(e(format!("all {} slots of RAM are in use by passes", class.slots.len())));
                }
                // every free slot is being read into: wait for one
                let free = |c: &Cache| c.slots[class.slots.clone()].iter().any(|s| s.pins == 0 && s.read.ready());
                let n = self.io.finished();
                if !free(&c) {
                    drop(c);
                    self.io.wait_more(n);
                    c = self.lock();
                }
            };
            self.hold(&mut g, &mut c.slots[k], layer, x, k as u32);
        }
        Ok(g)
    }

    fn hold(&self, g: &mut Guard<'_>, s: &mut Slot, layer: usize, x: usize, k: u32) {
        s.pins += 1;
        let m = self.layers[layer].as_ref().expect("a MoE layer");
        let place = Place::Ram { up: (s.up + m.up.skew(x)) as *const u8, down: (s.down + m.down.skew(x)) as *const u8 };
        g.held.push(Held { x, slot: k, place, read: Some(s.read.clone()), taken: false });
    }

    /// Read `ids` early, the surest first, when a later `ensure(layer, ..)` will probably want them. One only displaces
    /// an expert less wanted than `worth` (uses a token: the chance that the guess is right).
    pub fn prefetch(&self, layer: usize, ids: &[usize], worth: f64) -> Result<()> {
        let mut c = self.lock();
        for &x in ids {
            let i = self.index(layer, x)?;
            if c.hot_at[i] != NONE || c.at[i] != NONE {
                continue;
            }
            let Some(k) = self.victim(&c, layer, worth, false) else { break };
            self.start(&mut c, k, i, io::Rank::Early);
        }
        Ok(())
    }

    /// Drop every early read not started yet (a conversation ends, rows are rolled back)
    pub fn forget_early(&self) {
        self.forget(&mut self.lock(), |_| true);
    }

    /// Under the lock: a pass never takes hold of a read that is being dropped
    fn forget(&self, c: &mut Cache, which: impl Fn(usize) -> bool) {
        if self.io.forget_early(which) == 0 {
            return;
        }
        let Cache { slots, at, .. } = c;
        for s in slots.iter_mut().filter(|s| s.early && s.pins == 0 && s.read.failed()) {
            at[s.owner as usize] = NONE;
            s.owner = NONE;
            s.early = false;
            self.c.early_wasted.fetch_add(1, Relaxed);
        }
    }

    /// The routing of one token (a row) at `layer`: once a row, whatever the experts' tiers
    pub fn count(&self, layer: usize, ids: &[usize]) -> Result<()> {
        let Some(m) = self.layer(layer) else { return Err(e(format!("layer {layer} has no experts"))) };
        if let Some(x) = ids.iter().find(|x| **x >= m.experts) {
            return Err(e(format!("layer {layer} has {} experts, not {x}", m.experts)));
        }
        {
            let mut c = self.lock();
            c.heat.token(layer, m.first, m.experts, ids.iter().map(|x| m.first + x));
            c.hot_heat.token(layer, m.first, m.experts, ids.iter().map(|x| m.first + x));
            c.profile.token(m.first, ids);
        }
        if let Some(t) = &self.trace {
            use std::io::Write;
            let rec: Vec<u8> = [layer, ids.len()].iter().chain(ids).flat_map(|v| (*v as u16).to_le_bytes()).collect();
            t.lock().unwrap_or_else(|x| x.into_inner()).write_all(&rec).map_err(|x| e(format!("the routing trace: {x}")))?;
        }
        Ok(())
    }

    /// The background fill still running: experts to come
    pub fn filling(&self) -> usize {
        let mut c = self.lock();
        self.grown(&mut c);
        let growing = self.grower.thread.as_ref().is_some_and(|t| !t.is_finished());
        c.slots.iter().filter(|s| !s.read.ready() || growing && s.up == 0).count()
    }

    /// Start no more of the background fill, or go on with it
    pub fn hold_fill(&self, on: bool) {
        self.io.hold_fill(on);
    }

    pub fn stats(&self) -> Stats {
        let c = &self.c;
        let g = |a: &AtomicU64| a.load(Relaxed);
        Stats { vram: g(&c.vram), kept: g(&c.kept), ram: g(&c.ram), early_used: g(&c.early_used), early_late: g(&c.early_late), missed: g(&c.missed), early_wasted: g(&c.early_wasted), read_bytes: g(&c.read_bytes), cached_reads: self.io.cached(), wait_s: g(&c.wait_ns) as f64 / 1e9 }
    }

    /// The routing counts, this run's on top of the earlier ones', to `path`
    pub fn save_profile(&self, path: &Path) -> Result<()> {
        if let Some(t) = &self.trace {
            use std::io::Write;
            t.lock().unwrap_or_else(|x| x.into_inner()).flush().map_err(|x| e(format!("the routing trace: {x}")))?;
        }
        self.lock().profile.save(path, &self.layers).map_err(e)
    }
}

/// A slab's first 2 MiB boundary, the kernel asked for large pages from there (fewer faults while it fills)
fn huge(b: &mut [u8]) -> usize {
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_HUGEPAGE: i32 = 14;
    let at = (b.as_mut_ptr() as usize).next_multiple_of(2 << 20);
    let end = b.as_mut_ptr() as usize + b.len();
    // SAFETY: whole pages inside the slab; only advice.
    unsafe { madvise(at as *mut _, (end - at) / io::PAGE * io::PAGE, MADV_HUGEPAGE) };
    at
}

struct Held {
    x: usize,
    /// of the RAM's or the VRAM's, as `place` says
    slot: u32,
    place: Place,
    read: Option<Arc<io::Pending>>,
    taken: bool,
}

/// Experts of one layer, kept where they are while this lives
pub struct Guard<'a> {
    store: &'a Store,
    layer: usize,
    held: Vec<Held>,
    /// places in VRAM given out by `keep`: the place, the expert's index, whether its bytes are there
    coming: Vec<(u32, usize, bool)>,
}

impl Guard<'_> {
    fn waited(&self, h: &Held) -> Result<Place> {
        if let Some(r) = &h.read {
            if !r.ready() {
                let t = Instant::now();
                let _ = r.wait();
                self.store.c.wait_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            }
            r.wait().map_err(|x| e(format!("reading expert {}: {x}", h.x)))?;
        }
        Ok(h.place)
    }

    /// Expert `x` (one of those asked for), once it is in memory
    pub fn place(&self, x: usize) -> Result<Place> {
        let h = self.held.iter().find(|h| h.x == x).ok_or_else(|| e(format!("expert {x} was not asked for")))?;
        self.waited(h)
    }

    pub fn ready(&self, x: usize) -> bool {
        self.held.iter().any(|h| h.x == x && h.read.as_ref().is_none_or(|r| r.ready()))
    }

    /// The next expert that is in memory, each once, waiting when none is: the order to compute them in. None: all taken.
    pub fn next(&mut self) -> Result<Option<(usize, Place)>> {
        loop {
            let n = self.store.io.finished();
            if self.held.iter().all(|h| h.taken) {
                return Ok(None);
            }
            if let Some(k) = self.held.iter().position(|h| !h.taken && h.read.as_ref().is_none_or(|r| r.ready())) {
                self.held[k].taken = true;
                return Ok(Some((self.held[k].x, self.waited(&self.held[k])?)));
            }
            let t = Instant::now();
            self.store.io.wait_more(n);
            self.store.c.wait_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
    }
}

impl Guard<'_> {
    /// `ids` (of those asked for), the one most worth a place in VRAM first
    pub fn hottest(&self, ids: &[usize]) -> Result<Vec<usize>> {
        let c = self.store.lock();
        let mut v = ids.iter().map(|x| Ok((c.hot_heat.of(self.store.index(self.layer, *x)?), *x))).collect::<Result<Vec<_>>>()?;
        v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        Ok(v.into_iter().map(|x| x.1).collect())
    }

    /// A place in VRAM (up, down) for expert `x`, which this pass holds in RAM and copies to the card anyway: copy it there,
    /// use it there, and say so with `kept`. None: it is not worth more than what VRAM holds, or does not fit.
    /// The guard must live until the card is done with the copy and its use: passes after it find the expert in VRAM.
    pub fn keep(&mut self, x: usize) -> Result<Option<(*mut u8, *mut u8)>> {
        let s = self.store;
        let i = s.index(self.layer, x)?;
        if !self.held.iter().any(|h| h.x == x && matches!(h.place, Place::Ram { .. })) {
            return Err(e(format!("expert {x} is not held in RAM")));
        }
        if !s.layers[self.layer].as_ref().is_some_and(|m| m.fits(s.hot_room)) {
            return Ok(None);
        }
        let mut c = s.lock();
        // (another pass may be bringing it)
        if c.hot.iter().any(|h| h.owner == i as u32) {
            return Ok(None);
        }
        let worth = |h: &Hot| if h.owner == NONE { -1.0 } else { c.hot_heat.of(h.owner as usize) };
        let Some((k, old)) = c.hot.iter().enumerate().filter(|h| h.1.pins == 0).map(|(k, h)| (k, worth(h))).min_by(|a, b| a.1.total_cmp(&b.1)) else { return Ok(None) };
        if old >= c.hot_heat.of(i) {
            return Ok(None);
        }
        let Cache { hot, hot_at, .. } = &mut *c;
        let h = &mut hot[k];
        if h.owner != NONE {
            hot_at[h.owner as usize] = NONE;
        }
        (h.owner, h.pins) = (i as u32, 1);
        self.coming.push((k as u32, i, false));
        Ok(Some((h.up as *mut u8, h.down as *mut u8)))
    }

    /// The whole of expert `x` has been copied to its place from `keep` (or the copy is queued and the guard outlives it)
    pub fn kept(&mut self, x: usize) -> Result<()> {
        let i = self.store.index(self.layer, x)?;
        let k = self.coming.iter_mut().find(|k| k.1 == i).ok_or_else(|| e(format!("expert {x} has no place coming")))?;
        k.2 = true;
        Ok(())
    }
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        let mut c = self.store.lock();
        for h in &self.held {
            match h.place {
                Place::Vram { .. } => c.hot[h.slot as usize].pins -= 1,
                Place::Ram { .. } => c.slots[h.slot as usize].pins -= 1,
            }
        }
        for &(k, i, there) in &self.coming {
            c.hot[k as usize].pins -= 1;
            if there {
                c.hot_at[i] = k;
                self.store.c.kept.fetch_add(1, Relaxed);
            } else {
                c.hot[k as usize].owner = NONE;
            }
        }
    }
}
