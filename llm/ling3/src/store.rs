//! Where the routed experts are (docs/ports/ling33.md): 142 GiB of them against 124 GiB of RAM and a 16 GB card. Two caches over the
//! file, each least-recently-used:
//!
//! - page-locked RAM slots, got a slab at a time as they are first wanted, up to the plan's share; an expert missing there is read into
//!   one past the page cache (O_DIRECT, its three matrices at once, the file's page offset kept so that the drive writes straight into
//!   the slot);
//! - VRAM slots, which the card's products read: an expert a pass routes to crosses there from its RAM slot (on the copy lane), or the
//!   host multiplies it where it lies.
//!
//! The scheme is deepseek41's store (llm/deepseek41/src/store.rs at 07696ea; engines do not link each other) with what its measurements
//! chose fixed: RAM slots in size classes, a decode step's copies only for experts used within its last 8 sweeps, a prompt's copies
//! the first to go, a prompt's reads past a full cache into staging slabs. This engine's: a prompt pass's experts placed in rounds
//! (`scan`, `round`), so that a layer's 512 need not all have a VRAM slot at once, and the prompt's work memory as the lent tail.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use nextcuda_core::{DevBuf, Gpu, HostBuf, Result};
use nextcuda_gguf::{GType, Gguf};

use crate::e;

pub const PAGE: usize = 4096;
const O_DIRECT: i32 = 0o40000;
/// Bytes of pinned RAM got at a time
const SLAB: usize = 1 << 30;
/// Reads at once (the drive reaches its speed from 8 to 16)
const READERS: usize = 16;
/// An expert's score is the count of its uses by decode steps, each worth half after so many steps
const HALF: f64 = 12.0;
/// A step's expert is copied to the card when its score beats the least wanted one's there by this factor (log 2)
const MARGIN: f64 = 0.25;
/// ... and multiplied there at once when the host has at least so many others of its layer meanwhile (else the copy is for later steps)
const BESIDE: usize = 3;
/// VRAM slots a prompt's experts take turns in
const RING: usize = 96;
/// VRAM priorities (`Lru::used` there): a prompt's copies in their order from 1, decode's experts by score from here on
const KEPT: u64 = 1 << 40;

/// One matrix of a layer's experts as the file has it
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GType,
    /// bytes an expert
    pub stride: usize,
    shard: usize,
    offset: u64,
}

impl Mat {
    fn of(f: &Gguf, name: &str) -> Result<Mat> {
        let t = f.tensor(name).ok_or_else(|| e(format!("{name} is missing")))?;
        let &[n, _, _] = &t.shape[..] else { return Err(e(format!("{name}: {} dimensions, want 3", t.shape.len()))) };
        if n == 0 || t.bytes % n != 0 {
            return Err(e(format!("{name}: {} bytes for {n} experts", t.bytes)));
        }
        Ok(Mat { ty: t.ty, stride: (t.bytes / n) as usize, shard: t.shard, offset: t.offset })
    }
    fn at(&self, x: usize) -> u64 {
        self.offset + (x * self.stride) as u64
    }
    /// what a RAM slot sets aside for it: whole pages around any skew
    fn room(&self) -> usize {
        self.stride.next_multiple_of(PAGE) + PAGE
    }
}

/// A layer's three matrices
#[derive(Clone, Copy, Debug)]
pub struct Moe {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

impl Moe {
    fn mats(&self) -> [&Mat; 3] {
        [&self.gate, &self.up, &self.down]
    }
    /// bytes a VRAM slot needs, each matrix on 256
    pub fn vram(&self) -> usize {
        self.mats().iter().map(|m| m.stride.next_multiple_of(256)).sum()
    }
}

/// An expert's matrices on the card
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub gate: u64,
    pub up: u64,
    pub down: u64,
    /// the copy that brings it there (None: there already)
    pub ticket: Option<i64>,
    /// its copy has just been started
    pub fresh: bool,
}

/// Where a routed expert is multiplied: on the card, or by the host where it lies in page-locked RAM (its three matrices; valid until
/// the store's next call that may read or evict)
#[derive(Clone, Copy, Debug)]
pub enum Where {
    Card(Place),
    Host([*const u8; 3]),
    /// for the host, once `land` has waited for the key's read
    Late([*const u8; 3], u32),
}
// SAFETY: the pointers are read only, by the call they are given to.
unsafe impl Send for Where {}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// decode steps' uses: found in VRAM, multiplied by the host, copied to the card
    pub vram_hits: u64,
    pub host: u64,
    pub uploads: u64,
    /// decode steps' experts that had to be read when they were wanted, and the seconds waited for those and for guesses still on their way
    pub demand_reads: u64,
    pub demand_s: f64,
    /// a decode step's guesses of the next layer's experts read while this one computed; of those, the ones that layer took
    pub fetched: u64,
    pub fetch_used: u64,
    /// guesses copied from RAM to the card before their layer asked; of those, the ones it took
    pub pushed: u64,
    pub push_used: u64,
    /// prompts: experts found in VRAM, copied there, multiplied by the host; read before their layer, ahead of it; seconds waited for each
    pub scan_hits: u64,
    pub scan_uploads: u64,
    pub scan_host: u64,
    pub scan_reads: u64,
    pub scan_read_s: f64,
    pub ahead: u64,
    pub ahead_wait_s: f64,
    pub read_bytes: u64,
    /// reads through the page cache (no direct read possible)
    pub cached_reads: u64,
}

/// Slots in classes, each class's in the order of their last use
struct Lru {
    /// key -> slot, slot -> its key, last use, class
    at: HashMap<u32, usize>,
    owner: Vec<Option<u32>>,
    used: Vec<u64>,
    class: Vec<u8>,
    /// a class's owned slots by (last use, slot), its free ones
    order: Vec<BTreeSet<(u64, usize)>>,
    free: Vec<Vec<usize>>,
}

impl Lru {
    fn new(classes: usize) -> Lru {
        Lru { at: HashMap::new(), owner: Vec::new(), used: Vec::new(), class: Vec::new(), order: vec![BTreeSet::new(); classes], free: vec![Vec::new(); classes] }
    }
    fn add_slots(&mut self, n: usize, class: usize) {
        let from = self.owner.len();
        self.owner.extend(std::iter::repeat_n(None, n));
        self.used.extend(std::iter::repeat_n(0, n));
        self.class.extend(std::iter::repeat_n(class as u8, n));
        self.free[class].extend((from..from + n).rev());
    }
    /// The slots from `n` on gone, with what they hold
    fn truncate(&mut self, n: usize) {
        for s in n..self.owner.len() {
            self.drop_slot(s);
        }
        self.owner.truncate(n);
        self.used.truncate(n);
        self.class.truncate(n);
        self.free.iter_mut().for_each(|f| f.retain(|s| *s < n));
    }
    /// A free slot of the class, else its least recently used one if that was before `before`
    fn victim(&self, class: usize, before: u64) -> Option<usize> {
        self.free[class].last().copied().or_else(|| self.order[class].first().filter(|x| x.0 < before).map(|x| x.1))
    }
    fn touch(&mut self, slot: usize, now: u64) {
        let c = self.class[slot] as usize;
        if self.owner[slot].is_some() {
            self.order[c].remove(&(self.used[slot], slot));
            self.order[c].insert((now, slot));
        }
        self.used[slot] = now;
    }
    fn take(&mut self, slot: usize, key: u32, now: u64) {
        self.drop_slot(slot);
        let c = self.class[slot] as usize;
        if self.free[c].last() == Some(&slot) {
            self.free[c].pop();
        } else {
            self.free[c].retain(|s| *s != slot);
        }
        self.owner[slot] = Some(key);
        self.at.insert(key, slot);
        self.used[slot] = now;
        self.order[c].insert((now, slot));
    }
    fn drop_slot(&mut self, slot: usize) {
        if let Some(old) = self.owner[slot].take() {
            let c = self.class[slot] as usize;
            self.at.remove(&old);
            self.order[c].remove(&(self.used[slot], slot));
            self.free[c].push(slot);
        }
    }
}

/// How often decode steps used each expert (layer by layer from the first routed one), over how many steps: what a load fills RAM and VRAM by
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub steps: f32,
    pub uses: Vec<f32>,
}

impl Profile {
    /// A line "ling3 profile STEPS EXPERTS", then a line of counts a layer
    pub fn read(p: &std::path::Path) -> std::result::Result<Profile, String> {
        let t = std::fs::read_to_string(p).map_err(|x| format!("{}: {x}", p.display()))?;
        let mut l = t.lines().filter(|l| !l.starts_with('#'));
        let bad = || format!("{}: not a ling3 expert profile", p.display());
        let head: Vec<&str> = l.next().ok_or_else(bad)?.split_whitespace().collect();
        let ["ling3", "profile", steps, _] = head[..] else { return Err(bad()) };
        let uses = l.flat_map(str::split_whitespace).map(|v| v.parse().map_err(|_| bad())).collect::<std::result::Result<_, _>>()?;
        Ok(Profile { steps: steps.parse().map_err(|_| bad())?, uses })
    }
    pub fn write(&self, p: &std::path::Path, experts: usize) -> std::io::Result<usize> {
        let mut t = format!("ling3 profile {} {experts}\n", self.steps);
        for l in self.uses.chunks(experts) {
            t += &l.iter().map(|v| ((v * 10.0).round() / 10.0).to_string()).collect::<Vec<_>>().join(" ");
            t += "\n";
        }
        let new = p.with_extension("new");
        std::fs::write(&new, t)?;
        std::fs::rename(&new, p)?;
        Ok(self.uses.iter().filter(|u| **u > 0.0).count())
    }
}

/// A score (log 2) as a priority in VRAM
fn priority(v: f64) -> u64 {
    KEPT + ((v + 64.0).max(0.0) * 1_048_576.0) as u64
}

/// A decode step's read of one expert into a RAM slot that is its already: what needs it waits for it (`land`)
struct Coming {
    slot: usize,
    job: Reading,
}

/// A prompt pass's reads of the next layer's experts into a staging slab while this layer computes
struct Ahead {
    layer: usize,
    buf: usize,
    /// the experts' places in the slab
    keys: HashMap<u32, usize>,
    job: Reading,
}

pub struct Store {
    gpu: Arc<Gpu>,
    /// the layer of the first experts; `layers[i]` is layer `first + i`'s
    pub first: usize,
    pub layers: Vec<Moe>,
    pub experts: usize,
    /// (first of the fields that hold memory reads go into: its threads end before that goes)
    readers: Readers,
    /// VRAM: one allocation of `nmain` slots of `vslot` bytes, then the tail: a prompt's work memory, whose whole slots are the cache's
    /// too while no prompt runs (`v`'s slots past `nmain`)
    vram: DevBuf,
    vslot: usize,
    v: Lru,
    nmain: usize,
    tail: usize,
    ntail: usize,
    tail_on: bool,
    /// a VRAM slot's last copy, and the card's last products known to read it (a prompt's), as tickets; the last call that used it
    landing: Vec<Option<i64>>,
    read: Vec<Option<i64>>,
    busy: Vec<u64>,
    /// the latest copy the card's stream has been told to wait for (it, and the lane's before it, need no more waiting there), the latest ticket seen
    awaited: i64,
    latest: i64,
    /// the slots that hold a prompt's copies (their priorities below KEPT), the last such priority given
    ring: usize,
    turn: u64,
    /// the last copy to the card's ticket (one copy lane: it fences all before it)
    last_copy: Option<i64>,
    /// RAM: slabs of page-aligned slots, each slab's slots of one size class: `csz[c]` bytes, up to `ccap[c]` of them, for the layers
    /// `lcls` puts in class c
    slabs: Vec<HostBuf>,
    lcls: Vec<u8>,
    csz: Vec<usize>,
    ccap: Vec<usize>,
    chave: Vec<usize>,
    bases: Vec<usize>,
    /// each RAM slot's slab and its offset there
    in_slab: Vec<(usize, usize)>,
    /// two layers' slots outside the cache, for a prompt pass's reads once the cache is full (a pass over every layer's experts in turn
    /// would else evict what the next pass wants first): each slab, its slots' start. The next layer's reads go into the one this
    /// layer does not use, while it computes
    stage: Option<[(HostBuf, usize); 2]>,
    /// the slab the current layer's staged experts are in, their places there, its layer
    staged: (usize, usize, HashMap<u32, usize>),
    ahead: Option<Ahead>,
    /// decode steps' reads under way, by expert
    coming: HashMap<u32, Coming>,
    /// the last guesses read, until the layer they were for asks
    guessed: (usize, Vec<u32>),
    /// those copied to the card for the next call
    pushed: std::collections::HashSet<u32>,
    /// the largest slot (a staging slot's size)
    hslot: usize,
    h: Lru,
    /// where an expert's matrices start in its RAM or staging slot (the skew inside the first page)
    hoff: HashMap<u32, [usize; 3]>,
    tick: u64,
    /// decode steps so far; each expert's score at its last use, as log2 (score) + steps / HALF (falling with time by itself)
    steps: u64,
    score: Vec<f64>,
    pub stats: Stats,
    /// the reads that fill RAM at the load: layer (from the first), experts and slots
    filling: Vec<(usize, Vec<(u32, usize)>, Reading)>,
    /// each expert's uses by decode steps since the load, and those of earlier runs
    uses: Vec<u32>,
    profile: Option<Profile>,
    /// NS_LING3_TRACE: what each pass asked for, for offline replays of the caches
    trace: Option<std::io::BufWriter<File>>,
}

impl Store {
    /// Layers `first ..  n_layer`'s expert tensors, page-locked RAM for `ram_bytes` of them at most, got now, and the reads that fill it begun: by
    /// `profile`'s counts (`Profile::read`), the most used first. The card's part comes with `card`
    pub fn open(f: &Gguf, gpu: &Arc<Gpu>, first: usize, n_layer: usize, ram_bytes: u64, classes_n: usize, profile: Option<Profile>) -> Result<Store> {
        let layers: Vec<Moe> = (first..n_layer).map(|il| {
            let m = |n: &str| Mat::of(f, &format!("blk.{il}.ffn_{n}_exps.weight"));
            Ok(Moe { gate: m("gate")?, up: m("up")?, down: m("down")? })
        }).collect::<Result<_>>()?;
        let experts = f.tensor(&format!("blk.{first}.ffn_gate_exps.weight")).map_or(0, |t| t.shape[0] as usize);
        let vslot = layers.iter().map(Moe::vram).max().unwrap_or(1);
        let rooms: Vec<usize> = layers.iter().map(|l| l.mats().iter().map(|m| m.room()).sum()).collect();
        let hslot = rooms.iter().copied().max().unwrap_or(1);
        // two layers' staging slots out of the same budget
        let staging = 2 * experts * hslot;
        let (lcls, csz) = classes(&rooms, classes_n);
        let cache = (ram_bytes as usize).saturating_sub(staging);
        let ccap = caps(&lcls, &csz, cache);
        if ccap.iter().any(|&c| c < experts) {
            return Err(e(format!("room for {ccap:?} experts in {:.1} GiB of page-locked RAM: a layer's {experts} need to fit", ram_bytes as f64 / (1u64 << 30) as f64)));
        }
        let mut direct = Vec::new();
        let mut plain = Vec::new();
        for p in &f.paths {
            plain.push(File::open(p).map_err(|x| e(format!("{}: {x}", p.display())))?);
            direct.push(std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p).ok());
        }
        // the staging slabs first, before the RAM slots take what the driver will pin
        let slab = || -> Result<(HostBuf, usize)> {
            let mut s = HostBuf::new(gpu, experts * hslot + PAGE)?;
            let start = s.as_mut_slice().as_mut_ptr() as usize;
            Ok((s, start.next_multiple_of(PAGE) - start))
        };
        let stage = Some([slab()?, slab()?]);
        let (n, csz_n) = (layers.len() * experts, csz.len());
        let mut s = Store { gpu: gpu.clone(), first, layers, experts, readers: Readers::new(direct, plain)?, vram: DevBuf::new(gpu, 256)?, vslot, v: Lru::new(1), nmain: 0, tail: 0, ntail: 0, tail_on: true,
                            last_copy: None, slabs: Vec::new(), chave: vec![0; csz.len()], lcls, csz, ccap, bases: Vec::new(), in_slab: Vec::new(), stage, staged: (usize::MAX, 0, HashMap::new()),
                            ahead: None, coming: HashMap::new(), guessed: (usize::MAX, Vec::new()), pushed: Default::default(), hslot, h: Lru::new(csz_n), hoff: HashMap::new(), tick: 8 + n as u64, steps: 0,
                            score: vec![f64::NEG_INFINITY; n], landing: Vec::new(), read: Vec::new(), busy: Vec::new(), awaited: 0, latest: 0, ring: 0, turn: 0, stats: Stats::default(),
                            filling: Vec::new(), uses: vec![0; n], profile: profile.filter(|p| p.uses.len() == n),
                            trace: std::env::var_os("NS_LING3_TRACE").and_then(|p| File::create(p).ok()).map(std::io::BufWriter::new) };
        for c in 0..csz_n {
            while s.grow(c) {}
        }
        s.fill();
        Ok(s)
    }

    /// The experts most used by the profile (none: some of every layer) on their way into RAM, the least used the first to go
    fn fill(&mut self) {
        let count = |k: usize| self.profile.as_ref().map_or(0.0, |p| p.uses[k]);
        let mut order: Vec<usize> = (0..self.uses.len()).collect();
        // (unused ones: every layer's in turn)
        order.sort_by(|&a, &b| count(b).total_cmp(&count(a)).then((a % self.experts).cmp(&(b % self.experts))).then(a.cmp(&b)));
        let mut by_layer: Vec<Vec<(u32, usize)>> = vec![Vec::new(); self.layers.len()];
        for (rank, &k) in order.iter().enumerate() {
            let l = k / self.experts;
            let c = self.lcls[l] as usize;
            if let Some(&s) = self.h.free[c].last() {
                self.h.take(s, k as u32, (order.len() - rank) as u64);
                by_layer[l].push((k as u32, s));
            }
        }
        for (l, v) in by_layer.into_iter().enumerate().filter(|x| !x.1.is_empty()) {
            let reads: Vec<(u32, usize)> = v.iter().map(|&(k, s)| (k, self.bases[s])).collect();
            let r = self.readers.start(&self.layers[l], l * self.experts, &reads, false);
            self.filling.push((l, v, r));
        }
    }

    /// The card's part: VRAM for `vram_bytes` of experts beside a tail of `tail` bytes; the reads `open` began waited for, and the most used experts
    /// copied there
    pub fn card(&mut self, vram_bytes: u64, tail: usize) -> Result<()> {
        let nv = (vram_bytes / self.vslot as u64) as usize;
        if nv < 64 {
            return Err(e(format!("room for {nv} experts in VRAM: at least 64 (fewer dense layers on the card, a smaller context or fewer bits: NS_LING3_DENSE)")));
        }
        self.tail = tail.next_multiple_of(256);
        self.ntail = self.tail / self.vslot;
        self.nmain = nv;
        self.vram = DevBuf::new(&self.gpu, nv * self.vslot + self.tail)?;
        let n = nv + self.ntail;
        self.v.add_slots(n, 0);
        (self.landing, self.read, self.busy) = (vec![None; n], vec![None; n], vec![0; n]);
        for (l, slots, r) in std::mem::take(&mut self.filling) {
            match r.wait() {
                Ok(r) => {
                    let m = self.layers[l];
                    self.landed(&m, r);
                }
                Err(x) => {
                    slots.iter().for_each(|&(_, s)| self.h.drop_slot(s));
                    return Err(e(format!("reading layer {}'s experts: {x}", l + self.first)));
                }
            }
        }
        self.stats = Stats::default();
        let Some(p) = &self.profile else { return Ok(()) };
        // an expert's score as if it had been used at the profile's rate, at half weight: decode's own uses soon count more
        let steady = 0.5 / (1.0 - (-1.0 / HALF).exp2());
        let mut top: Vec<(f64, usize)> = p.uses.iter().enumerate().filter(|x| *x.1 > 0.0).map(|(k, &u)| ((u as f64 / p.steps.max(1.0) as f64 * steady).log2(), k)).collect();
        top.iter().for_each(|&(v, k)| self.score[k] = v);
        top.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (v, k) in top.into_iter().filter(|x| self.h.at.contains_key(&(x.1 as u32))).take(n).collect::<Vec<_>>() {
            let Some(&s) = self.v.free[0].last() else { break };
            self.v.take(s, k as u32, priority(v));
            self.copy(k / self.experts + self.first, k as u32, s, &[])?;
        }
        if let Some(t) = self.last_copy {
            self.gpu.wait_ticket(t)?;
        }
        self.landing.fill(None);
        Ok(())
    }

    /// What decode steps used so far, with half of what the profile it was loaded with had: the next load's
    pub fn profile(&self) -> Profile {
        let old = self.profile.as_ref();
        Profile { steps: self.steps as f32 + old.map_or(0.0, |p| p.steps / 2.0), uses: self.uses.iter().enumerate().map(|(k, &u)| u as f32 + old.map_or(0.0, |p| p.uses[k] / 2.0)).collect() }
    }

    /// VRAM slots now, those a prompt leaves, RAM slots so far and at most
    pub fn slots(&self) -> (usize, usize, usize, usize) {
        (self.v.owner.len(), self.nmain, self.h.owner.len(), self.ccap.iter().sum())
    }

    /// The prompt's work memory: its experts out of the cache first, then the copies into it and the card's products reading it waited for
    pub fn take_tail(&mut self) -> Result<DevBuf> {
        if self.tail_on {
            self.join_all()?;
            self.ring -= (self.nmain..self.v.owner.len()).filter(|&s| self.v.owner[s].is_some() && self.v.used[s] < KEPT).count();
            self.v.truncate(self.nmain);
            self.tail_on = false;
            if let Some(t) = self.last_copy {
                self.gpu.wait_ticket(t)?;
            }
            self.gpu.sync()?;
        }
        self.vram.view(self.nmain * self.vslot, self.tail)
    }

    /// After a prompt: the work memory's slots back in the cache, empty (a copy into one waits for the card's queue as any copy does)
    pub fn lend_tail(&mut self) {
        if !self.tail_on {
            self.v.add_slots(self.ntail, 0);
            for s in self.nmain..self.nmain + self.ntail {
                // (the prompt's work there is queued: a copy into it comes after)
                (self.landing[s], self.read[s], self.busy[s]) = (None, None, 0);
            }
            self.tail_on = true;
        }
    }

    /// After an error: every copy and product queued so far waited for, so that nothing they use is given out again under them
    pub fn drain(&mut self) -> Result<()> {
        if let Some(t) = self.last_copy {
            self.gpu.wait_ticket(t)?;
        }
        self.gpu.sync()
    }

    fn key(&self, layer: usize, x: usize) -> u32 {
        ((layer - self.first) * self.experts + x) as u32
    }

    fn moe(&self, layer: usize) -> Moe {
        self.layers[layer - self.first]
    }

    /// One more slab of RAM slots of class `c`, if its cap allows and the driver gives it
    fn grow(&mut self, c: usize) -> bool {
        let (have, cap, sz) = (self.chave[c], self.ccap[c], self.csz[c]);
        if have >= cap {
            return false;
        }
        let n = (SLAB / sz).max(1).min(cap - have);
        let Ok(mut b) = HostBuf::new(&self.gpu, n * sz + PAGE) else {
            // (the driver pins no more: what there is, is the cache)
            self.ccap[c] = have;
            return false;
        };
        let start = b.as_mut_slice().as_mut_ptr() as usize;
        let base = start.next_multiple_of(PAGE);
        self.slabs.push(b);
        for i in 0..n {
            self.bases.push(base + i * sz);
            self.in_slab.push((self.slabs.len() - 1, base - start + i * sz));
        }
        self.chave[c] += n;
        self.h.add_slots(n, c);
        true
    }

    /// A free RAM slot for layer `layer`'s experts (growing its class if it may), or none
    fn free_slot(&mut self, layer: usize) -> Option<usize> {
        let c = self.lcls[layer - self.first] as usize;
        if self.h.free[c].is_empty() && !self.grow(c) {
            return None;
        }
        self.h.free[c].last().copied()
    }

    /// How many of the last guesses this layer takes
    fn settle(&mut self, layer: usize, ids: &[usize]) {
        if self.guessed.0 == layer {
            self.stats.fetch_used += ids.iter().filter(|&&x| self.guessed.1.contains(&self.key(layer, x))).count() as u64;
        }
        self.guessed.0 = usize::MAX;
    }

    /// A trace's record: what (0 a decode step's experts, 1 its guess of a layer's, 2 a prompt pass's), layer, how many, the ids (u16)
    fn note(&mut self, what: u8, layer: usize, ids: &[usize]) {
        use std::io::Write;
        if let Some(t) = &mut self.trace {
            let mut b = vec![what, layer as u8];
            b.extend((ids.len() as u16).to_le_bytes());
            ids.iter().for_each(|x| b.extend((*x as u16).to_le_bytes()));
            let _ = t.write_all(&b);
        }
    }

    /// The bytes of an expert in RAM: its buffer (None: a RAM slot's slab, given) and offset there, its address
    fn lies(&self, k: u32) -> Option<(Option<usize>, usize, usize)> {
        if let Some(&j) = self.staged.2.get(&k) {
            let (b, off) = &self.stage.as_ref()?[self.staged.1];
            return Some((None, off + j * self.hslot, b.as_slice().as_ptr() as usize + off + j * self.hslot));
        }
        let &hs = self.h.at.get(&k)?;
        let (sl, b) = self.in_slab[hs];
        Some((Some(sl), b, self.bases[hs]))
    }

    /// The copy of layer `layer`'s expert `k` into VRAM slot `s`, after the card's queue `after`
    fn copy(&mut self, layer: usize, k: u32, s: usize, after: &[i64]) -> Result<i64> {
        let moe = self.moe(layer);
        let offs = *self.hoff.get(&k).ok_or_else(|| e("an expert whose bytes are nowhere in RAM"))?;
        let (slab, base, _) = self.lies(k).ok_or_else(|| e("an expert neither in VRAM nor in RAM"))?;
        let mut at = s * self.vslot;
        let mut last = 0;
        for (m, off) in moe.mats().iter().zip(offs) {
            let src = match slab {
                Some(sl) => &self.slabs[sl],
                None => &self.stage.as_ref().ok_or_else(|| e("no staging slabs"))?[self.staged.1].0,
            };
            last = self.vram.copy_from_host_async(at, src, base + off, m.stride, after)?;
            if last != 0 {
                self.last_copy = Some(last);
            }
            at += m.stride.next_multiple_of(256);
        }
        self.landing[s] = Some(last).filter(|&t| t != 0);
        self.latest = self.latest.max(last);
        Ok(last)
    }

    /// A slot of VRAM for expert `k` with priority `p`: a free one, else one below `below` that no use of this call `now` is in - a prompt's (`ring`: once
    /// it has its share of slots, else decode's least wanted)
    fn vram_slot(&mut self, below: u64, now: u64, ring: bool) -> Option<usize> {
        let s = match self.v.free[0].last() {
            Some(&s) => s,
            None => {
                let from = if ring && self.ring < RING { KEPT } else { 0 };
                // (a decode call's may still wait to be read until the next one is over: a unit's `fresh` experts are multiplied when it closes)
                let (busy, free) = (&self.busy, if ring { now } else { now - 1 });
                let o = &self.v.order[0];
                o.range((from, 0)..).find(|x| busy[x.1] < free).or_else(|| o.iter().find(|x| busy[x.1] < free)).filter(|x| x.0 < below).map(|x| x.1)?
            }
        };
        self.leave(s);
        Some(s)
    }

    /// VRAM slot `s` emptied
    fn leave(&mut self, s: usize) {
        if self.v.owner[s].is_some() && self.v.used[s] < KEPT {
            self.ring -= 1;
        }
        self.v.drop_slot(s);
    }

    /// VRAM slot `s`'s expert wanted by a decode step with score `p`
    fn keep(&mut self, s: usize, p: u64) {
        if self.v.used[s] < KEPT {
            self.ring -= 1;
        }
        self.v.touch(s, p);
    }

    /// The use of expert `k` by the step under way: its priority in VRAM now
    fn scored(&mut self, k: u32) -> u64 {
        let t = self.steps as f64 / HALF;
        self.uses[k as usize] += 1;
        let v = &mut self.score[k as usize];
        *v = t + (1.0 + (*v - t).exp2()).log2();
        priority(*v)
    }

    /// A ticket still worth waiting for: tickets are events kept in a ring of 4,096, and one so far back is long done
    fn live(&self, t: Option<i64>) -> Option<i64> {
        t.filter(|&t| t != 0 && self.latest - t < 2000)
    }

    /// Slot `s` as the products of the caller, who has the stream wait for its ticket, read it
    fn place_of(&mut self, layer: usize, s: usize, fresh: bool) -> Place {
        let ticket = self.live(self.landing[s]).filter(|&t| t > self.awaited);
        // (a `fresh` one's copy is waited for later than what else this call or the next launches: those must wait for theirs themselves)
        if !fresh {
            self.awaited = self.awaited.max(ticket.unwrap_or(0));
        }
        let moe = self.moe(layer);
        let base = self.vram.ptr() as u64 + (s * self.vslot) as u64;
        let g = moe.gate.stride.next_multiple_of(256) as u64;
        Place { gate: base, up: base + g, down: base + g + moe.up.stride.next_multiple_of(256) as u64, ticket, fresh }
    }

    fn host_of(&self, k: u32) -> Result<Where> {
        let offs = self.hoff.get(&k).ok_or_else(|| e("an expert whose bytes are nowhere in RAM"))?;
        let (_, _, addr) = self.lies(k).ok_or_else(|| e("an expert neither in VRAM nor in RAM"))?;
        Ok(Where::Host(std::array::from_fn(|i| (addr + offs[i]) as *const u8)))
    }

    /// A decode step's experts `ids` of layer `layer`, in that order (a few rows' at most): each on the card, or where it lies in RAM. Those
    /// missing in both are read first. `follow`: of those not in VRAM the most wanted one is copied there when decode has wanted it more than what
    /// it replaces. `link`: this share of the others, the most wanted first, crosses too, into the slots least wanted: for a pass in which the card
    /// waits for the host
    #[allow(clippy::too_many_arguments)]
    pub fn place(&mut self, layer: usize, ids: &[usize], follow: bool, link: f32) -> Result<Vec<Where>> {
        self.settle(layer, ids);
        self.note(0, layer, ids);
        self.staged = (usize::MAX, 0, HashMap::new());
        self.tick += 1;
        self.steps += u64::from(layer == self.first);
        let now = self.tick;
        let prio: Vec<u64> = ids.iter().map(|&x| self.scored(self.key(layer, x))).collect();
        let mut miss: Vec<usize> = Vec::new();
        for (i, &x) in ids.iter().enumerate() {
            let k = self.key(layer, x);
            // (an expert in VRAM is not a use of its bytes in RAM: those of one that stays there make room)
            if let Some(&s) = self.v.at.get(&k) {
                self.stats.push_used += u64::from(self.pushed.contains(&k));
                self.keep(s, prio[i]);
                self.busy[s] = now;
                continue;
            }
            miss.push(i);
            if let Some(&s) = self.h.at.get(&k) {
                self.h.touch(s, now);
            }
        }
        self.pushed.clear();
        for &i in &miss {
            let k = self.key(layer, ids[i]);
            if self.h.at.contains_key(&k) {
                continue;
            }
            // (the host may still be at the products of the call before: two units of a pass, `Model::staggered`)
            let slot = self.ram_slot(layer, now - 1)?.ok_or_else(|| e("no RAM slot free for an expert"))?;
            self.h.take(slot, k, now);
            self.stats.demand_reads += 1;
            self.begin(layer, k, slot, true);
        }
        // what has landed meanwhile (guesses of any layer) needs no waiting
        let done: Vec<u32> = self.coming.iter().filter(|c| c.1.job.done()).map(|c| *c.0).collect();
        self.land(&done)?;
        // the copy: on the way while the host has the others
        let mut come = None;
        if let Some(&i) = miss.iter().filter(|&&i| !self.coming.contains_key(&self.key(layer, ids[i]))).max_by_key(|&&i| prio[i]).filter(|_| follow) {
            if let Some(s) = self.vram_slot(prio[i].saturating_sub((MARGIN * 1_048_576.0) as u64), now, false) {
                let k = self.key(layer, ids[i]);
                // (the slot's last readers are queued before this: the copy waits for them)
                let after: Vec<i64> = self.gpu.ticket()?.into_iter().collect();
                self.latest = self.latest.max(after.first().copied().unwrap_or(0));
                self.v.take(s, k, prio[i]);
                self.busy[s] = now;
                self.stats.uploads += 1;
                if let Err(x) = self.copy(layer, k, s, &after) {
                    self.leave(s);
                    return Err(x);
                }
                come = Some((i, miss.len() > BESIDE));
            }
        }
        let mut crossed: Vec<usize> = come.iter().filter(|c| c.1).map(|c| c.0).collect();
        let more = ((miss.len() as f32 * link).round() as usize).saturating_sub(crossed.len());
        if more > 0 {
            let mut left: Vec<usize> = miss.iter().copied().filter(|&i| come.is_none_or(|c| c.0 != i) && !self.coming.contains_key(&self.key(layer, ids[i]))).collect();
            left.sort_by_key(|&i| (std::cmp::Reverse(prio[i]), i));
            for &i in left.iter().take(more) {
                let k = self.key(layer, ids[i]);
                let Some(s) = self.vram_slot(u64::MAX, now, false) else { break };
                let after: Vec<i64> = self.gpu.ticket()?.into_iter().collect();
                self.latest = self.latest.max(after.first().copied().unwrap_or(0));
                self.v.take(s, k, prio[i]);
                self.busy[s] = now;
                self.stats.uploads += 1;
                if let Err(x) = self.copy(layer, k, s, &after) {
                    self.leave(s);
                    return Err(x);
                }
                crossed.push(i);
            }
        }
        let mut out = Vec::with_capacity(ids.len());
        for (i, &x) in ids.iter().enumerate() {
            let k = self.key(layer, x);
            match self.v.at.get(&k).copied() {
                Some(s) if come != Some((i, false)) => {
                    let fresh = crossed.contains(&i);
                    self.stats.vram_hits += u64::from(!fresh);
                    out.push(Where::Card(self.place_of(layer, s, fresh)));
                }
                _ => {
                    self.stats.host += 1;
                    out.push(match self.host_of(k)? {
                        Where::Host(p) if self.coming.contains_key(&k) => Where::Late(p, k),
                        w => w,
                    });
                }
            }
        }
        Ok(out)
    }

    /// The first `n` of the guesses `ids` (the likeliest first) of layer `layer` that lie in RAM and not on the card start their way there, into the
    /// slots least wanted. For the time between a layer's host products and the next one's, when nothing else reads RAM: the next `place` finds them
    pub fn push(&mut self, layer: usize, ids: &[usize], n: usize) -> Result<()> {
        let now = self.tick;
        let go: Vec<u32> = ids.iter().map(|&x| self.key(layer, x)).filter(|k| !self.v.at.contains_key(k) && !self.coming.contains_key(k)).filter(|k| self.h.at.contains_key(k)).take(n).collect();
        for k in go {
            let Some(s) = self.vram_slot(u64::MAX, now, false) else { break };
            // (its RAM slot is the copy's source: not one the next call may give away)
            let hs = self.h.at[&k];
            self.h.touch(hs, now + 1);
            let after: Vec<i64> = self.gpu.ticket()?.into_iter().collect();
            self.latest = self.latest.max(after.first().copied().unwrap_or(0));
            // (its score as it stands: this is no use of it yet)
            self.v.take(s, k, priority(self.score[k as usize]).max(KEPT));
            self.busy[s] = now + 1;
            if let Err(x) = self.copy(layer, k, s, &after) {
                self.leave(s);
                return Err(x);
            }
            self.stats.pushed += 1;
            self.pushed.insert(k);
        }
        Ok(())
    }

    /// A RAM slot for one of the layer's experts: a free one, or the least recently used before `before` (none: all are in use)
    fn ram_slot(&mut self, layer: usize, before: u64) -> Result<Option<usize>> {
        if let Some(s) = self.free_slot(layer) {
            return Ok(Some(s));
        }
        let Some(s) = self.h.victim(self.lcls[layer - self.first] as usize, before) else { return Ok(None) };
        // (a read still on its way there - one never asked for since - ends first)
        if let Some(k) = self.h.owner[s].filter(|k| self.coming.contains_key(k)) {
            self.land(&[k])?;
        }
        Ok(Some(s))
    }

    /// Starts reading expert `k` of the layer into RAM slot `slot`
    fn begin(&mut self, layer: usize, k: u32, slot: usize, front: bool) {
        let job = self.readers.start(&self.moe(layer), (layer - self.first) * self.experts, &[(k, self.bases[slot])], front);
        self.hoff.extend(job.offs.iter().copied());
        self.coming.insert(k, Coming { slot, job });
    }

    /// Where an expert lies: 0 the card, 1 RAM (or on its way there), 2 only the file
    pub fn tier(&self, layer: usize, x: usize) -> u8 {
        let k = self.key(layer, x);
        if self.v.at.contains_key(&k) { 0 } else if self.h.at.contains_key(&k) { 1 } else { 2 }
    }

    /// What to wait for before these experts' bytes are used, without the store (their reads are registered by a later call)
    pub fn landings(&self, keys: &[u32]) -> Vec<Landing> {
        keys.iter().filter_map(|k| self.coming.get(k)).map(|c| Landing(c.job.batch.clone())).collect()
    }

    /// Waits for these experts' reads
    pub fn land(&mut self, keys: &[u32]) -> Result<()> {
        let t0 = Instant::now();
        let mut bad = None;
        for k in keys {
            let Some(c) = self.coming.remove(k) else { continue };
            let l = *k as usize / self.experts;
            match c.job.wait() {
                Ok(r) => {
                    let m = self.layers[l];
                    self.landed(&m, r);
                }
                Err(x) => {
                    self.h.drop_slot(c.slot);
                    bad = Some(e(format!("reading an expert of layer {}: {x}", l + self.first)));
                }
            }
        }
        self.stats.demand_s += t0.elapsed().as_secs_f64();
        bad.map_or(Ok(()), Err)
    }

    fn join_all(&mut self) -> Result<()> {
        let all: Vec<u32> = self.coming.keys().copied().collect();
        self.land(&all)
    }

    /// A prompt pass comes to layer `layer`, all of whose experts `ids` it will multiply: those in neither cache read now (what was read ahead
    /// is waited for), into free RAM slots, or once RAM is full into a staging slab. With `ahead`, the next layer's uncached experts
    /// (all of them) start their way into the other slab. The previous layer's products are done with (its router was read)
    pub fn scan(&mut self, layer: usize, ids: &[usize], ahead: bool) -> Result<()> {
        self.settle(layer, ids);
        self.join_all()?;
        self.note(2, layer, ids);
        self.tick += 1;
        let now = self.tick;
        let mut staged = (layer, 0, HashMap::new());
        if let Some(a) = self.ahead.take() {
            let t0 = Instant::now();
            let r = a.job.wait().map_err(|x| e(format!("reading layer {}'s experts ahead: {x}", a.layer)))?;
            self.stats.ahead_wait_s += t0.elapsed().as_secs_f64();
            self.stats.ahead += r.0.len() as u64;
            let m = self.moe(a.layer);
            self.landed(&m, r);
            if a.layer == layer {
                staged = (layer, a.buf, a.keys);
            }
        } else if self.staged.0 != usize::MAX {
            // (a layer whose reads were not ahead: into the slab the last one did not use)
            staged.1 = 1 - self.staged.1;
        }
        self.staged = staged;
        for &x in ids {
            let k = self.key(layer, x);
            if let Some(&s) = self.h.at.get(&k) {
                self.h.touch(s, now);
            }
        }
        let (mut reads, mut slots) = (Vec::new(), Vec::new());
        for &x in ids {
            let k = self.key(layer, x);
            if self.v.at.contains_key(&k) || self.h.at.contains_key(&k) || self.staged.2.contains_key(&k) {
                continue;
            }
            if let Some(slot) = self.free_slot(layer) {
                self.h.take(slot, k, now);
                slots.push((k, slot));
                reads.push((k, self.bases[slot]));
            } else {
                let j = self.staged.2.len();
                reads.push((k, self.stage_at(self.staged.1, j)?));
                self.staged.2.insert(k, j);
            }
        }
        if !reads.is_empty() {
            let (t0, moe) = (Instant::now(), self.moe(layer));
            self.stats.scan_reads += reads.len() as u64;
            match self.readers.start(&moe, (layer - self.first) * self.experts, &reads, true).wait() {
                Ok(r) => self.landed(&moe, r),
                Err(x) => {
                    slots.iter().for_each(|&(_, s)| self.h.drop_slot(s));
                    self.staged = (usize::MAX, 0, HashMap::new());
                    return Err(e(format!("reading layer {layer}'s experts: {x}")));
                }
            }
            self.stats.scan_read_s += t0.elapsed().as_secs_f64();
        }
        let nl = layer + 1;
        if ahead && nl < self.first + self.layers.len() && self.full(nl) {
            let nb = 1 - self.staged.1;
            let (mut keys, mut reads) = (HashMap::new(), Vec::new());
            for x in 0..self.experts {
                let k = self.key(nl, x);
                if !self.v.at.contains_key(&k) && !self.h.at.contains_key(&k) {
                    reads.push((k, self.stage_at(nb, keys.len())?));
                    keys.insert(k, keys.len());
                }
            }
            if !reads.is_empty() {
                // (the slab stays until the store's next scan or its drop, which wait for this first)
                let job = self.readers.start(&self.moe(nl), (nl - self.first) * self.experts, &reads, false);
                self.ahead = Some(Ahead { layer: nl, buf: nb, keys, job });
            }
        }
        Ok(())
    }

    /// Whether an expert is in VRAM now
    pub fn in_vram(&self, layer: usize, x: usize) -> bool {
        self.v.at.contains_key(&self.key(layer, x))
    }

    /// The most experts a round may bring
    pub fn round_max(&self) -> usize {
        (self.nmain / 4).min(self.experts)
    }

    /// After `scan`: these of the layer's experts on the card, the missing ones copied there (at most `round_max` a call) into the slots the prompts'
    /// copies take turns in. Once the products that read them are queued, `queued` must be told
    pub fn round(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<Place>> {
        self.tick += 1;
        let now = self.tick;
        for &x in ids {
            if let Some(&s) = self.v.at.get(&self.key(layer, x)) {
                self.busy[s] = now;
            }
        }
        let mut out = Vec::with_capacity(ids.len());
        for &x in ids {
            let k = self.key(layer, x);
            if let Some(&s) = self.v.at.get(&k) {
                self.stats.scan_hits += 1;
                out.push(self.place_of(layer, s, false));
                continue;
            }
            let s = self.vram_slot(u64::MAX, now, true).ok_or_else(|| e("no VRAM slot free for an expert"))?;
            // (what may still read or write the slot: the products `queued` told of, a copy no product waited for)
            let after: Vec<i64> = [self.live(self.read[s]), self.live(self.landing[s])].into_iter().flatten().collect();
            self.turn += 1;
            self.v.take(s, k, self.turn);
            self.ring += 1;
            self.busy[s] = now;
            self.stats.scan_uploads += 1;
            match self.copy(layer, k, s, &after) {
                Ok(_) => out.push(self.place_of(layer, s, false)),
                Err(x) => {
                    self.leave(s);
                    return Err(x);
                }
            }
        }
        Ok(out)
    }

    /// The products of the last `round` are queued: its slots may be written after them
    pub fn queued(&mut self) -> Result<()> {
        let (t, now) = (self.gpu.ticket()?, self.tick);
        self.latest = self.latest.max(t.unwrap_or(0));
        self.busy.iter().zip(&mut self.read).filter(|x| *x.0 == now).for_each(|x| *x.1 = t);
        Ok(())
    }

    /// After `scan`: where these experts lie in RAM, for the host (until the store's next call but `round`)
    pub fn hosts(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<[*const u8; 3]>> {
        self.stats.scan_host += ids.len() as u64;
        ids.iter().map(|&x| match self.host_of(self.key(layer, x))? {
            Where::Host(p) => Ok(p),
            _ => Err(e("an expert of the host's elsewhere")),
        }).collect()
    }

    /// A decode step's guess of layer `layer`'s experts (the next layer's router on this layer's input): those in neither cache start their way into
    /// RAM slots while this layer computes. The slots taken are none a call since the last but one has used (this layer's host products
    /// and copies read theirs; the ones before are done)
    pub fn prefetch(&mut self, layer: usize, ids: &[usize]) -> Result<()> {
        self.note(1, layer, ids);
        let now = self.tick;
        self.guessed = (layer, Vec::new());
        for &x in ids {
            let k = self.key(layer, x);
            if self.v.at.contains_key(&k) || self.h.at.contains_key(&k) {
                continue;
            }
            let Some(slot) = self.ram_slot(layer, now - 1)? else { break };
            self.h.take(slot, k, now);
            self.stats.fetched += 1;
            self.guessed.1.push(k);
            self.begin(layer, k, slot, false);
        }
        Ok(())
    }

    /// Whether layer `layer`'s RAM class has all its slots, none free
    fn full(&self, layer: usize) -> bool {
        let c = self.lcls[layer - self.first] as usize;
        self.chave[c] >= self.ccap[c] && self.h.free[c].is_empty()
    }

    /// Slot j of staging slab b
    fn stage_at(&self, b: usize, j: usize) -> Result<usize> {
        let (s, off) = &self.stage.as_ref().ok_or_else(|| e("no staging slabs"))?[b];
        Ok(s.as_slice().as_ptr() as usize + off + j * self.hslot)
    }

    /// A batch's experts are there: where, and how much was read
    fn landed(&mut self, moe: &Moe, r: (Vec<(u32, [usize; 3])>, u64)) {
        self.stats.read_bytes += r.0.len() as u64 * moe.mats().iter().map(|m| m.stride as u64).sum::<u64>();
        self.stats.cached_reads += r.1;
        self.hoff.extend(r.0);
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // the reads under way write into slabs that go now (a batch's drop waits for it)
        self.ahead = None;
        self.coming.clear();
        self.filling.clear();
    }
}

/// Reads of whole pages into page-aligned memory, by threads that stay (a decode step starts a few reads a layer)
struct Readers {
    sh: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

struct Shared {
    /// (shard, page offset in the file, address, bytes needed; the batch it belongs to), whether to stop
    jobs: Mutex<(VecDeque<(One, Arc<Batch>)>, bool)>,
    work: Condvar,
    direct: Vec<Option<File>>,
    plain: Vec<File>,
}

#[derive(Clone, Copy)]
struct One {
    shard: usize,
    at: u64,
    to: usize,
    need: usize,
}

/// Reads started together
struct Batch {
    left: Mutex<(usize, Option<String>)>,
    done: Condvar,
    cached: AtomicU64,
}

/// A read someone beside the store waits for
pub struct Landing(Arc<Batch>);

impl Landing {
    pub fn wait(&self) -> Result<()> {
        let mut l = self.0.left.lock().unwrap_or_else(|x| x.into_inner());
        while l.0 > 0 {
            l = self.0.done.wait(l).unwrap_or_else(|x| x.into_inner());
        }
        l.1.as_ref().map_or(Ok(()), |x| Err(e(format!("reading an expert: {x}"))))
    }
}

/// A batch under way: waited for with `wait`, and at the latest in its drop (the memory it writes stays until then)
struct Reading {
    batch: Arc<Batch>,
    /// each expert and its matrices' places in its slot
    offs: Vec<(u32, [usize; 3])>,
}

impl Reading {
    fn join(&self) -> std::result::Result<(), String> {
        let mut l = self.batch.left.lock().unwrap_or_else(|x| x.into_inner());
        while l.0 > 0 {
            l = self.batch.done.wait(l).unwrap_or_else(|x| x.into_inner());
        }
        l.1.take().map_or(Ok(()), Err)
    }
    fn done(&self) -> bool {
        self.batch.left.lock().unwrap_or_else(|x| x.into_inner()).0 == 0
    }
    /// Its experts' places and the reads that went through the page cache
    fn wait(mut self) -> std::result::Result<(Vec<(u32, [usize; 3])>, u64), String> {
        self.join()?;
        Ok((std::mem::take(&mut self.offs), self.batch.cached.load(Relaxed)))
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

impl Readers {
    fn new(direct: Vec<Option<File>>, plain: Vec<File>) -> Result<Readers> {
        let sh = Arc::new(Shared { jobs: Mutex::new((VecDeque::new(), false)), work: Condvar::new(), direct, plain });
        let threads = (0..READERS).map(|i| {
            let sh = sh.clone();
            std::thread::Builder::new().name(format!("ling-read{i}")).spawn(move || sh.serve()).map_err(|x| e(format!("a reader thread: {x}")))
        }).collect::<Result<_>>()?;
        Ok(Readers { sh, threads })
    }

    /// Starts reading experts' matrices (keys from `first`, the layer's first) into the slots at the given addresses; `front`: before what
    /// else waits (a decode step's own experts before its guesses)
    fn start(&self, moe: &Moe, first: usize, reads: &[(u32, usize)], front: bool) -> Reading {
        let (mut jobs, mut offs) = (Vec::with_capacity(3 * reads.len()), Vec::with_capacity(reads.len()));
        for &(k, base) in reads {
            let x = k as usize - first;
            let mut room = base;
            let mut o = [0usize; 3];
            for (i, m) in moe.mats().iter().enumerate() {
                let at = m.at(x);
                let head = (at % PAGE as u64) as usize;
                o[i] = room - base + head;
                jobs.push(One { shard: m.shard, at: at - head as u64, to: room, need: head + m.stride });
                room += m.room();
            }
            offs.push((k, o));
        }
        let batch = Arc::new(Batch { left: Mutex::new((jobs.len(), None)), done: Condvar::new(), cached: 0.into() });
        {
            let mut q = self.sh.jobs.lock().unwrap_or_else(|x| x.into_inner());
            for j in jobs {
                if front { q.0.push_front((j, batch.clone())) } else { q.0.push_back((j, batch.clone())) }
            }
        }
        self.sh.work.notify_all();
        Reading { batch, offs }
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        self.sh.jobs.lock().unwrap_or_else(|x| x.into_inner()).1 = true;
        self.sh.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Shared {
    fn serve(&self) {
        loop {
            let (j, b) = {
                let mut q = self.jobs.lock().unwrap_or_else(|x| x.into_inner());
                loop {
                    if let Some(j) = q.0.pop_front() {
                        break j;
                    }
                    if q.1 {
                        return;
                    }
                    q = self.work.wait(q).unwrap_or_else(|x| x.into_inner());
                }
            };
            let r = self.one(&j, &b.cached);
            let mut l = b.left.lock().unwrap_or_else(|x| x.into_inner());
            l.0 -= 1;
            if let Err(x) = r {
                l.1 = Some(x);
            }
            if l.0 == 0 {
                b.done.notify_all();
            }
        }
    }

    fn one(&self, j: &One, cached: &AtomicU64) -> std::result::Result<(), String> {
        // SAFETY: a room of a slot this read alone writes; whole pages, inside the slab, which outlives the batch (`Reading`).
        let dst = unsafe { std::slice::from_raw_parts_mut(j.to as *mut u8, j.need.next_multiple_of(PAGE)) };
        let mut f = self.direct[j.shard].as_ref().unwrap_or(&self.plain[j.shard]);
        let mut got = 0;
        while got < j.need {
            match f.read_at(&mut dst[got..], j.at + got as u64) {
                Ok(0) => return Err(format!("the file ends at {}, {} bytes early", j.at + got as u64, j.need - got)),
                Ok(n) => got += n,
                Err(x) if x.kind() == std::io::ErrorKind::Interrupted => {}
                // EINVAL / EFAULT: not possible as a direct read; through the page cache then
                Err(x) if matches!(x.raw_os_error(), Some(22 | 14)) && !std::ptr::eq(f, &self.plain[j.shard]) => {
                    f = &self.plain[j.shard];
                    cached.fetch_add(1, Relaxed);
                }
                Err(x) => return Err(x.to_string()),
            }
        }
        Ok(())
    }
}

/// Each layer's class and the classes' slot sizes: `n` sizes from the layers' own (the largest always one), cut where the layers' slots
/// sum least
fn classes(rooms: &[usize], n: usize) -> (Vec<u8>, Vec<usize>) {
    let mut vals: Vec<usize> = rooms.to_vec();
    vals.sort_unstable();
    vals.dedup();
    let top = *vals.last().unwrap_or(&0);
    let pick = |cl: &[usize]| rooms.iter().map(|&r| cl.iter().position(|&c| c >= r).unwrap_or(cl.len() - 1)).collect::<Vec<usize>>();
    let mut best: Option<(usize, Vec<usize>)> = None;
    let lower = &vals[..vals.len().saturating_sub(1)];
    // every choice of n - 1 sizes below the largest (a few layer sizes: few choices)
    let k = (n.max(1) - 1).min(lower.len());
    let mut idx: Vec<usize> = (0..k).collect();
    loop {
        let mut cl: Vec<usize> = idx.iter().map(|&i| lower[i]).collect();
        cl.push(top);
        let sum: usize = pick(&cl).iter().map(|&c| cl[c]).sum();
        if best.as_ref().is_none_or(|b| sum < b.0) {
            best = Some((sum, cl));
        }
        // the next combination
        let Some(i) = (0..k).rev().find(|&i| idx[i] < lower.len() - k + i) else { break };
        idx[i] += 1;
        for j in i + 1..k {
            idx[j] = idx[j - 1] + 1;
        }
    }
    let cl = best.map_or(vec![top], |b| b.1);
    (pick(&cl).into_iter().map(|c| c as u8).collect(), cl)
}

/// The classes' slot counts for `bytes` of RAM: each class its layers' share (layers times slot size)
fn caps(lcls: &[u8], csz: &[usize], bytes: usize) -> Vec<usize> {
    let w: Vec<usize> = (0..csz.len()).map(|c| lcls.iter().filter(|&&l| l as usize == c).count() * csz[c]).collect();
    let all: usize = w.iter().sum::<usize>().max(1);
    (0..csz.len()).map(|c| (bytes as f64 * w[c] as f64 / all as f64 / csz[c] as f64) as usize).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_reads_back_as_written() {
        let p = Profile { steps: 12.5, uses: vec![1.0, 0.0, 2.5, 7.0] };
        let f = std::env::temp_dir().join(format!("ling3-profile-{}", std::process::id()));
        assert_eq!(p.write(&f, 2).unwrap(), 3);
        assert_eq!(Profile::read(&f).unwrap(), p);
        std::fs::write(&f, "something else\n").unwrap();
        assert!(Profile::read(&f).is_err());
        let _ = std::fs::remove_file(&f);
    }

    #[test]
    fn classes_waste_least() {
        let (l, s) = classes(&[10, 10, 12, 20, 19], 2);
        assert_eq!((l, s), (vec![0, 0, 0, 1, 1], vec![12, 20]));
        let (l, s) = classes(&[7, 7], 3);
        assert_eq!((l, s), (vec![0, 0], vec![7]));
        // each class the same slots a layer
        assert_eq!(caps(&[0, 0, 0, 1], &[10, 30], 6000), vec![300, 100]);
    }

    #[test]
    fn the_least_recently_used_goes_first_and_never_one_in_use() {
        let mut l = Lru::new(2);
        l.add_slots(2, 1);
        l.take(0, 7, 1);
        assert_eq!((l.victim(1, 5), l.victim(0, 5)), (Some(1), None));
        l.take(1, 8, 2);
        assert_eq!(l.victim(1, 5), Some(0));
        l.touch(0, 5);
        assert_eq!(l.victim(1, 5), Some(1));
        l.touch(1, 5);
        assert_eq!(l.victim(1, 5), None);
        l.take(0, 9, 6);
        assert!(!l.at.contains_key(&7) && l.at[&9] == 0);
        // more slots, given back again with what they held
        l.add_slots(1, 1);
        l.take(2, 7, 7);
        l.truncate(2);
        assert!(!l.at.contains_key(&7) && l.victim(1, 9) == Some(1));
        l.drop_slot(1);
        assert_eq!(l.victim(1, 0), Some(1));
    }
}
