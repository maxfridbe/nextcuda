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

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::Arc;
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
/// An expert is copied to the card in a decode step only when one of the last so many used it
const RECENT: u64 = 8;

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
}

/// Where a routed expert is multiplied: on the card, or by the host where it lies in page-locked RAM (its three matrices; valid until
/// the store's next call that may read or evict)
#[derive(Clone, Copy, Debug)]
pub enum Where {
    Card(Place),
    Host([*const u8; 3]),
}
// SAFETY: the pointers are read only, by the call they are given to.
unsafe impl Send for Where {}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// decode steps' uses: found in VRAM, multiplied by the host, copied to the card
    pub vram_hits: u64,
    pub host: u64,
    pub uploads: u64,
    /// decode steps' experts that had to be read first, and the seconds that took
    pub demand_reads: u64,
    pub demand_s: f64,
    /// a decode step's guesses of the next layer's experts read while this one computed; of those, the ones that layer took; the
    /// seconds waited for them after
    pub fetched: u64,
    pub fetch_used: u64,
    pub fetch_wait_s: f64,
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

struct Lru {
    /// key -> slot, slot -> (key, last use)
    at: HashMap<u32, usize>,
    owner: Vec<Option<u32>>,
    used: Vec<u64>,
}

impl Lru {
    fn new() -> Lru {
        Lru { at: HashMap::new(), owner: Vec::new(), used: Vec::new() }
    }
    fn add_slots(&mut self, n: usize) {
        self.owner.extend(std::iter::repeat_n(None, n));
        self.used.extend(std::iter::repeat_n(0, n));
    }
    /// the least recently used slot not used at `now` among those `ok` takes (a free one first)
    fn victim_of(&self, now: u64, ok: impl Fn(usize) -> bool) -> Option<usize> {
        if let Some(i) = (0..self.owner.len()).find(|&i| ok(i) && self.owner[i].is_none()) {
            return Some(i);
        }
        (0..self.owner.len()).filter(|&i| ok(i) && self.used[i] < now).min_by_key(|&i| self.used[i])
    }
    fn take(&mut self, slot: usize, key: u32, now: u64) {
        self.drop_slot(slot);
        self.owner[slot] = Some(key);
        self.at.insert(key, slot);
        self.used[slot] = now;
    }
    fn drop_slot(&mut self, slot: usize) {
        if let Some(old) = self.owner[slot].take() {
            self.at.remove(&old);
        }
    }
}

/// The model's files, read direct where they can be (and through the page cache where not)
struct Files {
    direct: Vec<Option<File>>,
    plain: Vec<File>,
}

/// A decode step's reads of the experts it guesses the next layer takes, into RAM slots (registered when they start: nothing looks
/// before the store's next call, which joins this first)
struct Fetch {
    layer: usize,
    slots: Vec<(u32, usize)>,
    job: std::thread::JoinHandle<std::result::Result<Read, String>>,
}

/// A prompt pass's reads of the next layer's experts into a staging slab while this layer computes
struct Ahead {
    layer: usize,
    buf: usize,
    /// the experts' places in the slab
    keys: HashMap<u32, usize>,
    job: std::thread::JoinHandle<std::result::Result<Read, String>>,
}

/// What a read did: each expert's matrices' places in its slot, the reads through the page cache, the seconds
struct Read {
    offs: Vec<(u32, [usize; 3])>,
    cached: u64,
    secs: f64,
}

pub struct Store {
    gpu: Arc<Gpu>,
    /// the layer of the first experts; `layers[i]` is layer `first + i`'s
    pub first: usize,
    pub layers: Vec<Moe>,
    pub experts: usize,
    files: Arc<Files>,
    /// VRAM: one allocation of `nmain` slots of `vslot` bytes, then the tail: a prompt's work memory, whose whole slots are the cache's
    /// too while no prompt runs (`v`'s slots past `nmain`)
    vram: DevBuf,
    vslot: usize,
    v: Lru,
    nmain: usize,
    tail: usize,
    ntail: usize,
    tail_on: bool,
    /// the last copy to the card's ticket (one copy lane: it fences all before it)
    last_copy: Option<i64>,
    /// RAM: slabs of page-aligned slots, each slab's slots of one size class: `csz[c]` bytes, up to `ccap[c]` of them, for the layers
    /// `lcls` puts in class c
    slabs: Vec<HostBuf>,
    hcls: Vec<u8>,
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
    fetch: Option<Fetch>,
    /// the last guesses read, until the layer they were for asks
    guessed: (usize, Vec<u32>),
    /// the largest slot (a staging slot's size)
    hslot: usize,
    h: Lru,
    /// where an expert's matrices start in its RAM or staging slot (the skew inside the first page)
    hoff: HashMap<u32, [usize; 3]>,
    tick: u64,
    /// the share of host experts sent to the card instead, summed (`place`)
    credit: f32,
    /// each expert's last use by a decode step
    recent: Vec<u64>,
    pub stats: Stats,
}

impl Store {
    /// Layers `first ..  n_layer`'s expert tensors; VRAM for `vram_bytes` of experts beside a tail of `tail` bytes, page-locked RAM for
    /// `ram_bytes` at most
    pub fn open(f: &Gguf, gpu: &Arc<Gpu>, first: usize, n_layer: usize, vram_bytes: u64, tail: usize, ram_bytes: u64, classes_n: usize) -> Result<Store> {
        let layers: Vec<Moe> = (first..n_layer).map(|il| {
            let m = |n: &str| Mat::of(f, &format!("blk.{il}.ffn_{n}_exps.weight"));
            Ok(Moe { gate: m("gate")?, up: m("up")?, down: m("down")? })
        }).collect::<Result<_>>()?;
        let experts = f.tensor(&format!("blk.{first}.ffn_gate_exps.weight")).map_or(0, |t| t.shape[0] as usize);
        let vslot = layers.iter().map(Moe::vram).max().unwrap_or(1);
        let rooms: Vec<usize> = layers.iter().map(|l| l.mats().iter().map(|m| m.room()).sum()).collect();
        let hslot = rooms.iter().copied().max().unwrap_or(1);
        let nv = (vram_bytes / vslot as u64) as usize;
        if nv < 64 {
            return Err(e(format!("room for {nv} experts in VRAM: at least 64 (fewer dense layers on the card, a smaller context or fewer bits: NS_LING3_DENSE)")));
        }
        // two layers' staging slots out of the same budget
        let staging = 2 * experts * hslot;
        let (lcls, csz) = classes(&rooms, classes_n);
        let cache = (ram_bytes as usize).saturating_sub(staging);
        let ccap = caps(&lcls, &csz, cache);
        if ccap.iter().any(|&c| c < experts) {
            return Err(e(format!("room for {ccap:?} experts in {:.1} GiB of page-locked RAM: a layer's {experts} need to fit", ram_bytes as f64 / (1u64 << 30) as f64)));
        }
        let tail = tail.next_multiple_of(256);
        let ntail = tail / vslot;
        let vram = DevBuf::new(gpu, nv * vslot + tail)?;
        let mut v = Lru::new();
        v.add_slots(nv + ntail);
        let mut direct = Vec::new();
        let mut plain = Vec::new();
        for p in &f.paths {
            plain.push(File::open(p).map_err(|x| e(format!("{}: {x}", p.display())))?);
            direct.push(std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p).ok());
        }
        // the staging slabs now, before the RAM slots take what the driver will pin
        let slab = || -> Result<(HostBuf, usize)> {
            let mut s = HostBuf::new(gpu, experts * hslot + PAGE)?;
            let start = s.as_mut_slice().as_mut_ptr() as usize;
            Ok((s, start.next_multiple_of(PAGE) - start))
        };
        let stage = Some([slab()?, slab()?]);
        let n = layers.len() * experts;
        Ok(Store { gpu: gpu.clone(), first, layers, experts, files: Arc::new(Files { direct, plain }), vram, vslot, v, nmain: nv, tail, ntail, tail_on: true, last_copy: None,
                   slabs: Vec::new(), hcls: Vec::new(), chave: vec![0; csz.len()], lcls, csz, ccap, bases: Vec::new(), in_slab: Vec::new(), stage, staged: (usize::MAX, 0, HashMap::new()),
                   ahead: None, fetch: None, guessed: (usize::MAX, Vec::new()), hslot, h: Lru::new(), hoff: HashMap::new(), tick: RECENT * 1000, credit: 0.0, recent: vec![0; n],
                   stats: Stats::default() })
    }

    /// VRAM slots now, those a prompt leaves, RAM slots so far and at most
    pub fn slots(&self) -> (usize, usize, usize, usize) {
        (self.v.owner.len(), self.nmain, self.h.owner.len(), self.ccap.iter().sum())
    }

    /// The prompt's work memory: its experts out of the cache first, then the copies into it and the card's products reading it waited for
    pub fn take_tail(&mut self) -> Result<DevBuf> {
        if self.tail_on {
            self.join_fetch()?;
            for s in self.nmain..self.v.owner.len() {
                self.v.drop_slot(s);
            }
            self.v.owner.truncate(self.nmain);
            self.v.used.truncate(self.nmain);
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
            self.v.add_slots(self.ntail);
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
        self.hcls.extend(std::iter::repeat_n(c as u8, n));
        self.chave[c] += n;
        self.h.add_slots(n);
        true
    }

    /// A free RAM slot for layer `layer`'s experts (growing its class if it may), or none
    fn free_slot(&mut self, layer: usize) -> Option<usize> {
        let c = self.lcls[layer - self.first] as usize;
        loop {
            // (free slots only while a class fills: the slab last got)
            if self.h.at.len() < self.h.owner.len() {
                if let Some(s) = (0..self.h.owner.len()).rev().find(|&i| self.hcls[i] as usize == c && self.h.owner[i].is_none()) {
                    return Some(s);
                }
            }
            if !self.grow(c) {
                return None;
            }
        }
    }

    /// Before anything is read, evicted or looked up: the guesses' reads done and registered
    fn settle(&mut self, layer: usize, ids: &[usize]) -> Result<()> {
        self.join_fetch()?;
        if self.guessed.0 == layer {
            self.stats.fetch_used += ids.iter().filter(|&&x| self.guessed.1.contains(&self.key(layer, x))).count() as u64;
        }
        self.guessed.0 = usize::MAX;
        Ok(())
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
        Ok(last)
    }

    fn place_of(&self, layer: usize, s: usize, ticket: Option<i64>) -> Place {
        let moe = self.moe(layer);
        let base = self.vram.ptr() as u64 + (s * self.vslot) as u64;
        let g = moe.gate.stride.next_multiple_of(256) as u64;
        Place { gate: base, up: base + g, down: base + g + moe.up.stride.next_multiple_of(256) as u64, ticket: ticket.filter(|&t| t != 0) }
    }

    fn host_of(&self, k: u32) -> Result<Where> {
        let offs = self.hoff.get(&k).ok_or_else(|| e("an expert whose bytes are nowhere in RAM"))?;
        let (_, _, addr) = self.lies(k).ok_or_else(|| e("an expert neither in VRAM nor in RAM"))?;
        Ok(Where::Host(std::array::from_fn(|i| (addr + offs[i]) as *const u8)))
    }

    /// A decode step's experts `ids` of layer `layer`, in that order (a few rows' at most): each on the card, or where it lies in RAM. Those
    /// missing in both are read first. Of those not in VRAM a share `upload` is copied to the card all the same, so that VRAM follows
    /// what is used: when two or more miss (`one`: a pass of one row), one that a recent step used
    pub fn place(&mut self, layer: usize, ids: &[usize], upload: f32, one: bool) -> Result<Vec<Where>> {
        self.settle(layer, ids)?;
        self.staged = (usize::MAX, 0, HashMap::new());
        self.tick += 1;
        let now = self.tick;
        for &x in ids {
            let k = self.key(layer, x);
            if let Some(&s) = self.h.at.get(&k) {
                self.h.used[s] = now;
            }
            if let Some(&s) = self.v.at.get(&k) {
                self.v.used[s] = now;
            }
        }
        let missing: Vec<usize> = ids.iter().copied().filter(|&x| !self.v.at.contains_key(&self.key(layer, x)) && !self.h.at.contains_key(&self.key(layer, x))).collect();
        if !missing.is_empty() {
            let mut slots = Vec::new();
            for x in missing {
                let k = self.key(layer, x);
                let c = self.lcls[layer - self.first];
                let slot = match self.free_slot(layer) {
                    Some(s) => s,
                    None => self.h.victim_of(now, |i| self.hcls[i] == c).ok_or_else(|| e("no RAM slot free for an expert"))?,
                };
                self.h.take(slot, k, now);
                slots.push((k, slot));
            }
            let t0 = Instant::now();
            self.stats.demand_reads += slots.len() as u64;
            let r = self.read_slots(layer, &slots);
            self.stats.demand_s += t0.elapsed().as_secs_f64();
            r?;
        }
        let many = !one || ids.iter().filter(|&&x| !self.v.at.contains_key(&self.key(layer, x))).take(2).count() == 2;
        let window = RECENT * self.layers.len() as u64;
        let (mut out, mut after, mut admitted) = (Vec::with_capacity(ids.len()), None, false);
        for &x in ids {
            let k = self.key(layer, x);
            let old = std::mem::replace(&mut self.recent[k as usize], now);
            if let Some(&s) = self.v.at.get(&k) {
                self.stats.vram_hits += 1;
                out.push(Where::Card(self.place_of(layer, s, None)));
                continue;
            }
            // (twice the credit in a one-row pass, where most of it goes unspent; what is left of it is capped)
            self.credit = (self.credit + if one { (2.0 * upload).min(1.0) } else { upload }).min(2.0);
            let fit = many && !(one && admitted) && old != 0 && now - old <= window;
            let slot = if self.credit >= 1.0 && fit { self.v.victim_of(now, |_| true) } else { None };
            let Some(s) = slot else {
                self.credit = self.credit.min(1.0);
                self.stats.host += 1;
                out.push(self.host_of(k)?);
                continue;
            };
            self.credit -= 1.0;
            admitted = true;
            if after.is_none() {
                // (the slots' last readers are queued before this: the copies wait for them)
                after = Some(self.gpu.ticket()?.into_iter().collect::<Vec<i64>>());
            }
            self.v.take(s, k, now);
            self.stats.uploads += 1;
            match self.copy(layer, k, s, after.as_deref().unwrap_or(&[])) {
                Ok(t) => out.push(Where::Card(self.place_of(layer, s, Some(t)))),
                Err(x) => {
                    self.v.drop_slot(s);
                    return Err(x);
                }
            }
        }
        Ok(out)
    }

    /// Reads into RAM slots already taken; a failed read's slots are given back
    fn read_slots(&mut self, layer: usize, slots: &[(u32, usize)]) -> Result<()> {
        let reads: Vec<(u32, usize)> = slots.iter().map(|&(k, s)| (k, self.bases[s])).collect();
        let moe = self.moe(layer);
        match read(&self.files, &moe, (layer - self.first) * self.experts, &reads) {
            Ok(r) => {
                self.count(&moe, &r);
                self.hoff.extend(r.offs);
                Ok(())
            }
            Err(x) => {
                slots.iter().for_each(|&(_, s)| self.h.drop_slot(s));
                Err(e(format!("reading layer {layer}'s experts: {x}")))
            }
        }
    }

    /// A prompt pass comes to layer `layer`, all of whose experts `ids` it will multiply: those in neither cache read now (what was read ahead
    /// is waited for), into free RAM slots, or once RAM is full into a staging slab. With `ahead`, the next layer's uncached experts
    /// (all of them) start their way into the other slab. The previous layer's products are done with (its router was read)
    pub fn scan(&mut self, layer: usize, ids: &[usize], ahead: bool) -> Result<()> {
        self.settle(layer, ids)?;
        self.tick += 1;
        let now = self.tick;
        let mut staged = (layer, 0, HashMap::new());
        if let Some(a) = self.ahead.take() {
            let t0 = Instant::now();
            let r = a.job.join().unwrap_or_else(|_| Err("a reader panicked".into())).map_err(|x| e(format!("reading layer {}'s experts ahead: {x}", a.layer)))?;
            self.stats.ahead_wait_s += t0.elapsed().as_secs_f64();
            self.stats.ahead += r.offs.len() as u64;
            let m = self.moe(a.layer);
            self.count(&m, &r);
            if a.layer == layer {
                self.hoff.extend(r.offs);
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
                self.h.used[s] = now;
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
            match read(&self.files, &moe, (layer - self.first) * self.experts, &reads) {
                Ok(r) => {
                    self.count(&moe, &r);
                    self.hoff.extend(r.offs);
                }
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
                let (files, moe, first) = (self.files.clone(), self.moe(nl), (nl - self.first) * self.experts);
                // (the slab stays until the store's next scan or its drop, which join this first)
                let job = std::thread::Builder::new().name("ling-ahead".into()).spawn(move || read(&files, &moe, first, &reads)).map_err(|x| e(format!("a reader thread: {x}")))?;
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
        (self.nmain / 2).min(self.experts)
    }

    /// After `scan`: these of the layer's experts on the card, the missing ones copied there (at most `round_max` a call; a call's places
    /// hold until the next call's products are queued behind them). Copies made here are the first to go after it
    pub fn round(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<Place>> {
        self.tick += 1;
        let now = self.tick;
        for &x in ids {
            let k = self.key(layer, x);
            if let Some(&s) = self.v.at.get(&k) {
                self.v.used[s] = now;
            }
        }
        let (mut out, mut after, mut cold) = (Vec::with_capacity(ids.len()), None, Vec::new());
        for &x in ids {
            let k = self.key(layer, x);
            if let Some(&s) = self.v.at.get(&k) {
                self.stats.scan_hits += 1;
                out.push(self.place_of(layer, s, None));
                continue;
            }
            let s = self.v.victim_of(now, |_| true).ok_or_else(|| e("no VRAM slot free for an expert"))?;
            if after.is_none() {
                after = Some(self.gpu.ticket()?.into_iter().collect::<Vec<i64>>());
            }
            self.v.take(s, k, now);
            self.stats.scan_uploads += 1;
            match self.copy(layer, k, s, after.as_deref().unwrap_or(&[])) {
                Ok(t) => out.push(self.place_of(layer, s, Some(t))),
                Err(x) => {
                    self.v.drop_slot(s);
                    return Err(x);
                }
            }
            cold.push(s);
        }
        for s in cold {
            self.v.used[s] = 0;
        }
        Ok(out)
    }

    /// After `scan`: where these experts lie in RAM, for the host (until the store's next call but `round`)
    pub fn hosts(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<[*const u8; 3]>> {
        self.stats.scan_host += ids.len() as u64;
        ids.iter().map(|&x| match self.host_of(self.key(layer, x))? {
            Where::Host(p) => Ok(p),
            Where::Card(_) => Err(e("an expert of the host's on the card")),
        }).collect()
    }

    /// A decode step's guess of layer `layer`'s experts (the next layer's router on this layer's input): those in neither cache read into
    /// RAM slots on a thread while this layer computes. The slots taken are none a call since the last but one has used (this
    /// layer's host products and copies read theirs; the ones before are done)
    pub fn prefetch(&mut self, layer: usize, ids: &[usize]) -> Result<()> {
        self.join_fetch()?;
        let now = self.tick;
        let mut slots: Vec<(u32, usize)> = Vec::new();
        let mut reads = Vec::new();
        for &x in ids {
            let k = self.key(layer, x);
            if self.v.at.contains_key(&k) || self.h.at.contains_key(&k) {
                continue;
            }
            let c = self.lcls[layer - self.first];
            let slot = match self.free_slot(layer) {
                Some(s) => s,
                None => match (0..self.h.owner.len()).filter(|&i| self.hcls[i] == c && self.h.used[i] + 1 < now).min_by_key(|&i| self.h.used[i]) {
                    Some(s) => s,
                    None => break,
                },
            };
            self.h.take(slot, k, now.saturating_sub(1));
            slots.push((k, slot));
            reads.push((k, self.bases[slot]));
        }
        self.guessed = (layer, slots.iter().map(|r| r.0).collect());
        if reads.is_empty() {
            return Ok(());
        }
        let (files, moe, first) = (self.files.clone(), self.moe(layer), (layer - self.first) * self.experts);
        match std::thread::Builder::new().name("ling-fetch".into()).spawn(move || read(&files, &moe, first, &reads)) {
            Ok(job) => {
                self.fetch = Some(Fetch { layer, slots, job });
                Ok(())
            }
            Err(x) => {
                slots.iter().for_each(|&(_, s)| self.h.drop_slot(s));
                self.guessed = (usize::MAX, Vec::new());
                Err(e(format!("a reader thread: {x}")))
            }
        }
    }

    fn join_fetch(&mut self) -> Result<()> {
        let Some(f) = self.fetch.take() else { return Ok(()) };
        let t0 = Instant::now();
        let r = f.job.join().unwrap_or_else(|_| Err("a reader panicked".into()));
        self.stats.fetch_wait_s += t0.elapsed().as_secs_f64();
        match r {
            Ok(r) => {
                self.stats.fetched += r.offs.len() as u64;
                let m = self.moe(f.layer);
                self.count(&m, &r);
                self.hoff.extend(r.offs);
                Ok(())
            }
            Err(x) => {
                f.slots.iter().for_each(|&(_, s)| self.h.drop_slot(s));
                Err(e(format!("reading layer {}'s experts ahead: {x}", f.layer)))
            }
        }
    }

    /// Whether layer `layer`'s RAM class has all its slots, none free
    fn full(&self, layer: usize) -> bool {
        let c = self.lcls[layer - self.first] as usize;
        self.chave[c] >= self.ccap[c] && (self.h.at.len() == self.h.owner.len() || !(0..self.h.owner.len()).any(|i| self.hcls[i] as usize == c && self.h.owner[i].is_none()))
    }

    /// Slot j of staging slab b
    fn stage_at(&self, b: usize, j: usize) -> Result<usize> {
        let (s, off) = &self.stage.as_ref().ok_or_else(|| e("no staging slabs"))?[b];
        Ok(s.as_slice().as_ptr() as usize + off + j * self.hslot)
    }

    fn count(&mut self, moe: &Moe, r: &Read) {
        self.stats.read_bytes += r.offs.len() as u64 * moe.mats().iter().map(|m| m.stride as u64).sum::<u64>();
        self.stats.cached_reads += r.cached;
        let _ = r.secs;
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // the reads under way write into slabs that go now
        if let Some(a) = self.ahead.take() {
            let _ = a.job.join();
        }
        if let Some(f) = self.fetch.take() {
            let _ = f.job.join();
        }
    }
}

/// The experts' matrices (keys from `first`, the layer's first) into the slots at the given addresses, READERS reads at a time
fn read(files: &Files, moe: &Moe, first: usize, reads: &[(u32, usize)]) -> std::result::Result<Read, String> {
    let t0 = Instant::now();
    let mut jobs = Vec::new();
    let mut out = Vec::with_capacity(reads.len());
    for &(k, base) in reads {
        let x = k as usize - first;
        let mut room = base;
        let mut offs = [0usize; 3];
        for (i, m) in moe.mats().iter().enumerate() {
            let at = m.at(x);
            let head = (at % PAGE as u64) as usize;
            offs[i] = room - base + head;
            jobs.push((m.shard, at - head as u64, room, head + m.stride));
            room += m.room();
        }
        out.push((k, offs));
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let cached = std::sync::atomic::AtomicU64::new(0);
    let (direct, plain) = (&files.direct, &files.plain);
    let errs: Vec<String> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..READERS.min(jobs.len())).map(|_| sc.spawn(|| -> std::result::Result<(), String> {
            loop {
                let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(shard, at, to, need)) = jobs.get(j) else { return Ok(()) };
                // SAFETY: a room of a slot this read alone writes; whole pages, inside the slab.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, need.next_multiple_of(PAGE)) };
                let mut f = direct[shard].as_ref().unwrap_or(&plain[shard]);
                let mut got = 0;
                while got < need {
                    match f.read_at(&mut dst[got..], at + got as u64) {
                        Ok(0) => return Err(format!("the file ends at {}, {} bytes early", at + got as u64, need - got)),
                        Ok(n) => got += n,
                        Err(x) if x.kind() == std::io::ErrorKind::Interrupted => {}
                        // EINVAL / EFAULT: not possible as a direct read; through the page cache then
                        Err(x) if matches!(x.raw_os_error(), Some(22 | 14)) && !std::ptr::eq(f, &plain[shard]) => {
                            f = &plain[shard];
                            cached.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        Err(x) => return Err(x.to_string()),
                    }
                }
            }
        })).collect();
        hs.into_iter().filter_map(|h| h.join().unwrap_or_else(|_| Err("a reader panicked".into())).err()).collect()
    });
    if let Some(x) = errs.first() {
        return Err(x.clone());
    }
    Ok(Read { offs: out, cached: cached.into_inner(), secs: t0.elapsed().as_secs_f64() })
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
        let mut l = Lru::new();
        l.add_slots(2);
        l.take(0, 7, 1);
        assert_eq!(l.victim_of(5, |_| true), Some(1));
        l.take(1, 8, 2);
        assert_eq!(l.victim_of(5, |_| true), Some(0));
        l.used[0] = 5;
        assert_eq!(l.victim_of(5, |_| true), Some(1));
        l.used[1] = 5;
        assert_eq!(l.victim_of(5, |_| true), None);
        l.take(0, 9, 6);
        assert!(!l.at.contains_key(&7) && l.at[&9] == 0);
    }
}
