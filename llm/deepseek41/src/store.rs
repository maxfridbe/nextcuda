//! Where the routed experts are (docs/ports/deepseek41.md, section 3): 123 GiB of them against 124 GiB of RAM. Two
//! caches over the file, each least-recently-used:
//!
//! - page-locked RAM slots, got a slab at a time as they are first wanted, up to the plan's share; an expert missing there
//!   is read into one past the page cache (O_DIRECT, its three matrices at once, the file's page offset kept so that the
//!   drive writes straight into the slot);
//! - VRAM slots, which the card's products read: an expert a pass routes to crosses there from its RAM slot (on the copy
//!   lane), or the host multiplies it where it lies (`place`: most of them, as llama.cpp does with its CPU share).
//!
//! The scheme is ergo's store (llm/ergo/src/store.rs: direct reads into aligned slots, RAM under VRAM), cut down: no
//! prefetch, no heat, no profile yet. The file's reads are synchronous.

use crate::forward::test_fault;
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

/// One matrix of a layer's experts as the file has it
#[derive(Clone, Copy, Debug)]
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
    fn of(f: &Gguf, name: &str) -> Result<Mat> {
        let t = f.tensor(name).ok_or_else(|| e(format!("{name} is missing")))?;
        let &[n, rows, cols] = &t.shape[..] else { return Err(e(format!("{name}: {} dimensions, want 3", t.shape.len()))) };
        if n == 0 || t.bytes % n != 0 {
            return Err(e(format!("{name}: {} bytes for {n} experts", t.bytes)));
        }
        Ok(Mat { ty: t.ty, rows: rows as usize, cols: cols as usize, stride: (t.bytes / n) as usize, shard: t.shard, offset: t.offset })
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
}

/// An expert's matrices on the card
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub gate: u64,
    pub up: u64,
    pub down: u64,
}

/// Where a routed expert is multiplied: on the card, or by the host where it lies in page-locked RAM (its three
/// matrices; valid until the store's next call)
#[derive(Clone, Copy, Debug)]
pub enum Where {
    Card(Place),
    Host([*const u8; 3]),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub vram_hits: u64,
    /// RAM -> VRAM copies of experts read before
    pub ram_hits: u64,
    /// experts the host multiplied
    pub host: u64,
    pub uploads: u64,
    pub reads: u64,
    pub read_bytes: u64,
    pub read_s: f64,
    pub cached_reads: u64,
    /// of the reads, a prompt pass's of the next layer while this one computed; the seconds waited for them after
    pub ahead: u64,
    pub ahead_wait_s: f64,
    /// of the reads, a decode step's guesses of the next layer's experts read while this one computed; of those, the
    /// ones that layer took; the seconds waited for them after
    pub fetched: u64,
    pub fetch_used: u64,
    pub fetch_wait_s: f64,
    /// of fetch_wait_s: by how much of the guess the call then asked for - none, part, all - and the calls of each
    pub fetch_wait_by: [f64; 3],
    pub fetch_calls_by: [u64; 3],
    /// reads the call waited for itself (demand misses) and their seconds
    pub demand_reads: u64,
    pub sync_read_s: f64,
    /// NS_DS41_GROUP_LEND: the tail's slots taken back for a group
    pub tail_takes: u64,
    /// NS_DS41_GROUP_LEND: hits on an expert in a tail slot
    pub tail_hits: u64,
    /// NS_DS41_GROUP_LEND: seconds in `take_tail` (its fence: the copies and the card's queue waited for)
    pub tail_take_s: f64,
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
    /// the least recently used slot not used at `now` (a free one first)
    fn victim(&self, now: u64) -> Option<usize> {
        self.victim_of(now, |_| true)
    }
    /// the same among the slots `ok` takes
    fn victim_of(&self, now: u64, ok: impl Fn(usize) -> bool) -> Option<usize> {
        if let Some(i) = (0..self.owner.len()).find(|&i| ok(i) && self.owner[i].is_none()) {
            return Some(i);
        }
        (0..self.owner.len()).filter(|&i| ok(i) && self.used[i] < now).min_by_key(|&i| self.used[i])
    }
    fn take(&mut self, slot: usize, key: u32, now: u64) {
        if let Some(old) = self.owner[slot] {
            self.at.remove(&old);
        }
        self.owner[slot] = Some(key);
        self.at.insert(key, slot);
        self.used[slot] = now;
    }
}

/// The model's files, read direct where they can be (and through the page cache where not)
struct Files {
    direct: Vec<Option<File>>,
    plain: Vec<File>,
}

/// A decode step's reads of the experts it guesses the next layer takes, into RAM slots (registered when they start:
/// nothing looks before the next `place`, which joins this first)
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
    pub layers: Vec<Moe>,
    experts: usize,
    files: Arc<Files>,
    /// VRAM: one allocation of slots of `vslot` bytes, then the tail (`tail` bytes: NS_DS41_GROUP_CHUNKS' buffers)
    vram: DevBuf,
    vslot: usize,
    v: Lru,
    /// the slots before the tail; the tail's whole slots, lent to the cache between groups (NS_DS41_GROUP_LEND); whether
    /// they are in it now (`v`'s slots past `nmain`)
    nmain: usize,
    tail: usize,
    ntail: usize,
    tail_on: bool,
    /// out of the cache and fenced (the card's work and the copies before it done): a group may write it
    tail_safe: bool,
    /// the last copy to the card's ticket (one copy lane: it fences all before it)
    last_copy: Option<i64>,
    /// a failed call's copies not waited for yet (`drain`)
    undrained: bool,
    /// NS_DS41_TEST_FAULT: the expert whose upload a fault stopped
    fault_key: Option<(u32, usize)>,
    /// RAM: slabs of page-aligned slots; each slab's slots of one size class (NS_DS41_RAM_CLASSES): `csz[c]` bytes, up
    /// to `ccap[c]` of them, for the layers `lcls` puts in class c
    slabs: Vec<HostBuf>,
    hcls: Vec<u8>,
    lcls: Vec<u8>,
    csz: Vec<usize>,
    ccap: Vec<usize>,
    chave: Vec<usize>,
    bases: Vec<usize>,
    /// each RAM slot's slab and its offset there
    in_slab: Vec<(usize, usize)>,
    /// two layers' slots outside the cache, for a prompt pass's reads once the cache is full (a pass over every layer's
    /// experts in turn would else evict what the next pass wants first): each slab, its slots' start. The next layer's
    /// reads go into the one this layer does not use, while it computes
    stage: [Option<(HostBuf, usize)>; 2],
    ahead: Option<Ahead>,
    fetch: Option<Fetch>,
    /// the last guesses read, until the layer they were for asks
    guessed: (usize, Vec<u32>),
    /// the largest slot (a staging slot's size)
    hslot: usize,
    /// prompt passes past a full cache read into the staging slabs (made at open, when the budget and the driver allow)
    staging: bool,
    h: Lru,
    /// where an expert's matrices start in its RAM slot (the skew inside the first page)
    hoff: HashMap<u32, [usize; 3]>,
    tick: u64,
    /// the share of host experts sent to the card instead, summed (`place`)
    credit: f32,
    recent: Option<Vec<u64>>,
    pub stats: Stats,
    /// what the last `place` did with each id (NS_DS41_PLACE_TRACE): Kind as u8
    pub kinds: Vec<u8>,
    /// the last `place`'s copies: each id's own last copy's ticket (None: none made for it)
    pub tickets: Vec<Option<i64>>,
    /// NS_DS41_GROUP_CHUNKS: a call for a layer the next call takes again (another chunk of a group): it reads nothing
    /// ahead and marks no copy cold; its staged experts are kept for that call (`held`)
    pub hold: bool,
    /// the last call's staged experts, its layer, its staging slab and their places there
    held: Option<(usize, usize, HashMap<u32, usize>)>,
    /// each wait for a guess's reads (seconds), until taken (NS_DS41_TRACE)
    pub waits: Vec<f32>,
}

/// What `place` did with an expert
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Kind {
    /// on the card already
    VramHit = 0,
    /// copied to the card from its RAM slot
    UploadRam = 1,
    /// read from the file into RAM, then copied
    UploadRead = 2,
    /// multiplied by the host in its RAM slot
    HostRam = 3,
    /// read from the file into RAM, multiplied by the host
    HostRead = 4,
    /// read into a staging slot (a prompt pass past a full cache), multiplied by the host
    HostStaged = 5,
}

impl Store {
    /// The layers' expert tensors; VRAM for `vram_bytes` of experts, page-locked RAM for `ram_bytes` at most
    ///
    /// `tail_bytes` more VRAM after the slots, for NS_DS41_GROUP_CHUNKS' buffers (`tail`); with `lend`, its whole slots
    /// are the cache's too while no group runs (`take_tail`, `lend_tail`)
    pub fn open(f: &Gguf, gpu: &Arc<Gpu>, n_layer: usize, vram_bytes: u64, ram_bytes: u64, tail_bytes: u64, lend: bool) -> Result<Store> {
        let layers: Vec<Moe> = (0..n_layer).map(|il| {
            let m = |n: &str| Mat::of(f, &format!("blk.{il}.ffn_{n}_exps.weight"));
            Ok(Moe { gate: m("gate")?, up: m("up")?, down: m("down")? })
        }).collect::<Result<_>>()?;
        let experts = f.tensor("blk.0.ffn_gate_exps.weight").map_or(0, |t| t.shape[0] as usize);
        let vslot = layers.iter().map(|l| l.mats().iter().map(|m| m.stride.next_multiple_of(256)).sum::<usize>()).max().unwrap_or(0);
        let hslot = layers.iter().map(|l| l.mats().iter().map(|m| m.room()).sum::<usize>()).max().unwrap_or(0);
        let nv = (vram_bytes / vslot as u64) as usize;
        // (two layers' staging slots for prompt passes out of the same budget, when that leaves the cache two layers)
        let hmax = (ram_bytes / hslot as u64) as usize;
        let hmax = if hmax >= 4 * experts { hmax - 2 * experts } else { hmax };
        let rooms: Vec<usize> = layers.iter().map(|l| l.mats().iter().map(|m| m.room()).sum()).collect();
        let (lcls, csz) = classes(&rooms, ram_classes());
        let ccap = caps(&lcls, &csz, hmax * hslot);
        // a prompt's layer may route to every expert: both caches hold at least a layer's
        if nv < experts || ccap.iter().any(|&c| c < experts) {
            return Err(e(format!("room for {nv} experts in VRAM and {ccap:?} in RAM: a layer's {experts} need to fit both")));
        }
        let (tail, ntail) = tail_slots(tail_bytes, vslot, lend);
        let vram = DevBuf::new(gpu, nv * vslot + tail)?;
        let mut v = Lru::new();
        v.add_slots(nv + ntail);
        let mut direct = Vec::new();
        let mut plain = Vec::new();
        for p in &f.paths {
            plain.push(File::open(p).map_err(|x| e(format!("{}: {x}", p.display())))?);
            direct.push(std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p).ok());
        }
        let mut s = Store { gpu: gpu.clone(), layers, experts, files: Arc::new(Files { direct, plain }), vram, vslot, v, nmain: nv, tail, ntail, tail_on: ntail > 0, tail_safe: false, last_copy: None, undrained: false, fault_key: None, slabs: Vec::new(), bases: Vec::new(),
                            in_slab: Vec::new(), stage: [None, None], staging: hmax + 2 * experts <= (ram_bytes / hslot as u64) as usize, ahead: None, fetch: None,
                            guessed: (usize::MAX, Vec::new()), hslot, hcls: Vec::new(), chave: vec![0; csz.len()], lcls, csz, ccap,
                            h: Lru::new(), hoff: HashMap::new(), tick: 0, credit: 0.0, recent: recent_slots(n_layer, experts), stats: Stats::default(), kinds: Vec::new(), tickets: Vec::new(), hold: false, held: None, waits: Vec::new() };
        // the staging slabs now, before the RAM slots take what the driver will pin: without them a prompt's reads evict
        if s.staging && (s.stage_at(0, 0).is_err() || s.stage_at(1, 0).is_err()) {
            s.stage = [None, None];
            s.staging = false;
            s.ccap = caps(&s.lcls, &s.csz, (hmax + 2 * experts) * hslot);
        }
        Ok(s)
    }

    /// The tail's bytes (None: no tail)
    /// Whether the tail is lent (it holds a whole slot at least)
    pub fn lends(&self) -> bool {
        self.ntail > 0
    }

    pub fn tail_buf(&self) -> Result<Option<DevBuf>> {
        if self.tail == 0 {
            return Ok(None);
        }
        Ok(Some(self.vram.view(self.nmain * self.vslot, self.tail)?))
    }

    /// Before a group writes the tail: its slots out of the cache first (nothing places into them from here on), then
    /// the copies to the card and the card's work queued so far waited for (a copy into a tail slot or a product reading
    /// one). Their experts are in RAM or the file still. When the wait fails the tail stays out, and unsafe: this is an
    /// error now and at the next call, until a wait succeeds
    pub fn take_tail(&mut self) -> Result<()> {
        let t0 = std::time::Instant::now();
        let r = self.take_tail_in();
        self.stats.tail_take_s += t0.elapsed().as_secs_f64();
        r
    }

    fn take_tail_in(&mut self) -> Result<()> {
        if self.tail_on {
            self.join_fetch()?;
            for s in self.nmain..self.v.owner.len() {
                if let Some(k) = self.v.owner[s] {
                    self.v.at.remove(&k);
                }
            }
            self.v.owner.truncate(self.nmain);
            self.v.used.truncate(self.nmain);
            self.tail_on = false;
            self.tail_safe = false;
            self.stats.tail_takes += 1;
        }
        if !self.tail_safe {
            if test_fault("take") {
                return Err(e("test fault: take_tail's fence failed"));
            }
            self.fence()?;
            self.tail_safe = true;
        }
        Ok(())
    }

    /// The copies to the card (one lane: the last one's ticket) and the card's queue waited for
    fn fence(&self) -> Result<()> {
        if let Some(t) = self.last_copy {
            self.gpu.wait_ticket(t)?;
        }
        self.gpu.sync()
    }

    /// After a group: the tail's slots back in the cache, empty (a copy into one waits for the card's queue as any copy
    /// does). `done`: the group's work on the card waited for already; else (after an error) waited for here, and the
    /// tail kept out when that fails
    pub fn lend_tail(&mut self, done: bool) -> Result<()> {
        if self.ntail == 0 || self.tail_on {
            return Ok(());
        }
        if !done {
            self.tail_safe = false;
            if test_fault("lend") {
                return Err(e("test fault: lend_tail's fence failed"));
            }
            self.fence()?;
        }
        self.v.add_slots(self.ntail);
        self.tail_on = true;
        self.tail_safe = false;
        Ok(())
    }

    pub fn slots(&self) -> (usize, usize) {
        (self.v.owner.len(), self.h.owner.len())
    }

    fn key(&self, layer: usize, x: usize) -> u32 {
        (layer * self.experts + x) as u32
    }

    /// One more slab of RAM slots of class `c`, if its cap allows and the driver gives it
    fn grow(&mut self, c: usize) -> bool {
        let (have, cap, sz) = (self.chave[c], self.ccap[c], self.csz[c]);
        if have >= cap {
            return false;
        }
        let n = (SLAB / sz).max(1).min(cap - have);
        let Ok(mut b) = HostBuf::new(&self.gpu, n * sz + PAGE) else { return false };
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
        let c = self.lcls[layer] as usize;
        loop {
            if let Some(s) = (0..self.h.owner.len()).find(|&i| self.hcls[i] as usize == c && self.h.owner[i].is_none()) {
                return Some(s);
            }
            if !self.grow(c) {
                return None;
            }
        }
    }

    /// Layer `layer`'s experts `ids`, in that order: each on the card, or where it lies in RAM when `host[i]` allows that.
    /// What is in VRAM stays there; of the others, `upload` (0 to 1) of them are copied to the card all the same, so that
    /// VRAM keeps up with what is used, and the rest the host multiplies. The copies go on the copy lane after the work
    /// queued so far: the ticket returned is the last one's (the stream awaits it before reading them). The places hold
    /// until the next call. `ahead`: a scan that also reads the next layer's uncached experts meanwhile (all of them).
    /// `scan`: a pass that takes most of the layer's experts (a prompt's), whose reads past a full
    /// cache go to staging slots instead of evicting what the next pass wants; the host multiplies those.
    pub fn place(&mut self, layer: usize, ids: &[usize], host: &[bool], upload: f32, single: bool, scan: bool, ahead: bool) -> Result<(Vec<Where>, Option<i64>)> {
        // after a failed call whose copies could not be waited for: no source or slot reused until they are
        if self.undrained {
            if let Err(x) = self.drain() {
                eprintln!("deepseek41: a failed call's copies still not waited for ({x}): this call refused, nothing changed");
                return Err(x);
            }
            eprintln!("deepseek41: a failed call's copies waited for at last");
        }
        let r = self.place_in(layer, ids, host, upload, single, scan, ahead);
        if let Err(x) = &r {
            // A partial upload (or a failure after some copies): the copies queued so far read RAM slots and staging
            // slabs a later call may refill, and write slots now free. Waited for here; while that fails, every
            // later call waits first (fails closed)
            match self.drain() {
                Ok(()) => eprintln!("deepseek41: a place failed ({x}); its copies waited for"),
                Err(d) => eprintln!("deepseek41: a place failed ({x}), then waiting for its copies failed too: {d}"),
            }
        }
        r
    }

    /// The copy lane's queued copies waited for; `undrained` until that succeeds
    fn drain(&mut self) -> Result<()> {
        self.undrained = true;
        if test_fault("drain") {
            return Err(e("test fault: waiting for the copies failed"));
        }
        if let Some(t) = self.last_copy {
            self.gpu.wait_ticket(t)?;
        }
        self.undrained = false;
        Ok(())
    }

    fn place_in(&mut self, layer: usize, ids: &[usize], host: &[bool], upload: f32, single: bool, scan: bool, ahead: bool) -> Result<(Vec<Where>, Option<i64>)> {
        let class = match &self.fetch {
            Some(f) if f.layer == layer => {
                let n = f.slots.iter().filter(|(k, _)| ids.iter().any(|&x| self.key(layer, x) == *k)).count();
                Some(if n == 0 { 0 } else if n == f.slots.len() { 2 } else { 1 })
            }
            _ => None,
        };
        let w0 = self.stats.fetch_wait_s;
        self.join_fetch()?;
        if let Some(c) = class {
            let w = self.stats.fetch_wait_s - w0;
            self.stats.fetch_wait_by[c] += w;
            self.stats.fetch_calls_by[c] += 1;
            self.waits.push(w as f32);
        }
        if self.guessed.0 == layer {
            let keys: std::collections::HashSet<u32> = ids.iter().map(|&x| self.key(layer, x)).collect();
            self.stats.fetch_used += self.guessed.1.iter().filter(|k| keys.contains(k)).count() as u64;
            // NS_DS41_PROBATION: a guess the layer did not take is the first RAM slot reclaimed (its reads are joined)
            if probation() {
                for k in self.guessed.1.iter().filter(|k| !keys.contains(k)) {
                    if let Some(&s) = self.h.at.get(k) {
                        self.h.used[s] = 0;
                    }
                }
            }
        }
        self.guessed.0 = usize::MAX;
        self.tick += 1;
        let now = self.tick;
        let moe = self.layers[layer];
        // the copies this call uses, in RAM and on the card, are not evicted by its own reads and copies
        for &x in ids {
            let k = self.key(layer, x);
            if let Some(&s) = self.h.at.get(&k) {
                self.h.used[s] = now;
            }
            if let Some(&s) = self.v.at.get(&k) {
                self.v.used[s] = now;
            }
        }
        // what the last call read ahead: this layer's, staged
        let mut staged: HashMap<u32, usize> = HashMap::new();
        let mut cur = 0;
        if let Some(a) = self.ahead.take() {
            let t0 = Instant::now();
            let r = a.job.join().unwrap_or_else(|_| Err("a reader panicked".into())).map_err(|x| e(format!("reading layer {}'s experts ahead: {x}", a.layer)))?;
            self.stats.ahead_wait_s += t0.elapsed().as_secs_f64();
            self.stats.ahead += r.offs.len() as u64;
            let m = self.layers[a.layer];
            self.count(&m, &r);
            if a.layer == layer {
                cur = a.buf;
                self.hoff.extend(r.offs);
                staged = a.keys;
            }
        }
        // another chunk of a group at the same layer: the experts the last call staged are there still
        if let Some((hl, hb, hk)) = self.held.take() {
            if hl == layer && staged.is_empty() {
                cur = hb;
                staged = hk;
            }
        }
        // what must come from the file first: into a free or a least recently used RAM slot; in a prompt pass, once
        // RAM is full, into the staging slots
        let mut reads: Vec<(u32, usize)> = Vec::new();
        let mut slots: Vec<(u32, usize)> = Vec::new();
        for &x in ids {
            let k = self.key(layer, x);
            if self.v.at.contains_key(&k) || self.h.at.contains_key(&k) || staged.contains_key(&k) || reads.iter().any(|r| r.0 == k) {
                continue;
            }
            let slot = match self.free_slot(layer) {
                Some(s) => s,
                None if scan && self.staging => {
                    let j = staged.len();
                    let base = self.stage_at(cur, j)?;
                    staged.insert(k, j);
                    reads.push((k, base));
                    continue;
                }
                None => {
                    let (c, hcls) = (self.lcls[layer], &self.hcls);
                    self.h.victim_of(now, |i| hcls[i] == c).ok_or_else(|| e("no RAM slot free for an expert"))?
                }
            };
            self.h.take(slot, k, now);
            slots.push((k, slot));
            reads.push((k, self.bases[slot]));
        }
        if !reads.is_empty() {
            match read(&self.files, &moe, layer * self.experts, &reads) {
                Ok(r) => {
                    self.stats.demand_reads += r.offs.len() as u64;
                    self.stats.sync_read_s += r.secs;
                    self.count(&moe, &r);
                    self.hoff.extend(r.offs);
                }
                Err(x) => {
                    for &(k, slot) in &slots {
                        self.h.owner[slot] = None;
                        self.h.at.remove(&k);
                    }
                    return Err(e(format!("reading layer {layer}'s experts: {x}")));
                }
            }
        }
        // Count misses before allocating any VRAM slots. Keep the router and result order unchanged.
        let adaptive = single && self.recent.is_some();
        let enough = adaptive && ids.iter().filter(|&&x| !self.v.at.contains_key(&self.key(layer, x))).take(2).count() == 2;
        let mut admitted = false;
        let mut out = Vec::with_capacity(ids.len());
        let (mut after, mut last) = (None, None);
        let mut cold = Vec::new();
        self.kinds.clear();
        self.tickets.clear();
        for (&x, &h) in ids.iter().zip(host) {
            self.tickets.push(None);
            let k = self.key(layer, x);
            let eligible = if adaptive {
                let window = 8 * self.layers.len() as u64;
                let last = &mut self.recent.as_mut().unwrap()[k as usize];
                let old = std::mem::replace(last, now);
                enough && !admitted && old != 0 && now - old <= window
            } else {
                true
            };
            let read_now = reads.iter().any(|r| r.0 == k);
            if let Some(&s) = self.v.at.get(&k) {
                self.v.used[s] = now;
                self.stats.vram_hits += 1;
                self.kinds.push(Kind::VramHit as u8);
                if s >= self.nmain {
                    self.stats.tail_hits += 1;
                }
            } else {
                let offs = self.hoff[&k];
                // its slab and where it starts there; its address
                let (slab, base, addr) = match staged.get(&k) {
                    Some(&j) => {
                        let (b, off) = self.stage[cur].as_ref().expect("a staging slab its experts are in");
                        (None, off + j * self.hslot, b.as_slice().as_ptr() as usize + off + j * self.hslot)
                    }
                    None => {
                        let hs = *self.h.at.get(&k).ok_or_else(|| e("an expert neither in VRAM nor in RAM"))?;
                        self.h.used[hs] = now;
                        let (sl, b) = self.in_slab[hs];
                        (Some(sl), b, self.bases[hs])
                    }
                };
                if h {
                    // Twice the usual credit only for one-row passes. Unspent credit is capped below.
                    self.credit += if adaptive { (2.0 * upload).min(1.0) } else { upload };
                    if self.credit < 1.0 || !eligible || staged.contains_key(&k) {
                        self.credit = self.credit.min(1.0);
                        self.stats.host += 1;
                        self.kinds.push(if staged.contains_key(&k) { Kind::HostStaged } else if read_now { Kind::HostRead } else { Kind::HostRam } as u8);
                        out.push(Where::Host(std::array::from_fn(|i| (addr + offs[i]) as *const u8)));
                        continue;
                    }
                    self.credit -= 1.0;
                    admitted = true;
                }
                // (NS_DS41_TEST_FAULT same-slot: the expert whose upload failed goes back into the slot it failed in, if that
                // slot is still free and not used by this call - the normal victim otherwise)
                let s = match self.fault_key {
                    Some((fk, fs)) if fk == k && fs < self.v.owner.len() && test_fault("same-slot") && self.v.owner[fs].is_none() && self.v.used[fs] < now => fs,
                    _ => self.v.victim(now).ok_or_else(|| e("no VRAM slot free for an expert"))?,
                };
                if self.fault_key.is_some_and(|f| f.1 == s && f.0 != k) {
                    eprintln!("deepseek41: test fault: the failed upload's slot {s} taken next by layer {layer} expert {x}");
                }
                self.v.take(s, k, now);
                if scan && scan_cold() && !self.hold {
                    cold.push(s);
                }
                if !read_now {
                    self.stats.ram_hits += 1;
                }
                self.kinds.push(if read_now { Kind::UploadRead } else { Kind::UploadRam } as u8);
                self.stats.uploads += 1;
                // (the slot's last readers are queued before this: the copy waits for them)
                if after.is_none() {
                    after = Some(self.gpu.ticket()?.into_iter().collect::<Vec<i64>>());
                }
                let src = match slab {
                    Some(sl) => &self.slabs[sl],
                    None => &self.stage[cur].as_ref().expect("a staging slab its experts are in").0,
                };
                if self.fault_key.is_some_and(|f| f.0 == k) {
                    // (tests: the expert whose upload failed, again: where from and to)
                    eprintln!("deepseek41: test fault: layer {layer} expert {x} uploaded again into slot {s} from host {addr:#x}");
                    self.fault_key = None;
                }
                let mut at = s * self.vslot;
                for (mi, (m, off)) in moe.mats().iter().zip(offs).enumerate() {
                    // (NS_DS41_TEST_FAULT copy-group / copy-decode: an upload failing after its first matrix is queued)
                    if mi == 1 && test_fault(if !self.tail_on && self.ntail > 0 { "copy-group" } else if single { "copy-decode" } else { "copy-other" }) {
                        eprintln!("deepseek41: test fault: layer {layer} expert {x}'s upload into slot {s} from host {addr:#x} failed after its first matrix");
                        self.fault_key = Some((k, s));
                        self.v.owner[s] = None;
                        self.v.at.remove(&k);
                        return Err(e("test fault: an upload failed part-way"));
                    }
                    // the slot's bytes, written by the reads (joined) and not changed until the copy is done: the next
                    // call that could reuse the slot comes after the stream has waited for it
                    match self.vram.copy_from_host_async(at, src, base + off, m.stride, after.as_deref().unwrap_or(&[])) {
                        Ok(t) => {
                            last = Some(t);
                            if t != 0 {
                                self.last_copy = Some(t);
                            }
                        }
                        Err(x) => {
                            // (a slot part copied: not the expert's)
                            self.v.owner[s] = None;
                            self.v.at.remove(&k);
                            return Err(x);
                        }
                    }
                    at += m.stride.next_multiple_of(256);
                }
                *self.tickets.last_mut().expect("this id's") = last.filter(|&t| t != 0);
            }
            let s = self.v.at[&k];
            let base = self.vram.ptr() as u64 + (s * self.vslot) as u64;
            let g = moe.gate.stride.next_multiple_of(256) as u64;
            out.push(Where::Card(Place { gate: base, up: base + g, down: base + g + moe.up.stride.next_multiple_of(256) as u64 }));
        }
        // a prompt pass past a full cache: the next layer's experts not in either cache read meanwhile
        if scan && ahead && !self.hold && self.staging && layer + 1 < self.layers.len() && self.full(layer + 1) {
            let (nl, nb) = (layer + 1, 1 - cur);
            let mut keys = HashMap::new();
            let mut reads = Vec::new();
            for x in 0..self.experts {
                let k = self.key(nl, x);
                if !self.v.at.contains_key(&k) && !self.h.at.contains_key(&k) {
                    reads.push((k, self.stage_at(nb, keys.len())?));
                    keys.insert(k, keys.len());
                }
            }
            if !reads.is_empty() {
                let (files, moe, first) = (self.files.clone(), self.layers[nl], nl * self.experts);
                // (the slab stays until the store's next call or its drop, which join this first)
                let job = std::thread::Builder::new().name("ds41-ahead".into()).spawn_counted(move || read(&files, &moe, first, &reads))
                    .map_err(|x| e(format!("a reader thread: {x}")))?;
                self.ahead = Some(Ahead { layer: nl, buf: nb, keys, job });
            }
        }
        // NS_DS41_SCAN_COLD: a prompt pass's copies held through this call only, then the first ones evicted (the
        // oldest), so that a scan does not push out what decode steps keep using (a later call's copy into one of these
        // slots waits for the work queued so far, as any eviction's does)
        for s in cold {
            self.v.used[s] = 0;
        }
        if self.hold {
            self.held = Some((layer, cur, staged));
        }
        Ok((out, last.filter(|&t| t != 0)))
    }

    /// A decode step's guess of layer `layer`'s experts (the next layer's router on this layer's input): those in neither
    /// cache read into RAM slots on a thread while this layer computes. The slots taken are none a call since the last
    /// but one has used (this layer's host products and copies read theirs; the ones before are done)
    pub fn prefetch(&mut self, layer: usize, ids: &[usize]) -> Result<()> {
        self.join_fetch()?;
        let now = self.tick;
        let mut slots: Vec<(u32, usize)> = Vec::new();
        let mut reads = Vec::new();
        for &x in ids {
            let k = self.key(layer, x);
            if self.v.at.contains_key(&k) || self.h.at.contains_key(&k) || slots.iter().any(|r| r.0 == k) {
                continue;
            }
            let c = self.lcls[layer];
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
        let (files, moe, first) = (self.files.clone(), self.layers[layer], layer * self.experts);
        let job = if test_fault("spawn") {
            Err(std::io::Error::other("test fault"))
        } else {
            std::thread::Builder::new().name("ds41-fetch".into()).spawn_counted(move || read(&files, &moe, first, &reads))
        };
        let job = match job {
            Ok(j) => j,
            Err(x) => {
                // the slots taken above hold nothing yet: out of the cache again (as join_fetch does after a failed read)
                for (k, slot) in slots {
                    self.h.owner[slot] = None;
                    self.h.at.remove(&k);
                }
                self.guessed = (layer, Vec::new());
                return Err(e(format!("a reader thread: {x}")));
            }
        };
        self.fetch = Some(Fetch { layer, slots, job });
        Ok(())
    }

    fn join_fetch(&mut self) -> Result<()> {
        let Some(f) = self.fetch.take() else { return Ok(()) };
        let t0 = Instant::now();
        let r = f.job.join().unwrap_or_else(|_| Err("a reader panicked".into()));
        self.stats.fetch_wait_s += t0.elapsed().as_secs_f64();
        match r {
            Ok(r) => {
                self.stats.fetched += r.offs.len() as u64;
                let m = self.layers[f.layer];
                self.count(&m, &r);
                self.hoff.extend(r.offs);
                Ok(())
            }
            Err(x) => {
                for (k, slot) in f.slots {
                    self.h.owner[slot] = None;
                    self.h.at.remove(&k);
                }
                Err(e(format!("reading layer {}'s experts ahead: {x}", f.layer)))
            }
        }
    }

    /// Whether layer `layer`'s RAM class has all its slots, none free
    fn full(&self, layer: usize) -> bool {
        let c = self.lcls[layer] as usize;
        self.chave[c] >= self.ccap[c] && !(0..self.h.owner.len()).any(|i| self.hcls[i] as usize == c && self.h.owner[i].is_none())
    }

    /// Slot j of staging slab b, the slab made when first wanted
    fn stage_at(&mut self, b: usize, j: usize) -> Result<usize> {
        if self.stage[b].is_none() {
            let mut s = HostBuf::new(&self.gpu, self.experts * self.hslot + PAGE)?;
            let start = s.as_mut_slice().as_mut_ptr() as usize;
            self.stage[b] = Some((s, start.next_multiple_of(PAGE) - start));
        }
        let (s, off) = self.stage[b].as_ref().unwrap();
        Ok(s.as_slice().as_ptr() as usize + off + j * self.hslot)
    }

    fn count(&mut self, moe: &Moe, r: &Read) {
        self.stats.reads += r.offs.len() as u64;
        self.stats.read_bytes += r.offs.len() as u64 * moe.mats().iter().map(|m| m.stride as u64).sum::<u64>();
        self.stats.read_s += r.secs;
        self.stats.cached_reads += r.cached;
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // the reads ahead write into a staging slab: done before it goes
        if let Some(a) = self.ahead.take() {
            let _ = a.job.join();
        }
        if let Some(f) = self.fetch.take() {
            let _ = f.job.join();
        }
    }

}

/// The experts' matrices (keys from `first`, the layer's first) into the slots at the given addresses, READERS reads at a time
/// Threads spawned to read experts (a fetch's or a read ahead's, and each read's readers), all along: the trace's count
pub static SPAWNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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
        SPAWNS.fetch_add(READERS.min(jobs.len()) as u64, std::sync::atomic::Ordering::Relaxed);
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


/// NS_DS41_SCAN_COLD=1: Store::place's copies in a prompt pass (a scan) evicted first after their call
fn scan_cold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_SCAN_COLD").as_deref() == Ok("1"))
}

/// NS_DS41_PROBATION=1: a decode step's guessed expert that its layer did not take is reclaimed first
fn probation() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_PROBATION").as_deref() == Ok("1"))
}

/// NS_DS41_RAM_CLASSES: how many RAM slot sizes (1 to 4; default 1, every slot the largest layer's size)
fn ram_classes() -> usize {
    std::env::var("NS_DS41_RAM_CLASSES").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 4)
}

/// Each layer's class and the classes' slot sizes: `n` sizes from the layers' own (the largest always one), cut where
/// the layers' slots sum least
fn classes(rooms: &[usize], n: usize) -> (Vec<u8>, Vec<usize>) {
    let mut vals: Vec<usize> = rooms.to_vec();
    vals.sort_unstable();
    vals.dedup();
    let top = *vals.last().unwrap_or(&0);
    let pick = |cl: &[usize]| rooms.iter().map(|&r| cl.iter().position(|&c| c >= r).unwrap_or(cl.len() - 1)).collect::<Vec<usize>>();
    let mut best: Option<(usize, Vec<usize>)> = None;
    let lower = &vals[..vals.len().saturating_sub(1)];
    // every choice of n - 1 sizes below the largest (a few layer sizes: few choices)
    let k = (n - 1).min(lower.len());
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

/// Opt-in experiment. Only actual one-row demand updates the per-expert timestamp.
fn recent_slots(layers: usize, experts: usize) -> Option<Vec<u64>> {
    (std::env::var("NS_DS41_RECENT8").as_deref() == Ok("1")).then(|| vec![0; layers * experts])
}

/// NS_DS41_GROUP_LEND's tail: its bytes (256-aligned) and the whole slots lent. A tail under one slot is not made at
/// all when lending (the group then has buffers of its own), so a lent tail always has slots to take and give back
fn tail_slots(tail_bytes: u64, vslot: usize, lend: bool) -> (usize, usize) {
    let tail = (tail_bytes as usize).next_multiple_of(256);
    match (lend, tail / vslot.max(1)) {
        (false, _) => (tail, 0),
        (true, 0) => (0, 0),
        (true, n) => (tail, n),
    }
}

#[cfg(test)]
mod tail_tests {
    use super::tail_slots;

    #[test]
    fn a_sub_slot_tail_is_not_lent() {
        let vslot = 10_229_760;
        assert_eq!(tail_slots(5_000_000, vslot, true), (0, 0));
        assert_eq!(tail_slots(4 * 193 << 20, vslot, true).1, 4 * 193 * (1 << 20) / vslot);
        assert_eq!(tail_slots(5_000_000, vslot, false), (5_000_192, 0));
        assert_eq!(tail_slots(0, vslot, true), (0, 0));
    }
}

trait Counted {
    fn spawn_counted<F: FnOnce() -> T + Send + 'static, T: Send + 'static>(self, f: F) -> std::io::Result<std::thread::JoinHandle<T>>;
}

impl Counted for std::thread::Builder {
    fn spawn_counted<F: FnOnce() -> T + Send + 'static, T: Send + 'static>(self, f: F) -> std::io::Result<std::thread::JoinHandle<T>> {
        SPAWNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.spawn(f)
    }
}
