//! Where the routed experts are (docs/ports/deepseek41.md, section 3): 123 GiB of them against 124 GiB of RAM. Two
//! caches over the file, each least-recently-used:
//!
//! - page-locked RAM slots, got a slab at a time as they are first wanted, up to the plan's share; an expert missing there
//!   is read into one past the page cache (O_DIRECT, its three matrices at once, the file's page offset kept so that the
//!   drive writes straight into the slot);
//! - VRAM slots, which the products read: an expert a pass routes to crosses there from its RAM slot.
//!
//! The scheme is ergo's store (llm/ergo/src/store.rs: direct reads into aligned slots, RAM under VRAM), cut down: no
//! prefetch, no heat, no profile yet. `ensure` is synchronous: it returns once a layer's experts are on the card.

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

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub reads: u64,
    pub read_bytes: u64,
    pub read_s: f64,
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
    /// the least recently used slot not used at `now` (a free one first)
    fn victim(&self, now: u64) -> Option<usize> {
        if let Some(i) = self.owner.iter().position(Option::is_none) {
            return Some(i);
        }
        (0..self.owner.len()).filter(|&i| self.used[i] < now).min_by_key(|&i| self.used[i])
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

pub struct Store {
    gpu: Arc<Gpu>,
    pub layers: Vec<Moe>,
    experts: usize,
    direct: Vec<Option<File>>,
    plain: Vec<File>,
    /// VRAM: one allocation of slots of `vslot` bytes
    vram: DevBuf,
    vslot: usize,
    v: Lru,
    /// RAM: slabs of slots of `hslot` bytes, page-aligned; up to `hmax` slots
    slabs: Vec<HostBuf>,
    bases: Vec<usize>,
    hslot: usize,
    hmax: usize,
    h: Lru,
    /// where an expert's matrices start in its RAM slot (the skew inside the first page)
    hoff: HashMap<u32, [usize; 3]>,
    tick: u64,
    pub stats: Stats,
}

impl Store {
    /// The layers' expert tensors; VRAM for `vram_bytes` of experts, page-locked RAM for `ram_bytes` at most
    pub fn open(f: &Gguf, gpu: &Arc<Gpu>, n_layer: usize, vram_bytes: u64, ram_bytes: u64) -> Result<Store> {
        let layers: Vec<Moe> = (0..n_layer).map(|il| {
            let m = |n: &str| Mat::of(f, &format!("blk.{il}.ffn_{n}_exps.weight"));
            Ok(Moe { gate: m("gate")?, up: m("up")?, down: m("down")? })
        }).collect::<Result<_>>()?;
        let experts = f.tensor("blk.0.ffn_gate_exps.weight").map_or(0, |t| t.shape[0] as usize);
        let vslot = layers.iter().map(|l| l.mats().iter().map(|m| m.stride.next_multiple_of(256)).sum::<usize>()).max().unwrap_or(0);
        let hslot = layers.iter().map(|l| l.mats().iter().map(|m| m.room()).sum::<usize>()).max().unwrap_or(0);
        let nv = (vram_bytes / vslot as u64) as usize;
        let hmax = (ram_bytes / hslot as u64) as usize;
        // a prompt's layer may route to every expert: both caches hold at least a layer's
        if nv < experts || hmax < experts {
            return Err(e(format!("room for {nv} experts in VRAM and {hmax} in RAM: a layer's {experts} need to fit both")));
        }
        let vram = DevBuf::new(gpu, nv * vslot)?;
        let mut v = Lru::new();
        v.add_slots(nv);
        let mut direct = Vec::new();
        let mut plain = Vec::new();
        for p in &f.paths {
            plain.push(File::open(p).map_err(|x| e(format!("{}: {x}", p.display())))?);
            direct.push(std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p).ok());
        }
        Ok(Store { gpu: gpu.clone(), layers, experts, direct, plain, vram, vslot, v, slabs: Vec::new(), bases: Vec::new(), hslot, hmax, h: Lru::new(),
                   hoff: HashMap::new(), tick: 0, stats: Stats::default() })
    }

    pub fn slots(&self) -> (usize, usize) {
        (self.v.owner.len(), self.h.owner.len())
    }

    fn key(&self, layer: usize, x: usize) -> u32 {
        (layer * self.experts + x) as u32
    }

    /// One more slab of RAM slots, if the cap allows and the driver gives it
    fn grow(&mut self) -> bool {
        let have = self.h.owner.len();
        if have >= self.hmax {
            return false;
        }
        let n = (SLAB / self.hslot).max(1).min(self.hmax - have);
        let Ok(mut b) = HostBuf::new(&self.gpu, n * self.hslot + PAGE) else { return false };
        let base = b.as_mut_slice().as_mut_ptr() as usize;
        let base = base.next_multiple_of(PAGE);
        self.slabs.push(b);
        for i in 0..n {
            self.bases.push(base + i * self.hslot);
        }
        self.h.add_slots(n);
        true
    }

    /// Layer `layer`'s experts `ids` on the card, in that order. They stay there until the next call.
    pub fn ensure(&mut self, layer: usize, ids: &[usize]) -> Result<Vec<Place>> {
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
        // what must come from the file first
        let mut reads: Vec<(u32, usize)> = Vec::new();
        for &x in ids {
            let k = self.key(layer, x);
            if self.v.at.contains_key(&k) || self.h.at.contains_key(&k) || reads.iter().any(|r| r.0 == k) {
                continue;
            }
            let slot = loop {
                if let Some(s) = self.h.owner.iter().position(Option::is_none) {
                    break s;
                }
                if self.grow() {
                    continue;
                }
                break self.h.victim(now).ok_or_else(|| e("no RAM slot free for an expert"))?;
            };
            self.h.take(slot, k, now);
            reads.push((k, slot));
        }
        if !reads.is_empty() {
            self.read(&moe, layer, &reads)?;
        }
        let mut out = Vec::with_capacity(ids.len());
        for &x in ids {
            let k = self.key(layer, x);
            if let Some(&s) = self.v.at.get(&k) {
                self.v.used[s] = now;
                self.stats.vram_hits += 1;
            } else {
                let s = self.v.victim(now).ok_or_else(|| e("no VRAM slot free for an expert"))?;
                self.v.take(s, k, now);
                let hs = *self.h.at.get(&k).ok_or_else(|| e("an expert neither in VRAM nor in RAM"))?;
                self.h.used[hs] = now;
                if !reads.iter().any(|r| r.0 == k) {
                    self.stats.ram_hits += 1;
                }
                let offs = self.hoff[&k];
                let mut at = s * self.vslot;
                for (m, off) in moe.mats().iter().zip(offs) {
                    // SAFETY: the slot's bytes, written by the reads (joined) and not changed while this copy runs.
                    let src = unsafe { std::slice::from_raw_parts((self.bases[hs] + off) as *const u8, m.stride) };
                    self.vram.write(at, src)?;
                    at += m.stride.next_multiple_of(256);
                }
            }
            let s = self.v.at[&k];
            let base = self.vram.ptr() as u64 + (s * self.vslot) as u64;
            let g = moe.gate.stride.next_multiple_of(256) as u64;
            out.push(Place { gate: base, up: base + g, down: base + g + moe.up.stride.next_multiple_of(256) as u64 });
        }
        Ok(out)
    }

    /// The experts' matrices into their RAM slots, READERS reads at a time
    fn read(&mut self, moe: &Moe, layer: usize, reads: &[(u32, usize)]) -> Result<()> {
        let t0 = Instant::now();
        let mut jobs = Vec::new();
        for &(k, slot) in reads {
            let x = k as usize - layer * self.experts;
            let mut room = self.bases[slot];
            let mut offs = [0usize; 3];
            for (i, m) in moe.mats().iter().enumerate() {
                let at = m.at(x);
                let head = (at % PAGE as u64) as usize;
                offs[i] = room - self.bases[slot] + head;
                jobs.push((m.shard, at - head as u64, room, head + m.stride));
                room += m.room();
            }
            self.hoff.insert(k, offs);
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let cached = std::sync::atomic::AtomicU64::new(0);
        let (direct, plain) = (&self.direct, &self.plain);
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
            for &(k, slot) in reads {
                self.h.owner[slot] = None;
                self.h.at.remove(&k);
            }
            return Err(e(format!("reading layer {layer}'s experts: {x}")));
        }
        self.stats.reads += reads.len() as u64;
        self.stats.read_bytes += reads.len() as u64 * moe.mats().iter().map(|m| m.stride as u64).sum::<u64>();
        self.stats.read_s += t0.elapsed().as_secs_f64();
        self.stats.cached_reads += cached.into_inner();
        Ok(())
    }
}
