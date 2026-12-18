//! Where the routed experts are: every one of them once in page-locked RAM, gate, up and down on end, the file's blocks as
//! they are; and copies of the most wanted in VRAM. Nothing is read from the drive after the load.
//!
//! What a conversation asks for stays much the same over some tens of tokens and differs from one to the next: on the routing
//! of ten texts (reference/glm5next/skew.py) 900 places held by the other texts' counts served 13 % of the lookups, places
//! that follow the last tokens 47 %. So an expert that crosses to the card for a pass takes the place of the coldest one
//! there. The heat of an expert is its uses, each worth half after `half_life` tokens.

use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Mutex};

use nextcuda_core::{DevBuf, Error, Gpu, HostBuf, Result};
use nextcuda_gguf::Tensor;

use crate::cpu::{self, Layout};
use crate::model::{Model, Role};

fn e(s: impl Into<String>) -> Error {
    Error(s.into())
}

const NONE: u32 = u32::MAX;
const PAGE: usize = 4096;
/// Bytes of one read, and the threads that read
const PIECE: usize = 8 << 20;
const READERS: usize = 8;
/// Tokens after which a use counts half: 8 and 16 served alike, 128 a tenth less (budget.py)
const HALF_LIFE: f64 = 12.0;

/// One block's experts
pub struct Moe {
    pub lay: Layout,
    /// the offsets of up and down behind gate, and an expert's bytes
    pub at: (usize, usize, usize),
    ram: HostBuf,
}

impl Moe {
    /// Expert `x` in RAM
    pub fn host(&self, x: usize) -> *const u8 {
        self.ram.as_slice()[x * self.at.2..][..self.at.2].as_ptr()
    }
    pub fn ram(&self) -> (&HostBuf, usize) {
        (&self.ram, self.at.2)
    }
}

pub struct Store {
    pub experts: usize,
    /// by block; None: a dense layer
    pub layers: Vec<Option<Moe>>,
    /// VRAM: places of `room` bytes, and each expert's place [block][expert]
    hot: Option<DevBuf>,
    /// more places, in the work memory, while no long prompt needs it (`lend`)
    tail: Option<DevBuf>,
    open: std::sync::atomic::AtomicUsize,
    /// the last copy's ticket
    copied: std::sync::atomic::AtomicI64,
    room: usize,
    at: Vec<AtomicU32>,
    heat: Mutex<Heat>,
    /// uses since the load, and what earlier runs counted
    uses: Vec<AtomicU64>,
    before: Vec<f64>,
}

struct Heat {
    /// by expert, each use worth 2^(its token / half_life): what is older counts less without touching it
    of: Vec<f64>,
    clock: f64,
    /// by place: its expert, and the ticket after which it may be written over
    owner: Vec<u32>,
    used: Vec<Option<i64>>,
}

/// MemAvailable
pub fn available_ram() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    s.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok().map(|k| k << 10)
}

/// The layout of block `l`'s experts, None for a dense one
pub fn layout(m: &Model, l: u64) -> Result<Option<Layout>> {
    let Some(g) = m.tensor(l, Role::ExpGate) else { return Ok(None) };
    let (Some(u), Some(d)) = (m.tensor(l, Role::ExpUp), m.tensor(l, Role::ExpDown)) else { return Err(e(format!("block {l}: experts without their up or down"))) };
    if u.ty != g.ty || !cpu::supports(g.ty.code() as i32) || !cpu::supports(d.ty.code() as i32) {
        return Err(e(format!("block {l}: experts of types {} / {} / {}, which the CPU's products do not take", g.ty.name(), u.ty.name(), d.ty.name())));
    }
    Ok(Some(Layout { d: m.g.n_embd as usize, n_ff: m.g.ffn_expert as usize, gu: g.ty.code() as i32, down: d.ty.code() as i32, clamp: m.g.swiglu_limit as f32 }))
}

/// A piece of a tensor to read: bytes [from, from + len) of it, into the slab `to` of a block where expert x starts at x * per
struct Read<'a> {
    t: &'a Tensor,
    from: usize,
    len: usize,
    stride: usize,
    to: usize,
    per: usize,
    off: usize,
}

#[repr(align(4096))]
#[derive(Clone)]
struct Page(#[allow(dead_code)] [u8; PAGE]);

fn read(files: &[(std::fs::File, std::fs::File)], r: &Read, room: &mut [Page]) -> std::io::Result<()> {
    let (direct, plain) = &files[r.t.shard];
    let start = r.t.offset as usize + r.from;
    let lo = start / PAGE * PAGE;
    let hi = (start + r.len).next_multiple_of(PAGE);
    // SAFETY: whole pages of plain bytes.
    let b = unsafe { std::slice::from_raw_parts_mut(room.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(room)) };
    let mut got = 0;
    while got < start + r.len - lo {
        // (a direct read takes whole pages only, but for the file's end)
        let f = if got.is_multiple_of(PAGE) { direct } else { plain };
        match f.read_at(&mut b[got..hi - lo], (lo + got) as u64) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => got += n,
            Err(x) if x.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) if got.is_multiple_of(PAGE) => got += plain.read_at(&mut b[got..hi - lo], (lo + got) as u64)?,
            Err(x) => return Err(x),
        }
    }
    let (mut at, mut p) = (r.from, start - lo);
    while at < r.from + r.len {
        let (x, o) = (at / r.stride, at % r.stride);
        let n = (r.stride - o).min(r.from + r.len - at);
        // SAFETY: inside expert x's part of the slab, which no other read writes; the slab outlives the readers.
        unsafe { std::ptr::copy_nonoverlapping(b[p..p + n].as_ptr(), (r.to + x * r.per + r.off + o) as *mut u8, n) };
        at += n;
        p += n;
    }
    Ok(())
}

impl Store {
    /// All experts of blocks 0 .. `blocks` into RAM
    pub fn load(m: &Model, gpu: &Arc<Gpu>, blocks: u64, keep_free: u64, pinned: bool) -> Result<Store> {
        let n = m.g.n_expert as usize;
        let lays = (0..blocks).map(|l| layout(m, l)).collect::<Result<Vec<_>>>()?;
        let need: u64 = lays.iter().flatten().map(|l| (n * l.at().2) as u64).sum();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if let Some(a) = available_ram().filter(|a| *a < need + keep_free) {
            return Err(e(format!("the experts need {:.1} GiB of RAM and {:.0} GiB are to stay free: {:.1} GiB is available", gib(need), gib(keep_free), gib(a))));
        }
        let files = m.file.paths.iter().map(|p| {
            let plain = std::fs::File::open(p)?;
            // O_DIRECT: past the page cache, which would hold a second copy
            let direct = std::fs::OpenOptions::new().read(true).custom_flags(0o40000).open(p).or_else(|_| plain.try_clone())?;
            Ok((direct, plain))
        }).collect::<std::io::Result<Vec<_>>>().map_err(|x| e(x.to_string()))?;
        let (tx, rx) = mpsc::channel::<Read>();
        let rx = Mutex::new(rx);
        let failed = Mutex::new(None::<String>);
        let mut layers = Vec::new();
        std::thread::scope(|s| -> Result<()> {
            for _ in 0..READERS {
                s.spawn(|| {
                    let mut room = vec![Page([0; PAGE]); PIECE / PAGE + 2];
                    loop {
                        let r = rx.lock().unwrap_or_else(|x| x.into_inner()).recv();
                        let Ok(r) = r else { return };
                        if let Err(x) = read(&files, &r, &mut room) {
                            *failed.lock().unwrap_or_else(|x| x.into_inner()) = Some(format!("reading {}: {x}", r.t.name));
                        }
                    }
                });
            }
            // the memory is got here, block by block, while the readers fill what there is
            let tx = tx;
            for (l, lay) in lays.iter().enumerate() {
                let Some(lay) = lay else {
                    layers.push(None);
                    continue;
                };
                let at = lay.at();
                let mut ram = if pinned { HostBuf::new(gpu, n * at.2)? } else { HostBuf::pageable(gpu, n * at.2) };
                let to = ram.as_mut_slice().as_mut_ptr() as usize;
                for (role, off, stride) in [(Role::ExpGate, 0, at.0), (Role::ExpUp, at.0, at.1 - at.0), (Role::ExpDown, at.1, at.2 - at.1)] {
                    let t = m.tensor(l as u64, role).ok_or_else(|| e("an expert tensor is missing"))?;
                    if t.bytes as usize != n * stride {
                        return Err(e(format!("{}: {} bytes for {n} experts of {stride}", t.name, t.bytes)));
                    }
                    for from in (0..n * stride).step_by(PIECE) {
                        let _ = tx.send(Read { t, from, len: PIECE.min(n * stride - from), stride, to, per: at.2, off });
                    }
                }
                layers.push(Some(Moe { lay: *lay, at, ram }));
            }
            Ok(())
        })?;
        if let Some(x) = failed.into_inner().unwrap_or_else(|x| x.into_inner()) {
            return Err(e(x));
        }
        let room = layers.iter().flatten().map(|m: &Moe| m.at.2.next_multiple_of(256)).max().unwrap_or(0);
        let all = layers.len() * n;
        Ok(Store { experts: n, layers, hot: None, tail: None, open: 0.into(), copied: (-1).into(), room, at: (0..all).map(|_| AtomicU32::new(NONE)).collect(), heat: Mutex::new(Heat { of: vec![0.0; all], clock: 0.0, owner: Vec::new(), used: Vec::new() }), uses: (0..all).map(|_| AtomicU64::new(0)).collect(), before: vec![0.0; all] })
    }

    /// experts VRAM holds
    pub fn places(&self) -> usize {
        self.open.load(Relaxed)
    }

    pub fn room(&self) -> usize {
        self.room
    }

    /// Places in `b` beside the others: how many
    pub fn more(&mut self, b: DevBuf) -> usize {
        let n = b.len.saturating_sub(255) / self.room.max(1);
        let h = self.heat.get_mut().unwrap_or_else(|x| x.into_inner());
        if h.owner.is_empty() || n == 0 {
            return 0;
        }
        h.owner.extend((0..n).map(|_| NONE));
        h.used.extend((0..n).map(|_| None));
        self.tail = Some(b);
        n
    }

    /// Opens as many places of `more` as leave its first `keep` bytes alone, and closes the others: true when that changed
    /// something. Nothing on the card may use that memory before (opening) or after (closing) without waiting for the ticket `last_copy`
    pub fn lend(&self, keep: usize) -> bool {
        let mut h = self.heat();
        let Some(tail) = &self.tail else { return false };
        let first = self.hot.as_ref().map_or(0, |b| b.len / self.room.max(1));
        let to = first + tail.len.saturating_sub(keep.saturating_add(255)) / self.room.max(1);
        let was = self.open.swap(to, Relaxed);
        for p in to..was.max(to) {
            let o = std::mem::replace(&mut h.owner[p], NONE);
            h.used[p] = None;
            if o != NONE {
                self.at[o as usize].store(NONE, Relaxed);
            }
        }
        was != to
    }

    pub fn last_copy(&self) -> Option<i64> {
        Some(self.copied.load(Relaxed)).filter(|t| *t >= 0)
    }

    /// Place `p`: its buffer, the offset in it, its address
    fn place(&self, p: usize) -> Option<(&DevBuf, usize, u64)> {
        let hot = self.hot.as_ref()?;
        let n = hot.len / self.room;
        let (b, o) = if p < n {
            (hot, p * self.room)
        } else {
            // (from the end: a pass that needs little of that memory takes its beginning)
            let b = self.tail.as_ref()?;
            (b, b.len.checked_sub((p - n + 1) * self.room)? & !255)
        };
        Some((b, o, b.ptr() as u64 + o as u64))
    }

    /// `bytes` of VRAM filled with the most used experts of earlier runs (without counts: the blocks' first, in turn)
    pub fn warm(&mut self, gpu: &Arc<Gpu>, bytes: usize) -> Result<usize> {
        let mut order: Vec<usize> = (0..self.at.len()).filter(|i| self.layers[i / self.experts].is_some()).collect();
        let n = (bytes / self.room.max(1)).min(order.len());
        order.sort_by(|a, b| self.before[*b].total_cmp(&self.before[*a]).then((a % self.experts).cmp(&(b % self.experts))).then(a.cmp(b)));
        if n == 0 {
            return Ok(0);
        }
        let hot = DevBuf::new(gpu, n * self.room)?;
        let mut last = None;
        for (p, i) in order[..n].iter().enumerate() {
            let m = self.layers[i / self.experts].as_ref().ok_or_else(|| e("no experts there"))?;
            last = Some(hot.copy_from_host_async(p * self.room, &m.ram, i % self.experts * m.at.2, m.at.2, &[])?);
            self.at[*i].store(p as u32, Relaxed);
        }
        if let Some(t) = last {
            gpu.wait_ticket(t)?;
        }
        self.hot = Some(hot);
        self.open = n.into();
        let h = self.heat.get_mut().unwrap_or_else(|x| x.into_inner());
        h.owner = order[..n].iter().map(|i| *i as u32).collect();
        h.used = vec![None; n];
        // among the experts not asked for yet the earlier runs' favourites stay longest
        let most = self.before.iter().copied().fold(1e-9, f64::max);
        h.of.iter_mut().zip(&self.before).for_each(|(h, b)| *h = b / most * 1e-6);
        Ok(n)
    }

    fn heat(&self) -> std::sync::MutexGuard<'_, Heat> {
        self.heat.lock().unwrap_or_else(|x| x.into_inner())
    }

    /// `rows` more tokens: what is counted from here on is theirs
    pub fn tick(&self, rows: usize) {
        let mut h = self.heat();
        h.clock += rows as f64 / HALF_LIFE;
        if h.clock > 500.0 {
            let k = (-h.clock).exp2();
            h.of.iter_mut().for_each(|x| *x *= k);
            h.clock = 0.0;
        }
    }

    /// Block `l` routes row `r` (of `of`) of the pass to each of these experts
    pub fn count(&self, l: usize, uses: impl Iterator<Item = (usize, usize)>, of: usize) {
        let mut h = self.heat();
        for (x, r) in uses {
            let i = l * self.experts + x;
            self.uses[i].fetch_add(1, Relaxed);
            h.of[i] += (h.clock - (of - 1 - r) as f64 / HALF_LIFE).exp2();
        }
    }

    /// `ids` of block `l`, the most wanted first
    pub fn hottest(&self, l: usize, ids: &mut [usize]) {
        let h = self.heat();
        ids.sort_by(|a, b| h.of[l * self.experts + b].total_cmp(&h.of[l * self.experts + a]).then(a.cmp(b)));
    }

    /// A place for expert `x` of block `l`, which is about to be copied there: that of the coldest expert, when that is
    /// colder (not asked when the expert is only a guess: !`sure`) and not `held` (block, expert). Its address, its number, and the ticket its old content is needed until
    pub fn admit(&self, l: usize, x: usize, held: &dyn Fn(usize, usize) -> bool, sure: bool) -> Option<(u64, usize, Option<i64>)> {
        self.hot.as_ref()?;
        let mut h = self.heat();
        let open = self.open.load(Relaxed);
        let i = l * self.experts + x;
        let free = |o: usize| !held(o / self.experts, o % self.experts);
        let (p, cold) = h.owner[..open].iter().enumerate().filter(|(_, o)| **o == NONE || free(**o as usize)).map(|(p, o)| (p, if *o == NONE { -1.0 } else { h.of[*o as usize] })).min_by(|a, b| a.1.total_cmp(&b.1))?;
        if sure && cold >= h.of[i] {
            return None;
        }
        if h.owner[p] != NONE {
            self.at[h.owner[p] as usize].store(NONE, Relaxed);
        }
        h.owner[p] = i as u32;
        self.at[i].store(p as u32, Relaxed);
        Some((self.place(p)?.2, p, h.used[p].take()))
    }

    /// Copies expert `x` of block `l` into place `p`: the ticket
    pub fn fill(&self, l: usize, x: usize, p: usize, after: Option<i64>) -> Result<i64> {
        let ((b, o, _), m) = (self.place(p).ok_or_else(|| e("no places"))?, self.layers[l].as_ref().ok_or_else(|| e("a dense layer"))?);
        let t = b.copy_from_host_async(o, &m.ram, x * m.at.2, m.at.2, after.as_slice())?;
        self.copied.store(t, Relaxed);
        Ok(t)
    }

    /// The place of the expert at `a` is read until ticket `t`
    pub fn busy(&self, a: u64, t: Option<i64>) {
        let Some(hot) = &self.hot else { return };
        let n = hot.len / self.room;
        let o = (a as usize).wrapping_sub(hot.ptr() as usize);
        let p = match &self.tail {
            _ if o < hot.len => o / self.room,
            Some(b) if (a as usize).wrapping_sub(b.ptr() as usize) < b.len => n + (b.ptr() as usize + b.len - a as usize) / self.room - 1,
            _ => return,
        };
        if let Some(u) = self.heat().used.get_mut(p) {
            *u = t;
        }
    }

    /// Expert `x` of block `l` in VRAM, if it is there
    pub fn vram(&self, l: usize, x: usize) -> Option<u64> {
        let p = self.at[l * self.experts + x].load(Relaxed);
        if p == NONE {
            return None;
        }
        Some(self.place(p as usize)?.2)
    }

    /// The counts of earlier runs: little-endian f32 [blocks][experts] behind "GLMR" and the two numbers
    pub fn read_profile(&mut self, p: &std::path::Path) -> Result<()> {
        let b = std::fs::read(p).map_err(|x| e(format!("{}: {x}", p.display())))?;
        let w = |i: usize| b[i..i + 4].try_into().map(u32::from_le_bytes).unwrap_or(0) as usize;
        if b.len() < 12 || &b[..4] != b"GLMR" || w(8) != self.experts || b.len() != 12 + w(4) * w(8) * 4 {
            return Err(e(format!("{}: not a routing profile of this model", p.display())));
        }
        for (v, c) in self.before.iter_mut().zip(b[12..].chunks_exact(4)) {
            *v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
        }
        Ok(())
    }

    /// This run's counts on top of half the earlier ones'
    pub fn save_profile(&self, p: &std::path::Path) -> std::io::Result<usize> {
        let mut b = b"GLMR".to_vec();
        b.extend((self.layers.len() as u32).to_le_bytes());
        b.extend((self.experts as u32).to_le_bytes());
        let mut n = 0;
        for (u, v) in self.uses.iter().zip(&self.before) {
            let x = u.load(Relaxed) as f64 + v * 0.5;
            n += (x > 0.0) as usize;
            b.extend((x as f32).to_le_bytes());
        }
        std::fs::write(p, b)?;
        Ok(n)
    }
}

#[cfg(test)]
mod lend_tests {
    use super::*;

    /// 4 places and 3 more that can be lent, 2 blocks of 8 experts
    fn store(gpu: &Arc<Gpu>) -> Store {
        let heat = Heat { of: vec![0.0; 16], clock: 0.0, owner: (0..4).collect(), used: vec![None; 4] };
        let mut s = Store { experts: 8, layers: Vec::new(), hot: Some(DevBuf::new(gpu, 4 * 256).unwrap()), tail: None, open: 4.into(), copied: (-1).into(), room: 256,
                            at: (0..16).map(|i| AtomicU32::new(if i < 4 { i } else { NONE })).collect(), heat: Mutex::new(heat), uses: (0..16).map(|_| AtomicU64::new(0)).collect(), before: vec![0.0; 16] };
        assert_eq!(s.more(DevBuf::new(gpu, 3 * 256 + 255).unwrap()), 3);
        s
    }

    #[test]
    fn lent_places_fill_before_anything_is_dropped_and_go_back_with_what_they_hold() {
        let s = store(&Gpu::detached("test"));
        assert_eq!(s.places(), 4);
        assert!(s.lend(0) && !s.lend(0), "the second time nothing changes");
        assert_eq!(s.places(), 7);
        let got: Vec<u64> = (0..3).map(|x| s.admit(1, x, &|_, _| false, true).unwrap().0).collect();
        assert!((0..4).all(|x| s.vram(0, x).is_some()) && (0..3).all(|x| s.vram(1, x) == Some(got[x])));
        // a pass that needs one place's room takes the beginning of that memory
        assert!(s.lend(256));
        assert_eq!((0..3).filter(|x| s.vram(1, *x).is_some()).count(), 2);
        let low = *got.iter().min().unwrap();
        assert!((0..3).all(|x| s.vram(1, x) != Some(low)));
        s.lend(usize::MAX);
        assert!((0..3).all(|x| s.vram(1, x).is_none()) && (0..4).all(|x| s.vram(0, x).is_some()));
        assert_eq!(s.places(), 4);
    }

    #[test]
    fn a_place_is_marked_busy_by_its_address_on_both_sides() {
        let s = store(&Gpu::detached("test"));
        s.lend(0);
        for p in 0..7 {
            s.busy(s.place(p).unwrap().2, Some(p as i64));
        }
        assert_eq!(s.heat().used, (0..7).map(Some).collect::<Vec<_>>());
    }
}
