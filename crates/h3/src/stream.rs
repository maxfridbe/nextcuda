//! A denoiser larger than its card: as many blocks on the card as fit, the others' matrices in pinned host memory and
//! copied over ahead of their turn, every step (an int8 H3 is 19.5 GiB, Q6_K 15.4: a 16 GB card holds neither beside a
//! clip's buffers). The copies run on the copy stream while the blocks before compute and are ordered against the
//! kernels on the card (`Buf::feed`), so the host never waits for one.
//!
//! `SLOTS` buffers take the streamed blocks in turn. Which blocks stream: spread over the stack (`order`), so a copy has
//! the resident blocks between two streamed ones to hide behind, and nested: a longer clip moves more blocks off the
//! card, the ones already off stay off.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::device::{Buf, Device, Pinned};
use crate::{Ctx as _, Error, Result};

/// Buffers the streamed blocks take turns in: one computing, one landing
pub const SLOTS: usize = 2;
/// Where a matrix may start in a slot (cuBLASLt's int8 operands are the pickiest)
const ALIGN: usize = 256;

/// Host memory left free beside the pinned copies
const HOST_FLOOR: u64 = 8 << 30;

/// The order blocks leave the card in: each next one far from those already gone (the van der Corput sequence over the
/// stack), so any first k of them are spread about evenly
pub fn order(n: usize) -> Vec<usize> {
    let bits = usize::BITS - n.max(2).next_power_of_two().leading_zeros() - 1;
    let mut out: Vec<usize> = Vec::with_capacity(n);
    for i in 0..1usize << bits {
        let r = i.reverse_bits() >> (usize::BITS - bits);
        if r < n {
            out.push(r);
        }
    }
    out
}

/// The blocks to stream when the card has `room` bytes for all the matrices: none when they fit, else the fewest of
/// `order`'s first with which the resident ones and the slots do. `Err`: not even everything streamed.
pub fn plan(bytes: &[u64], room: u64) -> std::result::Result<Vec<usize>, u64> {
    let total: u64 = bytes.iter().sum();
    if total <= room {
        return Ok(Vec::new());
    }
    let (mut left, mut widest) = (total, 0u64);
    let mut out = Vec::new();
    for i in order(bytes.len()) {
        left -= bytes[i];
        widest = widest.max(bytes[i]);
        out.push(i);
        // SLOTS blocks or fewer would only sit in their slots
        if out.len() > SLOTS && left + SLOTS as u64 * widest <= room {
            out.sort_unstable();
            return Ok(out);
        }
    }
    Err(SLOTS as u64 * widest)
}

/// A block's matrices, one after the other: (name, file offset, bytes, where it starts in the slot)
pub type Parts = Vec<(String, u64, usize, usize)>;

/// `parts` laid out: the starts filled in; the bytes they take
pub fn lay_out(parts: &mut Parts) -> usize {
    let mut at = 0;
    for p in parts.iter_mut() {
        p.3 = at;
        at = (at + p.2).next_multiple_of(ALIGN);
    }
    at
}

/// The streamed blocks' pinned copies, kept by the engine across its releases of the blocks
#[derive(Default)]
pub struct HostCache {
    blocks: BTreeMap<usize, Arc<Pinned>>,
}

impl HostCache {
    /// Reads the blocks of `want` that are not kept yet from `path` with `threads` readers. (Those a longer clip
    /// streamed stay: the next long clip needs them again.)
    /// Refused when the host has not the memory (a floor of 8 GiB stays free).
    pub fn fill(&mut self, dev: &Arc<Device>, path: &Path, want: &[(usize, Parts, usize)], threads: usize) -> Result<u64> {
        self.blocks.retain(|i, p| p.device().same(dev) && want.iter().all(|w| w.0 != *i || w.2 == p.len()));
        let new: Vec<&(usize, Parts, usize)> = want.iter().filter(|w| !self.blocks.contains_key(&w.0)).collect();
        let need: u64 = new.iter().map(|w| w.2 as u64).sum();
        if need == 0 {
            return Ok(0);
        }
        if let Some(room) = crate::moe::host_room().filter(|r| *r < need + HOST_FLOOR) {
            let g = |b: u64| b as f64 / 1073741824.0;
            return Err(Error(format!(
                "the blocks that do not fit on the card need {:.1} GiB of pinned host memory with {:.1} GiB left free, and the host has {:.1} GiB: free host memory, or take a smaller denoiser (Q4_K_M)",
                g(need), g(HOST_FLOOR), g(room))));
        }
        let made = new.iter().map(|w| dev.alloc_pinned(w.2).map(|p| (w.0, p))).collect::<Result<Vec<_>>>().ctx("pinned memory for the streamed blocks")?;
        let next = AtomicUsize::new(0);
        let failed: Mutex<Option<Error>> = Mutex::new(None);
        std::thread::scope(|s| {
            for _ in 0..threads.max(1) {
                s.spawn(|| {
                    let run = || -> Result<()> {
                        let f = File::open(path)?;
                        loop {
                            let j = next.fetch_add(1, Ordering::Relaxed);
                            if j >= new.len() || failed.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                                return Ok(());
                            }
                            for (name, at, n, start) in &new[j].1 {
                                // SAFETY: block j's memory is this thread's alone (the counter hands each out once), and
                                // nothing is uploaded from it before the threads are joined.
                                f.read_exact_at(unsafe { made[j].1.region(*start, *n) }, *at).ctx(format!("reading {name}"))?;
                            }
                        }
                    };
                    if let Err(e) = run() {
                        failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
                    }
                });
            }
        });
        if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
        self.blocks.extend(made.into_iter().map(|(i, p)| (i, Arc::new(p))));
        Ok(need)
    }
}

/// The streamed blocks of a stack on one card
pub struct Stream {
    dev: Arc<Device>,
    /// the streamed blocks, ascending, and each one's pinned matrices: the p-th runs from slot p % SLOTS
    pub blocks: Vec<usize>,
    host: Vec<Arc<Pinned>>,
    slots: Vec<Arc<Buf>>,
    /// which block each slot holds or is being fed
    holds: Mutex<[Option<usize>; SLOTS]>,
}

impl Stream {
    /// The slots for `want` (their pinned copies already in `cache`)
    pub fn new(dev: &Arc<Device>, want: &[(usize, Parts, usize)], cache: &HostCache) -> Result<Stream> {
        let widest = want.iter().map(|w| w.2).max().unwrap_or(0);
        Ok(Stream {
            dev: dev.clone(),
            blocks: want.iter().map(|w| w.0).collect(),
            host: want.iter().map(|w| cache.blocks.get(&w.0).cloned().ok_or_else(|| Error(format!("block {} has no pinned copy", w.0)))).collect::<Result<_>>()?,
            slots: (0..SLOTS).map(|_| dev.alloc(widest).map(Arc::new)).collect::<Result<_>>().ctx("the streamed blocks' slots")?,
            holds: Mutex::new([None; SLOTS]),
        })
    }

    /// The bytes of the slots on the card
    pub fn slot_bytes(&self) -> u64 {
        self.slots.iter().map(|b| b.len() as u64).sum()
    }

    /// The bytes copied over a step
    pub fn bytes(&self) -> u64 {
        self.host.iter().map(|h| h.len() as u64).sum()
    }

    /// The slot block `i` runs from
    pub fn slot_of(&self, i: usize) -> Option<&Arc<Buf>> {
        self.blocks.binary_search(&i).ok().map(|p| &self.slots[p % SLOTS])
    }

    fn feed(&self, holds: &mut [Option<usize>; SLOTS], p: usize) -> Result<()> {
        let s = p % SLOTS;
        if holds[s] != Some(p) {
            holds[s] = None;
            self.slots[s].feed(s, &self.host[p]).ctx(format!("copying block {} to the card", self.blocks[p]))?;
            holds[s] = Some(p);
        }
        Ok(())
    }

    /// Before block `i`'s kernels are queued: they wait for its matrices (copied now if they were not on their way)
    pub fn begin(&self, i: usize) -> Result<()> {
        let Ok(p) = self.blocks.binary_search(&i) else { return Ok(()) };
        let mut h = self.holds.lock().unwrap_or_else(|e| e.into_inner());
        self.feed(&mut h, p)?;
        self.dev.fed(p % SLOTS)
    }

    /// After block `i`'s kernels are queued: its slot goes to the next block that runs from it (after the last, the
    /// first one's, for the next step)
    pub fn end(&self, i: usize) -> Result<()> {
        let Ok(p) = self.blocks.binary_search(&i) else { return Ok(()) };
        self.dev.fed_done(p % SLOTS)?;
        let next = if p + SLOTS < self.blocks.len() { p + SLOTS } else { p % SLOTS };
        self.feed(&mut self.holds.lock().unwrap_or_else(|e| e.into_inner()), next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_leave_the_card_spread_out_and_nested() {
        let o = order(50);
        let mut s = o.clone();
        s.sort_unstable();
        assert_eq!(s, (0..50).collect::<Vec<_>>(), "every block once");
        for k in 3..50 {
            let mut f = o[..k].to_vec();
            f.sort_unstable();
            let gap = f.windows(2).map(|w| w[1] - w[0]).max().unwrap();
            assert!(gap <= 64 / k.next_power_of_two() * 4, "the first {k}: {f:?}");
        }
    }

    #[test]
    fn the_plan_streams_the_fewest_that_fit_with_their_slots() {
        let b = vec![4u64; 50];
        assert_eq!(plan(&b, 200), Ok(vec![]));
        // one unit short: two blocks in two slots would save nothing, three save one
        let p = plan(&b, 199).unwrap();
        assert_eq!(p.len(), 3);
        for room in [30u64, 100, 150, 180] {
            let p = plan(&b, room).unwrap();
            let on = (50 - p.len() as u64) * 4 + 8;
            assert!(on <= room && on + 4 > room, "{room}: {on}");
        }
        assert_eq!(plan(&b, 7), Err(8));
        assert_eq!(plan(&b, 8).unwrap().len(), 50);
    }

    #[test]
    fn a_blocks_matrices_start_aligned() {
        let mut p: Parts = vec![("a".into(), 0, 100, 9), ("b".into(), 100, 256, 9), ("c".into(), 356, 1, 9)];
        assert_eq!(lay_out(&mut p), 768);
        assert_eq!(p.iter().map(|x| x.3).collect::<Vec<_>>(), [0, 256, 512]);
    }
}
