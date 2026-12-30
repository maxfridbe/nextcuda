//! NS_MG_LONG=1: contexts past what the card holds beside the weights (to the model's 1M tokens).
//!
//! - The full layers' caches (13 of 52; ~13 KB a token in all) start small and grow with the session: a grown cache is a
//!   new allocation with the old positions copied in (rows [kv head][cap][128] half, so only the stride changes). The
//!   attention kernels index keys by absolute position, so a session's bits do not depend on its caches' sizes.
//! - When the card runs out of room for them, layers' matrices move to pinned host memory, a layer at a time (every
//!   other layer first, so a pass's copies overlap the resident layers between them), and stream through two VRAM slots:
//!   a layer's matrices copied into its slot on the copy lane while the layers before it run. The products read the same
//!   bytes at another address: the same bits. The norms stay on the card (a post norm reads the next layer's).
//! - A new conversation (a reset, a checkpoint restored) gives the room back: the caches shrink to what it needs and the
//!   streamed layers return to the card while there is room.

use std::cell::Cell;
use std::sync::Arc;

use nextcuda_core::{DevBuf, Gpu, HostBuf};

use crate::{e, Layer, Mat, Result};

/// A session's first caches and a restored checkpoint's are multiples of this (positions)
pub(crate) const ALIGN: usize = 8192;
/// A cache's growth: to the next multiple of this (positions; 16,384 are 218 MB of the full layers' caches, about a
/// layer's matrices)
pub(crate) const STEP: usize = 16384;

/// Where a layer's eight matrices sit in its own buffer (q, k, v, gate, o, ffn_gate, up, down)
pub(crate) struct Place {
    pub off: [usize; 8],
    pub bytes: usize,
}

pub(crate) struct Long {
    gpu: Arc<Gpu>,
    /// per layer: its matrices on the card (None: streamed from `host`)
    pub bufs: Vec<Option<DevBuf>>,
    host: Vec<Option<HostBuf>>,
    pub places: Vec<Place>,
    /// the streamed layers, ascending
    pub streamed: Vec<usize>,
    /// their views into the slots (by `streamed` index parity)
    staged: Vec<Option<Layer>>,
    /// per layer back on the card after streaming: its views into its new buffer (the engine's `layers` point into the
    /// buffer it had at the load, freed when it left)
    moved: Vec<Option<Layer>>,
    slots: Option<[DevBuf; 2]>,
    slot_bytes: usize,
    /// per slot: the main stream's ticket after its last reader, the copy's ticket into it
    free_t: [Cell<Option<i64>>; 2],
    ready_t: [Cell<Option<i64>>; 2],
    /// the order layers leave the card (every other layer first, from the top)
    order: Vec<usize>,
    /// a new session's full-layer caches (positions)
    pub cap0: usize,
    /// VRAM kept free (bytes)
    pub reserve: usize,
    pub evicted: Cell<usize>,
    pub promoted: Cell<usize>,
}

// SAFETY: the Cells are touched only under the engine's work lock (one pass at a time); the buffers are device or
// pinned memory owned here.
unsafe impl Send for Long {}

impl Long {
    pub fn new(gpu: &Arc<Gpu>, bufs: Vec<DevBuf>, places: Vec<Place>, cap0: usize, reserve: usize) -> Long {
        let n = bufs.len();
        let mut order: Vec<usize> = (0..n).rev().filter(|l| l % 2 == 1).collect();
        order.extend((0..n).rev().filter(|l| l % 2 == 0));
        let slot_bytes = places.iter().map(|p| p.bytes).max().unwrap_or(0);
        Long { gpu: gpu.clone(), bufs: bufs.into_iter().map(Some).collect(), host: (0..n).map(|_| None).collect(), places, streamed: Vec::new(),
               staged: (0..n).map(|_| None).collect(), moved: (0..n).map(|_| None).collect(), slots: None, slot_bytes, free_t: [Cell::new(None), Cell::new(None)],
               ready_t: [Cell::new(None), Cell::new(None)], order, cap0, reserve, evicted: Cell::new(0), promoted: Cell::new(0) }
    }

    /// The bytes the matrices of every layer take (what can leave the card)
    pub fn evictable(&self) -> usize {
        self.places.iter().map(|p| p.bytes).sum()
    }
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }
    fn free(&self) -> Result<usize> {
        Ok(self.gpu.free_or_guess()? as usize)
    }

    /// Room for `need` more bytes on the card (past the reserve), layers moved to host memory as it takes
    pub fn make_room(&mut self, need: usize, layers: &[Layer]) -> Result<()> {
        while self.free()? < need + self.reserve {
            if !self.evict_one(layers)? {
                return Err(e(format!("museglimmer: no room on the card for {} MiB more of context (every layer's matrices already streamed)", need >> 20)));
            }
        }
        Ok(())
    }

    /// Layer `l`'s matrices to pinned host memory, its VRAM freed
    fn evict_layer(&mut self, l: usize) -> Result<()> {
        let buf = self.bufs[l].take().expect("a resident layer");
        self.moved[l] = None;
        let mut hb = HostBuf::new(&self.gpu, buf.len)?;
        buf.read(0, hb.as_mut_slice())?;
        drop(buf);
        self.host[l] = Some(hb);
        self.streamed.push(l);
        self.streamed.sort_unstable();
        self.evicted.set(self.evicted.get() + 1);
        Ok(())
    }

    fn next_out(&self) -> Option<usize> {
        self.order.iter().copied().find(|&l| self.bufs[l].is_some())
    }

    /// One more layer's matrices to host memory (the slots made with the first ones); false when none is left
    pub fn evict_one(&mut self, layers: &[Layer]) -> Result<bool> {
        let Some(l) = self.next_out() else { return Ok(false) };
        self.gpu.sync()?;
        self.evict_layer(l)?;
        if self.slots.is_none() {
            // the slots need two layers' room: more layers go first
            while self.free()? < 2 * self.slot_bytes + self.reserve {
                let Some(m) = self.next_out() else { return Err(e("museglimmer: no room for the streaming slots")) };
                self.evict_layer(m)?;
            }
            self.slots = Some([DevBuf::new(&self.gpu, self.slot_bytes)?, DevBuf::new(&self.gpu, self.slot_bytes)?]);
            self.free_t = [Cell::new(None), Cell::new(None)];
            self.ready_t = [Cell::new(None), Cell::new(None)];
        }
        self.restage(layers)?;
        eprintln!("[museglimmer long: {} of {} layers' matrices streamed from host memory ({:.2} GiB pinned)]", self.streamed.len(), self.bufs.len(),
                  self.streamed_bytes() as f64 / (1u64 << 30) as f64);
        Ok(true)
    }

    /// Streamed layers back to the card while there is room (the slots let go when none is left streamed)
    pub fn promote(&mut self, layers: &[Layer]) -> Result<()> {
        if self.streamed.is_empty() {
            return Ok(());
        }
        let mut changed = false;
        self.gpu.sync()?;
        loop {
            // the layer that left last comes back first
            let Some(l) = self.order.iter().rev().copied().find(|&l| self.bufs[l].is_none()) else { break };
            let bytes = self.places[l].bytes;
            // the last one also gives the slots back
            let last = self.streamed.len() == 1;
            let room = self.free()? + if last { 2 * self.slot_bytes } else { 0 };
            if room < bytes + self.reserve {
                break;
            }
            if last {
                self.slots = None;
            }
            let b = match DevBuf::new(&self.gpu, bytes) {
                Ok(b) => b,
                Err(_) => {
                    if last {
                        // new slots: the streamed layer's views made again below
                        self.slots = Some([DevBuf::new(&self.gpu, self.slot_bytes)?, DevBuf::new(&self.gpu, self.slot_bytes)?]);
                        changed = true;
                    }
                    break;
                }
            };
            let hb = self.host[l].take().expect("a streamed layer's host copy");
            b.write(0, &hb.as_slice()[..bytes])?;
            self.moved[l] = Some(views(&b, &layers[l], &self.places[l])?);
            self.bufs[l] = Some(b);
            self.streamed.retain(|&m| m != l);
            self.promoted.set(self.promoted.get() + 1);
            changed = true;
        }
        if changed {
            self.free_t = [Cell::new(None), Cell::new(None)];
            self.ready_t = [Cell::new(None), Cell::new(None)];
            self.restage(layers)?;
            eprintln!("[museglimmer long: layers back on the card, {} of {} still streamed]", self.streamed.len(), self.bufs.len());
        }
        Ok(())
    }

    /// The streamed layers' views into their slots (slot = index in `streamed` mod 2)
    fn restage(&mut self, layers: &[Layer]) -> Result<()> {
        let mut staged: Vec<Option<Layer>> = (0..self.staged.len()).map(|_| None).collect();
        if let Some(slots) = &self.slots {
            for (i, &l) in self.streamed.iter().enumerate() {
                staged[l] = Some(views(&slots[i % 2], &layers[l], &self.places[l])?);
            }
        }
        self.staged = staged;
        Ok(())
    }

    /// A pass begins: the first two streamed layers' copies queued
    pub fn begin_pass(&self) -> Result<()> {
        for i in 0..self.streamed.len().min(2) {
            self.issue(i)?;
        }
        Ok(())
    }

    /// The copy of streamed layer `i` (its index in `streamed`) into its slot, after the slot's last reader
    fn issue(&self, i: usize) -> Result<()> {
        let (Some(slots), Some(&l)) = (&self.slots, self.streamed.get(i)) else { return Ok(()) };
        let s = i % 2;
        let hb = self.host[l].as_ref().expect("a streamed layer's host copy");
        let after: Vec<i64> = self.free_t[s].get().into_iter().collect();
        let t = slots[s].copy_from_host_async(0, hb, 0, self.places[l].bytes, &after)?;
        self.ready_t[s].set(Some(t));
        Ok(())
    }

    /// Layer `l` about to run: the layer to run it with (its staged views once its copy is in, when streamed)
    pub fn enter<'a>(&'a self, l: usize, resident: &'a Layer) -> Result<&'a Layer> {
        if self.bufs[l].is_some() {
            return Ok(self.moved[l].as_ref().unwrap_or(resident));
        }
        let i = self.streamed.iter().position(|&m| m == l).expect("a streamed layer");
        if let Some(t) = self.ready_t[i % 2].get() {
            self.gpu.await_ticket(t)?;
        }
        self.staged[l].as_ref().ok_or_else(|| e("museglimmer: a streamed layer without its views"))
    }

    /// Layer `l` queued: its slot free after it, the next streamed layer for that slot's copy queued
    pub fn leave(&self, l: usize) -> Result<()> {
        if self.bufs[l].is_some() {
            return Ok(());
        }
        let i = self.streamed.iter().position(|&m| m == l).expect("a streamed layer");
        self.free_t[i % 2].set(self.gpu.ticket()?);
        if i + 2 < self.streamed.len() {
            self.issue(i + 2)?;
        }
        Ok(())
    }

    /// Bytes of layers' matrices streamed each pass
    pub fn streamed_bytes(&self) -> usize {
        self.streamed.iter().map(|&l| self.places[l].bytes).sum()
    }
}

/// Layer `ly`'s matrices as views into `buf` at their places (its norms, which stay in the slab, as they are)
fn views(buf: &DevBuf, ly: &Layer, p: &Place) -> Result<Layer> {
    let m = |w: &Mat, j: usize| -> Result<Mat> { Ok(Mat { buf: buf.view(p.off[j], w.buf.len)?, ty: w.ty, rows: w.rows, cols: w.cols }) };
    let n = |b: &DevBuf| b.view(0, b.len);
    Ok(Layer {
        attn_norm: n(&ly.attn_norm)?,
        q: m(&ly.q, 0)?,
        k: m(&ly.k, 1)?,
        v: m(&ly.v, 2)?,
        gate: m(&ly.gate, 3)?,
        o: m(&ly.o, 4)?,
        q_norm: n(&ly.q_norm)?,
        k_norm: n(&ly.k_norm)?,
        post_attn: n(&ly.post_attn)?,
        ffn_norm: n(&ly.ffn_norm)?,
        ffn_gate: m(&ly.ffn_gate, 5)?,
        up: m(&ly.up, 6)?,
        down: m(&ly.down, 7)?,
        post_ffn: n(&ly.post_ffn)?,
    })
}
