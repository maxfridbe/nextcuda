//! A long context (past the session's own rows on the card, NS_NC_KV_VRAM): every attention layer's keys, values and
//! indexer keys in pinned host memory (the session's), and on the card a mirror in the expert cache's last slots - the
//! indexer keys of every row (each token scores them all) and a ring of the latest rows' keys and values (row p at
//! p % M). A row the ring no longer holds is read from the host (mapped) by the kernels that use it: the selected rows
//! of a decode step are gathered first, a prompt's attention reads its selected rows where they are. The mirror takes
//! only what the context in use needs (it grows with the rows, the ring to what the cache can spare beside a prompt
//! pass, and back to NS_NC_KV_RING rows for decode), and it is the same values as the session's own rows would be: the
//! answers do not change with where the rows are.

use crate::{e, LState, NSession, Nc, Result};
use nextcuda_core::{DevBuf, HostBuf};

/// The host's rows of a session: per attention layer, keys [cap][256], values [cap][256], indexer keys [cap][128]
pub struct Host {
    pub cap: usize,
    _bufs: Vec<HostBuf>,
    pub k: Vec<DevBuf>,
    pub v: Vec<DevBuf>,
    pub i: Vec<DevBuf>,
}

impl Host {
    /// Attention layer j's keys (0), values (1) or indexer keys (2)
    pub fn side(&self, j: usize, i: usize) -> &DevBuf {
        match i {
            0 => &self.k[j],
            1 => &self.v[j],
            _ => &self.i[j],
        }
    }
    fn at(&self, j: usize, i: usize) -> usize {
        let _ = j;
        let kb = self.k[0].len;
        match i {
            0 => 0,
            1 => kb,
            _ => 2 * kb,
        }
    }
    pub fn read(&self, j: usize, i: usize, dst: &mut [u8]) -> Result<()> {
        let at = self.at(j, i);
        let src = self._bufs[j].as_slice();
        if at + dst.len() > src.len() {
            return Err(e("reading past a long context's host rows"));
        }
        dst.copy_from_slice(&src[at..at + dst.len()]);
        Ok(())
    }
    pub fn write(&mut self, j: usize, i: usize, src: &[u8]) -> Result<()> {
        let at = self.at(j, i);
        let dst = self._bufs[j].as_mut_slice();
        if at + src.len() > dst.len() {
            return Err(e("writing past a long context's host rows"));
        }
        dst[at..at + src.len()].copy_from_slice(src);
        Ok(())
    }
}

/// What a pass of a long session reads: the mirror's views
pub struct View {
    pub m: usize,
    pub icap: usize,
    pub rk: Vec<DevBuf>,
    pub rv: Vec<DevBuf>,
    pub ik: Vec<DevBuf>,
}

/// The mirror on the card (one session's at a time)
pub struct Mirror {
    sess: u64,
    gen: u64,
    /// ring rows (keys and values) and indexer rows
    m: usize,
    icap: usize,
    /// rows written so far (the ring holds max(0, hi - m) .. hi, the indexer 0 .. hi)
    hi: usize,
    /// where its regions start in the cache's slots
    ring_at: usize,
    ik_at: usize,
}

impl Nc {
    fn na(&self) -> usize {
        self.g.attn.iter().filter(|a| **a).count()
    }

    /// A delta layer's place among them
    pub(crate) fn gdp_ord(&self, l: usize) -> usize {
        self.g.attn[..l].iter().filter(|a| !**a).count()
    }

    /// An attention layer's place among them
    pub(crate) fn mqa_ord(&self, l: usize) -> usize {
        self.g.attn[..l].iter().filter(|a| **a).count()
    }

    /// The host's rows for a session of `cap` tokens
    fn host_rows(&self, cap: usize) -> Result<Host> {
        let g = &self.g;
        let (kb, ib) = (cap * g.head * 2, cap * g.idx_dim * 2);
        let (mut bufs, mut k, mut v, mut i) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..self.na() {
            let mut h = HostBuf::new(&self.gpu, 2 * kb + ib)?;
            if !h.pinned() {
                return Err(e("a long context's rows need pinned host memory"));
            }
            k.push(h.device_view(0, kb)?);
            v.push(h.device_view(kb, kb)?);
            i.push(h.device_view(2 * kb, ib)?);
            bufs.push(h);
        }
        Ok(Host { cap, _bufs: bufs, k, v, i })
    }

    /// The session's rows to the host (its own rows on the card hold them until now)
    pub(crate) fn go_long(&self, s: &mut NSession) -> Result<()> {
        if s.long {
            return Ok(());
        }
        if s.host.as_ref().is_none_or(|h| h.cap < s.max_ctx) {
            let t0 = std::time::Instant::now();
            s.host = Some(self.host_rows(s.max_ctx)?);
            eprintln!("[nemochonk: a long context: {} tokens' rows in pinned host memory ({:.1} GiB, {:.1} s)]", s.max_ctx,
                               (s.max_ctx * self.na() * (2 * self.g.head + self.g.idx_dim) * 2) as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
        }
        let h = s.host.as_ref().unwrap();
        let g = &self.g;
        let mut j = 0;
        for st in &s.st {
            if let LState::Mqa { k, v, ik } = st {
                h.k[j].copy_within(0, k, 0, s.pos * g.head * 2)?;
                h.v[j].copy_within(0, v, 0, s.pos * g.head * 2)?;
                h.i[j].copy_within(0, ik, 0, s.pos * g.idx_dim * 2)?;
                j += 1;
            }
        }
        self.gpu.sync()?;
        s.long = true;
        s.gen += 1;
        Ok(())
    }

    /// The mirror's slots back to the cache (when `sess` holds it, or any session's with None)
    pub(crate) fn drop_mirror(&self, sess: Option<u64>) -> Result<()> {
        let mut mg = self.kvm.lock().unwrap();
        if mg.as_ref().is_some_and(|m| sess.is_none_or(|id| m.sess == id)) {
            *mg = None;
            self.gpu.sync()?;
            let mut guard = self.cache.lock().unwrap();
            if let Some(c) = guard.as_mut() {
                for j in c.n - c.kv_lent..c.n {
                    c.stamp[j] = 0;
                }
                c.kv_lent = 0;
            }
        }
        Ok(())
    }

    /// The most rows a prompt pass of a long session takes now, the slots beside the mirror's indexer rows and its
    /// smallest ring holding a lent arena and two layers and a quarter of experts
    pub(crate) fn long_rows(&self, s: &NSession, t: usize) -> usize {
        let guard = self.cache.lock().unwrap();
        let Some(c) = guard.as_ref() else { return t };
        let g = &self.g;
        let icap = self.icap_for(s.pos + t, s);
        let ik_bytes = self.na() * icap * g.idx_dim * 2;
        let mut r = t;
        while r > self.resident {
            let need = 2 * g.experts + g.experts / 4 + self.borrow_slots(r, c.slot_bytes);
            let room = c.n.saturating_sub(need) * c.slot_bytes;
            if room >= ik_bytes + 2 * 4096 + self.na() * r.next_multiple_of(256) * g.head * 4 {
                break;
            }
            r /= 2;
        }
        r.max(1)
    }

    fn borrow_slots(&self, t: usize, slot_bytes: usize) -> usize {
        if t > self.resident && self.borrow_bytes > 0 {
            ((t * self.arena_row + self.arena_fixed).next_multiple_of(4096).min(self.borrow_bytes)).div_ceil(slot_bytes) + 1
        } else {
            0
        }
    }

    fn icap_for(&self, need: usize, s: &NSession) -> usize {
        let cur = self.kvm.lock().unwrap().as_ref().filter(|m| m.sess == s.id && m.gen == s.gen).map_or(0, |m| m.icap);
        if cur >= need {
            cur
        } else {
            (need + need / 2).max(65536).next_multiple_of(4096).min(s.max_ctx.next_multiple_of(256))
        }
    }

    /// The mirror ready for a pass of `t` rows at the session's position: its views into `s.view`
    pub(crate) fn long_ready(&self, s: &mut NSession, t: usize) -> Result<()> {
        let g = &self.g;
        let na = self.na();
        let (rk_b, ik_b) = (g.head * 2, g.idx_dim * 2);
        let need = s.pos + t;
        let icap = self.icap_for(need, s);
        let mut mg = self.kvm.lock().unwrap();
        let cur = mg.as_ref().filter(|m| m.sess == s.id && m.gen == s.gen && m.hi == s.pos);
        // the ring: a prompt pass's as large as the cache can spare (up to the rows there are), a decode step's
        // NS_NC_KV_RING rows
        let (c_n, slot_bytes) = {
            let guard = self.cache.lock().unwrap();
            let c = guard.as_ref().ok_or_else(|| e("a long context needs the expert cache's slots"))?;
            (c.n, c.slot_bytes)
        };
        let ik_bytes = na * icap * ik_b;
        let m = if t > 8 {
            let spare = 2 * g.experts + g.experts / 4 + self.borrow_slots(t, slot_bytes);
            let room = (c_n.saturating_sub(spare) * slot_bytes).saturating_sub(ik_bytes + 2 * 4096);
            let most = ((room / (na * 2 * rk_b)) / 256 * 256).min(self.ring_max);
            if most < t {
                return Err(e(format!("a long context: no room for a ring of {t} rows beside {icap} indexer rows")));
            }
            let want = need.next_multiple_of(256).min(most);
            match cur {
                Some(c) if c.m >= want && c.m <= most => c.m,
                Some(c) if c.m > 0 => want.max((c.m * 3 / 2).next_multiple_of(256)).min(most),
                _ => want,
            }
        } else {
            let ring = self.ring_dec.max(256);
            let want = need.next_multiple_of(256).min(ring);
            match cur {
                Some(c) if c.m >= t && c.m <= ring && (c.m >= want || need < 2 * c.m) => c.m,
                _ => want,
            }
        };
        let keep_ik = cur.is_some_and(|c| c.icap == icap);
        let keep_ring = cur.is_some_and(|c| c.m == m);
        let (mut ring_at, mut ik_at) = cur.map_or((0, 0), |c| (c.ring_at, c.ik_at));
        if !(keep_ik && keep_ring) {
            let t0 = std::time::Instant::now();
            // the regions from the cache's end: the indexer rows, then the ring below them
            self.await_pending()?;
            self.gpu.sync()?;
            let mut guard = self.cache.lock().unwrap();
            let c = guard.as_mut().unwrap();
            let total = c.n * c.slot_bytes;
            let ik_new = (total - ik_bytes) / 256 * 256;
            let ring_new = (ik_new - na * m * 2 * rk_b) / 256 * 256;
            let first = ring_new / c.slot_bytes;
            for j in first..c.n {
                if c.owner[j] >= 0 {
                    c.map[c.owner[j] as usize] = -1;
                    c.owner[j] = -1;
                }
                c.stamp[j] = u64::MAX;
            }
            for j in c.n - c.kv_lent..first {
                c.stamp[j] = 0;
            }
            c.kv_lent = c.n - first;
            let slots = c.slots.view(0, total)?;
            drop(guard);
            let h = s.host.as_ref().unwrap();
            // (the indexer rows stay where they are when only the ring changes)
            let ik_moved = !keep_ik || ik_new != ik_at;
            if ik_moved {
                for j in 0..na {
                    if s.pos > 0 {
                        slots.view(ik_new + j * icap * ik_b, icap * ik_b)?.copy_within(0, &h.i[j], 0, s.pos * ik_b)?;
                    }
                }
            }
            if !keep_ring || ring_new != ring_at {
                let lo = s.pos.saturating_sub(m);
                for j in 0..na {
                    for (side, hb) in [(0, &h.k[j]), (1, &h.v[j])] {
                        let rv = slots.view(ring_new + (2 * j + side) * m * rk_b, m * rk_b)?;
                        let mut p = lo;
                        while p < s.pos {
                            let run = (m - p % m).min(s.pos - p);
                            rv.copy_within((p % m) * rk_b, hb, p * rk_b, run * rk_b)?;
                            p += run;
                        }
                    }
                }
            }
            self.gpu.sync()?;
            if std::env::var("NS_NC_KV_LOG").is_ok() {
                eprintln!("[nemochonk: the long context's mirror at {} rows: {icap} indexer rows, a ring of {m} ({} slots, {:.2} s)]", s.pos,
                                   c_n - first, t0.elapsed().as_secs_f64());
            }
            ring_at = ring_new;
            ik_at = ik_new;
        }
        *mg = Some(Mirror { sess: s.id, gen: s.gen, m, icap, hi: s.pos, ring_at, ik_at });
        let guard = self.cache.lock().unwrap();
        let c = guard.as_ref().unwrap();
        let mut v = View { m, icap, rk: Vec::new(), rv: Vec::new(), ik: Vec::new() };
        for j in 0..na {
            v.rk.push(c.slots.view(ring_at + 2 * j * m * rk_b, m * rk_b)?);
            v.rv.push(c.slots.view(ring_at + (2 * j + 1) * m * rk_b, m * rk_b)?);
            v.ik.push(c.slots.view(ik_at + j * icap * ik_b, icap * ik_b)?);
        }
        s.view = Some(v);
        Ok(())
    }

    /// After a long pass: the rows the mirror holds
    pub(crate) fn long_done(&self, s: &mut NSession) {
        s.view = None;
        if let Some(m) = self.kvm.lock().unwrap().as_mut().filter(|m| m.sess == s.id && m.gen == s.gen) {
            m.hi = s.pos;
        }
    }
}
