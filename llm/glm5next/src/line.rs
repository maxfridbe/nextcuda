//! A verify pass with its rows one behind the other. Side by side the rows share each read of the weights, but the card waits
//! for the CPU and the CPU for the card. Here the card does a row's dense part of a layer while the CPU multiplies the experts of
//! the row before it: row r's attention needs of row r - 1 only that layer's attention states, not its experts. With two rows or
//! more one of them can always go on:
//!
//!   the CPU    experts l, row 0    experts l, row 1        experts l + 1, row 0  ..
//!   the card   dense l, row 1      dense l + 1, row 0      dense l + 1, row 1    ..
//!
//! A row's numbers are those of a pass of its own (products of one row). Everything on the card goes through its one queue in
//! order; only the experts' copies have their own.
//!
//! With `Options::units` a longer pass goes as that many units of neighbouring rows instead, each unit side by side within
//! itself (its rows share the reads of the experts they have in common; each product of the card still a row at a time, so a
//! row keeps the bits of a pass of its own) and the units one behind the other as above.

use std::time::Instant;

use nextcuda_core::{DevBuf, Result};

use crate::card::run;
use crate::moe::{floats, floats_mut, route, Use};
use crate::{cpu, e, Block, Glm, Role, Session, State};

/// One unit's buffers on the card (its rows `r0 ..  r0 + t`; `normed` its rows [t][d], then their router's scores [t][n_expert]),
/// and the ticket after which those are in RAM
struct Row {
    r0: usize,
    t: usize,
    x: DevBuf,
    x1: DevBuf,
    normed: DevBuf,
    y: DevBuf,
    post: DevBuf,
    comb: DevBuf,
    ready: Option<i64>,
    /// its experts' sum waits in RAM to be added
    due: bool,
}

/// The sizes of the units of a pass of `n` rows: one a row, or `units` of neighbouring rows (the first ones a row larger)
pub(crate) fn units(n: usize, units: usize) -> Vec<usize> {
    let k = if units == 0 || units >= n { n } else { units.max(2) };
    (0..k).map(|i| n / k + (i < n % k) as usize).collect()
}

impl Glm<'_> {
    pub(crate) fn line(&self, s: &mut Session, tokens: &[u32], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let (g, c) = (&self.g, &self.card);
        let (n, d, ne, pos, t0) = (tokens.len(), g.n_embd as usize, g.n_expert as usize, s.pos, Instant::now());
        self.begin(n)?;
        self.store.tick(n);
        let row = d * 4;
        let streams = [c.arena.f32(n * 4 * d)?, c.arena.f32(n * 4 * d)?];
        let sizes = units(n, self.opt.units);
        let widest = sizes.iter().copied().max().unwrap_or(1);
        let mut r0 = 0;
        let mut rows = sizes.iter().map(|&t| {
            let w = Row { r0, t, x: streams[0].view(r0 * 4 * row, t * 4 * row)?, x1: streams[1].view(r0 * 4 * row, t * 4 * row)?, normed: c.arena.f32(t * (d + ne))?, y: c.arena.f32(t * d)?,
                          post: c.arena.f32(t * 4)?, comb: c.arena.f32(t * 16)?, ready: None, due: false };
            r0 += t;
            Ok(w)
        }).collect::<Result<Vec<_>>>()?;
        let nu = rows.len();
        // (`Options::line_dense`: the dense layers before the first of experts, all the rows of the pass as one unit; nothing on the
        // CPU to overlap there, and each of their matrices read once)
        let first = (0..g.n_layer as usize).find(|l| self.store.layers[*l].is_some()).unwrap_or(g.n_layer as usize);
        let mut all = if self.opt.line_dense && nu > 1 && first > 0 {
            Some(Row { r0: 0, t: n, x: streams[0].view(0, n * 4 * row)?, x1: streams[1].view(0, n * 4 * row)?, normed: c.arena.f32(n * (d + ne))?, y: c.arena.f32(n * d)?,
                       post: c.arena.f32(n * 4)?, comb: c.arena.f32(n * 16)?, ready: None, due: false })
        } else {
            None
        };
        let part = c.arena.f32(if all.is_some() { n.max(widest) } else { widest } * 800)?;
        // (each product of a unit's rows a row at a time, until the pass is over or has failed)
        struct Back<'a>(&'a std::sync::atomic::AtomicBool, bool);
        impl Drop for Back<'_> {
            fn drop(&mut self) {
                self.0.store(self.1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _by_row = (widest > 1).then(|| Back(&c.by_row, c.by_row.swap(true, std::sync::atomic::Ordering::Relaxed)));
        let m0 = c.arena.mark();
        let x0 = self.embed(tokens)?;
        for i in 0..4 {
            streams[0].copy_2d(i * row, 4 * row, &x0, 0, row, row, n)?;
        }
        let mut undo = self.undo.lock().unwrap_or_else(|x| x.into_inner());
        let id = self.serial.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        undo.of = id;
        let mut stage = self.stage.lock().unwrap_or_else(|x| x.into_inner());
        let mut ram = self.back.lock().unwrap_or_else(|x| x.into_inner());
        stage.clear();
        // in RAM, by unit: what its router saw and said, and its experts' sum
        let one = (2 * d + ne) * 4;
        let mut back: Vec<&mut [u8]> = Vec::with_capacity(nu);
        let mut rest = ram.as_mut_slice();
        for w in &rows {
            if rest.len() < w.t * one {
                return Err(e("no room for the rows in RAM"));
            }
            let (a, b) = std::mem::take(&mut rest).split_at_mut(w.t * one);
            back.push(a);
            rest = b;
        }
        let layers = g.n_layer as usize;
        for l in 0..(first + 1).min(layers) {
            if let (true, Some(w)) = (l < first, all.as_mut()) {
                c.arena.rewind(m0);
                // (each product of the rows still a row at a time)
                let _one = Back(&c.by_row, c.by_row.swap(true, std::sync::atomic::Ordering::Relaxed));
                self.dense_half(s, l, w, n, pos, &part, undo.rows[l].as_ref(), back[0])?;
                continue;
            }
            for r in 0..if l < first { nu } else { 1 } {
                c.arena.rewind(m0);
                self.dense_half(s, l, &mut rows[r], n, pos, &part, undo.rows[l].as_ref(), back[r])?;
            }
        }
        let mut tm = crate::Times::default();
        for l in first..layers {
            for r in 0..nu {
                let t1 = Instant::now();
                if let Some(k) = rows[r].ready.take() {
                    c.gpu.wait_ticket(k)?;
                }
                let t2 = Instant::now();
                tm.wait += (t2 - t1).as_secs_f64();
                c.arena.rewind(m0);
                let m = self.store.layers[l].as_ref().ok_or_else(|| e("a dense layer behind one of experts"))?;
                let (t, r0) = (rows[r].t, rows[r].r0);
                let (seen, _) = back[r].split_at_mut(t * (d + ne) * 4);
                let seen = floats(seen);
                let mut uses: Vec<Use> = Vec::with_capacity(t * g.n_expert_used as usize);
                route(&seen[t * d..], &stage.bias[l], g.n_expert_used as usize, g.expert_norm, g.expert_scale as f32, &mut uses);
                self.store.count(l, uses.iter().map(|u| (u.x, r0 + u.row)), n);
                let (hot, mut cold): (Vec<Use>, Vec<Use>) = uses.iter().partition(|u| self.store.vram(l, u.x).is_some());
                let mut miss: Vec<usize> = cold.iter().map(|u| u.x).collect();
                miss.sort_unstable();
                miss.dedup();
                self.store.hottest(l, &mut miss);
                let mut k = 0;
                while k < self.opt.cross.min(miss.len()) && (k + 1) as f32 * self.opt.line_cost <= (miss.len() - k) as f32 {
                    k += 1;
                }
                let (mut come, mut last) = (Vec::new(), None);
                let fresh = std::mem::take(&mut stage.fresh);
                for &ex in &miss[..k] {
                    // (what the row before brought may still be read; everything older was done when this row's ticket passed)
                    let held = |bl: usize, o: usize| bl == l && uses.iter().any(|u| u.x == o) || fresh.contains(&(bl, o));
                    let Some((_, p, _)) = self.store.admit(l, ex, &held, true) else { break };
                    last = Some(self.store.fill(l, ex, p, None)?);
                    come.push(ex);
                }
                let new: Vec<Use> = uses.iter().copied().filter(|u| come.contains(&u.x)).collect();
                cold.retain(|u| !come.contains(&u.x));
                // (the order in which a row's are summed; one expert's rows next to each other share a read of it)
                cold.sort_unstable_by_key(|u| (u.x, u.row));
                let jobs: Vec<cpu::Job> = cold.iter().map(|u| cpu::Job { w: m.host(u.x), weight: u.w, row: u.row }).collect();
                let (nl, nr) = if r + 1 < nu { (l, r + 1) } else { (l + 1, 0) };
                let (here, next) = if nr == r { return Err(e("a line of one row")) } else if nr > r {
                    let (a, b) = back.split_at_mut(nr);
                    (&mut *a[r], &mut *b[0])
                } else {
                    let (a, b) = back.split_at_mut(r);
                    (&mut *b[0], &mut *a[nr])
                };
                let (seen, sum) = here.split_at_mut(t * (d + ne) * 4);
                let (seen, sum) = (&floats(seen)[..t * d], floats_mut(sum));
                rows[r].due = !jobs.is_empty();
                // the cores begin, the card gets its work meanwhile
                let mut mult = 0.0;
                let (took, pool, lay) = (&mut mult, &self.pool, &m.lay);
                let work = Box::new(move || {
                    let t = Instant::now();
                    if !jobs.is_empty() {
                        sum.fill(0.0);
                        // SAFETY: whole experts of this layer's layout, in RAM as long as the store.
                        unsafe { cpu::experts(pool, &jobs, lay, seen, sum) };
                    }
                    *took = t.elapsed().as_secs_f64();
                });
                // SAFETY: waited for below, or at the drop on the way out of an error.
                let work = unsafe { self.lead.start(work) };
                self.resident(l, &rows[r].normed, t, &rows[r].y, &hot)?;
                // the next unit goes before what waits for the copies
                if nl < layers {
                    self.dense_half(s, nl, &mut rows[nr], n, pos, &part, undo.rows[nl].as_ref(), next)?;
                }
                if let Some(k) = last {
                    c.gpu.await_ticket(k)?;
                    self.resident(l, &rows[r].normed, t, &rows[r].y, &new)?;
                    stage.fresh = come.iter().map(|x| (l, *x)).collect();
                }
                tm.launch += t2.elapsed().as_secs_f64();
                work.wait();
                tm.mult += mult;
                tm.cpu += t2.elapsed().as_secs_f64();
                tm.hot += hot.len() as u64;
                tm.cold += cold.len() as u64;
                tm.crossed += come.len() as u64;
            }
        }
        for r in 0..nu {
            self.experts_in(layers - 1, &mut rows[r], back[r])?;
        }
        drop((undo, stage));
        {
            let mut t = self.times.lock().unwrap_or_else(|x| x.into_inner());
            t.wait += tm.wait;
            t.launch += tm.launch;
            t.cpu += tm.cpu;
            t.mult += tm.mult;
            t.hot += tm.hot;
            t.cold += tm.cold;
            t.crossed += tm.crossed;
        }
        c.arena.rewind(m0);
        drop(ram);
        self.head(s, tokens, &streams[0], n_out, Some(id), t0, &mut |_, _| Ok(()))
    }

    /// The end of layer `l` for a unit: the CPU's sum to the card's, and both into the streams
    fn experts_in(&self, l: usize, w: &mut Row, back: &[u8]) -> Result<()> {
        let (g, c) = (&self.g, &self.card);
        let (d, t) = (g.n_embd as usize, w.t);
        if self.store.layers[l].is_none() {
            return Ok(());
        }
        if std::mem::take(&mut w.due) {
            let sum = &back[t * (d + g.n_expert as usize) * 4..][..t * d * 4];
            // (the kernel reads it from page-locked RAM, as the copy queue may have an expert in front; it is not written again
            // before this unit's next ticket, which comes after)
            run!(c, add(w.y.fp(), sum.as_ptr().cast(), (t * d) as i64))?;
        }
        run!(c, hc_post(w.y.fp(), w.x1.fp(), w.post.fp(), w.comb.fp(), w.x.fp(), t as i64, d as i64))
    }

    /// A unit of the `n` rows through layer `l` as far as the router, its rows on their way to RAM, and the shared expert
    /// behind them
    #[allow(clippy::too_many_arguments)]
    fn dense_half(&self, s: &mut Session, l: usize, w: &mut Row, n: usize, pos: usize, part: &DevBuf, undo: Option<&DevBuf>, back: &mut [u8]) -> Result<()> {
        let (g, c, b) = (&self.g, &self.card, &self.blocks[l]);
        let (d, ne, eps, he, it) = (g.n_embd as usize, g.n_expert as usize, g.rms_eps as f32, g.hc_eps as f32, g.hc_iters as i32);
        let (r, t) = (w.r0, w.t);
        let quiet = &mut |_: &str, _: &DevBuf| Ok(());
        if l > 0 {
            self.experts_in(l - 1, w, back)?;
        }
        let pre = |b: &Block, f: Role, sc: Role, ba: Role, nw: Role, x: &DevBuf| -> Result<()> {
            run!(c, hc_pre(x.fp(), b.mat(f)?.w.ptr(), b.vec(sc)?.fp(), b.vec(ba)?.fp(), b.vec(nw)?.fp(), w.normed.fp(), w.post.fp(), w.comb.fp(), part.fp(), t as i64, d as i64, eps, he, it))
        };
        pre(b, Role::HcAttnFn, Role::HcAttnScale, Role::HcAttnBase, Role::AttnNorm, &w.x)?;
        let y = match &s.layers[l] {
            State::Kda(k) => self.kda(l, &w.normed, t, k, false, undo.map(|u| (u, n, r)), quiet)?,
            State::Mla(m) => self.mla(l, &w.normed, t, m, pos + r, quiet)?,
        };
        run!(c, hc_post(y.fp(), w.x.fp(), w.post.fp(), w.comb.fp(), w.x1.fp(), t as i64, d as i64))?;
        pre(b, Role::HcFfnFn, Role::HcFfnScale, Role::HcFfnBase, Role::FfnNorm, &w.x1)?;
        if self.store.layers[l].is_none() {
            self.gated(b, [Role::FfnGate, Role::FfnUp, Role::FfnDown], &w.normed, &w.y, t)?;
            return run!(c, hc_post(w.y.fp(), w.x1.fp(), w.post.fp(), w.comb.fp(), w.x.fp(), t as i64, d as i64));
        }
        c.mul(b.mat(Role::Router)?, &w.normed, &None, &w.normed.view(t * d * 4, t * ne * 4)?, t)?;
        c.fetch(&w.normed, &mut back[..t * (d + ne) * 4])?;
        w.ready = c.gpu.ticket()?;
        self.gated(b, [Role::ShGate, Role::ShUp, Role::ShDown], &w.normed, &w.y, t)
    }
}

#[cfg(test)]
mod tests {
    use super::units;

    #[test]
    fn units_cover_the_rows_in_order() {
        assert_eq!(units(2, 0), vec![1, 1]);
        assert_eq!(units(6, 0), vec![1; 6]);
        assert_eq!(units(6, 2), vec![3, 3]);
        assert_eq!(units(5, 2), vec![3, 2]);
        assert_eq!(units(6, 3), vec![2, 2, 2]);
        assert_eq!(units(3, 2), vec![2, 1]);
        // never fewer than two (one would be no line), never more than the rows
        assert_eq!(units(4, 1), vec![2, 2]);
        assert_eq!(units(2, 5), vec![1, 1]);
    }
}
