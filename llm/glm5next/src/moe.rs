//! The routed half of a layer: the router and the shared expert on the card, the routed experts where they are.

use std::sync::Arc;
use std::time::Instant;

use nextcuda_core::{DevBuf, Gpu, Result};

use crate::card::{run, SMALL};
use crate::{cpu, e, Glm, Role};

/// Places in VRAM for the experts a prompt brings, used in turn
const STAGES: usize = 6;
/// Rows of one expert a product on the card takes at a time
const ROWS: usize = 2048;

/// The time an expert takes over PCIe, and on the CPU with `rows` rows beside such copies, 8 rows to a read (measured on an
/// 8-core Tiger Lake with PCIe 4.0 x16 at 12.5 GB/s): only their ratio counts, `Options::cpu_share` scales it
const CROSS_MS: f32 = 0.57;
fn cpu_ms(rows: usize) -> f32 {
    let one = |n: usize| (0.06 + 0.04 * n as f32).max(0.24);
    (rows / cpu::MAX_ROWS) as f32 * one(cpu::MAX_ROWS) + if rows.is_multiple_of(cpu::MAX_ROWS) { 0.0 } else { one(rows % cpu::MAX_ROWS) }
}

pub(crate) struct Stage {
    buf: DevBuf,
    room: usize,
    /// the ticket after which each place may be written again
    free: Vec<Option<i64>>,
    next: usize,
    /// experts on their way on a guess: block, expert, ticket
    early: Vec<(usize, usize, i64)>,
    /// experts whose places the card may still read when the next ones are copied: block, expert
    pub fresh: Vec<(usize, usize)>,
    /// the routers' biases, by block
    pub bias: Vec<Vec<f32>>,
}

impl Stage {
    pub fn new(gpu: &Arc<Gpu>, room: usize) -> Result<Stage> {
        Ok(Stage { buf: DevBuf::new(gpu, room * STAGES)?, room, free: vec![None; STAGES], next: 0, early: Vec::new(), fresh: Vec::new(), bias: Vec::new() })
    }

    /// Before a pass: what the one before was about is done
    pub fn clear(&mut self) {
        self.early.clear();
        self.fresh.clear();
    }
}

/// A use of an expert
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Use {
    pub row: usize,
    pub x: usize,
    pub w: f32,
}

/// Each row's experts and their weights, as llama.cpp picks them: the `used` largest sigmoid(score) + bias (the lower index on
/// a tie), the weights sigmoid(score) over their sum, times `scale`
pub(crate) fn route(scores: &[f32], bias: &[f32], used: usize, norm: bool, scale: f32, out: &mut Vec<Use>) {
    let n = bias.len();
    let mut p: Vec<(f32, f32, usize)> = Vec::with_capacity(n);
    for (row, s) in scores.chunks_exact(n).enumerate() {
        p.clear();
        p.extend(s.iter().zip(bias).enumerate().map(|(x, (s, b))| {
            let p = 1.0 / (1.0 + (-s).exp());
            (p + b, p, x)
        }));
        p.select_nth_unstable_by(used - 1, |a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
        let top = &mut p[..used];
        top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
        let sum = if norm { top.iter().map(|t| t.1).sum::<f32>().max(6.103_515_6e-5) } else { 1.0 };
        out.extend(top.iter().map(|t| Use { row, x: t.2, w: t.1 / sum * scale }));
    }
}

/// As `route`, many rows on `threads` threads
#[allow(clippy::too_many_arguments)]
fn route_many(scores: &[f32], bias: &[f32], used: usize, norm: bool, scale: f32, threads: usize, out: &mut Vec<Use>) {
    let n = bias.len();
    let rows = (scores.len() / n).div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        let parts: Vec<_> = scores.chunks(rows * n).map(|p| s.spawn(move || {
            let mut v = Vec::with_capacity(rows * used);
            route(p, bias, used, norm, scale, &mut v);
            v
        })).collect();
        for (i, p) in parts.into_iter().enumerate() {
            match p.join() {
                Ok(v) => out.extend(v.into_iter().map(|u| Use { row: u.row + i * rows, ..u })),
                Err(x) => std::panic::resume_unwind(x),
            }
        }
    });
}

pub(crate) fn floats(b: &[u8]) -> &[f32] {
    // SAFETY: page-locked memory starts on a page; any bits are a float.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), b.len() / 4) }
}

pub(crate) fn floats_mut(b: &mut [u8]) -> &mut [f32] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast(), b.len() / 4) }
}

impl Glm<'_> {
    /// y [t][d] = the shared expert + the routed ones of x [t][d], behind which there is room for the scores and for
    /// those that `ahead` has the next layer's router give this layer's streams
    pub(crate) fn moe(&self, l: usize, x: &DevBuf, t: usize, y: &DevBuf, ahead: Option<&dyn Fn() -> Result<()>>, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<()> {
        let (g, c, b) = (&self.g, &self.card, &self.blocks[l]);
        let (d, ne) = (g.n_embd as usize, g.n_expert as usize);
        let t0 = Instant::now();
        let scores = x.view(t * d * 4, t * ne * 4)?;
        let router = b.mat(Role::Router)?;
        c.mul(router, x, &None, &scores, t)?;
        c.section("router")?;
        let mut stage = self.stage.lock().unwrap_or_else(|x| x.into_inner());
        let mut back = self.back.lock().unwrap_or_else(|x| x.into_inner());
        let mut uses = Vec::with_capacity(t * g.n_expert_used as usize);
        let shared = [Role::ShGate, Role::ShUp, Role::ShDown];
        if t > SMALL {
            for r in (0..t).step_by(crate::CHUNK) {
                let n = crate::CHUNK.min(t - r);
                let mark = c.arena.mark();
                self.gated(b, shared, &x.view(r * d * 4, n * d * 4)?, &y.view(r * d * 4, n * d * 4)?, n)?;
                c.arena.rewind(mark);
            }
            c.section("shared experts")?;
            route_many(&scores.to_f32()?, &stage.bias[l], g.n_expert_used as usize, g.expert_norm, g.expert_scale as f32, self.pool.threads(), &mut uses);
            self.tell(l, &uses, tap)?;
            c.section("routing in RAM")?;
            return self.bring(l, x, t, y, &uses, &mut stage);
        }
        let (rows, rest) = back.as_mut_slice().split_at_mut(t * (d + ne) * 4);
        c.fetch(&x.view(0, rows.len())?, rows)?;
        let ready = c.gpu.ticket()?;
        // the card goes on with the shared expert while the host routes
        self.gated(b, shared, x, y, t)?;
        c.section("shared experts")?;
        let (rest, next) = rest.split_at_mut(t * d * 4);
        let next = &mut next[..t * ne * 4];
        let guessed = match ahead {
            Some(f) => {
                f()?;
                c.fetch(&x.view(t * (d + ne) * 4, t * ne * 4)?, next)?;
                c.gpu.ticket()?
            }
            None => None,
        };
        let launched = Instant::now();
        if let Some(k) = ready {
            c.gpu.wait_ticket(k)?;
        }
        let t1 = Instant::now();
        let rows = floats(rows);
        route(&rows[t * d..t * (d + ne)], &stage.bias[l], g.n_expert_used as usize, g.expert_norm, g.expert_scale as f32, &mut uses);
        self.tell(l, &uses, tap)?;
        self.store.count(l, uses.iter().map(|u| (u.x, u.row)), t);
        let (hot, mut cold): (Vec<Use>, Vec<Use>) = uses.iter().partition(|u| self.store.vram(l, u.x).is_some());
        // (those that came early may still be on their way)
        let mut early = (0, 0);
        for (bl, ex, k) in std::mem::take(&mut stage.early) {
            early.0 += 1;
            if bl == l && hot.iter().any(|u| u.x == ex) {
                early.1 += 1;
                c.gpu.await_ticket(k)?;
            }
        }
        c.section("router")?;
        self.resident(l, x, t, y, &hot)?;
        c.section("experts in VRAM")?;
        // of those missing the most wanted cross to the card, to stay there, as many as arrive while the CPU has the others
        let mut miss: Vec<usize> = cold.iter().map(|u| u.x).collect();
        miss.sort_unstable();
        miss.dedup();
        self.store.hottest(l, &mut miss);
        let mut n = 0;
        while n < self.opt.cross.min(miss.len()) && (n + 1) as f32 * self.opt.cross_cost <= (miss.len() - n) as f32 {
            n += 1;
        }
        let (mut come, mut last) = (Vec::new(), None);
        for &ex in &miss[..n] {
            // (no work queued since the ticket above reads the places of other layers: nothing to wait for; the copies are in order)
            let Some((_, p, _)) = self.store.admit(l, ex, &|bl, o| bl == l && uses.iter().any(|u| u.x == o), true) else { break };
            last = Some(self.store.fill(l, ex, p, None)?);
            come.push(ex);
        }
        if let Some(k) = last {
            let (new, rest): (Vec<Use>, Vec<Use>) = cold.iter().partition(|u| come.contains(&u.x));
            cold = rest;
            c.gpu.await_ticket(k)?;
            self.resident(l, x, t, y, &new)?;
        }
        // what the next layer's router says of this layer's streams, the most wanted first
        let look = || -> Result<Vec<usize>> {
            if let Some(k) = guessed {
                c.gpu.wait_ticket(k)?;
            }
            let mut g2 = Vec::new();
            route(floats(next), &stage.bias[l + 1], g.n_expert_used as usize, g.expert_norm, 1.0, &mut g2);
            g2.sort_by(|a, b| b.w.total_cmp(&a.w));
            let mut v: Vec<usize> = Vec::new();
            g2.iter().for_each(|u| if !v.contains(&u.x) { v.push(u.x) });
            Ok(v)
        };
        let mut guess = Vec::new();
        let mut sent = Vec::new();
        if self.opt.ahead > 0 && ahead.is_some() {
            // the link is free as soon as the crossings are over: these arrive while the cores and then the card work
            guess = look()?;
            for &ex in &guess {
                if sent.len() >= self.opt.ahead {
                    break;
                }
                if self.store.vram(l + 1, ex).is_some() {
                    continue;
                }
                let held = |bl: usize, o: usize| bl == l && uses.iter().any(|u| u.x == o) || bl == l + 1 && guess.contains(&o);
                let Some((_, p, _)) = self.store.admit(l + 1, ex, &held, false) else { break };
                sent.push((l + 1, ex, self.store.fill(l + 1, ex, p, None)?));
            }
        }
        let mut mult = 0.0;
        if !cold.is_empty() {
            let m = self.store.layers[l].as_ref().ok_or_else(|| e("a dense layer"))?;
            // one expert's rows next to each other share a read of it
            cold.sort_unstable_by_key(|u| (u.x, u.row));
            let jobs: Vec<cpu::Job> = cold.iter().map(|u| cpu::Job { w: m.host(u.x), weight: u.w, row: u.row }).collect();
            let sum = floats_mut(&mut rest[..t * d * 4]);
            sum.fill(0.0);
            // SAFETY: whole experts of this layer's layout, in RAM as long as the store.
            let t2 = Instant::now();
            unsafe { cpu::experts(&self.pool, &jobs, &m.lay, &rows[..t * d], sum) };
            mult = t2.elapsed().as_secs_f64();
            let s = c.arena.f32(t * d)?;
            // SAFETY: page-locked, and not written again before the next layer's ticket, which comes after this copy.
            crate::ffi::check(unsafe { (nextcuda_core::api()?.copy_to)(c.gpu.raw(), s.ptr(), sum.as_ptr().cast(), t * d * 4) }, "the CPU's experts to the card")?;
            run!(c, add(y.fp(), s.fp(), (t * d) as i64))?;
        }
        if self.opt.warm > 0 && ahead.is_some() {
            if guess.is_empty() {
                guess = look()?;
            }
            let m = self.store.layers[l + 1].as_ref().ok_or_else(|| e("a dense layer"))?;
            let of: Vec<*const u8> = guess.iter().filter(|x| self.store.vram(l + 1, **x).is_none()).take(self.opt.warm).map(|x| m.host(*x)).collect();
            // SAFETY: whole experts in RAM, which outlives the pool.
            unsafe { cpu::warm(&self.pool, &of, m.lay.at().2) };
        }
        stage.early = sent;
        let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
        tm.wait += (t1 - t0).as_secs_f64();
        tm.launch += (launched - t0).as_secs_f64();
        tm.mult += mult;
        tm.early += early.0;
        tm.early_used += early.1;
        tm.cpu += t1.elapsed().as_secs_f64();
        tm.hot += hot.len() as u64;
        tm.cold += cold.len() as u64;
        tm.crossed += come.len() as u64;
        Ok(())
    }

    /// The choice, for who listens (ids and weights as floats: a tap's one type)
    fn tell(&self, l: usize, uses: &[Use], tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<()> {
        if !self.listening() {
            return Ok(());
        }
        tap(&format!("ffn_moe_topk-{l}"), &self.card.up(&uses.iter().map(|u| u.x as f32).collect::<Vec<_>>())?)?;
        tap(&format!("ffn_moe_weights_scaled-{l}"), &self.card.up(&uses.iter().map(|u| u.w).collect::<Vec<_>>())?)
    }

    /// y += the experts in VRAM, all in three launches
    pub(crate) fn resident(&self, l: usize, x: &DevBuf, t: usize, y: &DevBuf, uses: &[Use]) -> Result<()> {
        if uses.is_empty() {
            return Ok(());
        }
        let c = &self.card;
        let m = self.store.layers[l].as_ref().ok_or_else(|| e("a dense layer"))?;
        let (d, ff, n) = (m.lay.d, m.lay.n_ff, uses.len());
        let at: Vec<u64> = uses.iter().map(|u| self.store.vram(l, u.x).unwrap_or(0)).collect();
        // gate and up in one launch, then down
        let gu: Vec<u64> = at.iter().copied().chain(at.iter().map(|a| a + m.at.0 as u64)).collect();
        let dn: Vec<u64> = at.iter().map(|a| a + m.at.1 as u64).collect();
        let row: Vec<i32> = uses.iter().chain(uses).map(|u| u.row as i32).collect();
        let xq = c.quantized(x, t, d)?;
        let mid = c.arena.f32(2 * n * ff)?;
        run!(c, mmvq_ptrs(m.lay.gu, c.pull(&gu)?.ptr(), c.pull(&row)?.ptr().cast(), xq.ptr(), mid.fp(), d as i64, ff as i64, 2 * n as i64))?;
        run!(c, swiglu(mid.fp(), mid.fp().wrapping_add(n * ff), mid.fp(), (n * ff) as i64, m.lay.clamp))?;
        let mq = c.quantized(&mid, n, ff)?;
        let o = c.arena.f32(n * d)?;
        run!(c, mmvq_ptrs(m.lay.down, c.pull(&dn)?.ptr(), self.ident.ptr().cast(), mq.ptr(), o.fp(), ff as i64, d as i64, n as i64))?;
        self.sum(y, &o, t, uses)
    }

    /// y [row] += w * o [j] for use j (the uses in the order of their rows)
    fn sum(&self, y: &DevBuf, o: &DevBuf, t: usize, uses: &[Use]) -> Result<()> {
        let c = &self.card;
        let mut tp = vec![0i32; t + 1];
        uses.iter().for_each(|u| tp[u.row + 1] += 1);
        (0..t).for_each(|r| tp[r + 1] += tp[r]);
        let mut at: Vec<i32> = tp[..t].to_vec();
        let (mut ent, mut w) = (vec![0i32; uses.len()], vec![0f32; uses.len()]);
        for (j, u) in uses.iter().enumerate() {
            let k = at[u.row] as usize;
            (ent[k], w[k]) = (j as i32, u.w);
            at[u.row] += 1;
        }
        run!(c, combine(y.fp(), o.fp(), c.pull(&tp)?.ptr().cast(), c.pull(&ent)?.ptr().cast(), c.pull(&w)?.fp(), t as i64, self.g.n_embd as i64))
    }

    /// y += the routed experts of a prompt's rows: each expert to the card once, its rows multiplied together there; some that
    /// few rows ask for by the CPU meanwhile
    fn bring(&self, l: usize, x: &DevBuf, t: usize, y: &DevBuf, uses: &[Use], st: &mut Stage) -> Result<()> {
        let c = &self.card;
        let m = self.store.layers[l].as_ref().ok_or_else(|| e("a dense layer"))?;
        let d = m.lay.d;
        let mut by: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.store.experts];
        for u in uses {
            by[u.x].push((u.row, u.w));
        }
        self.store.count(l, uses.iter().map(|u| (u.x, u.row)), t);
        let mut order: Vec<usize> = (0..by.len()).filter(|x| !by[*x].is_empty()).collect();
        // those in VRAM first: the first copies run beside them
        order.sort_by_key(|x| (self.store.vram(l, *x).is_none(), *x));
        // of those missing, the ones few rows want go to the CPU while the others cross: as many as it does in that time
        let mut miss: Vec<usize> = order.iter().copied().filter(|x| self.store.vram(l, *x).is_none()).collect();
        miss.sort_by_key(|x| (by[*x].len(), *x));
        let (mut n, mut busy) = (0, 0.0);
        while n < miss.len() {
            busy += cpu_ms(by[miss[n]].len());
            if busy > (miss.len() - n - 1) as f32 * CROSS_MS * self.opt.cpu_share {
                break;
            }
            n += 1;
        }
        miss.truncate(n);
        let cpu_x = miss;
        let card_x: Vec<usize> = order.iter().copied().filter(|x| !cpu_x.contains(x)).collect();
        let mut wide = self.wide.lock().unwrap_or_else(|x| x.into_inner());
        let (h, sum) = match wide.as_mut() {
            Some(b) if !cpu_x.is_empty() => b.as_mut_slice().split_at_mut(t * d * 4),
            _ => (&mut [][..], &mut [][..]),
        };
        if !cpu_x.is_empty() {
            c.fetch(&x.view(0, t * d * 4)?, h)?;
            if let Some(k) = c.gpu.ticket()? {
                c.gpu.wait_ticket(k)?;
            }
        }
        let mut jobs = Vec::new();
        for ex in &cpu_x {
            jobs.extend(by[*ex].iter().map(|r| cpu::Job { w: m.host(*ex), weight: r.1, row: r.0 }));
        }
        let (h, out) = (floats(h), floats_mut(if cpu_x.is_empty() { sum } else { &mut sum[..t * d * 4] }));
        let t1 = Instant::now();
        let (brought, cpu_s) = std::thread::scope(|s| -> Result<(u64, f64)> {
            let cores = (!jobs.is_empty()).then(|| {
                let out = &mut *out;
                s.spawn(move || {
                    let t = Instant::now();
                    out.fill(0.0);
                    // SAFETY: whole experts of this layer's layout, in RAM as long as the store.
                    unsafe { cpu::experts(&self.pool, &jobs, &m.lay, h, out) };
                    t.elapsed().as_secs_f64()
                })
            });
            let mark = c.arena.mark();
            let brought = self.stream(l, x, t, y, &by, &card_x, st)?;
            // (the queue is in order: what takes these places next runs after the products)
            c.arena.rewind(mark);
            Ok((brought, cores.map_or(Ok(0.0), |h| h.join()).map_err(|_| e("the CPU's experts panicked"))?))
        })?;
        let all = t1.elapsed().as_secs_f64();
        if !cpu_x.is_empty() {
            let b = c.arena.f32(t * d)?;
            // SAFETY: page-locked, and not written again before the next layer's ticket, which comes after this copy.
            crate::ffi::check(unsafe { (nextcuda_core::api()?.copy_to)(c.gpu.raw(), b.ptr(), out.as_ptr().cast(), t * d * 4) }, "the CPU's experts to the card")?;
            run!(c, add(y.fp(), b.fp(), (t * d) as i64))?;
        }
        let mut tm = self.times.lock().unwrap_or_else(|x| x.into_inner());
        tm.brought += brought;
        tm.read_cpu += cpu_s;
        tm.read_experts += all;
        tm.read_cpu_n += cpu_x.len() as u64;
        Ok(())
    }

    /// y += the rows of the experts `card_x` on the card, those not in VRAM brought there: how many were
    #[allow(clippy::too_many_arguments)]
    fn stream(&self, l: usize, x: &DevBuf, t: usize, y: &DevBuf, by: &[Vec<(usize, f32)>], card_x: &[usize], st: &mut Stage) -> Result<u64> {
        let c = &self.card;
        let m = self.store.layers[l].as_ref().ok_or_else(|| e("a dense layer"))?;
        let (d, ff) = (m.lay.d, m.lay.n_ff);
        let (gu, dn) = ((ff * d) as i64, (ff * d) as i64);
        let w = c.arena.bytes(3 * ff * d * 2)?;
        let wv = |i: usize| w.view(i * ff * d * 2, ff * d * 2);
        let (wg, wu, wd) = (wv(0)?, wv(1)?, wv(2)?);
        // the experts' rows, added to y whenever there are two a token (all eight would take room from the expert cache)
        let room = (2 * t).min(card_x.iter().map(|x| by[*x].len()).sum());
        let o = c.arena.f32(room * d)?;
        let mut done = Vec::with_capacity(room);
        // two copies on their way while one expert is multiplied
        let mut coming: std::collections::VecDeque<(u64, Option<(Option<usize>, i64)>)> = Default::default();
        let mut it = card_x.iter();
        let mut brought = 0;
        for &ex in card_x {
            while coming.len() < STAGES - 1 {
                let Some(&n) = it.next() else { break };
                if let Some(a) = self.store.vram(l, n) {
                    coming.push_back((a, None));
                    continue;
                }
                brought += 1;
                // what the last rows want keeps a place in VRAM
                if let Some((a, p, after)) = self.store.admit(l, n, &|bl, o| bl == l && !by[o].is_empty(), true) {
                    coming.push_back((a, Some((None, self.store.fill(l, n, p, after)?))));
                    continue;
                }
                let p = st.next;
                st.next = (p + 1) % STAGES;
                let (ram, one) = m.ram();
                let after: Vec<i64> = st.free[p].into_iter().collect();
                let k = st.buf.copy_from_host_async(p * st.room, ram, n * one, one, &after)?;
                coming.push_back((st.buf.ptr() as u64 + (p * st.room) as u64, Some((Some(p), k))));
            }
            let (a, copy) = coming.pop_front().ok_or_else(|| e("an expert without a place"))?;
            if let Some((_, k)) = copy {
                c.gpu.await_ticket(k)?;
            }
            let at = |o: usize| (a + o as u64) as *const std::ffi::c_void;
            run!(c, dequant_f16(m.lay.gu, at(0), gu, wg.ptr()))?;
            run!(c, dequant_f16(m.lay.gu, at(m.at.0), gu, wu.ptr()))?;
            run!(c, dequant_f16(m.lay.down, at(m.at.1), dn, wd.ptr()))?;
            for part in by[ex].chunks(ROWS) {
                let n = part.len();
                if done.len() + n > room {
                    let mark = c.arena.mark();
                    self.sum(y, &o, t, &done)?;
                    // (the queue is in order: what takes these places next runs after the sum)
                    c.arena.rewind(mark);
                    done.clear();
                }
                let mark = c.arena.mark();
                let ids: Vec<i32> = part.iter().map(|r| r.0 as i32).collect();
                let xh = c.arena.bytes(n * d * 2)?;
                run!(c, gather_half(x.fp(), c.up(&ids)?.ptr().cast(), xh.ptr(), d as i64, n as i64))?;
                let (gt, up) = (c.arena.f32(n * ff)?, c.arena.f32(n * ff)?);
                run!(c, gemm_f16(wg.ptr(), xh.ptr(), gt.fp(), n as i64, ff as i64, d as i64))?;
                run!(c, gemm_f16(wu.ptr(), xh.ptr(), up.fp(), n as i64, ff as i64, d as i64))?;
                let mh = c.arena.bytes(n * ff * 2)?;
                run!(c, swiglu_half(gt.fp(), up.fp(), mh.ptr(), (n * ff) as i64, m.lay.clamp))?;
                run!(c, gemm_f16(wd.ptr(), mh.ptr(), o.view(done.len() * d * 4, n * d * 4)?.fp(), n as i64, d as i64, ff as i64))?;
                done.extend(part.iter().map(|r| crate::moe::Use { row: r.0, x: ex, w: r.1 }));
                c.arena.rewind(mark);
            }
            let t = c.gpu.ticket()?;
            match copy {
                Some((Some(p), _)) => st.free[p] = t,
                _ => self.store.busy(a, t),
            }
        }
        self.sum(y, &o, t, &done)?;
        Ok(brought)
    }
}

#[cfg(test)]
mod tests {
    use super::{route, route_many, Use};

    #[test]
    fn the_largest_sums_win_and_ties_go_to_the_lower_index() {
        let mut v = Vec::new();
        route(&[0.0, 0.0, 2.0, 0.0], &[0.0, 0.0, -1.0, 0.0], 2, true, 2.5, &mut v);
        assert_eq!(v, [Use { row: 0, x: 0, w: 1.25 }, Use { row: 0, x: 1, w: 1.25 }]);
    }

    #[test]
    fn many_rows_are_routed_as_one_by_one() {
        let scores: Vec<f32> = (0..37 * 12).map(|i| ((i * 7919) % 101) as f32 / 20.0 - 2.5).collect();
        let bias: Vec<f32> = (0..12).map(|i| i as f32 * 0.01).collect();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        route(&scores, &bias, 3, true, 2.5, &mut a);
        route_many(&scores, &bias, 3, true, 2.5, 5, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn weights_leave_the_bias_out() {
        let mut v = Vec::new();
        route(&[0.0, 1.0, -9.0, 0.0, 1.0, -9.0], &[0.0, 0.0, 5.0], 2, true, 1.0, &mut v);
        assert_eq!(v.iter().map(|u| (u.row, u.x)).collect::<Vec<_>>(), [(0, 2), (0, 1), (1, 2), (1, 1)]);
        let p = |s: f32| 1.0 / (1.0 + (-s).exp());
        assert!((v[0].w - p(-9.0) / (p(-9.0) + p(1.0))).abs() < 1e-7);
    }
}
