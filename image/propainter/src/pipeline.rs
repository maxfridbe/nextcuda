//! inference_propainter.py's video inpainting, as a stream. The official script holds the whole clip; every step of it
//! reads only nearby frames, so the same arithmetic runs over a clip of any length with a few hundred frames in hand:
//!
//! ```text
//!   flow:        RAFT on each pair (i, i + 1), both ways (the script's short clips only batch the pairs)
//!   completion:  sub-videos of `subvideo` flows (default 80) with 5 flows of context each side; each keeps its middle
//!   propagation: sub-videos of min(100, subvideo) frames with 10 frames of context each side; each keeps its middle
//!   windows:     every 5th frame c: the local frames c - 5 .. c + 5 and the references c - 40, c - 30 .. c + 30
//!                (every 10th, not local; every 10th of the whole clip when it is no longer than `subvideo`); the
//!                local frames' pixels composed into the output - a frame two windows make is their average, truncated
//!                to bytes each time, in window order, as the script does
//! ```
//!
//! A step runs once what it reads is in (or the clip has ended: its end clamps the ranges), so the stream's output is
//! the script's whole-clip output frame for frame; a frame goes out once the last window over it is done, and what no
//! step will read again is dropped.

use std::collections::BTreeMap;

use nextcuda_core::{Error, Result};

use crate::flowcomp::FlowComp;
use crate::gen::{img_propagation, Generator};
use crate::net::{Ctx, T};
use crate::raft::{Frame, Raft};

/// The script's settings
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// --subvideo_length
    pub subvideo: usize,
    /// --neighbor_length
    pub neighbor: usize,
    /// --ref_stride
    pub ref_stride: usize,
    /// --raft_iter
    pub raft_iters: usize,
    /// --mask_dilation
    pub dilation: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings { subvideo: 80, neighbor: 10, ref_stride: 10, raft_iters: 20, dilation: 4 }
    }
}

/// The networks, on one card
pub struct Nets {
    pub raft: Raft,
    pub fc: FlowComp,
    pub gen: Generator,
}

/// What a stage made, for the check (`Stream::grab`)
pub type Grab<'a> = &'a mut dyn FnMut(&str, usize, &[f32]) -> Result<()>;

/// scipy.ndimage.binary_dilation(mask, iterations = n) with its default (cross) structure: 1 where within n steps
/// (4-connected) of a set pixel
pub fn dilate(m: &[u8], w: usize, h: usize, n: usize) -> Vec<u8> {
    let mut cur: Vec<u8> = m.iter().map(|&v| (v != 0) as u8).collect();
    for _ in 0..n {
        let mut next = cur.clone();
        for y in 0..h {
            for x in 0..w {
                if cur[y * w + x] != 0 {
                    continue;
                }
                let on = (x > 0 && cur[y * w + x - 1] != 0) || (x + 1 < w && cur[y * w + x + 1] != 0) || (y > 0 && cur[(y - 1) * w + x] != 0)
                    || (y + 1 < h && cur[(y + 1) * w + x] != 0);
                if on {
                    next[y * w + x] = 1;
                }
            }
        }
        cur = next;
    }
    cur
}

/// The reference frames of the window at `c` (get_ref_index)
pub fn ref_ids(c: usize, neighbors: &[usize], len: usize, stride: usize, ref_num: Option<usize>) -> Vec<usize> {
    let mut r = vec![];
    match ref_num {
        None => {
            for i in (0..len).step_by(stride) {
                if !neighbors.contains(&i) {
                    r.push(i);
                }
            }
        }
        Some(n) => {
            let half = stride * (n / 2);
            let start = c.saturating_sub(half);
            let end = (c + half).min(len);
            let mut i = start;
            while i < end {
                if !neighbors.contains(&i) {
                    if r.len() > n {
                        break;
                    }
                    r.push(i);
                }
                i += stride;
            }
        }
    }
    r
}

/// A frame's pixels [-1, 1] from bytes, as to_tensors()(...) * 2 - 1
fn to_unit(rgb: &[u8]) -> Vec<f32> {
    rgb.iter().map(|&v| (v as f32 / 255.0) * 2.0 - 1.0).collect()
}

/// The stream's state
pub struct Stream<'a> {
    nets: &'a Nets,
    ctx: &'a Ctx,
    set: Settings,
    pub w: usize,
    pub h: usize,
    /// frames received, and whether the clip has ended
    n: usize,
    ended: bool,
    frames: BTreeMap<usize, Vec<u8>>,
    /// the dilated masks, 0 / 1 (the flow masks are the same: both dilated `dilation` times)
    masks: BTreeMap<usize, Vec<u8>>,
    last: Option<(usize, Frame)>,
    gt_f: BTreeMap<usize, Vec<f32>>,
    gt_b: BTreeMap<usize, Vec<f32>>,
    pred_f: BTreeMap<usize, Vec<f32>>,
    pred_b: BTreeMap<usize, Vec<f32>>,
    upd_f: BTreeMap<usize, Vec<f32>>,
    upd_m: BTreeMap<usize, Vec<f32>>,
    comp: BTreeMap<usize, Vec<u8>>,
    /// each frame's encoder features [H/4, W/4, 128] (host), made once for every window it is in
    enc: BTreeMap<usize, Vec<f32>>,
    /// the next completion block, propagation block, window centre and frame out
    fc_next: usize,
    ip_next: usize,
    win_next: usize,
    out_next: usize,
    /// windows done, and keep everything (the check)
    pub windows: usize,
    keep: bool,
    /// seconds in RAFT, the flow completion, the image propagation and the windows (NC_PROPAINTER_PROFILE=1: logged at
    /// the end)
    pub prof: [f64; 4],
    pub grab: Option<Box<dyn FnMut(&str, usize, &[f32]) -> Result<()> + 'a>>,
}

impl<'a> Stream<'a> {
    pub fn new(nets: &'a Nets, ctx: &'a Ctx, set: Settings, w: usize, h: usize, keep: bool) -> Result<Stream<'a>> {
        if w % 8 != 0 || h % 8 != 0 || w < 64 || h < 64 {
            return Err(Error(format!("propainter works on sizes that are multiples of 8, at least 64 ({w} x {h})")));
        }
        if set.neighbor < 2 || set.ref_stride == 0 || set.subvideo < 2 || set.raft_iters == 0 {
            return Err(Error("propainter: neighbor_length 2 or more, ref_stride and subvideo_length 1 or more, raft_iter 1 or more".into()));
        }
        Ok(Stream { nets, ctx, set, w, h, n: 0, ended: false, frames: BTreeMap::new(), masks: BTreeMap::new(), last: None, gt_f: BTreeMap::new(),
                    gt_b: BTreeMap::new(), pred_f: BTreeMap::new(), pred_b: BTreeMap::new(), upd_f: BTreeMap::new(), upd_m: BTreeMap::new(),
                    comp: BTreeMap::new(), enc: BTreeMap::new(), fc_next: 0, ip_next: 0, win_next: 0, out_next: 0, windows: 0, keep, prof: [0.0; 4], grab: None })
    }

    fn grab(&mut self, what: &str, i: usize, v: &[f32]) -> Result<()> {
        match &mut self.grab {
            Some(g) => g(what, i, v),
            None => Ok(()),
        }
    }

    fn up(&self, v: &[f32], c: usize) -> Result<T> {
        let t = self.ctx.t(1, self.h, self.w, c)?;
        t.upload(v)?;
        Ok(t)
    }

    /// up a run of frames from a map: [k, h, w, c]
    fn up_run(&self, m: &BTreeMap<usize, Vec<f32>>, ids: &[usize], c: usize) -> Result<T> {
        let t = self.ctx.t(ids.len(), self.h, self.w, c)?;
        let per = self.h * self.w * c;
        let mut all = Vec::with_capacity(ids.len() * per);
        for i in ids {
            all.extend_from_slice(m.get(i).ok_or_else(|| Error(format!("propainter: frame {i}'s data is not in hand")))?);
        }
        t.upload(&all)?;
        Ok(t)
    }

    fn mask_f32(&self, i: usize) -> Result<Vec<f32>> {
        Ok(self.masks.get(&i).ok_or_else(|| Error(format!("propainter: mask {i} not in hand")))?.iter().map(|&v| v as f32).collect())
    }

    fn masks_run(&self, ids: &[usize]) -> Result<T> {
        let mut m = BTreeMap::new();
        for &i in ids {
            m.insert(i, self.mask_f32(i)?);
        }
        self.up_run(&m, ids, 1)
    }

    fn frames_run(&self, ids: &[usize]) -> Result<T> {
        let mut m = BTreeMap::new();
        for &i in ids {
            m.insert(i, to_unit(self.frames.get(&i).ok_or_else(|| Error(format!("propainter: frame {i} not in hand")))?));
        }
        self.up_run(&m, ids, 3)
    }

    /// A frame (RGB bytes) and its mask (a byte a pixel, non-zero = remove) in; the frames now finished out
    pub fn push(&mut self, rgb: Vec<u8>, mask: &[u8], out: &mut dyn FnMut(usize, Vec<u8>) -> Result<()>) -> Result<()> {
        let (w, h) = (self.w, self.h);
        if rgb.len() != w * h * 3 || mask.len() != w * h {
            return Err(Error(format!("propainter: a frame of {} bytes and a mask of {} for {w} x {h}", rgb.len(), mask.len())));
        }
        let i = self.n;
        let t0 = std::time::Instant::now();
        self.masks.insert(i, dilate(mask, w, h, self.set.dilation));
        // RAFT: this frame's encodings, and the pair with the one before
        let mark = self.ctx.arena.mark();
        let img = self.up(&to_unit(&rgb), 3)?;
        let p2 = std::env::var("NC_PROPAINTER_PROFILE").as_deref() == Ok("2");
        let te = std::time::Instant::now();
        let fr = self.nets.raft.frame(self.ctx, &img)?;
        if p2 {
            self.ctx.wait()?;
            eprintln!("  raft encoders: {:.3} s", te.elapsed().as_secs_f64());
        }
        let te = std::time::Instant::now();
        self.ctx.arena.rewind(mark);
        if let Some((j, prev)) = self.last.take() {
            let first = j == 0;
            let mut grabs: Vec<(String, Vec<f32>)> = vec![];
            let ff = self.nets.raft.flow(self.ctx, &prev, &fr, self.set.raft_iters, &mut |what, t| {
                if first {
                    grabs.push((format!("raft_{what}"), t.to_host()?));
                }
                Ok(())
            })?;
            let fb = self.nets.raft.flow(self.ctx, &fr, &prev, self.set.raft_iters, &mut |_, _| Ok(()))?;
            if first {
                self.ctx.wait()?;
                self.grab("raft_fmap1", 0, &prev.fmap.to_host()?)?;
                self.grab("raft_fmap2", 0, &fr.fmap.to_host()?)?;
                self.grab("raft_cnet", 0, &prev.cnet.to_host()?)?;
                for (n, v) in grabs {
                    self.grab(&n, 0, &v)?;
                }
            }
            let (hf, hb) = (ff.to_host()?, fb.to_host()?);
            self.grab("flows_f", j, &hf)?;
            self.grab("flows_b", j, &hb)?;
            if p2 {
                eprintln!("  raft two flows: {:.3} s", te.elapsed().as_secs_f64());
            }
            self.gt_f.insert(j, hf);
            self.gt_b.insert(j, hb);
        }
        self.last = Some((i, fr));
        self.prof[0] += t0.elapsed().as_secs_f64();
        self.frames.insert(i, rgb);
        self.n += 1;
        self.advance(out)
    }

    /// The clip has ended: everything left is made and out
    pub fn finish(&mut self, out: &mut dyn FnMut(usize, Vec<u8>) -> Result<()>) -> Result<()> {
        self.ended = true;
        self.last = None;
        if self.n == 0 {
            return Ok(());
        }
        if self.n < 2 {
            return Err(Error("propainter needs two frames or more".into()));
        }
        self.advance(out)?;
        if self.out_next != self.n {
            return Err(Error(format!("propainter: {} of {} frames made", self.out_next, self.n)));
        }
        if std::env::var("NC_PROPAINTER_PROFILE").as_deref() == Ok("1") {
            let n = self.n as f64;
            let [r, c, p, w] = self.prof;
            eprintln!("propainter: a frame's seconds: RAFT {:.3}, completion {:.3}, propagation {:.3}, windows {:.3} ({} windows)", r / n, c / n, p / n, w / n,
                      self.windows);
        }
        Ok(())
    }

    /// Runs every step whose inputs are in
    fn advance(&mut self, out: &mut dyn FnMut(usize, Vec<u8>) -> Result<()>) -> Result<()> {
        loop {
            let mut did = false;
            for (k, step) in [(1usize, Self::try_complete as fn(&mut Self) -> Result<bool>), (2, Self::try_propagate), (3, Self::try_window)] {
                let t0 = std::time::Instant::now();
                if step(self)? {
                    did = true;
                    self.prof[k] += t0.elapsed().as_secs_f64();
                }
            }
            self.emit(out)?;
            if !did {
                return Ok(());
            }
        }
    }

    /// flow completion block fc_next: flows [s, e) of the flow_length = n - 1 (once the clip's end or enough flows are in)
    fn try_complete(&mut self) -> Result<bool> {
        let l = self.set.subvideo;
        let f = self.fc_next * l;
        let flen_known = if self.ended { Some(self.n - 1) } else { None };
        if let Some(fl) = flen_known {
            if f >= fl {
                return Ok(false);
            }
        }
        // flows in hand: n - 1 (pairs); the block reads flows up to f + l + 5 (exclusive)
        let need = f + l + 5;
        let have = self.n.saturating_sub(1);
        let fl = match flen_known {
            Some(fl) => fl,
            None if have >= need + 1 => usize::MAX,   // the block's end is not the clip's: one flow more says so
            None => return Ok(false),
        };
        let s = f.saturating_sub(5);
        let e = (f + l + 5).min(fl);
        let keep_to = (f + l).min(fl);
        let ids: Vec<usize> = (s..e).collect();
        let first = self.fc_next == 0;
        let per = self.h * self.w * 2;
        // forward, then backward (its flows and masks in reverse time order, the result put back in order): one
        // direction's tensors at a time on the card
        let hf = self.complete_dir(&ids, false, first)?;
        let hb = self.complete_dir(&ids, true, false)?;
        for (k, &i) in ids.iter().enumerate() {
            if i >= f && i < keep_to {
                self.grab("pred_f", i, &hf[k * per..(k + 1) * per])?;
                self.grab("pred_b", i, &hb[k * per..(k + 1) * per])?;
                self.pred_f.insert(i, hf[k * per..(k + 1) * per].to_vec());
                self.pred_b.insert(i, hb[k * per..(k + 1) * per].to_vec());
            }
        }
        self.fc_next += 1;
        if !self.keep {
            let lo = (self.fc_next * l).saturating_sub(5);
            self.gt_f.retain(|&k, _| k >= lo);
            self.gt_b.retain(|&k, _| k >= lo);
        }
        Ok(true)
    }

    /// One direction of forward_bidirect_flow + combine_flow over the flows `ids`: forward, flow i with mask i; backward,
    /// flow i (from i + 1 to i) with mask i + 1, the sequence reversed in time through the network. The combined flows
    /// on the host, in the order of `ids`
    fn complete_dir(&mut self, ids: &[usize], backward: bool, first: bool) -> Result<Vec<f32>> {
        let ctx = self.ctx;
        let mark = ctx.arena.mark();
        let order: Vec<usize> = if backward { ids.iter().rev().copied().collect() } else { ids.to_vec() };
        let mids: Vec<usize> = order.iter().map(|&i| if backward { i + 1 } else { i }).collect();
        let gt = self.up_run(if backward { &self.gt_b } else { &self.gt_f }, &order, 2)?;
        let m = self.masks_run(&mids)?;
        let k = crate::ffi::api()?;
        let mix = |a: &T, b: &T, mk: &T| -> Result<T> {
            let o = ctx.t(a.n, a.h, a.w, a.c)?;
            // SAFETY: a, b, o [px, 2], mk [px].
            crate::ffi::check(unsafe { (k.mask_mix)(crate::ffi::g(&ctx.gpu), a.p(), b.p(), mk.p(), a.px() as i64, a.c as i64, 1, o.p()) }, "mask mix")?;
            Ok(o)
        };
        // the masked flows: flow * (1 - mask); the network takes them and the masks (and drops them when it is done
        // with them); the flows and masks come up again for the combination
        let zeros = ctx.zeros(order.len(), self.h, self.w, 2)?;
        let masked = mix(&zeros, &gt, &m)?;
        drop((zeros, gt));
        let mut st = crate::flowcomp::Stages { x: vec![], e1: vec![], e2: vec![], mid: vec![], prop: vec![] };
        let pred = self.nets.fc.run(ctx, masked, m, if first { Some(&mut st) } else { None })?;
        if first {
            self.grab("fc_x", 0, &st.x)?;
            self.grab("fc_e1", 0, &st.e1)?;
            self.grab("fc_e2", 0, &st.e2)?;
            self.grab("fc_mid", 0, &st.mid)?;
            self.grab("fc_prop", 0, &st.prop)?;
            self.grab("fc_flow", 0, &pred.to_host()?)?;
        }
        let gt = self.up_run(if backward { &self.gt_b } else { &self.gt_f }, &order, 2)?;
        let m = self.masks_run(&mids)?;
        // combine: the prediction inside the mask, the flow outside
        let comb = mix(&pred, &gt, &m)?;
        ctx.wait()?;
        let h = comb.to_host()?;
        drop((pred, comb, gt, m));
        ctx.arena.rewind(mark);
        // the kernel context's scratch (grown to the largest work) back to the card between steps
        ctx.nsd.trim()?;
        if !backward {
            return Ok(h);
        }
        let per = self.h * self.w * 2;
        let n = order.len();
        let mut out = vec![0f32; h.len()];
        for j in 0..n {
            out[(n - 1 - j) * per..(n - j) * per].copy_from_slice(&h[j * per..(j + 1) * per]);
        }
        Ok(out)
    }

    /// image propagation block ip_next: frames [s, e) (once their completed flows are in)
    fn try_propagate(&mut self) -> Result<bool> {
        let sub = self.set.subvideo.min(100);
        let f = self.ip_next * sub;
        if self.ended && f >= self.n {
            return Ok(false);
        }
        let want = f + sub + 10;   // frames [s, e), flows [s, e - 1)
        let e = if self.ended { want.min(self.n) } else { want };
        if !self.ended && self.n < want + 1 {
            return Ok(false);
        }
        let s = f.saturating_sub(10);
        if (s..e - 1).any(|i| !self.pred_f.contains_key(&i)) {
            return Ok(false);
        }
        let keep_to = (f + sub).min(e);
        let ids: Vec<usize> = (s..e).collect();
        let flow_ids: Vec<usize> = (s..e - 1).collect();
        let ctx = self.ctx;
        let mark = ctx.arena.mark();
        let fr = self.frames_run(&ids)?;
        let m = self.masks_run(&ids)?;
        let k = crate::ffi::api()?;
        let zeros = ctx.zeros(ids.len(), self.h, self.w, 3)?;
        let masked = ctx.t(ids.len(), self.h, self.w, 3)?;
        // SAFETY: [px, 3] and [px] as named.
        crate::ffi::check(unsafe { (k.mask_mix)(crate::ffi::g(&ctx.gpu), zeros.p(), fr.p(), m.p(), fr.px() as i64, 3, 1, masked.p()) }, "masked frames")?;
        drop((zeros, fr));
        let pf = self.up_run(&self.pred_f, &flow_ids, 2)?;
        let pb = self.up_run(&self.pred_b, &flow_ids, 2)?;
        let (prop, um) = img_propagation(ctx, &masked, &pf, &pb, &m)?;
        drop((masked, pf, pb));
        let fr = self.frames_run(&ids)?;
        let upd = ctx.t(ids.len(), self.h, self.w, 3)?;
        crate::ffi::check(unsafe { (k.mask_mix)(crate::ffi::g(&ctx.gpu), prop.p(), fr.p(), m.p(), fr.px() as i64, 3, 1, upd.p()) }, "updated frames")?;
        ctx.wait()?;
        let (hf, hm) = (upd.to_host()?, um.to_host()?);
        let (p3, p1) = (self.h * self.w * 3, self.h * self.w);
        for (j, &i) in ids.iter().enumerate() {
            if i >= f && i < keep_to {
                self.grab("upd_frames", i, &hf[j * p3..(j + 1) * p3])?;
                self.upd_f.insert(i, hf[j * p3..(j + 1) * p3].to_vec());
                self.upd_m.insert(i, hm[j * p1..(j + 1) * p1].to_vec());
            }
        }
        drop(prop);
        ctx.arena.rewind(mark);
        // the kernel context's scratch (grown to the largest work) back to the card between steps
        ctx.nsd.trim()?;
        self.ip_next += 1;
        Ok(true)
    }

    /// the window at win_next (once its frames are updated)
    fn try_window(&mut self) -> Result<bool> {
        let c = self.win_next;
        if self.ended && c >= self.n {
            return Ok(false);
        }
        let ns = self.set.neighbor / 2;
        let l = self.set.subvideo;
        // the clip's length matters for the clamps and for the references (every 10th of a clip no longer than l)
        let len = if self.ended { self.n } else { usize::MAX };
        let ref_num = if self.ended && self.n <= l { None } else if !self.ended && self.n <= l + 1 { return Ok(false) } else { Some(l / self.set.ref_stride) };
        let hi = (c + ns + 1).min(len);
        let neighbors: Vec<usize> = (c.saturating_sub(ns)..hi).collect();
        let refs = ref_ids(c, &neighbors, len, self.set.ref_stride, ref_num);
        let all: Vec<usize> = neighbors.iter().chain(refs.iter()).copied().collect();
        if all.iter().any(|i| !self.upd_f.contains_key(i)) {
            return Ok(false);
        }
        let flows: Vec<usize> = neighbors[..neighbors.len() - 1].to_vec();
        if flows.iter().any(|i| !self.pred_f.contains_key(i)) {
            return Ok(false);
        }
        let ctx = self.ctx;
        let mark = ctx.arena.mark();
        let mi = self.masks_run(&all)?;
        let mu = self.up_run(&self.upd_m, &all, 1)?;
        // the encoder's features: the frames not encoded yet, then the window's from the cache
        let new: Vec<usize> = all.iter().copied().filter(|i| !self.enc.contains_key(i)).collect();
        if !new.is_empty() {
            let m = ctx.arena.mark();
            let imgs = self.up_run(&self.upd_f, &new, 3)?;
            let nmi = self.masks_run(&new)?;
            let nmu = self.up_run(&self.upd_m, &new, 1)?;
            let e = self.nets.gen.encode_frames(ctx, &imgs, &nmi, &nmu)?;
            ctx.wait()?;
            let hv = e.to_host()?;
            let per = e.h * e.w * e.c;
            for (j, &i) in new.iter().enumerate() {
                self.enc.insert(i, hv[j * per..(j + 1) * per].to_vec());
            }
            drop((e, imgs, nmi, nmu));
            ctx.arena.rewind(m);
        }
        let enc = {
            let (eh, ew) = (self.h / 4, self.w / 4);
            let t = ctx.t(all.len(), eh, ew, 128)?;
            let mut v = Vec::with_capacity(all.len() * eh * ew * 128);
            for i in &all {
                v.extend_from_slice(&self.enc[i]);
            }
            t.upload(&v)?;
            t
        };
        let ff = self.up_run(&self.pred_f, &flows, 2)?;
        let fb = self.up_run(&self.pred_b, &flows, 2)?;
        let first = self.windows < 2;
        let mut st = crate::gen::Stages::default();
        let pred = self.nets.gen.run(ctx, &enc, &mi, &mu, &ff, &fb, neighbors.len(), if first { Some(&mut st) } else { None })?;
        let pv = pred.to_host()?;
        if first {
            let k = self.windows;
            for (n, v) in [("enc", &st.enc), ("prop", &st.prop), ("ss", &st.ss), ("tb0", &st.tb0), ("tb7", &st.tb7), ("sc", &st.sc), ("dec", &st.dec)] {
                self.grab(&format!("w{k}_{n}"), 0, v)?;
            }
            self.grab(&format!("w{k}_img"), 0, &pv)?;
        }
        ctx.arena.rewind(mark);
        // the kernel context's scratch (grown to the largest work) back to the card between steps
        ctx.nsd.trim()?;
        // compose: the prediction's bytes inside the (dilated) mask, the original outside; averaged with an earlier
        // window's, truncated
        let p1 = self.h * self.w;
        for (j, &i) in neighbors.iter().enumerate() {
            let ori = self.frames.get(&i).ok_or_else(|| Error(format!("propainter: frame {i} not in hand")))?;
            let mk = self.masks.get(&i).ok_or_else(|| Error(format!("propainter: mask {i} not in hand")))?;
            let mut img = vec![0u8; p1 * 3];
            for p in 0..p1 {
                for ch in 0..3 {
                    let v = ((pv[(j * p1 + p) * 3 + ch] + 1.0) / 2.0) * 255.0;
                    let pu = v as u8;
                    img[p * 3 + ch] = if mk[p] != 0 { pu } else { ori[p * 3 + ch] };
                }
            }
            match self.comp.get_mut(&i) {
                None => {
                    self.comp.insert(i, img);
                }
                Some(prev) => {
                    for (a, b) in prev.iter_mut().zip(img) {
                        *a = ((*a as f32) * 0.5 + (b as f32) * 0.5) as u8;
                    }
                }
            }
        }
        self.windows += 1;
        self.win_next += ns;
        Ok(true)
    }

    /// The finished frames out, and what no step will read again dropped
    fn emit(&mut self, out: &mut dyn FnMut(usize, Vec<u8>) -> Result<()>) -> Result<()> {
        let ns = self.set.neighbor / 2;
        loop {
            let f = self.out_next;
            if f >= self.n {
                break;
            }
            // done once no later window reaches it: the next window's first local frame is past it, or none is left
            let next_first = self.win_next.saturating_sub(ns);
            let none_left = self.ended && self.win_next >= self.n;
            if !(next_first > f || none_left) {
                break;
            }
            let Some(img) = self.comp.remove(&f) else { break };
            out(f, img)?;
            self.out_next += 1;
        }
        // a clip no longer than a sub-video takes every ref_stride-th frame of the whole clip as its references: nothing
        // is dropped (it is short); before its end is known no window runs (try_window waits for it)
        let short = self.n <= self.set.subvideo + 1;
        if !self.keep && !short {
            // the oldest anything still reads: a window's references reach back ref_stride * (ref_num / 2), a
            // propagation block 10 frames, a completion block 5 flows
            let back = self.set.ref_stride * (self.set.subvideo / self.set.ref_stride / 2) + self.set.neighbor;
            let lo_win = self.win_next.saturating_sub(back);
            let lo_ip = (self.ip_next * self.set.subvideo.min(100)).saturating_sub(10);
            let lo_fc = (self.fc_next * self.set.subvideo).saturating_sub(5);
            let lo = lo_win.min(lo_ip).min(self.out_next);
            self.frames.retain(|&k, _| k >= lo);
            self.masks.retain(|&k, _| k >= lo.min(lo_fc));
            self.upd_f.retain(|&k, _| k >= lo_win);
            self.enc.retain(|&k, _| k >= lo_win);
            self.upd_m.retain(|&k, _| k >= lo_win);
            self.pred_f.retain(|&k, _| k >= lo.min(lo_ip));
            self.pred_b.retain(|&k, _| k >= lo.min(lo_ip));
        }
        Ok(())
    }

    /// frames made so far
    pub fn done(&self) -> usize {
        self.out_next
    }
}
