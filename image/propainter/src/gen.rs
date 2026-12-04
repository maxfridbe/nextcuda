//! ProPainter's InpaintGenerator (model/propainter.py) and its image propagation, at inference.
//!
//! ```text
//!   image propagation (no weights): each frame's masked pixels filled from its neighbours along the completed flow,
//!     backward then forward, where the flow is consistent both ways (nearest-neighbour warp) -> updated frames + masks
//!   a window of frames (the local ones, then the far references):
//!     encoder [frames, mask, updated mask] -> 128 at H/4 (strided convs, then grouped convs fed the 256-channel
//!       feature again at each step)
//!     feature propagation over the local frames: backward then forward, each frame's feature warped along the
//!       flow at H/4 and aligned by a deformable conv (offsets = 3 tanh(..) + the flow), refined, fused
//!     soft split: 7 x 7 patches, stride 3 -> 512-wide tokens; 8 blocks of temporal sparse window attention
//!       (windows of 5 x 9 tokens: a window holding masked tokens attends over every other frame's window, rolled
//!       neighbours and 4 x 4-pooled tokens; the others within their own frame) + the fusion feed-forward
//!       (overlapping patches averaged); soft composition back to H/4, added to the features
//!     decoder: bilinear x2 + conv twice -> tanh -> the local frames' pixels [-1, 1]
//! ```

use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::Dt;
use nextcuda_gguf::pth::Pth;

use crate::ffi::{self, check, g};
use crate::flowcomp::{DAlign, Deconv};
use crate::net::{act, cat, ew, fbcheck, maxpool, resize, warp, Act, Conv, Ctx, Ew, Lin, Shape, Weights, T};

const C: usize = 128;
const HID: usize = 512;
const HEADS: usize = 4;
const WIN: (usize, usize) = (5, 9);
const EXPAND: (usize, usize) = (3, 5);
const POOL: usize = 4;
const KS: usize = 7;
const STRIDE: usize = 3;
const PAD: usize = 3;
const FFN: usize = 1960;
const DEPTH: usize = 8;

/// The image propagation (BidirectionalPropagation, learnable = False, 'nearest'): updated frames [t, H, W, 3] and
/// masks [t, H, W, 1] of masked frames x and masks, the completed flows ff, fb [t - 1, H, W, 2] (tensors of their own)
pub fn img_propagation(ctx: &Ctx, x: &T, ff: &T, fb: &T, mask: &T) -> Result<(T, T)> {
    let k = ffi::api()?;
    let t = x.n;
    let (h, w) = (x.h, x.w);
    let p = h * w;
    let feats = [ctx.own(t, h, w, 3)?, ctx.own(t, h, w, 3)?];
    let masks = [ctx.own(t, h, w, 1)?, ctx.own(t, h, w, 1)?];
    for (pass, backward) in [(0usize, true), (1, false)] {
        let order: Vec<usize> = if backward { (0..t).rev().collect() } else { (0..t).collect() };
        let (src_f, src_m) = if backward { (x, mask) } else { (&feats[0], &masks[0]) };
        let (prop_f, check_f) = if backward { (ff, fb) } else { (fb, ff) };
        let mut prev = order[0];
        for (i, &idx) in order.iter().enumerate() {
            let cur = src_f.at(idx)?;
            let mc = src_m.at(idx)?;
            let of = feats[pass].at(idx)?;
            let om = masks[pass].at(idx)?;
            if i == 0 {
                cur.copy_to(&of)?;
                mc.copy_to(&om)?;
                prev = idx;
                continue;
            }
            let fi = if backward { idx } else { i - 1 };
            let fl = prop_f.at(fi)?;
            let fc = check_f.at(fi)?;
            let mark = ctx.arena.mark();
            let valid = fbcheck(ctx, &fl, &fc)?;
            let warped = warp(ctx, &feats[pass].at(prev)?, &fl, true)?;
            let mpv = warp(ctx, &masks[pass].at(prev)?, &fl, false)?;
            // SAFETY: each holds p pixels (feat 3 values a pixel).
            check(unsafe { (k.imgprop)(g(&ctx.gpu), cur.p(), warped.p(), mc.p(), valid.p(), mpv.p(), p as i64, of.p(), om.p()) }, "image propagation")?;
            ctx.arena.rewind(mark);
            prev = idx;
        }
    }
    let [_, f] = feats;
    let [_, m] = masks;
    Ok((f, m))
}

/// The feature propagation (learnable)
struct FeatProp {
    align: [DAlign; 2],
    backbone: [[Conv; 2]; 2],
    fuse: [Conv; 2],
}

impl FeatProp {
    fn load(gpu: &Arc<Gpu>, wt: &Weights) -> Result<FeatProp> {
        let al = |m: &str| DAlign::load(gpu, &wt.sub(&format!("deform_align.{m}")), 16, 3.0);
        let two = |w: Weights| -> Result<[Conv; 2]> { Ok([Conv::load(gpu, &w, "0", Shape::same(3))?, Conv::load(gpu, &w, "2", Shape::same(3))?]) };
        Ok(FeatProp {
            align: [al("backward_1")?, al("forward_1")?],
            backbone: [two(wt.sub("backbone.backward_1"))?, two(wt.sub("backbone.forward_1"))?],
            fuse: two(wt.sub("fuse"))?,
        })
    }

    /// x [l, h, w, 128], flows at this size ff, fb [l - 1, h, w, 2], masks [l, h, w, 2] -> [l, h, w, 128]
    fn run(&self, ctx: &Ctx, x: &T, ff: &T, fb: &T, mask: &T) -> Result<T> {
        let t = x.n;
        let (h, w) = (x.h, x.w);
        let outs = [ctx.t(t, h, w, C)?, ctx.t(t, h, w, C)?];
        for (pass, backward) in [(0usize, true), (1, false)] {
            let order: Vec<usize> = if backward { (0..t).rev().collect() } else { (0..t).collect() };
            let (prop_f, check_f) = if backward { (ff, fb) } else { (fb, ff) };
            let mut prev = order[0];
            for (i, &idx) in order.iter().enumerate() {
                let cur = if backward { x.at(idx)? } else { outs[0].at(idx)? };
                let mc = mask.at(idx)?;
                let out = outs[pass].at(idx)?;
                let mark = ctx.arena.mark();
                let feat_prop = if i == 0 {
                    cur.copy_to(&out)?;
                    None
                } else {
                    let fi = if backward { idx } else { i - 1 };
                    let fl = prop_f.at(fi)?;
                    let fc = check_f.at(fi)?;
                    let prev_f = outs[pass].at(prev)?;
                    let valid = fbcheck(ctx, &fl, &fc)?;
                    let warped = warp(ctx, &prev_f, &fl, false)?;
                    let cond = cat(ctx, &[&cur, &warped, &fl, &valid, &mc])?;
                    Some(self.align[pass].run(ctx, &prev_f, &cond, Some(&fl))?)
                };
                let fp = match &feat_prop {
                    Some(f) => f,
                    None => &out,
                };
                let feat = cat(ctx, &[&cur, fp, &mc])?;
                let y = self.backbone[pass][0].run(ctx, &feat, Act::Leaky(0.2))?;
                let y = self.backbone[pass][1].run(ctx, &y, Act::None)?;
                let sum = ew(ctx, Ew::Add, fp, Some(&y), None)?;
                sum.copy_to(&out)?;
                ctx.arena.rewind(mark);
                prev = idx;
            }
        }
        let f = cat(ctx, &[&outs[0], &outs[1], mask])?;
        let y = self.fuse[0].run(ctx, &f, Act::Leaky(0.2))?;
        let y = self.fuse[1].run(ctx, &y, Act::None)?;
        ew(ctx, Ew::Add, &y, Some(x), None)
    }
}

/// One TemporalSparseTransformer block's weights
struct Block {
    ln1: (DevBuf, DevBuf),
    ln2: (DevBuf, DevBuf),
    q: Lin,
    k: Lin,
    v: Lin,
    proj: Lin,
    pool_w: DevBuf,
    pool_b: DevBuf,
    fc1: Lin,
    fc2: Lin,
}

impl Block {
    fn load(gpu: &Arc<Gpu>, wt: &Weights) -> Result<Block> {
        let a = wt.sub("attention");
        let ln = |n: &str| -> Result<(DevBuf, DevBuf)> {
            Ok((DevBuf::from_f32(gpu, &wt.f32(&format!("{n}.weight"))?)?, DevBuf::from_f32(gpu, &wt.f32(&format!("{n}.bias"))?)?))
        };
        Ok(Block {
            ln1: ln("norm1")?,
            ln2: ln("norm2")?,
            q: Lin::load(gpu, &a, "query")?,
            k: Lin::load(gpu, &a, "key")?,
            v: Lin::load(gpu, &a, "value")?,
            proj: Lin::load(gpu, &a, "proj")?,
            pool_w: DevBuf::from_f32(gpu, &a.f32("pool_layer.weight")?)?,
            pool_b: DevBuf::from_f32(gpu, &a.f32("pool_layer.bias")?)?,
            fc1: Lin::load(gpu, wt, "mlp.fc1.0")?,
            fc2: Lin::load(gpu, wt, "mlp.fc2.1")?,
        })
    }
}

/// What the generator made on the way (for the check)
#[derive(Default)]
pub struct Stages {
    pub enc: Vec<f32>,
    pub prop: Vec<f32>,
    pub ss: Vec<f32>,
    pub tb0: Vec<f32>,
    pub tb7: Vec<f32>,
    pub sc: Vec<f32>,
    pub dec: Vec<f32>,
}

pub struct Generator {
    enc: Vec<Conv>,
    feat_prop: FeatProp,
    ss: Lin,
    sc: Lin,
    sc_bias: Conv,
    blocks: Vec<Block>,
    dec: (Deconv, Conv, Deconv, Conv),
}

/// The encoder's groups at layers 10, 12, 14, 16 (model/propainter.py's Encoder.group)
const GROUPS: [usize; 4] = [2, 4, 8, 1];

impl Generator {
    pub fn load(gpu: &Arc<Gpu>, pth: &Pth) -> Result<Generator> {
        let wt = Weights::new(pth, "");
        let e = wt.sub("encoder.layers");
        let mut enc = vec![];
        for (i, s) in [(0usize, 2usize), (2, 1), (4, 2), (6, 1), (8, 1)] {
            enc.push(Conv::load(gpu, &e, &i.to_string(), Shape::stride(3, s))?);
        }
        for (j, gr) in GROUPS.iter().enumerate() {
            enc.push(Conv::load(gpu, &e, &(10 + 2 * j).to_string(), Shape { groups: *gr, ..Shape::same(3) })?);
        }
        // the soft split's embedding reads the unfolded patch as (c, ky, kx); the columns here are (ky, kx, c)
        let ssw = wt.f32("ss.embedding.weight")?;
        let taps = KS * KS;
        let mut ssr = vec![0f32; ssw.len()];
        for n in 0..HID {
            for c in 0..C {
                for t in 0..taps {
                    ssr[n * taps * C + t * C + c] = ssw[n * taps * C + c * taps + t];
                }
            }
        }
        let scw = wt.f32("sc.embedding.weight")?;
        let scb = wt.f32("sc.embedding.bias")?;
        let mut scr = vec![0f32; scw.len()];
        let mut scbr = vec![0f32; scb.len()];
        for c in 0..C {
            for t in 0..taps {
                let (to, from) = (t * C + c, c * taps + t);
                scr[to * HID..(to + 1) * HID].copy_from_slice(&scw[from * HID..(from + 1) * HID]);
                scbr[to] = scb[from];
            }
        }
        let d = wt.sub("decoder");
        let mut blocks = vec![];
        for i in 0..DEPTH {
            blocks.push(Block::load(gpu, &wt.sub(&format!("transformers.transformer.{i}")))?);
        }
        Ok(Generator {
            enc,
            feat_prop: FeatProp::load(gpu, &wt.sub("feat_prop_module"))?,
            ss: Lin::from(gpu, &ssr, Some(&wt.f32("ss.embedding.bias")?), HID, taps * C)?,
            sc: Lin::from(gpu, &scr, Some(&scbr), taps * C, HID)?,
            sc_bias: Conv::load(gpu, &wt, "sc.bias_conv", Shape::same(3))?,
            blocks,
            dec: (Deconv::load(gpu, &d, "0")?, Conv::load(gpu, &d, "2", Shape::same(3))?, Deconv::load(gpu, &d, "4")?, Conv::load(gpu, &d, "6", Shape::same(3))?),
        })
    }

    fn encode(&self, ctx: &Ctx, x: &T) -> Result<T> {
        let k = ffi::api()?;
        let mut out = x.shaped(x.n, x.h, x.w, x.c)?;
        for l in &self.enc[..4] {
            out = l.run(ctx, &out, Act::Leaky(0.2))?;
        }
        let x0 = out;
        out = self.enc[4].run(ctx, &x0, Act::Leaky(0.2))?;
        for (j, gr) in GROUPS.iter().enumerate() {
            let (a, b) = (x0.c / gr, out.c / gr);
            let inp = ctx.t(x0.n, x0.h, x0.w, (a + b) * gr)?;
            for gi in 0..*gr {
                let base = gi * (a + b);
                // SAFETY: the tensors hold px rows of their channels.
                check(unsafe { (k.copy_ch)(g(&ctx.gpu), inp.p(), inp.c as i64, base as i64, x0.p(), x0.c as i64, (gi * a) as i64, a as i64, x0.px() as i64) },
                      "encoder group")?;
                check(unsafe { (k.copy_ch)(g(&ctx.gpu), inp.p(), inp.c as i64, (base + a) as i64, out.p(), out.c as i64, (gi * b) as i64, b as i64,
                                           out.px() as i64) }, "encoder group")?;
            }
            out = self.enc[5 + j].run(ctx, &inp, Act::Leaky(0.2))?;
        }
        Ok(out)
    }

    /// One block over the tokens x [t, fh, fw, 512] in place (folding back to `fold`, the features' size); `wins` the
    /// windows holding masked tokens, `tsel` the frames their keys come from
    #[allow(clippy::too_many_arguments)]
    fn block(&self, ctx: &Ctx, b: &Block, x: &T, fold: (usize, usize), wins: &[usize], tsel: &DevBuf, nt: usize) -> Result<()> {
        let k = ffi::api()?;
        let (t, fh, fw) = (x.n, x.h, x.w);
        let (wh, ww) = WIN;
        let nh = fh.div_ceil(wh) * wh;
        let nw = fw.div_ceil(ww) * ww;
        let mark = ctx.arena.mark();
        let prof = std::env::var("NC_PROPAINTER_PROFILE").as_deref() == Ok("2");
        let mut tm = std::time::Instant::now();
        let mut lap = |what: &str| -> Result<()> {
            if prof {
                ctx.wait()?;
                eprintln!("    block {what}: {:.3} s", tm.elapsed().as_secs_f64());
                tm = std::time::Instant::now();
            }
            Ok(())
        };
        let y = ctx.t(t, fh, fw, HID)?;
        ctx.nsd.layer_norm(x.p().cast(), Dt::F32, x.px(), HID, b.ln1.0.ptr(), b.ln1.1.ptr(), 1e-5, y.p().cast(), Dt::F32)?;
        let yp = ctx.t(t, nh, nw, HID)?;
        // SAFETY: the sizes as named.
        check(unsafe { (k.pad)(g(&ctx.gpu), y.p(), t as i64, fh as i64, fw as i64, nh as i64, nw as i64, HID as i64, 0, yp.p()) }, "pad")?;
        let q = b.q.run(ctx, &yp)?;
        let kk = b.k.run(ctx, &yp)?;
        let v = b.v.run(ctx, &yp)?;
        let (ph, pw) = (nh / POOL, nw / POOL);
        let pool = ctx.t(t, ph, pw, HID)?;
        check(unsafe { (k.dwpool)(g(&ctx.gpu), yp.p(), t as i64, nh as i64, nw as i64, HID as i64, POOL as i64, b.pool_w.ptr().cast(), b.pool_b.ptr().cast(),
                                  pool.p()) }, "pool")?;
        let pk = b.k.run(ctx, &pool)?;
        let pv = b.v.run(ctx, &pool)?;
        let qw = ctx.t(t, nh, nw, HID)?;
        let kw = ctx.t(t, nh, nw, HID)?;
        let vw = ctx.t(t, nh, nw, HID)?;
        for (src, dst) in [(&q, &qw), (&kk, &kw), (&v, &vw)] {
            check(unsafe { (k.windows)(g(&ctx.gpu), src.p(), t as i64, nh as i64, nw as i64, wh as i64, ww as i64, HID as i64, 0, dst.p()) }, "windows")?;
        }
        lap("qkv + pool + windows")?;
        let nwin = (nh / wh) * (nw / ww);
        let per = wh * ww;
        // every window within its own frames first; the masked ones then over their keys
        let ow = ctx.t(t, nh, nw, HID)?;
        // SAFETY: the windows' rows as named.
        check(unsafe { (k.win_attn)(g(&ctx.gpu), qw.p(), kw.p(), vw.p(), (nwin * t) as i64, per as i64, HEADS as i64, (HID / HEADS) as i64, HID as i64, ow.p()) },
              "window attention")?;
        lap("window attention (all)")?;
        let p = ph * pw;
        let r = 4 * (wh * ww - (wh - EXPAND.0) * (ww - EXPAND.1));
        let nk = nt * (per + r + p);
        if !wins.is_empty() {
            let keys = ctx.arena.f32(nk * HID)?;
            let vals = ctx.arena.f32(nk * HID)?;
            // half precision for the long ones (FlashAttention-2's kernel, nsd's): the queries, keys and values as
            // IEEE half, the output back to float32; float32 attention_qk when the context is float32
            let half = ctx.half;
            let (kh, vh, qh, oh) = if half {
                (Some(ctx.arena.bytes(nk * HID * 2)?), Some(ctx.arena.bytes(nk * HID * 2)?), Some(ctx.arena.bytes(t * per * HID * 2)?),
                 Some(ctx.arena.bytes(t * per * HID * 2)?))
            } else {
                (None, None, None, None)
            };
            for &wi in wins {
                for (src, pl, dst) in [(&kk, &pk, &keys), (&v, &pv, &vals)] {
                    check(unsafe { (k.window_keys)(g(&ctx.gpu), src.p(), pl.p(), t as i64, nh as i64, nw as i64, wh as i64, ww as i64, EXPAND.0 as i64,
                                                   EXPAND.1 as i64, p as i64, HID as i64, wi as i64, tsel.ptr().cast(), nt as i64, dst.ptr().cast()) },
                          "window keys")?;
                }
                let qo = wi * t * per * HID;
                if let (Some(kh), Some(vh), Some(qh), Some(oh)) = (&kh, &vh, &qh, &oh) {
                    // SAFETY: the buffers hold the counts named.
                    check(unsafe { (k.to_half)(g(&ctx.gpu), keys.ptr().cast(), (nk * HID) as i64, kh.ptr()) }, "to half")?;
                    check(unsafe { (k.to_half)(g(&ctx.gpu), vals.ptr().cast(), (nk * HID) as i64, vh.ptr()) }, "to half")?;
                    check(unsafe { (k.to_half)(g(&ctx.gpu), qw.p().add(qo), (t * per * HID) as i64, qh.ptr()) }, "to half")?;
                    ctx.nsd.flash_attention(qh.ptr(), t * per, HID, kh.ptr(), vh.ptr(), nk, HID, HEADS, HEADS, oh.ptr())?;
                    check(unsafe { (k.to_float)(g(&ctx.gpu), oh.ptr(), (t * per * HID) as i64, ow.p().add(qo)) }, "to float")?;
                } else {
                    // SAFETY: window wi's rows of qw and ow are t x per rows of HID.
                    ctx.nsd.attention_qk(unsafe { qw.p().add(qo) }.cast(), t * per, HID, keys.ptr(), vals.ptr(), nk, HID, Dt::F32, HEADS, HID / HEADS,
                                         unsafe { ow.p().add(qo) }.cast(), Dt::F32)?;
                }
            }
        }
        lap(&format!("masked attention ({} windows, {nk} keys)", wins.len()))?;
        let on = ctx.t(t, nh, nw, HID)?;
        check(unsafe { (k.windows)(g(&ctx.gpu), ow.p(), t as i64, nh as i64, nw as i64, wh as i64, ww as i64, HID as i64, 1, on.p()) }, "windows back")?;
        let oc = ctx.t(t, fh, fw, HID)?;
        check(unsafe { (k.pad)(g(&ctx.gpu), on.p(), t as i64, fh as i64, fw as i64, nh as i64, nw as i64, HID as i64, 1, oc.p()) }, "unpad")?;
        let att = b.proj.run(ctx, &oc)?;
        crate::net::ew_into(ctx, Ew::Add, x, Some(&att), None, x)?;
        lap("back + proj")?;
        // the fusion feed-forward
        let y2 = ctx.t(t, fh, fw, HID)?;
        ctx.nsd.layer_norm(x.p().cast(), Dt::F32, x.px(), HID, b.ln2.0.ptr(), b.ln2.1.ptr(), 1e-5, y2.p().cast(), Dt::F32)?;
        let h1 = b.fc1.run(ctx, &y2)?;
        let h2 = ctx.t(t, fh, fw, FFN)?;
        let (hh, wwf) = fold;
        check(unsafe { (k.fold_unfold)(g(&ctx.gpu), h1.p(), t as i64, fh as i64, fw as i64, KS as i64, KS as i64, STRIDE as i64, PAD as i64, hh as i64, wwf as i64,
                                       (FFN / (KS * KS)) as i64, h2.p()) }, "fold / unfold")?;
        ctx.nsd.gelu(h2.p().cast(), Dt::F32, h2.len(), false)?;
        let m = b.fc2.run(ctx, &h2)?;
        crate::net::ew_into(ctx, Ew::Add, x, Some(&m), None, x)?;
        lap("feed-forward")?;
        ctx.wait()?;
        ctx.arena.rewind(mark);
        Ok(())
    }

    /// The encoder's features [t, H/4, W/4, 128] of frames [t, H, W, 3] (the updated ones) and their masks_in and
    /// masks_updated [t, H, W, 1]: frame by frame (a frame's features are the same in every window it is in, so the
    /// stream makes them once: pipeline.rs)
    pub fn encode_frames(&self, ctx: &Ctx, frames: &T, masks_in: &T, masks_upd: &T) -> Result<T> {
        let inp = cat(ctx, &[frames, masks_in, masks_upd])?;
        self.encode(ctx, &inp)
    }

    /// The local frames' inpainted pixels [l, H, W, 3] in [-1, 1] (after tanh) of a window: the frames' encoder
    /// features `enc` [t, H/4, W/4, 128] (encode_frames), masks_in and masks_updated [t, H, W, 1], the local frames'
    /// completed flows ff, fb [l - 1, H, W, 2], `l` local frames first, then the references
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, ctx: &Ctx, enc: &T, masks_in: &T, masks_upd: &T, ff: &T, fb: &T, l: usize, mut stages: Option<&mut Stages>) -> Result<T> {
        let t = masks_in.n;
        let (hh, ww) = (masks_in.h, masks_in.w);
        let (h, w) = (hh / 4, ww / 4);
        let mark = ctx.arena.mark();
        let prof = std::env::var("NC_PROPAINTER_PROFILE").as_deref() == Ok("2");
        let mut tm = std::time::Instant::now();
        let mut lap = |what: &str| -> Result<()> {
            if prof {
                ctx.wait()?;
                eprintln!("  window {what}: {:.3} s", tm.elapsed().as_secs_f64());
                tm = std::time::Instant::now();
            }
            Ok(())
        };

        let dsf = ew(ctx, Ew::Scale(0.25), &resize(ctx, ff, h, w, false, false)?, None, None)?;
        let dsb = ew(ctx, Ew::Scale(0.25), &resize(ctx, fb, h, w, false, false)?, None, None)?;
        let dmi = resize(ctx, &masks_in.frames(0, l)?, h, w, true, false)?;
        let dmu = resize(ctx, &masks_upd.frames(0, l)?, h, w, true, false)?;
        let mpool = maxpool(ctx, &dmi, (KS, KS), (STRIDE, STRIDE), (PAD, PAD))?;
        let pmask = cat(ctx, &[&dmi, &dmu])?;
        let local = self.feat_prop.run(ctx, &enc.frames(0, l)?, &dsf, &dsb, &pmask)?;
        lap("propagation")?;
        let encf = ctx.t(t, h, w, C)?;
        local.copy_to(&encf.frames(0, l)?)?;
        if t > l {
            enc.frames(l, t - l)?.copy_to(&encf.frames(l, t - l)?)?;
        }
        if let Some(s) = stages.as_deref_mut() {
            ctx.wait()?;
            s.enc = enc.to_host()?;
            s.prop = local.to_host()?;
        }
        // the soft split
        let k = ffi::api()?;
        let fh = (h + 2 * PAD - KS) / STRIDE + 1;
        let fw = (w + 2 * PAD - KS) / STRIDE + 1;
        let kk = KS * KS * C;
        let col = ctx.t(t, fh, fw, kk)?;
        check(unsafe { (k.im2col)(g(&ctx.gpu), encf.p(), t as i64, h as i64, w as i64, C as i64, 0, C as i64, KS as i64, KS as i64, STRIDE as i64, STRIDE as i64,
                                  PAD as i64, PAD as i64, 1, 1, 0, fh as i64, fw as i64, 0, (t * fh * fw) as i64, 0, col.p().cast()) }, "soft split")?;
        let tok = self.ss.run(ctx, &col)?;
        if let Some(s) = stages.as_deref_mut() {
            ctx.wait()?;
            s.ss = tok.to_host()?;
        }
        // the windows with masked tokens: those whose pooled mask is set in any local frame
        ctx.wait()?;
        let mp = mpool.to_host()?;
        let (wh, wwn) = WIN;
        let nh = fh.div_ceil(wh) * wh;
        let nw = fw.div_ceil(wwn) * wwn;
        let (a, bw) = (nh / wh, nw / wwn);
        let mut wins = vec![];
        for wi in 0..a * bw {
            let (wy, wx) = (wi / bw, wi % bw);
            let mut s = 0f32;
            for f in 0..l {
                let mut m = f32::NEG_INFINITY;
                for py in 0..wh {
                    for px in 0..wwn {
                        let (y, xx) = (wy * wh + py, wx * wwn + px);
                        let v = if y < fh && xx < fw { mp[(f * fh + y) * fw + xx] } else { 0.0 };
                        m = m.max(v);
                    }
                }
                s += m;
            }
            if s != 0.0 {
                wins.push(wi);
            }
        }
        let sels: Vec<Vec<i32>> = (0..2).map(|i| (i..t).step_by(2).map(|v| v as i32).collect()).collect();
        let selbufs: Vec<DevBuf> = sels.iter().map(|s| {
            let b = DevBuf::new(&ctx.gpu, s.len().max(1) * 4)?;
            // SAFETY: plain ints as bytes
            b.write(0, unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 4) })?;
            Ok(b)
        }).collect::<Result<_>>()?;
        lap(&format!("split ({} of {} windows masked)", wins.len(), a * bw))?;
        for (i, b) in self.blocks.iter().enumerate() {
            self.block(ctx, b, &tok, (h, w), &wins, &selbufs[i % 2], sels[i % 2].len())?;
            if let Some(s) = stages.as_deref_mut() {
                if i == 0 {
                    s.tb0 = tok.to_host()?;
                }
                if i == DEPTH - 1 {
                    s.tb7 = tok.to_host()?;
                }
            }
        }
        lap("8 transformer blocks")?;
        // the soft composition
        let pat = self.sc.run(ctx, &tok)?;
        let folded = ctx.t(t, h, w, C)?;
        check(unsafe { (k.fold)(g(&ctx.gpu), pat.p(), t as i64, fh as i64, fw as i64, KS as i64, KS as i64, STRIDE as i64, PAD as i64, h as i64, w as i64, C as i64,
                                folded.p()) }, "soft composition")?;
        let sc = self.sc_bias.run(ctx, &folded, Act::None)?;
        if let Some(s) = stages.as_deref_mut() {
            ctx.wait()?;
            s.sc = sc.to_host()?;
        }
        let feat = ew(ctx, Ew::Add, &encf.frames(0, l)?, Some(&sc.frames(0, l)?), None)?;
        drop((encf, sc));
        // the decoder is 2-D, frame by frame: two frames at a time (its last upsampled layer, 64 channels at the full
        // size, is 2.3 GB over 11 frames at 1024 x 800)
        let out = ctx.own(l, hh, ww, 3)?;
        let mut f0 = 0;
        while f0 < l {
            let k = 2.min(l - f0);
            let d = self.dec.0.run(ctx, &feat.frames(f0, k)?, Act::Leaky(0.2))?;
            let d = self.dec.1.run(ctx, &d, Act::Leaky(0.2))?;
            let d = self.dec.2.run(ctx, &d, Act::Leaky(0.2))?;
            self.dec.3.run_into(ctx, &d, 0, d.c, &out.frames(f0, k)?, Act::None)?;
            f0 += k;
        }
        lap("composition + decoder")?;
        if let Some(s) = stages.as_deref_mut() {
            ctx.wait()?;
            s.dec = out.to_host()?;
        }
        act(ctx, &out, Act::Tanh)?;
        ctx.wait()?;
        ctx.arena.rewind(mark);
        if out.n != l {
            return Err(Error("the generator made the wrong number of frames".into()));
        }
        Ok(out)
    }
}
