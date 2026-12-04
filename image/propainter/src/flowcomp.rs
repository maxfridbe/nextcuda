//! ProPainter's recurrent flow completion network (model/recurrent_flow_completion.py): the flow inside the masks
//! filled in from the flow around them, over a run of frames.
//!
//! ```text
//!   [flow * (1 - mask), mask] -> conv (1, 5, 5) stride 2, replicate padding, leaky 0.2           [t, H/2, W/2, 32]
//!   encoder1: P3D blocks (a (1, 3, 3) conv, leaky, a (3, 1, 1) conv along time, dilation 2) -> 64 at H/4
//!   encoder2: -> 128 at H/8; three dilated (1, 3, 3) convs (3, 2, 1)
//!   second-order deformable propagation, backward then forward (each frame's feature from the two before it,
//!     aligned by a modulated deformable conv whose offsets the features predict)
//!   decoders: conv, bilinear x2 + conv (plus encoder1's features at H/4), down to the flow [t, H, W, 2]
//! ```
//!
//! `DAlign` (the deformable alignment) is ProPainter's too: the generator's feature propagation uses it with the
//! flow added to its offsets.

use std::sync::Arc;

use nextcuda_core::{Gpu, Result};
use nextcuda_gguf::pth::Pth;

use crate::ffi::{self, check, g};
use crate::net::{cat, ew, offsets, resize, Act, Conv, Ctx, Deform, Ew, Shape, Weights, T};

/// A deformable alignment: conv_offset (four 3 x 3 convs) -> offsets and a mask -> deform_conv2d
pub struct DAlign {
    offs: [Conv; 4],
    dcn: Deform,
    groups: usize,
    mag: f32,
}

impl DAlign {
    pub fn load(gpu: &Arc<Gpu>, wt: &Weights, groups: usize, mag: f32) -> Result<DAlign> {
        let o = wt.sub("conv_offset");
        let c = |n: &str| Conv::load(gpu, &o, n, Shape::same(3));
        Ok(DAlign { offs: [c("0")?, c("2")?, c("4")?, c("6")?], dcn: Deform::load(gpu, wt, groups)?, groups, mag })
    }

    /// The aligned feature of x [1, h, w, ci] given the condition cond (and the flow [1, h, w, 2], added to the offsets)
    pub fn run(&self, ctx: &Ctx, x: &T, cond: &T, flow: Option<&T>) -> Result<T> {
        let mut o = self.offs[0].run(ctx, cond, Act::Leaky(0.1))?;
        o = self.offs[1].run(ctx, &o, Act::Leaky(0.1))?;
        o = self.offs[2].run(ctx, &o, Act::Leaky(0.1))?;
        o = self.offs[3].run(ctx, &o, Act::None)?;
        let (off, mask) = offsets(ctx, &o, self.groups, self.mag, flow)?;
        self.dcn.run(ctx, x, &off, &mask)
    }
}

/// A (3, 1, 1) convolution along time, dilation 2, padding 2 (P3DBlock's conv2)
struct TConv {
    lin: crate::net::Lin,
    ci: usize,
    co: usize,
}

impl TConv {
    fn load(gpu: &Arc<Gpu>, wt: &Weights, name: &str) -> Result<TConv> {
        let t = wt.pth.need(&format!("{}{name}.weight", wt.prefix)).map_err(|e| nextcuda_core::Error(e.0))?;
        let (co, ci) = (t.shape[0], t.shape[1]);
        let w = crate::net::taps_last(&wt.f32(&format!("{name}.weight"))?, co, ci, 3);
        Ok(TConv { lin: crate::net::Lin::from(gpu, &w, Some(&wt.f32(&format!("{name}.bias"))?), co, 3 * ci)?, ci, co })
    }

    fn run(&self, ctx: &Ctx, x: &T) -> Result<T> {
        let k = ffi::api()?;
        let p = x.h * x.w;
        let out = ctx.t(x.n, x.h, x.w, self.co)?;
        let mark = ctx.arena.mark();
        let col = ctx.arena.f32(p * 3 * self.ci)?;
        for t in 0..x.n {
            // SAFETY: x holds n x p x ci floats, col p x 3 ci.
            check(unsafe { (k.tcols)(g(&ctx.gpu), x.p(), x.n as i64, p as i64, self.ci as i64, t as i64, 2, col.ptr().cast()) }, "temporal columns")?;
            self.lin.apply(ctx, col.ptr().cast(), p, unsafe { out.p().add(t * p * self.co) })?;
        }
        ctx.arena.rewind(mark);
        Ok(out)
    }
}

/// P3DBlock (no residual): a (1, k, k) conv + leaky 0.2, then the temporal conv
struct P3d {
    c1: Conv,
    c2: TConv,
}

impl P3d {
    fn load(gpu: &Arc<Gpu>, wt: &Weights, stride: usize) -> Result<P3d> {
        Ok(P3d { c1: Conv::load(gpu, wt, "conv1.0", Shape::stride(3, stride))?, c2: TConv::load(gpu, wt, "conv2.0")? })
    }
    fn run(&self, ctx: &Ctx, x: &T) -> Result<T> {
        let y = self.c1.run(ctx, x, Act::Leaky(0.2))?;
        self.c2.run(ctx, &y)
    }
}

/// deconv: bilinear x2 (align_corners) then a 3 x 3 conv
pub struct Deconv(pub Conv);

impl Deconv {
    pub fn load(gpu: &Arc<Gpu>, wt: &Weights, name: &str) -> Result<Deconv> {
        Ok(Deconv(Conv::load(gpu, wt, &format!("{name}.conv"), Shape::same(3))?))
    }
    pub fn run(&self, ctx: &Ctx, x: &T, a: Act) -> Result<T> {
        let up = resize(ctx, x, 2 * x.h, 2 * x.w, false, true)?;
        self.0.run(ctx, &up, a)
    }
}

/// The second-order bidirectional propagation
struct Prop2 {
    align: [DAlign; 2],
    backbone: [[Conv; 2]; 2],
    fusion: Conv,
}

impl Prop2 {
    fn load(gpu: &Arc<Gpu>, wt: &Weights) -> Result<Prop2> {
        let al = |m: &str| DAlign::load(gpu, &wt.sub(&format!("deform_align.{m}")), 16, 5.0);
        let bb = |m: &str| -> Result<[Conv; 2]> {
            let b = wt.sub(&format!("backbone.{m}"));
            Ok([Conv::load(gpu, &b, "0", Shape::same(3))?, Conv::load(gpu, &b, "2", Shape::same(3))?])
        };
        Ok(Prop2 { align: [al("backward_")?, al("forward_")?], backbone: [bb("backward_")?, bb("forward_")?],
                   fusion: Conv::load(gpu, wt, "fusion", Shape::pad((0, 0)))? })
    }

    /// x [t, h, w, c] -> [t, h, w, c]
    fn run(&self, ctx: &Ctx, x: &T) -> Result<T> {
        let t = x.n;
        let c = x.c;
        let zeros = ctx.zeros(1, x.h, x.w, c)?;
        // the backward pass's features, by frame index (kept for the forward pass), then the forward pass's
        let mut back: Vec<Option<T>> = (0..t).map(|_| None).collect();
        let mut fwd: Vec<Option<T>> = (0..t).map(|_| None).collect();
        for (m, dir) in [(0usize, true), (1, false)] {
            let order: Vec<usize> = if dir { (0..t).rev().collect() } else { (0..t).collect() };
            let mut done: Vec<usize> = vec![];
            let mut feat_prop = ctx.zeros(1, x.h, x.w, c)?;
            for (i, &idx) in order.iter().enumerate() {
                let cur = x.at(idx)?;
                if i > 0 {
                    let n2 = if i > 1 { if dir { back[done[i - 2]].as_ref().unwrap() } else { fwd[done[i - 2]].as_ref().unwrap() } } else { &zeros };
                    let cond = cat(ctx, &[&feat_prop, &cur, n2])?;
                    let two = cat(ctx, &[&feat_prop, n2])?;
                    feat_prop = self.align[m].run(ctx, &two, &cond, None)?;
                }
                let feat = if dir { cat(ctx, &[&cur, &feat_prop])? } else { cat(ctx, &[&cur, back[idx].as_ref().unwrap(), &feat_prop])? };
                let y = self.backbone[m][0].run(ctx, &feat, Act::Leaky(0.1))?;
                let y = self.backbone[m][1].run(ctx, &y, Act::None)?;
                feat_prop = ew(ctx, Ew::Add, &feat_prop, Some(&y), None)?;
                let keep = ctx.t(1, x.h, x.w, c)?;
                feat_prop.copy_to(&keep)?;
                if dir { back[idx] = Some(keep) } else { fwd[idx] = Some(keep) }
                done.push(idx);
            }
        }
        let out = ctx.t(t, x.h, x.w, c)?;
        for i in 0..t {
            let f = cat(ctx, &[back[i].as_ref().unwrap(), fwd[i].as_ref().unwrap()])?;
            let o = out.at(i)?;
            self.fusion.run_into(ctx, &f, 0, f.c, &o, Act::None)?;
        }
        ew(ctx, Ew::Add, &out, Some(x), None)
    }
}

pub struct FlowComp {
    down: Conv,
    enc1: [P3d; 2],
    enc2: [P3d; 2],
    mid: [Conv; 3],
    prop: Prop2,
    dec2: (Conv, Deconv),
    dec1: (Conv, Deconv),
    up: (Conv, Deconv),
}

/// What the network made on the way (for the check)
pub struct Stages {
    pub x: Vec<f32>,
    pub e1: Vec<f32>,
    pub e2: Vec<f32>,
    pub mid: Vec<f32>,
    pub prop: Vec<f32>,
}

impl FlowComp {
    pub fn load(gpu: &Arc<Gpu>, pth: &Pth) -> Result<FlowComp> {
        let wt = Weights::new(pth, "");
        let d3 = |n: &str, d: usize| Conv::load(gpu, &wt, n, Shape { p: (d, d), d: (d, d), ..Shape::same(3) });
        Ok(FlowComp {
            down: Conv::load(gpu, &wt, "downsample.0", Shape { replicate: true, ..Shape::stride(5, 2) })?,
            enc1: [P3d::load(gpu, &wt.sub("encoder1.0"), 1)?, P3d::load(gpu, &wt.sub("encoder1.2"), 2)?],
            enc2: [P3d::load(gpu, &wt.sub("encoder2.0"), 1)?, P3d::load(gpu, &wt.sub("encoder2.2"), 2)?],
            mid: [d3("mid_dilation.0", 3)?, d3("mid_dilation.2", 2)?, d3("mid_dilation.4", 1)?],
            prop: Prop2::load(gpu, &wt.sub("feat_prop_module"))?,
            dec2: (Conv::load(gpu, &wt, "decoder2.0", Shape::same(3))?, Deconv::load(gpu, &wt, "decoder2.2")?),
            dec1: (Conv::load(gpu, &wt, "decoder1.0", Shape::same(3))?, Deconv::load(gpu, &wt, "decoder1.2")?),
            up: (Conv::load(gpu, &wt, "upsample.0", Shape::same(3))?, Deconv::load(gpu, &wt, "upsample.2")?),
        })
    }

    /// The completed flow [t, H, W, 2] (a tensor of its own) of masked flows [t, H, W, 2] (already times 1 - mask) and
    /// their masks [t, H, W, 1]
    pub fn run(&self, ctx: &Ctx, flows: T, masks: T, stages: Option<&mut Stages>) -> Result<T> {
        let mark = ctx.arena.mark();
        let (n, hh, ww) = (flows.n, flows.h, flows.w);
        // each large tensor dropped at its last use: at 1024 x 800 a sub-video's first layers are 2.4 GB each
        let inp = cat(ctx, &[&flows, &masks])?;
        drop((flows, masks));
        let x = self.down.run(ctx, &inp, Act::Leaky(0.2))?;
        drop(inp);
        let x_host = if stages.is_some() { ctx.wait()?; Some(x.to_host()?) } else { None };
        let y = self.enc1[0].c1.run(ctx, &x, Act::Leaky(0.2))?;
        drop(x);
        let mut e1 = self.enc1[0].c2.run(ctx, &y)?;
        drop(y);
        crate::net::act(ctx, &e1, Act::Leaky(0.2))?;
        e1 = self.enc1[1].run(ctx, &e1)?;
        crate::net::act(ctx, &e1, Act::Leaky(0.2))?;
        let mut e2 = self.enc2[0].run(ctx, &e1)?;
        crate::net::act(ctx, &e2, Act::Leaky(0.2))?;
        e2 = self.enc2[1].run(ctx, &e2)?;
        crate::net::act(ctx, &e2, Act::Leaky(0.2))?;
        let mut mid = self.mid[0].run(ctx, &e2, Act::Leaky(0.2))?;
        mid = self.mid[1].run(ctx, &mid, Act::Leaky(0.2))?;
        mid = self.mid[2].run(ctx, &mid, Act::Leaky(0.2))?;
        let prop = self.prop.run(ctx, &mid)?;
        if let Some(s) = stages {
            ctx.wait()?;
            *s = Stages { x: x_host.unwrap_or_default(), e1: e1.to_host()?, e2: e2.to_host()?, mid: mid.to_host()?, prop: prop.to_host()? };
        }
        drop(e2);
        drop(mid);
        // the decoders are 2-D, frame by frame: run over a few frames at a time (their upsampled layers at H/2 are
        // the stage's largest: 4.5 GB over 85 frames at 1024 x 800)
        let out = ctx.own(n, hh, ww, 2)?;
        let step = 8;
        let mut f0 = 0;
        while f0 < n {
            let k = step.min(n - f0);
            let d2 = self.dec2.0.run(ctx, &prop.frames(f0, k)?, Act::Leaky(0.2))?;
            let d2 = self.dec2.1.run(ctx, &d2, Act::Leaky(0.2))?;
            let d2 = ew(ctx, Ew::Add, &d2, Some(&e1.frames(f0, k)?), None)?;
            let d1 = self.dec1.0.run(ctx, &d2, Act::Leaky(0.2))?;
            let d1 = self.dec1.1.run(ctx, &d1, Act::Leaky(0.2))?;
            let f = self.up.0.run(ctx, &d1, Act::Leaky(0.2))?;
            let up = resize(ctx, &f, 2 * f.h, 2 * f.w, false, true)?;
            self.up.1 .0.run_into(ctx, &up, 0, up.c, &out.frames(f0, k)?, Act::None)?;
            f0 += k;
        }
        drop(e1);
        ctx.wait()?;
        ctx.arena.rewind(mark);
        Ok(out)
    }
}
