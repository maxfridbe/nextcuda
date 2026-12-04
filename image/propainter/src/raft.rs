//! RAFT (Teed and Deng; the "things" checkpoint ProPainter ships, raft-things.pth): optical flow between two frames,
//! float32 as ProPainter runs it.
//!
//! ```text
//!   feature encoder (instance norm) on each frame -> fmap [H/8, W/8, 256]
//!   context encoder (batch norm, folded into its convolutions at load) on the first -> net = tanh(..128), inp = relu(128..)
//!   correlation of every pixel pair / 16 -> a pyramid of 4 levels (2 x 2 average pooling over the second frame)
//!   iterations: a 9 x 9 window of each level at the current match (324 values) + the flow -> the motion encoder,
//!     the separable ConvGRU (1 x 5 then 5 x 1), the flow head's update
//!   the last iteration's flow at 1/8, convex-upsampled by the mask head's weights -> [H, W, 2]
//! ```
//!
//! A frame's encodings are made once and serve both of its pairs and both directions (`Frame`); RAFT's instance norm
//! is per image, so this is the arithmetic of encoding the pair together. The mask head runs only at the last
//! iteration: its output is used for the final upsampling only.

use std::sync::Arc;

use nextcuda_core::{Gpu, Result};
use nextcuda_gguf::pth::Pth;

use crate::ffi::{self, check, g};
use crate::net::{act, cat, ew, slice, Act, Conv, Ctx, Ew, Lin, Shape, Weights, T};

const LEVELS: usize = 4;
const RADIUS: usize = 4;

/// A convolution followed by a batch norm (eval: its running statistics), folded into one
fn conv_bn(gpu: &Arc<Gpu>, wt: &Weights, conv: &str, bn: &str, sh: Shape) -> Result<Conv> {
    let mut c = Conv::load(gpu, wt, conv, sh)?;
    let gam = wt.f32(&format!("{bn}.weight"))?;
    let bet = wt.f32(&format!("{bn}.bias"))?;
    let mean = wt.f32(&format!("{bn}.running_mean"))?;
    let var = wt.f32(&format!("{bn}.running_var"))?;
    let w = c.lin.w.to_f32()?;
    let b = match &c.lin.b {
        Some(b) => b.to_f32()?,
        None => vec![0.0; c.co],
    };
    let k = w.len() / c.co;
    let mut w2 = vec![0f32; w.len()];
    let mut b2 = vec![0f32; c.co];
    for o in 0..c.co {
        let s = gam[o] as f64 / (var[o] as f64 + 1e-5).sqrt();
        for j in 0..k {
            w2[o * k + j] = (w[o * k + j] as f64 * s) as f32;
        }
        b2[o] = ((b[o] as f64 - mean[o] as f64) * s + bet[o] as f64) as f32;
    }
    c.lin = Lin::from(gpu, &w2, Some(&b2), c.co, k)?;
    Ok(c)
}

enum Norm {
    Instance,
    Batch,
}

/// RAFT's ResidualBlock
struct Res {
    c1: Conv,
    c2: Conv,
    down: Option<Conv>,
    inst: bool,
}

impl Res {
    fn load(gpu: &Arc<Gpu>, wt: &Weights, stride: usize, norm: &Norm) -> Result<Res> {
        let inst = matches!(norm, Norm::Instance);
        let mk = |conv: &str, bn: &str, sh: Shape| if inst { Conv::load(gpu, wt, conv, sh) } else { conv_bn(gpu, wt, conv, bn, sh) };
        let c1 = mk("conv1", "norm1", Shape::stride(3, stride))?;
        let c2 = mk("conv2", "norm2", Shape::same(3))?;
        let down = if stride > 1 { Some(mk("downsample.0", "downsample.1", Shape { p: (0, 0), ..Shape::stride(1, stride) })?) } else { None };
        Ok(Res { c1, c2, down, inst })
    }

    fn run(&self, ctx: &Ctx, x: &T) -> Result<T> {
        let y = if self.inst {
            let y = self.c1.run(ctx, x, Act::None)?;
            inorm(ctx, &y, true)?;
            let y = self.c2.run(ctx, &y, Act::None)?;
            inorm(ctx, &y, true)?;
            y
        } else {
            let y = self.c1.run(ctx, x, Act::Relu)?;
            self.c2.run(ctx, &y, Act::Relu)?
        };
        let sc = match &self.down {
            Some(d) => {
                let s = d.run(ctx, x, Act::None)?;
                if self.inst {
                    inorm(ctx, &s, false)?;
                }
                s
            }
            None => T { buf: x.buf.view(0, x.len() * 4)?, n: x.n, h: x.h, w: x.w, c: x.c },
        };
        let out = ew(ctx, Ew::Add, &sc, Some(&y), None)?;
        act(ctx, &out, Act::Relu)?;
        Ok(out)
    }
}

fn inorm(ctx: &Ctx, x: &T, relu: bool) -> Result<()> {
    let k = ffi::api()?;
    // SAFETY: x holds n x hw x c floats.
    check(unsafe { (k.instnorm)(g(&ctx.gpu), x.p(), x.n as i64, (x.h * x.w) as i64, x.c as i64, 1e-5, relu as i32) }, "instance norm")
}

/// RAFT's BasicEncoder
struct Enc {
    conv1: Conv,
    layers: Vec<Res>,
    conv2: Conv,
    inst: bool,
}

impl Enc {
    fn load(gpu: &Arc<Gpu>, wt: &Weights, norm: Norm) -> Result<Enc> {
        let inst = matches!(norm, Norm::Instance);
        let conv1 = if inst { Conv::load(gpu, wt, "conv1", Shape::stride(7, 2))? } else { conv_bn(gpu, wt, "conv1", "norm1", Shape::stride(7, 2))? };
        let mut layers = vec![];
        for (l, s) in [(1, 1), (2, 2), (3, 2)] {
            layers.push(Res::load(gpu, &wt.sub(&format!("layer{l}.0")), s, &norm)?);
            layers.push(Res::load(gpu, &wt.sub(&format!("layer{l}.1")), 1, &norm)?);
        }
        let conv2 = Conv::load(gpu, wt, "conv2", Shape { p: (0, 0), ..Shape::same(1) })?;
        Ok(Enc { conv1, layers, conv2, inst })
    }

    fn run(&self, ctx: &Ctx, x: &T) -> Result<T> {
        let mark = ctx.arena.mark();
        let mut y = if self.inst {
            let y = self.conv1.run(ctx, x, Act::None)?;
            inorm(ctx, &y, true)?;
            y
        } else {
            self.conv1.run(ctx, x, Act::Relu)?
        };
        for l in &self.layers {
            y = l.run(ctx, &y)?;
        }
        let (ho, wo) = (y.h, y.w);
        let out = ctx.own(1, ho, wo, self.conv2.co)?;
        self.conv2.run_into(ctx, &y, 0, y.c, &out, Act::None)?;
        ctx.wait()?;
        ctx.arena.rewind(mark);
        Ok(out)
    }
}

/// The update block: motion encoder, separable ConvGRU, flow head and mask head
struct Update {
    convc1: Conv,
    convc2: Conv,
    convf1: Conv,
    convf2: Conv,
    conv: Conv,
    /// each GRU half's z and r convolutions as one (they read the same input): 256 outputs, z then r; then q
    gru: [[Conv; 2]; 2],
    fh1: Conv,
    fh2: Conv,
    m1: Conv,
    m2: Conv,
}

impl Update {
    fn load(gpu: &Arc<Gpu>, wt: &Weights) -> Result<Update> {
        let e = wt.sub("encoder");
        let gr = wt.sub("gru");
        let h = Shape::pad((0, 2));
        let v = Shape::pad((2, 0));
        let gconv = |n: &str, sh: Shape| Conv::load(gpu, &gr, n, sh);
        // convz and convr stacked: one unfolding and one product for both
        let zr = |w: &Weights, k: &str, sh: Shape| -> Result<Conv> {
            let t = w.pth.need(&format!("{}convz{k}.weight", w.prefix)).map_err(|e| nextcuda_core::Error(e.0))?;
            let (co, ci, kh, kw) = (t.shape[0], t.shape[1], t.shape[2], t.shape[3]);
            let mut wv = w.f32(&format!("convz{k}.weight"))?;
            wv.extend(w.f32(&format!("convr{k}.weight"))?);
            let mut bv = w.f32(&format!("convz{k}.bias"))?;
            bv.extend(w.f32(&format!("convr{k}.bias"))?);
            Conv::from(gpu, &wv, Some(&bv), 2 * co, ci, kh, kw, sh)
        };
        Ok(Update {
            convc1: Conv::load(gpu, &e, "convc1", Shape::pad((0, 0)))?,
            convc2: Conv::load(gpu, &e, "convc2", Shape::same(3))?,
            convf1: Conv::load(gpu, &e, "convf1", Shape::same(7))?,
            convf2: Conv::load(gpu, &e, "convf2", Shape::same(3))?,
            conv: Conv::load(gpu, &e, "conv", Shape::same(3))?,
            gru: [[zr(&gr, "1", h)?, gconv("convq1", h)?], [zr(&gr, "2", v)?, gconv("convq2", v)?]],
            fh1: Conv::load(gpu, &wt.sub("flow_head"), "conv1", Shape::same(3))?,
            fh2: Conv::load(gpu, &wt.sub("flow_head"), "conv2", Shape::same(3))?,
            m1: Conv::load(gpu, &wt.sub("mask"), "0", Shape::same(3))?,
            m2: Conv::load(gpu, &wt.sub("mask"), "2", Shape::pad((0, 0)))?,
        })
    }
}

/// A frame's encodings: the feature map, and the context network's output [.., 256] (before its split)
pub struct Frame {
    pub fmap: T,
    pub cnet: T,
}

pub struct Raft {
    fnet: Enc,
    cnet: Enc,
    upd: Update,
}

impl Raft {
    pub fn load(gpu: &Arc<Gpu>, pth: &Pth) -> Result<Raft> {
        let root = if pth.tensor("module.fnet.conv1.weight").is_some() { "module." } else { "" };
        let wt = Weights::new(pth, root);
        Ok(Raft { fnet: Enc::load(gpu, &wt.sub("fnet"), Norm::Instance)?, cnet: Enc::load(gpu, &wt.sub("cnet"), Norm::Batch)?, upd: Update::load(gpu, &wt.sub("update_block"))? })
    }

    /// A frame's encodings (img [1, H, W, 3] in [-1, 1])
    pub fn frame(&self, ctx: &Ctx, img: &T) -> Result<Frame> {
        Ok(Frame { fmap: self.fnet.run(ctx, img)?, cnet: self.cnet.run(ctx, img)? })
    }

    /// The flow from frame a to frame b [1, H, W, 2] (a tensor of its own); `grab` sees the first iteration's update
    /// ("delta0") and its upsampled flow ("up0")
    pub fn flow(&self, ctx: &Ctx, a: &Frame, b: &Frame, iters: usize, grab: &mut dyn FnMut(&str, &T) -> Result<()>) -> Result<T> {
        let k = ffi::api()?;
        let (h, w) = (a.fmap.h, a.fmap.w);
        let p = h * w;
        let mark = ctx.arena.mark();
        // the correlation pyramid: a plane [h_i, w_i] per pixel of a
        let mut lv: Vec<T> = vec![];
        let c0 = ctx.t(p, h, w, 1)?;
        if ctx.half {
            // the all-pairs product in half (accumulated in float32): 84 GFLOP a flow at 1024 x 800
            let ah = ctx.arena.bytes(p * 256 * 2)?;
            let bh = ctx.arena.bytes(p * 256 * 2)?;
            // SAFETY: the feature maps hold p x 256 floats, ah and bh as many halves.
            check(unsafe { (k.to_half)(g(&ctx.gpu), a.fmap.p(), (p * 256) as i64, ah.ptr()) }, "to half")?;
            check(unsafe { (k.to_half)(g(&ctx.gpu), b.fmap.p(), (p * 256) as i64, bh.ptr()) }, "to half")?;
            ctx.nsd.linear(ah.ptr(), nextcuda_diffusion::kernels::Dt::F16, p, 256, bh.ptr(), p, std::ptr::null(), c0.p().cast(),
                           nextcuda_diffusion::kernels::Dt::F32)?;
        } else {
            ctx.nsd.linear(a.fmap.p().cast(), nextcuda_diffusion::kernels::Dt::F32, p, 256, b.fmap.p().cast(), p, std::ptr::null(), c0.p().cast(),
                           nextcuda_diffusion::kernels::Dt::F32)?;
        }
        let c0s = ew(ctx, Ew::Scale(1.0 / 16.0), &c0, None, None)?;
        lv.push(c0s);
        for i in 1..LEVELS {
            let prev = &lv[i - 1];
            let nx = ctx.t(p, prev.h / 2, prev.w / 2, 1)?;
            // SAFETY: the planes as named.
            check(unsafe { (k.avgpool2)(g(&ctx.gpu), prev.p(), p as i64, prev.h as i64, prev.w as i64, nx.p()) }, "corr pyramid")?;
            lv.push(nx);
        }
        let hw: Vec<i64> = lv.iter().flat_map(|l| [l.h as i64, l.w as i64]).collect();
        // the coordinates: the pixel grid (x, y), and where each pixel's match is now
        let grid: Vec<f32> = (0..p).flat_map(|i| [(i % w) as f32, (i / w) as f32]).collect();
        let coords0 = ctx.t(1, h, w, 2)?;
        coords0.upload(&grid)?;
        // the iteration's state in two buffers each, written in turn (no allocation, no wait inside the loop: the
        // stream is in order)
        let co = [ctx.t(1, h, w, 2)?, ctx.t(1, h, w, 2)?];
        coords0.copy_to(&co[0])?;
        let hdim = 128;
        let nets = [ctx.t(1, h, w, hdim)?, ctx.t(1, h, w, hdim)?];
        {
            let n0 = slice(ctx, &a.cnet, 0, hdim)?;
            act(ctx, &n0, Act::Tanh)?;
            n0.copy_to(&nets[0])?;
        }
        let inp = slice(ctx, &a.cnet, hdim, hdim)?;
        act(ctx, &inp, Act::Relu)?;
        let u = &self.upd;
        let per = 4 * (2 * RADIUS + 1) * (2 * RADIUS + 1);
        for it in 0..iters {
            let (cur, nxt) = (it % 2, (it + 1) % 2);
            let coords1 = &co[cur];
            let net = &nets[cur];
            let im = ctx.arena.mark();
            let corr = ctx.t(1, h, w, per)?;
            // SAFETY: the pyramid's planes and the coordinates as named.
            check(unsafe { (k.corr_lookup)(g(&ctx.gpu), lv[0].p(), lv[1].p(), lv[2].p(), lv[3].p(), hw.as_ptr(), h as i64, w as i64, coords1.p(), RADIUS as i64,
                                           corr.p()) }, "corr lookup")?;
            let flow = ew(ctx, Ew::Scale(-1.0), &coords0, Some(coords1), None)?;
            // the motion encoder
            let cor = u.convc1.run(ctx, &corr, Act::Relu)?;
            let cor = u.convc2.run(ctx, &cor, Act::Relu)?;
            let flo = u.convf1.run(ctx, &flow, Act::Relu)?;
            let flo = u.convf2.run(ctx, &flo, Act::Relu)?;
            let cf = cat(ctx, &[&cor, &flo])?;
            let out = u.conv.run(ctx, &cf, Act::Relu)?;
            let motion = cat(ctx, &[&out, &flow])?;
            let x = cat(ctx, &[&inp, &motion])?;
            // the separable GRU: horizontal, then vertical (the vertical's result in the next buffer)
            let mid = ctx.t(1, h, w, hdim)?;
            for (gi, gru) in u.gru.iter().enumerate() {
                let hin = if gi == 0 { net } else { &mid };
                let hx = cat(ctx, &[hin, &x])?;
                let zr = gru[0].run(ctx, &hx, Act::Sigmoid)?;
                let z = slice(ctx, &zr, 0, hdim)?;
                let r = slice(ctx, &zr, hdim, hdim)?;
                let rh = ew(ctx, Ew::Mul, &r, Some(hin), None)?;
                let rhx = cat(ctx, &[&rh, &x])?;
                let q = gru[1].run(ctx, &rhx, Act::Tanh)?;
                let dst = if gi == 0 { &mid } else { &nets[nxt] };
                crate::net::ew_into(ctx, Ew::Gru, hin, Some(&q), Some(&z), dst)?;
            }
            let net = &nets[nxt];
            let d1 = u.fh1.run(ctx, net, Act::Relu)?;
            let delta = u.fh2.run(ctx, &d1, Act::None)?;
            let nc = &co[nxt];
            crate::net::ew_into(ctx, Ew::Add, coords1, Some(&delta), None, nc)?;
            if it == 0 {
                grab("delta0", &delta)?;
            }
            let last = it + 1 == iters;
            if last || it == 0 {
                let m = u.m1.run(ctx, net, Act::Relu)?;
                let m = u.m2.run(ctx, &m, Act::None)?;
                let m = ew(ctx, Ew::Scale(0.25), &m, None, None)?;
                let fl = ew(ctx, Ew::Scale(-1.0), &coords0, Some(nc), None)?;
                let up = if last { ctx.own(1, 8 * h, 8 * w, 2)? } else { ctx.t(1, 8 * h, 8 * w, 2)? };
                // SAFETY: the sizes as named.
                check(unsafe { (k.convex_up)(g(&ctx.gpu), fl.p(), m.p(), h as i64, w as i64, up.p()) }, "convex upsampling")?;
                if it == 0 {
                    grab("up0", &up)?;
                }
                if last {
                    ctx.wait()?;
                    ctx.arena.rewind(mark);
                    return Ok(up);
                }
            }
            ctx.arena.rewind(im);
        }
        Err(nextcuda_core::Error("RAFT ran no iteration".into()))
    }
}
