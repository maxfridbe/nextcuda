//! The layers the three networks are made of, on one card: float32 tensors channels-last ([N, H, W, C]), convolutions
//! as an unfolding into columns and one cuBLAS product (`nsd.linear`, float32 without TF32), their weights reordered
//! at load from PyTorch's [co, ci, kh, kw] to [co, kh, kw, ci] to match the columns.
//!
//! Temporaries come from the card's arena (`Ctx::t`), released by rewinding it to a mark around each stage; what
//! outlives a stage is its own `DevBuf`.

use std::ffi::c_void;
use std::sync::Arc;

use nextcuda_core::{Arena, DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::{Dt, Nsd};
use nextcuda_gguf::pth::Pth;

use crate::ffi::{self, check, g};

/// bytes of unfolded columns at a time
const COL_BYTES: usize = 256 << 20;
/// a tensor larger than this is its own allocation rather than the arena's
const BIG: usize = 128 << 20;

/// What the layers run on: the card, its kernel context and its arena
pub struct Ctx {
    pub gpu: Arc<Gpu>,
    pub nsd: Nsd,
    pub arena: Arena,
    /// the products in half precision (inputs and weights IEEE half, accumulated in float32: the tensor cores), as
    /// the script's --fp16; else float32 throughout (its default, and the check's)
    pub half: bool,
}

impl Ctx {
    pub fn new(gpu: &Arc<Gpu>, arena_bytes: usize, half: bool) -> Result<Ctx> {
        Ok(Ctx { gpu: gpu.clone(), nsd: Nsd::new(gpu)?, arena: Arena::new(gpu, arena_bytes)?, half })
    }

    /// A temporary tensor (its values undefined): a small one from the arena, a large one an allocation of its own,
    /// freed when it is dropped (the arena frees only by rewinding, so a stage's large activations would all be held
    /// to its end: the flow completion's 85 frames at 1024 x 800 are 2.2 GB a layer)
    pub fn t(&self, n: usize, h: usize, w: usize, c: usize) -> Result<T> {
        let len = n * h * w * c;
        if len * 4 > BIG {
            return self.own(n, h, w, c);
        }
        Ok(T { buf: self.arena.f32(len)?, n, h, w, c })
    }

    /// A tensor of its own (outlives the arena's marks)
    pub fn own(&self, n: usize, h: usize, w: usize, c: usize) -> Result<T> {
        Ok(T { buf: DevBuf::f32(&self.gpu, n * h * w * c)?, n, h, w, c })
    }

    pub fn zeros(&self, n: usize, h: usize, w: usize, c: usize) -> Result<T> {
        let t = self.t(n, h, w, c)?;
        t.buf.fill(0)?;
        Ok(t)
    }

    pub fn wait(&self) -> Result<()> {
        self.nsd.wait()
    }
}

/// A float32 tensor [n, h, w, c] on the card
pub struct T {
    pub buf: DevBuf,
    pub n: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl T {
    pub fn p(&self) -> *mut f32 {
        self.buf.ptr().cast()
    }
    pub fn len(&self) -> usize {
        self.n * self.h * self.w * self.c
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn px(&self) -> usize {
        self.n * self.h * self.w
    }
    /// image i of the batch, as a view
    pub fn at(&self, i: usize) -> Result<T> {
        self.frames(i, 1)
    }
    /// images i .. i + k, as a view
    pub fn frames(&self, i: usize, k: usize) -> Result<T> {
        let per = self.h * self.w * self.c * 4;
        Ok(T { buf: self.buf.view(i * per, k * per)?, n: k, h: self.h, w: self.w, c: self.c })
    }
    /// the same values seen as another shape of as many
    pub fn shaped(&self, n: usize, h: usize, w: usize, c: usize) -> Result<T> {
        if n * h * w * c != self.len() {
            return Err(Error(format!("reshape of {} values to {n}x{h}x{w}x{c}", self.len())));
        }
        Ok(T { buf: self.buf.view(0, self.len() * 4)?, n, h, w, c })
    }
    pub fn to_host(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; self.len() * 4];
        self.buf.read(0, &mut b)?;
        Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }
    pub fn upload(&self, v: &[f32]) -> Result<()> {
        if v.len() != self.len() {
            return Err(Error(format!("upload of {} values into {}", v.len(), self.len())));
        }
        // SAFETY: plain floats as bytes
        self.buf.write(0, unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) })
    }
    /// copy of the values into `dst` (the same count)
    pub fn copy_to(&self, dst: &T) -> Result<()> {
        dst.buf.copy_within(0, &self.buf, 0, self.len() * 4)
    }
}

pub fn none() -> *const c_void {
    std::ptr::null()
}

/// Activations
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    None,
    Relu,
    Leaky(f32),
    Tanh,
    Sigmoid,
}

impl Act {
    fn code(self) -> (i32, f32) {
        match self {
            Act::None => (0, 0.0),
            Act::Relu => (1, 0.0),
            Act::Leaky(a) => (2, a),
            Act::Tanh => (3, 0.0),
            Act::Sigmoid => (4, 0.0),
        }
    }
}

pub fn act(ctx: &Ctx, x: &T, a: Act) -> Result<()> {
    if a == Act::None {
        return Ok(());
    }
    let k = ffi::api()?;
    let (code, s) = a.code();
    // SAFETY: x holds its len values.
    check(unsafe { (k.act)(g(&ctx.gpu), x.p(), x.len() as i64, x.c as i64, std::ptr::null(), code, s) }, "activation")
}

/// The weights of a checkpoint by name
pub struct Weights<'a> {
    pub pth: &'a Pth,
    pub prefix: String,
}

impl<'a> Weights<'a> {
    pub fn new(pth: &'a Pth, prefix: &str) -> Weights<'a> {
        Weights { pth, prefix: prefix.to_string() }
    }
    pub fn sub(&self, name: &str) -> Weights<'a> {
        Weights { pth: self.pth, prefix: format!("{}{name}.", self.prefix) }
    }
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let full = format!("{}{name}", self.prefix);
        self.pth.f32(&full).map_err(|e| Error(format!("{full}: {}", e.0)))
    }
    pub fn has(&self, name: &str) -> bool {
        self.pth.tensor(&format!("{}{name}", self.prefix)).is_some()
    }
}

/// [co, ci, kh, kw] -> [co, kh, kw, ci]
pub fn taps_last(w: &[f32], co: usize, ci: usize, taps: usize) -> Vec<f32> {
    let mut r = vec![0f32; w.len()];
    for o in 0..co {
        for c in 0..ci {
            for t in 0..taps {
                r[(o * taps + t) * ci + c] = w[(o * ci + c) * taps + t];
            }
        }
    }
    r
}

/// A matrix product's weights: w [n, k] float32 and the same as IEEE half (out = x . w^T + b)
pub struct Lin {
    pub w: DevBuf,
    pub wh: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
}

/// IEEE half bits of a float32, rounded to nearest even
pub fn f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let r = if rem > mid || (rem == mid && half & 1 == 1) { half + 1 } else { half };
        return sign | r as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let r = if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) { half + 1 } else { half };
    sign | r as u16
}

impl Lin {
    pub fn from(gpu: &Arc<Gpu>, w: &[f32], b: Option<&[f32]>, n: usize, k: usize) -> Result<Lin> {
        if w.len() != n * k {
            return Err(Error(format!("a linear layer of {} values, {n} x {k} expected", w.len())));
        }
        let wh = DevBuf::new(gpu, n * k * 2)?;
        let bits: Vec<u8> = w.iter().flat_map(|&v| f16_bits(v).to_le_bytes()).collect();
        wh.write(0, &bits)?;
        Ok(Lin { w: DevBuf::from_f32(gpu, w)?, wh, b: b.map(|b| DevBuf::from_f32(gpu, b)).transpose()?, n, k })
    }
    /// nn.Linear's weight [n, k] and bias under `name`
    pub fn load(gpu: &Arc<Gpu>, wt: &Weights, name: &str) -> Result<Lin> {
        let t = wt.pth.need(&format!("{}{name}.weight", wt.prefix)).map_err(|e| Error(e.0))?;
        let (n, k) = match t.shape.as_slice() {
            [n, k] => (*n, *k),
            s => return Err(Error(format!("{name}: a linear layer's weight of shape {s:?}"))),
        };
        let w = wt.f32(&format!("{name}.weight"))?;
        let b = if wt.has(&format!("{name}.bias")) { Some(wt.f32(&format!("{name}.bias"))?) } else { None };
        Lin::from(gpu, &w, b.as_deref(), n, k)
    }
    /// out [m, n] (rows of `n`) = x [m, k] . w^T + b, x float32 (made half first when the context is)
    pub fn apply(&self, ctx: &Ctx, x: *const f32, m: usize, out: *mut f32) -> Result<()> {
        if !ctx.half {
            return self.apply_cols(ctx, x.cast(), false, m, out);
        }
        let k = ffi::api()?;
        let mark = ctx.arena.mark();
        let xh = ctx.arena.bytes(m * self.k * 2)?;
        // SAFETY: x holds m x k floats, xh as many halves.
        check(unsafe { (k.to_half)(g(&ctx.gpu), x, (m * self.k) as i64, xh.ptr()) }, "to half")?;
        let r = self.apply_cols(ctx, xh.ptr(), true, m, out);
        ctx.arena.rewind(mark);
        r
    }
    /// The same over columns already in the product's type (`half`: IEEE half, else float32)
    pub fn apply_cols(&self, ctx: &Ctx, x: *const std::ffi::c_void, half: bool, m: usize, out: *mut f32) -> Result<()> {
        let b = self.b.as_ref().map_or(none(), |b| b.ptr() as *const _);
        if half {
            ctx.nsd.linear(x, Dt::F16, m, self.k, self.wh.ptr(), self.n, b, out.cast(), Dt::F32)
        } else {
            ctx.nsd.linear(x, Dt::F32, m, self.k, self.w.ptr(), self.n, b, out.cast(), Dt::F32)
        }
    }
    /// The product over the rows of x [.., k]: a new tensor [.., n]
    pub fn run(&self, ctx: &Ctx, x: &T) -> Result<T> {
        if x.c != self.k {
            return Err(Error(format!("a linear layer of {} inputs given {}", self.k, x.c)));
        }
        let out = ctx.t(x.n, x.h, x.w, self.n)?;
        self.apply(ctx, x.p(), x.px(), out.p())?;
        Ok(out)
    }
}

/// A 2-D convolution (a 3-D one of kernel 1 x kh x kw runs as it frame by frame)
pub struct Conv {
    pub lin: Lin,
    pub ci: usize,
    pub co: usize,
    pub kh: usize,
    pub kw: usize,
    pub s: (usize, usize),
    pub p: (usize, usize),
    pub d: (usize, usize),
    pub groups: usize,
    pub replicate: bool,
}

/// How a convolution is laid out
#[derive(Clone, Copy)]
pub struct Shape {
    pub s: (usize, usize),
    pub p: (usize, usize),
    pub d: (usize, usize),
    pub groups: usize,
    pub replicate: bool,
}

impl Shape {
    pub fn same(k: usize) -> Shape {
        Shape { s: (1, 1), p: (k / 2, k / 2), d: (1, 1), groups: 1, replicate: false }
    }
    pub fn stride(k: usize, s: usize) -> Shape {
        Shape { s: (s, s), ..Shape::same(k) }
    }
    pub fn pad(p: (usize, usize)) -> Shape {
        Shape { s: (1, 1), p, d: (1, 1), groups: 1, replicate: false }
    }
}

impl Conv {
    /// `name`.weight [co, ci / groups, kh, kw] (or a conv3d's [co, ci, 1, kh, kw]) and `name`.bias
    pub fn load(gpu: &Arc<Gpu>, wt: &Weights, name: &str, sh: Shape) -> Result<Conv> {
        let t = wt.pth.need(&format!("{}{name}.weight", wt.prefix)).map_err(|e| Error(e.0))?;
        let dims: Vec<usize> = t.shape.clone();
        let (co, cig, kh, kw) = match dims.as_slice() {
            [co, ci, kh, kw] => (*co, *ci, *kh, *kw),
            [co, ci, 1, kh, kw] => (*co, *ci, *kh, *kw),
            _ => return Err(Error(format!("{name}: a convolution's weight of shape {dims:?}"))),
        };
        let w = wt.f32(&format!("{name}.weight"))?;
        let b = if wt.has(&format!("{name}.bias")) { Some(wt.f32(&format!("{name}.bias"))?) } else { None };
        Conv::from(gpu, &w, b.as_deref(), co, cig, kh, kw, sh)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from(gpu: &Arc<Gpu>, w: &[f32], b: Option<&[f32]>, co: usize, cig: usize, kh: usize, kw: usize, sh: Shape) -> Result<Conv> {
        let r = taps_last(w, co, cig, kh * kw);
        Ok(Conv { lin: Lin::from(gpu, &r, b, co, kh * kw * cig)?, ci: cig * sh.groups, co, kh, kw, s: sh.s, p: sh.p, d: sh.d, groups: sh.groups,
                  replicate: sh.replicate })
    }

    pub fn out_hw(&self, h: usize, w: usize) -> (usize, usize) {
        let o = |n: usize, k: usize, s: usize, p: usize, d: usize| (n + 2 * p - d * (k - 1) - 1) / s + 1;
        (o(h, self.kh, self.s.0, self.p.0, self.d.0), o(w, self.kw, self.s.1, self.p.1, self.d.1))
    }

    /// act(conv(x) + b) into a new tensor
    pub fn run(&self, ctx: &Ctx, x: &T, a: Act) -> Result<T> {
        let (ho, wo) = self.out_hw(x.h, x.w);
        let out = ctx.t(x.n, ho, wo, self.co)?;
        self.run_into(ctx, x, 0, x.c, &out, a)?;
        Ok(out)
    }

    /// act(conv(x's channels c0 .. c0 + ci) + b) into `out` [x.n, ho, wo, co]
    pub fn run_into(&self, ctx: &Ctx, x: &T, c0: usize, cn: usize, out: &T, a: Act) -> Result<()> {
        if cn != self.ci {
            return Err(Error(format!("a convolution of {} channels given {cn}", self.ci)));
        }
        let k = ffi::api()?;
        let (ho, wo) = self.out_hw(x.h, x.w);
        let px = x.n * ho * wo;
        let cig = self.ci / self.groups;
        let cog = self.co / self.groups;
        let kk = self.kh * self.kw * cig;
        let es = if ctx.half { 2 } else { 4 };
        let tile = (COL_BYTES / (kk * es)).max(1).min(px);
        let mark = ctx.arena.mark();
        let col = ctx.arena.bytes(tile * kk * es)?;
        let tmp = if self.groups > 1 { Some(ctx.arena.f32(tile * cog)?) } else { None };
        let wsz = cog * kk;
        for gi in 0..self.groups {
            let wg = self.lin.w.view(gi * wsz * 4, wsz * 4)?;
            let whg = self.lin.wh.view(gi * wsz * 2, wsz * 2)?;
            let bg = match &self.lin.b {
                Some(b) => Some(b.view(gi * cog * 4, cog * 4)?),
                None => None,
            };
            let lin = Lin { w: wg, wh: whg, b: bg, n: cog, k: kk };
            let mut p0 = 0;
            while p0 < px {
                let n = tile.min(px - p0);
                // SAFETY: x holds n x h x w x c floats, col tile x kk.
                check(unsafe {
                    (k.im2col)(g(&ctx.gpu), x.p(), x.n as i64, x.h as i64, x.w as i64, x.c as i64, (c0 + gi * cig) as i64, cig as i64, self.kh as i64,
                               self.kw as i64, self.s.0 as i64, self.s.1 as i64, self.p.0 as i64, self.p.1 as i64, self.d.0 as i64, self.d.1 as i64,
                               self.replicate as i32, ho as i64, wo as i64, p0 as i64, n as i64, ctx.half as i32, col.ptr())
                }, "im2col")?;
                match &tmp {
                    None => lin.apply_cols(ctx, col.ptr(), ctx.half, n, unsafe { out.p().add(p0 * self.co) })?,
                    Some(t) => {
                        lin.apply_cols(ctx, col.ptr(), ctx.half, n, t.ptr().cast())?;
                        // SAFETY: out holds px rows of co.
                        check(unsafe { (k.copy_ch)(g(&ctx.gpu), out.p().add(p0 * self.co), self.co as i64, (gi * cog) as i64, t.ptr().cast(), cog as i64, 0,
                                                   cog as i64, n as i64) }, "group copy")?;
                    }
                }
                p0 += n;
            }
        }
        ctx.arena.rewind(mark);
        act(ctx, out, a)
    }
}

/// torchvision's deform_conv2d (3 x 3, stride 1, padding 1) with a modulation mask: the weight [co, ci, 3, 3]
pub struct Deform {
    pub lin: Lin,
    pub ci: usize,
    pub co: usize,
    pub groups: usize,
}

impl Deform {
    pub fn load(gpu: &Arc<Gpu>, wt: &Weights, groups: usize) -> Result<Deform> {
        let t = wt.pth.need(&format!("{}weight", wt.prefix)).map_err(|e| Error(e.0))?;
        let (co, ci) = (t.shape[0], t.shape[1]);
        let w = taps_last(&wt.f32("weight")?, co, ci, 9);
        Ok(Deform { lin: Lin::from(gpu, &w, Some(&wt.f32("bias")?), co, 9 * ci)?, ci, co, groups })
    }

    /// out [1, h, w, co] from x [1, h, w, ci], offset [h w, 18 G] and mask [h w, 9 G]
    pub fn run(&self, ctx: &Ctx, x: &T, offset: &DevBuf, mask: &DevBuf) -> Result<T> {
        let k = ffi::api()?;
        let px = x.h * x.w;
        let kk = 9 * self.ci;
        let es = if ctx.half { 2 } else { 4 };
        let tile = (COL_BYTES / (kk * es)).max(1).min(px);
        let out = ctx.t(1, x.h, x.w, self.co)?;
        let mark = ctx.arena.mark();
        let col = ctx.arena.bytes(tile * kk * es)?;
        let mut p0 = 0;
        while p0 < px {
            let n = tile.min(px - p0);
            // SAFETY: the buffers hold the sizes named.
            check(unsafe { (k.deform_cols)(g(&ctx.gpu), x.p(), x.h as i64, x.w as i64, self.ci as i64, self.groups as i64, offset.ptr().cast(), mask.ptr().cast(),
                                           p0 as i64, n as i64, ctx.half as i32, col.ptr()) }, "deform columns")?;
            self.lin.apply_cols(ctx, col.ptr(), ctx.half, n, unsafe { out.p().add(p0 * self.co) })?;
            p0 += n;
        }
        ctx.arena.rewind(mark);
        Ok(out)
    }
}

/// Channel concatenation of tensors of the same n, h, w
pub fn cat(ctx: &Ctx, xs: &[&T]) -> Result<T> {
    let k = ffi::api()?;
    let (n, h, w) = (xs[0].n, xs[0].h, xs[0].w);
    let c: usize = xs.iter().map(|x| x.c).sum();
    let out = ctx.t(n, h, w, c)?;
    let mut off = 0;
    for x in xs {
        if x.px() != n * h * w {
            return Err(Error("concatenating tensors of different sizes".into()));
        }
        // SAFETY: both hold px rows.
        check(unsafe { (k.copy_ch)(g(&ctx.gpu), out.p(), c as i64, off as i64, x.p(), x.c as i64, 0, x.c as i64, x.px() as i64) }, "concat")?;
        off += x.c;
    }
    Ok(out)
}

/// Channels c0 .. c0 + cn of x as a new tensor
pub fn slice(ctx: &Ctx, x: &T, c0: usize, cn: usize) -> Result<T> {
    let k = ffi::api()?;
    let out = ctx.t(x.n, x.h, x.w, cn)?;
    // SAFETY: both hold px rows.
    check(unsafe { (k.copy_ch)(g(&ctx.gpu), out.p(), cn as i64, 0, x.p(), x.c as i64, c0 as i64, cn as i64, x.px() as i64) }, "slice")?;
    Ok(out)
}

/// Element-wise operations (pp_ew's)
pub enum Ew {
    Add,
    Mul,
    MulNot,
    Gru,
    Scale(f32),
}

/// out = op(a, b[, c]) into a new tensor shaped as a
pub fn ew(ctx: &Ctx, op: Ew, a: &T, b: Option<&T>, c: Option<&T>) -> Result<T> {
    let out = ctx.t(a.n, a.h, a.w, a.c)?;
    ew_into(ctx, op, a, b, c, &out)?;
    Ok(out)
}

pub fn ew_into(ctx: &Ctx, op: Ew, a: &T, b: Option<&T>, c: Option<&T>, out: &T) -> Result<()> {
    let k = ffi::api()?;
    let (code, s) = match op {
        Ew::Add => (0, 0.0),
        Ew::Mul => (1, 0.0),
        Ew::MulNot => (2, 0.0),
        Ew::Gru => (3, 0.0),
        Ew::Scale(s) => (4, s),
    };
    for o in [b, c].into_iter().flatten() {
        if o.len() != a.len() {
            return Err(Error(format!("element-wise over {} and {} values", a.len(), o.len())));
        }
    }
    let pb = b.map_or(std::ptr::null(), |t| t.p() as *const f32);
    let pc = c.map_or(std::ptr::null(), |t| t.p() as *const f32);
    // SAFETY: each holds a.len() values.
    check(unsafe { (k.ew)(g(&ctx.gpu), code, a.p(), pb, pc, s, a.len() as i64, out.p()) }, "element-wise")
}

/// Bilinear resize (align_corners `ac`) or nearest
pub fn resize(ctx: &Ctx, x: &T, ho: usize, wo: usize, nearest: bool, ac: bool) -> Result<T> {
    let k = ffi::api()?;
    let out = ctx.t(x.n, ho, wo, x.c)?;
    // SAFETY: the sizes as named.
    check(unsafe { (k.resize)(g(&ctx.gpu), x.p(), x.n as i64, x.h as i64, x.w as i64, x.c as i64, ho as i64, wo as i64, nearest as i32, ac as i32, out.p()) },
          "resize")?;
    Ok(out)
}

/// flow_warp(x, flow) (flow [n, h, w, 2])
pub fn warp(ctx: &Ctx, x: &T, flow: &T, nearest: bool) -> Result<T> {
    let k = ffi::api()?;
    let out = ctx.t(x.n, x.h, x.w, x.c)?;
    // SAFETY: the sizes as named.
    check(unsafe { (k.warp)(g(&ctx.gpu), x.p(), x.n as i64, x.h as i64, x.w as i64, x.c as i64, flow.p(), nearest as i32, out.p()) }, "warp")?;
    Ok(out)
}

/// fbConsistencyCheck(fw, bw): [n, h, w, 1]
pub fn fbcheck(ctx: &Ctx, fw: &T, bw: &T) -> Result<T> {
    let k = ffi::api()?;
    let out = ctx.t(fw.n, fw.h, fw.w, 1)?;
    // SAFETY: the sizes as named.
    check(unsafe { (k.fbcheck)(g(&ctx.gpu), fw.p(), bw.p(), fw.n as i64, fw.h as i64, fw.w as i64, out.p()) }, "fb check")?;
    Ok(out)
}

/// max_pool2d (padding at -inf)
pub fn maxpool(ctx: &Ctx, x: &T, k: (usize, usize), s: (usize, usize), p: (usize, usize)) -> Result<T> {
    let api = ffi::api()?;
    let ho = (x.h + 2 * p.0 - k.0) / s.0 + 1;
    let wo = (x.w + 2 * p.1 - k.1) / s.1 + 1;
    let out = ctx.t(x.n, ho, wo, x.c)?;
    // SAFETY: the sizes as named.
    check(unsafe { (api.maxpool)(g(&ctx.gpu), x.p(), x.n as i64, x.h as i64, x.w as i64, x.c as i64, k.0 as i64, k.1 as i64, s.0 as i64, s.1 as i64, p.0 as i64,
                                 p.1 as i64, ho as i64, wo as i64, out.p()) }, "max pool")?;
    Ok(out)
}

/// The offsets and mask of a deformable alignment from its conv_offset's output o [P, 27 G]
pub fn offsets(ctx: &Ctx, o: &T, groups: usize, mag: f32, flow: Option<&T>) -> Result<(DevBuf, DevBuf)> {
    let k = ffi::api()?;
    let p = o.px();
    let off = ctx.arena.f32(p * 18 * groups)?;
    let mask = ctx.arena.f32(p * 9 * groups)?;
    let fl = flow.map_or(std::ptr::null(), |f| f.p() as *const f32);
    // SAFETY: the sizes as named.
    check(unsafe { (k.offsets)(g(&ctx.gpu), o.p(), p as i64, groups as i64, mag, fl, off.ptr().cast(), mask.ptr().cast()) }, "offsets")?;
    Ok((off, mask))
}
