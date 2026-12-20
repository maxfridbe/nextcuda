//! pi-H3's DWD head ("Decoding Without a Decoder", Lakonik/pi-H3's `*_dwd_adapter`): at the last sampling step the
//! denoiser's own final hidden states of the video rows become the clip's frames, and H3's video decoder never runs.
//! After nextsycl's port (its dwd.rs and fastvae.rs), on the kernels this crate already has:
//!
//! ```text
//!   f  = LayerNorm(h) * (1 + scale) + shift         (scale, shift) = dwd_norm_out.linear(silu(e(t)))   no affine
//!   x  = feature_expand(f)                          each 2x2-latent token -> its 4 Sol tokens (one a latent pixel)
//!   x  = 8 layers of the Sol-H3 decoder             x += s1 out(attention(norm(x)));  x += s2 w2(swiglu(w1(norm(x))))
//!   px = norm_out, then proj_out (4 frames a latent) or first_frame_proj_out (the one frame of a block's first)
//! ```
//!
//! A layer's attention: windows of 5 latent frames x 16 x 16 tokens, odd layers shifted by (2, 8, 8); a native block is 5
//! latent frames (17 frames) and owns 5 global tokens (4 registers and a zero token), which every window over the block
//! has as further keys, and which attend to the whole block themselves. Here a window runs with its global tokens as
//! further queries too (their results are dropped): plain self-attention over equal sequences, `nsd_attention_batch`.
//!
//! The norm's scale and shift are one row for all the video rows (one timestep), so a run folds them into `feature_expand`:
//! the expansion of the plain layer norm with `W diag(1 + scale)` and `b + W shift`. Matrices int8 ConvRot or bfloat16, the
//! activations bfloat16, the residual stream float32. The layers' matrices (0.6 GB) are on the card for the decode only.

use std::path::PathBuf;
use std::sync::Arc;

use crate::device::{Device, Tensor};
use crate::dit::{host, rotations, small};
use crate::dtype::DType;
use crate::ops::{self, Int8Linear, Linear, Rows};
use crate::safetensors::Checkpoint;
use crate::{Error, Result};

const HEADS: usize = 32;
const HEAD_DIM: usize = 64;
/// the Sol decoder's width, and the Sol tokens a denoiser token covers (32 x 32 pixels: 2 x 2 latent pixels)
const DIM: usize = HEADS * HEAD_DIM;
const EXPAND: usize = 4;
const ROT_DIM: usize = 48;
const EPS: f32 = 1e-5;
const OUT_C: usize = 3;
const PATCH: usize = 16;
const PATCH_T: usize = 4;
/// the native block (latent frames), the window (latent pixels), the odd layers' shift in time, the frames a block's first
/// latent does not have
const BLOCK: usize = 5;
const WINDOW: usize = 16;
const T_SHIFT: usize = 2;
const TRIM: usize = 3;
/// global tokens a block: 4 registers and a zero token
const GLOBALS: usize = 5;
/// MLP rows at a time (its two widest buffers)
const MLP_ROWS: usize = 8192;
const PREFIX: &str = "dwd_pixel_refiner.";

/// The head as an engine keeps it: the small parts on the host, the layers in the adapter file
pub struct DwdHead {
    path: PathBuf,
    pub layers: usize,
    /// dwd_norm_out.linear: [2 hidden, t_dim] and its bias - (scale, shift) of silu(e(t))
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    /// feature_expand: [4 DIM, hidden] and its bias (a run folds the norm's scale and shift in)
    expand_w: Vec<f32>,
    expand_b: Vec<f32>,
    pub hidden: usize,
    pub t_dim: usize,
}

/// The frames a DWD head makes of t latent frames: 4 a latent, 1 for the first of every 5-latent block
pub fn frames(t: usize) -> usize {
    PATCH_T * t - TRIM * t.div_ceil(BLOCK)
}

impl DwdHead {
    /// Whether an adapter file has a DWD head
    pub fn in_file(ck: &Checkpoint) -> bool {
        ck.entries.contains_key("dwd_norm_out.linear.weight") && ck.entries.contains_key("dwd_pixel_refiner.feature_expand.weight")
    }

    pub fn load(ck: &Checkpoint) -> Result<DwdHead> {
        let shape = |n: &str| -> Result<Vec<usize>> { Ok(ck.get(n)?.shape.clone()) };
        let (ns, es) = (shape("dwd_norm_out.linear.weight")?, shape("dwd_pixel_refiner.feature_expand.weight")?);
        let h = DwdHead {
            path: ck.path.clone(),
            layers: layers_in(ck),
            norm_w: host(ck, "dwd_norm_out.linear.weight")?,
            norm_b: host(ck, "dwd_norm_out.linear.bias")?,
            expand_w: host(ck, "dwd_pixel_refiner.feature_expand.weight")?,
            expand_b: host(ck, "dwd_pixel_refiner.feature_expand.bias")?,
            hidden: ns[0] / 2,
            t_dim: ns[1],
        };
        if h.layers == 0 || es != [EXPAND * DIM, h.hidden] || h.norm_b.len() != 2 * h.hidden || h.expand_b.len() != EXPAND * DIM {
            return Err(Error(format!("{}: {} layers, dwd_norm_out {ns:?} and feature_expand {es:?} are no DWD head this engine runs", ck.path.display(), h.layers)));
        }
        Ok(h)
    }

    /// Bytes on the card a decode of t x h x w latent pixels takes, its weights in int8 counted in
    pub fn need_bytes(&self, t: usize, h: usize, w: usize) -> u64 {
        let nmax = BLOCK.min(t) * h * w;
        let wins = (h + WINDOW).div_ceil(WINDOW) * (w + WINDOW).div_ceil(WINDOW);
        let packed = nmax + 2 * GLOBALS * wins;
        let bytes = t * h * w * DIM * 4                         // the stream
            + (nmax * 5 + packed * 4 + 2 * nmax * 3) * DIM * 2  // a window's buffers, the blocks' keys
            + MLP_ROWS * 12 * DIM * 2
            + EXPAND * DIM * self.hidden * 4;
        bytes as u64 + (2 << 30)                                // the layers (0.6 GiB), the products' and the attention's work
    }

    /// `feature_expand` with the norm's scale and shift at the timestep's curve point `temb` folded in (float64 sums)
    fn folded(&self, temb: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let c = self.hidden;
        let silu: Vec<f64> = temb.iter().map(|v| *v as f64 / (1.0 + (-*v as f64).exp())).collect();
        let mods: Vec<f64> = self.norm_w.chunks_exact(self.t_dim).zip(&self.norm_b).map(|(w, b)| *b as f64 + w.iter().zip(&silu).map(|(a, b)| *a as f64 * b).sum::<f64>()).collect();
        let (scale, shift) = mods.split_at(c);
        let mut w = self.expand_w.clone();
        let mut b = self.expand_b.clone();
        std::thread::scope(|s| {
            let per = b.len().div_ceil(6);
            for (w, b) in w.chunks_mut(per * c).zip(b.chunks_mut(per)) {
                s.spawn(move || {
                    for (w, b) in w.chunks_exact_mut(c).zip(b) {
                        *b = (*b as f64 + w.iter().zip(shift).map(|(w, s)| *w as f64 * s).sum::<f64>()) as f32;
                        w.iter_mut().zip(scale).for_each(|(w, s)| *w = (*w as f64 * (1.0 + s)) as f32);
                    }
                });
            }
        });
        (w, b)
    }

    /// The video rows' final hidden states (bfloat16 [t h2 w2, hidden], the rows in (t, y, x) order; t = 0 a block's first)
    /// and their timestep's curve point -> frames [3, frames, 32 h2, 32 w2] in [0, 1] and their count. `tick` between the
    /// temporal windows (cancel checks).
    #[allow(clippy::too_many_arguments)]
    pub fn decode(&self, dev: &Arc<Device>, hidden: &[u8], temb: &[f32], t: usize, h2: usize, w2: usize, threads: usize, tick: &mut dyn FnMut() -> Result<()>) -> Result<(Vec<f32>, usize)> {
        let c = self.hidden;
        let (h, w, per) = (2 * h2, 2 * w2, h2 * w2);
        if hidden.len() != t * per * c * 2 || temb.len() != self.t_dim {
            return Err(Error(format!("dwd: {} bytes of hidden states and a {}-value curve point for {t}x{h2}x{w2} tokens of {c}", hidden.len(), temb.len())));
        }
        let gather = dev.api.moe.ok_or("the kernel library has no nsd_moe_gather_rows: rebuild it (kernels/build.sh)")?.gather_rows;
        let sol = Sol::load(dev, &Checkpoint::open(&self.path)?, threads)?;
        let x = Tensor::new(dev, DType::F32, &[t * h * w, DIM])?;
        {
            let (fw, fb) = self.folded(temb);
            let expand = Linear { weight: f32_tensor(dev, &[EXPAND * DIM, c], &fw)?, bias: Some(f32_tensor(dev, &[EXPAND * DIM], &fb)?) };
            let zero = Tensor::from_bytes(dev, DType::I32, &[per * EXPAND], &vec![0u8; per * EXPAND * 4])?;
            // Sol token (y, x) of a latent frame <- sub-token (y % 2) * 2 + x % 2 of denoiser token (y / 2, x / 2)
            let order = i32_tensor(dev, &(0..h * w).map(|i| { let (y, x) = (i / w, i % w); ((y / 2 * w2 + x / 2) * EXPAND + y % 2 * 2 + x % 2) as i32 }).collect::<Vec<_>>())?;
            let (f, e, o) = (Tensor::new(dev, DType::F32, &[per, c])?, Tensor::new(dev, DType::BF16, &[per, EXPAND * DIM])?, Tensor::new(dev, DType::BF16, &[per * EXPAND, DIM])?);
            let ones = f32_tensor(dev, &[1, DIM], &[1.0; DIM])?;
            x_zero(&x)?;
            for ti in 0..t {
                tick()?;
                let src = Tensor::from_bytes(dev, DType::BF16, &[per, c], &hidden[ti * per * c * 2..][..per * c * 2])?;
                ops::layer_norm(&src, c, None, None, EPS, &f)?;
                expand.forward(&f, &e)?;
                // SAFETY: per * 4 rows of DIM bfloat16 values from e into o by a table of rows inside e.
                dev.check(unsafe { gather(dev.ctx, e.buf.ptr().cast_const(), DType::BF16.kernel_code()?, order.buf.ptr().cast_const().cast(), (per * EXPAND) as i64, DIM as i64, o.buf.ptr()) })?;
                // widened into the (zero) stream
                ops::gate_add(&*x.rows(ti * h * w, h * w)?, &o, &zero, &ones)?;
            }
        }
        sol.run(x, t, h, w, tick)
    }
}

fn x_zero(x: &Tensor) -> Result<()> {
    const PART: usize = 64 << 20;
    let zero = vec![0u8; PART.min(x.buf.len())];
    (0..x.buf.len()).step_by(PART).try_for_each(|at| x.buf.write(at, &zero[..PART.min(x.buf.len() - at)]))
}

fn layers_in(ck: &Checkpoint) -> usize {
    ck.entries.keys().filter_map(|k| k.strip_prefix(PREFIX)?.strip_prefix("blocks.")?.split('.').next()?.parse::<usize>().ok()).max().map_or(0, |m| m + 1)
}

fn f32_tensor(dev: &Arc<Device>, shape: &[usize], v: &[f32]) -> Result<Tensor> {
    Tensor::from_bytes(dev, DType::F32, shape, &v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

fn i32_tensor(dev: &Arc<Device>, v: &[i32]) -> Result<Tensor> {
    Tensor::from_bytes(dev, DType::I32, &[v.len()], &v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

enum Lin {
    F(Linear),
    I8(Int8Linear),
}

impl Lin {
    fn forward(&self, x: &Tensor, out: &Tensor) -> Result<()> {
        match self {
            Lin::F(l) => l.forward(x, out),
            Lin::I8(l) => l.forward(x, out),
        }
    }
}

struct Layer {
    n1: Tensor,
    n2: Tensor,
    s1: Tensor,
    s2: Tensor,
    qkv: Lin,
    out: Lin,
    w1: Lin,
    w2: Lin,
}

/// The decoder layers and the pixel heads on the card
struct Sol {
    dev: Arc<Device>,
    layers: Vec<Layer>,
    /// the global tokens' start: the registers and a zero token, float32 [GLOBALS, DIM]
    globals: Vec<f32>,
    norm_w: Tensor,
    norm_b: Tensor,
    /// a latent frame's 4 frames, and the one frame of a block's first latent
    proj: Linear,
    first: Linear,
}

/// The spatial windows of one temporal window that have the same number of tokens: `seqs` sequences of `len` rows from
/// row `first` of the packed order
#[derive(Debug, PartialEq)]
struct Group {
    first: usize,
    seqs: usize,
    len: usize,
}

/// One temporal window of a layer: its frames, the native blocks it overlaps, and its spatial windows packed one after
/// the other, each followed by its blocks' global rows
struct Chunk {
    t0: usize,
    t1: usize,
    blocks: Vec<usize>,
    /// packed row -> its source: token i of the chunk ((t, y, x) order from t0), or `n + 5 j + s` global s of `blocks[j]`
    from: Vec<i32>,
    /// token -> its packed row
    back: Vec<i32>,
    groups: Vec<Group>,
}

/// The temporal windows of a layer over t x h x w tokens, the odd layers' shifted
fn chunks(t: usize, h: usize, w: usize, odd: bool) -> Vec<Chunk> {
    let (s, st) = if odd { (WINDOW / 2, T_SHIFT) } else { (0, 0) };
    let spans = |len: usize, size: usize, shift: usize| -> Vec<(usize, usize)> {
        (0..(len + shift).div_ceil(size)).map(|i| ((i * size).saturating_sub(shift), ((i + 1) * size - shift).min(len))).filter(|(a, b)| a < b).collect()
    };
    let (ys, xs) = (spans(h, WINDOW, s), spans(w, WINDOW, s));
    spans(t, BLOCK, st).into_iter().map(|(t0, t1)| {
        let blocks: Vec<usize> = (t0 / BLOCK..=(t1 - 1) / BLOCK).collect();
        let n = (t1 - t0) * h * w;
        let mut windows: Vec<((usize, usize), (usize, usize))> = ys.iter().flat_map(|y| xs.iter().map(move |x| (*y, *x))).collect();
        let area = |((y0, y1), (x0, x1)): &((usize, usize), (usize, usize))| (y1 - y0) * (x1 - x0);
        windows.sort_by_key(area);
        let (mut from, mut back, mut groups) = (Vec::new(), vec![0i32; n], Vec::<Group>::new());
        for win in &windows {
            let ((y0, y1), (x0, x1)) = *win;
            let len = (t1 - t0) * area(win) + blocks.len() * GLOBALS;
            match groups.last_mut() {
                Some(g) if g.len == len => g.seqs += 1,
                _ => groups.push(Group { first: from.len(), seqs: 1, len }),
            }
            for tt in 0..t1 - t0 {
                for y in y0..y1 {
                    for x in x0..x1 {
                        let token = (tt * h + y) * w + x;
                        back[token] = from.len() as i32;
                        from.push(token as i32);
                    }
                }
            }
            from.extend((0..blocks.len() * GLOBALS).map(|g| (n + g) as i32));
        }
        Chunk { t0, t1, blocks, from, back, groups }
    }).collect()
}

/// (cos, sin) of one temporal window's tokens by their place in it: [BLOCK h w, ROT_DIM / 2, 2], local time first; a
/// window that starts at local time lt takes rows from lt h w
fn rope_table(h: usize, w: usize, odd: bool, inv_freq: &[f32]) -> Vec<f32> {
    let s = if odd { WINDOW / 2 } else { 0 };
    let c = |i: usize, n: usize| (2.0 * ((i as f64 + 0.5) / n as f64) - 1.0) * std::f64::consts::TAU;
    let mut pos = Vec::with_capacity(BLOCK * h * w * 3);
    for lt in 0..BLOCK {
        for y in 0..h {
            for x in 0..w {
                pos.extend_from_slice(&[c(lt, BLOCK), c((y + s) % WINDOW, WINDOW), c((x + s) % WINDOW, WINDOW)]);
            }
        }
    }
    rotations(&pos, inv_freq)
}

impl Sol {
    fn load(dev: &Arc<Device>, ck: &Checkpoint, threads: usize) -> Result<Sol> {
        const LIN: [&str; 4] = ["attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"];
        let blocks = format!("{PREFIX}blocks.");
        let int8 = ck.quant(&format!("{blocks}0.attn.to_qkv"))?.is_some();
        let mut big = match int8 {
            true => crate::load::load(dev, ck, threads, |n| n.strip_prefix(blocks.as_str()).and_then(|r| r.split_once('.'))
                                          .is_some_and(|(_, l)| LIN.iter().any(|x| l == format!("{x}.weight") || l == format!("{x}.weight_scale"))))?.tensors,
            false => Default::default(),
        };
        // [h0: q k v][h1: q k v] ... -> [q of every head][k ...][v ...]: the source head-part of each output one
        let order: Vec<usize> = (0..3).flat_map(|part| (0..HEADS).map(move |h| h * 3 + part)).collect();
        let regroup = |t: Tensor| -> Result<Tensor> {
            let out = Tensor::new(dev, t.dtype, &t.shape)?;
            for (dst, src) in order.iter().enumerate() {
                out.copy_rows(dst * HEAD_DIM, &t, src * HEAD_DIM, HEAD_DIM)?;
            }
            dev.wait()?;
            Ok(out)
        };
        let layers = (0..layers_in(ck)).map(|i| -> Result<Layer> {
            let p = format!("{blocks}{i}");
            let mut lin = |l: &str| -> Result<Lin> {
                let name = format!("{p}.{l}");
                let mut b = host(ck, &format!("{name}.bias"))?;
                if l == LIN[0] {
                    b = order.iter().flat_map(|s| b[s * HEAD_DIM..(s + 1) * HEAD_DIM].to_vec()).collect();
                }
                let bias = Some(f32_tensor(dev, &[b.len()], &b)?);
                let fix = |t: Tensor| if l == LIN[0] { regroup(t) } else { Ok(t) };
                Ok(match ck.quant(&name)? {
                    Some(q) => {
                        let mut take = |n: &str| big.remove(&format!("{name}.{n}")).ok_or_else(|| Error(format!("{name}.{n} was not loaded")));
                        Lin::I8(Int8Linear::new(fix(take("weight")?)?, fix(take("weight_scale")?)?, bias, q.convrot.then_some(q.group))?)
                    }
                    None => {
                        let w = format!("{name}.weight");
                        Lin::F(Linear { weight: fix(Tensor::from_bytes(dev, DType::BF16, &ck.get(&w)?.shape, &crate::denoiser::bf16_bytes(&host(ck, &w)?))?)?, bias })
                    }
                })
            };
            let (qkv, out, w1, w2) = (lin(LIN[0])?, lin(LIN[1])?, lin(LIN[2])?, lin(LIN[3])?);
            let row = |n: &str| f32_tensor(dev, &[1, DIM], &host(ck, &format!("{p}.{n}"))?);
            Ok(Layer { n1: small(dev, ck, &format!("{p}.norm1.weight"))?, n2: small(dev, ck, &format!("{p}.norm2.weight"))?, s1: row("scale1")?, s2: row("scale2")?, qkv, out, w1, w2 })
        }).collect::<Result<Vec<_>>>()?;
        let lin32 = |name: &str, outs: usize| -> Result<Linear> {
            let w = format!("{PREFIX}{name}.weight");
            if ck.get(&w)?.shape != [outs, DIM] {
                return Err(Error(format!("{}: {w} is {:?}, expected [{outs}, {DIM}]", ck.path.display(), ck.get(&w)?.shape)));
            }
            Ok(Linear { weight: f32_tensor(dev, &[outs, DIM], &host(ck, &w)?)?, bias: Some(small(dev, ck, &format!("{PREFIX}{name}.bias"))?) })
        };
        let mut globals: Vec<f32> = host(ck, &format!("{PREFIX}register_tokens"))?.iter().map(|v| crate::dtype::bf16_to_f32(crate::dtype::f32_to_bf16(*v))).collect();
        globals.resize(GLOBALS * DIM, 0.0);
        Ok(Sol {
            layers,
            globals,
            norm_w: small(dev, ck, &format!("{PREFIX}norm_out.weight"))?,
            norm_b: small(dev, ck, &format!("{PREFIX}norm_out.bias"))?,
            proj: lin32("proj_out", OUT_C * PATCH_T * PATCH * PATCH)?,
            first: lin32("first_frame_proj_out", OUT_C * PATCH * PATCH)?,
            dev: dev.clone(),
        })
    }

    /// The layers and the pixel head on the residual stream `x` (float32 [t h w, DIM], tokens in (t, y, x) order; t = 0 a
    /// block's first) -> pixels [3, frames, 16 h, 16 w] in [0, 1] and the frame count
    fn run(&self, x: Tensor, t: usize, h: usize, w: usize, tick: &mut dyn FnMut() -> Result<()>) -> Result<(Vec<f32>, usize)> {
        let dev = &self.dev;
        let gather = dev.api.moe.ok_or("the kernel library has no nsd_moe_gather_rows")?.gather_rows;
        let pick = |src: &Tensor, rows: &Tensor, n: usize, c: usize, dst: &Tensor| -> Result<()> {
            if dst.elements() < n * c || rows.elements() < n {
                return Err(Error(format!("dwd: {n} rows of {c} into {:?}", dst.shape)));
            }
            // SAFETY: n rows of c bfloat16 values; `rows` holds rows of `src` (the chunk's tables).
            dev.check(unsafe { gather(dev.ctx, src.buf.ptr().cast_const(), DType::BF16.kernel_code()?, rows.buf.ptr().cast_const().cast(), n as i64, c as i64, dst.buf.ptr()) })
        };
        let (hw, nb) = (h * w, t.div_ceil(BLOCK));
        let gs = nb * GLOBALS;
        let inv_freq: Vec<f32> = (0..ROT_DIM / 6).map(|i| 1.0 / 100f32.powf(i as f32 * 6.0 / ROT_DIM as f32)).collect();
        let parts = [false, true].map(|odd| chunks(t, h, w, odd));
        let tables = parts.iter().map(|p| p.iter().map(|c| Ok((i32_tensor(dev, &c.from)?, i32_tensor(dev, &c.back)?))).collect::<Result<Vec<_>>>()).collect::<Result<Vec<_>>>()?;
        let cs = [false, true].into_iter().map(|odd| f32_tensor(dev, &[BLOCK * hw, ROT_DIM], &rope_table(h, w, odd, &inv_freq))).collect::<Result<Vec<_>>>()?;
        let cs_g = f32_tensor(dev, &[gs, ROT_DIM], &rotations(&vec![0.0; gs * 3], &inv_freq))?;
        let ones = f32_tensor(dev, &[HEAD_DIM], &[1.0; HEAD_DIM])?;
        let g = f32_tensor(dev, &[gs, DIM], &self.globals.repeat(nb))?;

        let nmax = parts.iter().flatten().map(|c| c.back.len()).max().unwrap_or(0).max(gs);
        let packed = parts.iter().flatten().map(|c| c.from.len()).max().unwrap_or(0);
        let buf = |rows: usize, c: usize| Tensor::new(dev, DType::BF16, &[rows, c]);
        let (hb, o, y) = (buf(nmax, DIM)?, buf(nmax, DIM)?, buf(nmax, DIM)?);
        let (qkv, qkv_g, og) = (buf(nmax + 2 * GLOBALS, 3 * DIM)?, buf(gs, 3 * DIM)?, buf(gs, DIM)?);
        let (pk, att) = (buf(packed, 3 * DIM)?, buf(packed, DIM)?);
        let (f1, act) = (buf(MLP_ROWS, 8 * DIM)?, buf(MLP_ROWS, 4 * DIM)?);
        // the q, k, v rows of two native blocks (a shifted window is over two), their global rows last
        let keys = [buf(BLOCK * hw + GLOBALS, 3 * DIM)?, buf(BLOCK * hw + GLOBALS, 3 * DIM)?];
        let zero = Tensor::from_bytes(dev, DType::I32, &[nmax.max(MLP_ROWS)], &vec![0u8; nmax.max(MLP_ROWS) * 4])?;
        let part = |t, i: usize, row: usize, tokens: usize| Rows { t, offset: (row * 3 + i) * DIM, stride: 3 * DIM, tokens, heads: HEADS, dim: HEAD_DIM };

        let mlp = |xs: &Tensor, n: usize, l: &Layer| -> Result<()> {
            for r0 in (0..n).step_by(MLP_ROWS) {
                let m = MLP_ROWS.min(n - r0);
                let (xm, hm, fm, am, ym) = (xs.rows(r0, m)?, hb.rows(0, m)?, f1.rows(0, m)?, act.rows(0, m)?, y.rows(0, m)?);
                ops::rms_norm_mod(&xm, &l.n2, EPS, None, &hm)?;
                l.w1.forward(&hm, &fm)?;
                ops::swiglu(&fm, &am)?;
                l.w2.forward(&am, &ym)?;
                ops::gate_add(&xm, &ym, &*zero.rows(0, m)?, &l.s2)?;
            }
            Ok(())
        };
        for (li, l) in self.layers.iter().enumerate() {
            let odd = li % 2;
            // the last layer's global rows are never read
            let last = li + 1 == self.layers.len();
            ops::rms_norm_mod(&g, &l.n1, EPS, None, &*hb.rows(0, gs)?)?;
            l.qkv.forward(&*hb.rows(0, gs)?, &qkv_g)?;
            for i in 0..2 {
                ops::rms_rope(part(&qkv_g, i, 0, gs), &ones, EPS, &cs_g, ROT_DIM)?;
            }
            for (c, (from, back)) in parts[odd].iter().zip(&tables[odd]) {
                tick()?;
                let n = c.back.len();
                let (xc, hc) = (x.rows(c.t0 * hw, n)?, hb.rows(0, n)?);
                ops::rms_norm_mod(&xc, &l.n1, EPS, None, &hc)?;
                l.qkv.forward(&hc, &*qkv.rows(0, n)?)?;
                let angles = cs[odd].rows((c.t0 + odd * T_SHIFT) % BLOCK * hw, n)?;
                for i in 0..2 {
                    ops::rms_rope(part(&qkv, i, 0, n), &ones, EPS, &angles, ROT_DIM)?;
                }
                for (j, b) in c.blocks.iter().enumerate() {
                    qkv.copy_rows(n + j * GLOBALS, &qkv_g, b * GLOBALS, GLOBALS)?;
                    if !last {
                        let (fa, fb) = (c.t0.max(b * BLOCK), c.t1.min((b + 1) * BLOCK));
                        keys[b % 2].copy_rows((fa - b * BLOCK) * hw, &qkv, (fa - c.t0) * hw, (fb - fa) * hw)?;
                    }
                }
                pick(&qkv, from, c.from.len(), 3 * DIM, &pk)?;
                for g in &c.groups {
                    let rows = g.seqs * g.len;
                    ops::attention_batch(part(&pk, 0, g.first, rows), part(&pk, 1, g.first, rows), part(&pk, 2, g.first, rows), g.seqs, &*att.rows(g.first, rows)?)?;
                }
                pick(&att, back, n, DIM, &o)?;
                l.out.forward(&*o.rows(0, n)?, &*y.rows(0, n)?)?;
                ops::gate_add(&xc, &*y.rows(0, n)?, &*zero.rows(0, n)?, &l.s1)?;
                mlp(&xc, n, l)?;
                // the global rows over their whole block, as the stream was before this layer, once its last window gave its rows
                for b in c.blocks.iter().filter(|b| !last && c.t1 >= ((*b + 1) * BLOCK).min(t)) {
                    let (k, rows) = (&keys[b % 2], (((b + 1) * BLOCK).min(t) - b * BLOCK) * hw);
                    k.copy_rows(rows, &qkv_g, b * GLOBALS, GLOBALS)?;
                    let keys = rows + GLOBALS;
                    ops::attention_over(part(&qkv_g, 0, b * GLOBALS, GLOBALS), part(k, 1, 0, keys), part(k, 2, 0, keys), &*og.rows(b * GLOBALS, GLOBALS)?)?;
                }
            }
            if last {
                break;
            }
            l.out.forward(&og, &*y.rows(0, gs)?)?;
            ops::gate_add(&g, &*y.rows(0, gs)?, &*zero.rows(0, gs)?, &l.s1)?;
            mlp(&g, gs, l)?;
        }
        drop((hb, o, y, qkv, qkv_g, og, pk, att, f1, act, keys));
        self.pixels(&x, t, h, w, tick)
    }
}

impl Sol {
    /// The head, a latent frame at a time: layer norm, the float32 projection, the patches into frames
    fn pixels(&self, x: &Tensor, t: usize, h: usize, w: usize, tick: &mut dyn FnMut() -> Result<()>) -> Result<(Vec<f32>, usize)> {
        let dev = &self.dev;
        let (hw, count) = (h * w, frames(t));
        let (fw, plane) = (w * PATCH, hw * PATCH * PATCH);
        let mut px = vec![0f32; OUT_C * count * plane];
        let (normed, four, one) = (Tensor::new(dev, DType::F32, &[hw, DIM])?, Tensor::new(dev, DType::F32, &[hw, self.proj.outputs()])?,
                                   Tensor::new(dev, DType::F32, &[hw, self.first.outputs()])?);
        let mut at = 0;
        for ti in 0..t {
            tick()?;
            ops::layer_norm(&*x.rows(ti * hw, hw)?, DIM, Some(&self.norm_w), Some(&self.norm_b), EPS, &normed)?;
            let (v, nt) = match ti % BLOCK {
                0 => {
                    self.first.forward(&normed, &one)?;
                    (one.to_f32()?, 1)
                }
                _ => {
                    self.proj.forward(&normed, &four)?;
                    (four.to_f32()?, PATCH_T)
                }
            };
            let per = OUT_C * nt * PATCH * PATCH;
            std::thread::scope(|s| {
                for (f, dst) in px.chunks_mut(plane).enumerate() {
                    let (ch, frame) = (f / count, f % count);
                    if !(at..at + nt).contains(&frame) {
                        continue;
                    }
                    let (v, j) = (&v, ch * nt + frame - at);
                    s.spawn(move || {
                        for (tok, vals) in v.chunks_exact(per).enumerate() {
                            let (y, x) = (tok / w, tok % w);
                            for py in 0..PATCH {
                                dst[(y * PATCH + py) * fw + x * PATCH..][..PATCH].copy_from_slice(&vals[(j * PATCH + py) * PATCH..][..PATCH]);
                            }
                        }
                    });
                }
            });
            at += nt;
        }
        Ok((crate::vae::finalize(px, count, plane), count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_follow_17k_plus_5() {
        for (t, f) in [(2, 5), (7, 22), (37, 124), (72, 243), (107, 362)] {
            assert_eq!(frames(t), f);
        }
    }

    /// Every token is in exactly one window, beside the tokens at most a window away and its blocks' global rows
    #[test]
    fn the_windows_cover_every_token_once() {
        for (t, h, w) in [(37, 30, 52), (7, 20, 36), (12, 17, 33), (2, 16, 16)] {
            for odd in [false, true] {
                let cs = chunks(t, h, w, odd);
                assert_eq!((cs[0].t0, cs.last().unwrap().t1), (0, t));
                assert!(cs.windows(2).all(|p| p[0].t1 == p[1].t0));
                for c in &cs {
                    let n = (c.t1 - c.t0) * h * w;
                    assert_eq!(c.back.len(), n);
                    assert!(c.back.iter().enumerate().all(|(i, p)| c.from[*p as usize] == i as i32), "back undoes from");
                    assert_eq!(c.from.iter().filter(|f| **f < n as i32).count(), n, "once each");
                    assert!(c.blocks.len() <= 1 + odd as usize && c.blocks[0] == c.t0 / BLOCK);
                    let (mut at, mut seen) = (0, 0);
                    for g in &c.groups {
                        assert_eq!(g.first, at);
                        for s in 0..g.seqs {
                            let rows = &c.from[at + s * g.len..at + (s + 1) * g.len];
                            let (tokens, globals) = rows.split_at(g.len - c.blocks.len() * GLOBALS);
                            assert_eq!(globals, (n..n + c.blocks.len() * GLOBALS).map(|v| v as i32).collect::<Vec<_>>());
                            let ys: Vec<usize> = tokens.iter().map(|i| *i as usize % (h * w) / w).collect();
                            let xs: Vec<usize> = tokens.iter().map(|i| *i as usize % w).collect();
                            assert!(ys.iter().max().unwrap() - ys.iter().min().unwrap() < WINDOW && xs.iter().max().unwrap() - xs.iter().min().unwrap() < WINDOW);
                            seen += tokens.len();
                        }
                        at += g.seqs * g.len;
                    }
                    assert_eq!((at, seen), (c.from.len(), n));
                }
            }
        }
        // shifted: the first temporal window is 3 latent frames, then 5 over two blocks
        let c = chunks(37, 90, 160, true);
        assert_eq!((c[0].t0, c[0].t1, c[1].t0, c[1].t1, c[1].blocks.clone()), (0, 3, 3, 8, vec![0, 1]));
        // 2560x1440: 6 x 10 windows unshifted, 7 x 11 shifted
        assert_eq!(chunks(37, 90, 160, false)[0].groups.iter().map(|g| g.seqs).sum::<usize>(), 60);
        assert_eq!(c[0].groups.iter().map(|g| g.seqs).sum::<usize>(), 77);
    }
}
