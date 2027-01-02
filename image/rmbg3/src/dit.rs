//! The transformer: Bria's Fibo 2.0 (diffusers' transformer_bria_fibo2.py), Z-Image's single-stream block at 3,584
//! features (28 heads x 128), 44 of them after two refiner blocks, reading the text encoder in two ways: a perceiver
//! squeezes its states into "gist" tokens that stand before the picture's, and five injection blocks cross-attend to
//! them.
//!
//! ```text
//!   x_embedder([noisy matte's patches | picture's patches]) -> 2 refiner blocks
//!   gist = perceiver(latent_queries[:g], text[0])                    (once a picture: no timestep in it)
//!   [gist | noisy | picture] -> 44 blocks -> the noisy rows: layernorm * (1 + scale), linear -> velocity
//!   block: x += tanh(g1) * rmsnorm(attention(rmsnorm(x) * (1 + s1)))
//!          x += tanh(gate) * rmsnorm(cross_attention(rmsnorm(x), text[1 + i]))      (blocks 6, 14, 22, 30, 38; no RoPE)
//!          x += tanh(g2) * rmsnorm(w2(silu(w1 h) * w3 h)),  h = rmsnorm(x) * (1 + s2)
//! ```
//!
//! s1 g1 s2 g2 come from the timestep's embedding for the noisy rows and from timestep 0's for the clean ones (gist and
//! picture): runs of rows, so each modulated call is made a run at a time. Positions (frame, row, column): gist token j at
//! (1 + j, 0, 0), the noisy matte on frame 513, the picture on frame 514. The RoPE pairs features (2i, 2i + 1); the
//! shared kernel rotates (i, 64 + i), so q's and k's rows (and norms) are reordered at load.

use std::ffi::c_void;
use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::{Dt, Nsd};
use nextcuda_gguf::safetensors::SafeTensors;
use nextcuda_zimage::ffi::{self as zk, check, ACT_SCALE};

use crate::mat::{Mat, Weights};

pub const DIM: usize = 3584;
const HEADS: usize = 28;
const HEAD: usize = 128;
/// a patch: 2 x 2 x 32 latent channels, feature c * 4 + dy * 2 + dx
pub const PATCH_IN: usize = 128;
/// a text bundle's width: three of the encoder's layers side by side
pub const TEXT: usize = 7680;
const EPS: f32 = 1e-5;
const ADALN: usize = 256;
const AXES: [usize; 3] = [32, 48, 48];
const THETA: f64 = 256.0;
/// the blocks that read the text encoder, each its own bundle (1 + its place here; bundle 0 is the perceiver's)
pub const INJECT: [usize; 5] = [6, 14, 22, 30, 38];
/// the picture's frame is the one after the noisy matte's
const MATTE_FRAME: i64 = 513;

/// Gist tokens for `text` tokens: 256 at 256 tokens to 512 at 2,048, up to a multiple of 64
pub fn gist_count(text: usize) -> usize {
    let ratio = ((text as f64 - 256.0) / 1792.0).clamp(0.0, 1.0);
    (((256.0 + ratio * 256.0) / 64.0).ceil() as usize * 64).clamp(256, 512)
}

struct Attention {
    /// [q | k | v] of one input (a block's own), or q alone with `kv` of another
    q: Mat,
    kv: Option<Mat>,
    o: Mat,
    norm_q: DevBuf,
    norm_k: DevBuf,
}

struct Ffn {
    w13: Mat,
    w2: Mat,
}

struct Inject {
    att: Attention,
    n1: DevBuf,
    n2: DevBuf,
    /// tanh(cross_attn_gate), once a feature (the residual kernel's form)
    gate: DevBuf,
}

struct Block {
    att: Attention,
    ffn: Ffn,
    n1: DevBuf,
    n2: DevBuf,
    f1: DevBuf,
    f2: DevBuf,
    ada: (DevBuf, DevBuf),
    inject: Option<Inject>,
}

struct Perceiver {
    cross: Attention,
    own: Attention,
    ffn: Ffn,
    cn: DevBuf,
    sn: DevBuf,
    fnorm: DevBuf,
}

pub struct Dit {
    gpu: Arc<Gpu>,
    x_w: DevBuf,
    x_b: DevBuf,
    t1: (Vec<f32>, Vec<f32>),
    t2: (Vec<f32>, Vec<f32>),
    refiner: Vec<Block>,
    layers: Vec<Block>,
    queries: Vec<f32>,
    perceiver: Vec<Perceiver>,
    norm_out: DevBuf,
    final_ada: (Vec<f32>, Vec<f32>),
    final_w: DevBuf,
    final_b: DevBuf,
    pub bytes: u64,
}

/// scale1, tanh(gate1), scale2, tanh(gate2), float32 [3584] each
struct Mod([DevBuf; 4]);

/// A timestep's modulations, a block each, and the final layer's scale
pub struct Mods {
    refiner: Vec<Mod>,
    layers: Vec<Mod>,
    final_scale: DevBuf,
}

/// `n` rows from row `at`, modulated by the step's timestep (`noisy`) or by timestep 0
#[derive(Clone, Copy)]
struct Run {
    at: usize,
    n: usize,
    noisy: bool,
}

/// What the text encoder gives the transformer, once a picture
pub struct Text {
    pub gist: DevBuf,
    pub gists: usize,
    tokens: usize,
    /// the injection blocks' [k | v], k normed, half scaled by ACT_SCALE
    kv: Vec<DevBuf>,
}

/// Intermediates for a check: (name, values)
pub type Grabs = Vec<(String, Vec<f32>)>;

fn rope_perm(j: usize) -> usize {
    if j < HEAD / 2 { 2 * j } else { 2 * (j - HEAD / 2) + 1 }
}

/// [q | k | v]'s rows: q's and k's in the rotation kernel's order, v's as they are
fn qkv_row(r: usize) -> usize {
    if r < 2 * DIM { r / HEAD * HEAD + rope_perm(r % HEAD) } else { r }
}

/// (cos, sin) a token and pair for positions (frame, row, column)
pub fn rope_table(idx: &[[i64; 3]]) -> Vec<f32> {
    let inv: Vec<(usize, f64)> = AXES.iter().enumerate()
        .flat_map(|(a, d)| (0..d / 2).map(move |i| (a, 1.0 / THETA.powf(2.0 * i as f64 / *d as f64)))).collect();
    idx.iter().flat_map(|p| inv.iter().flat_map(move |(a, f)| {
        let t = p[*a] as f64 * f;
        [t.cos() as f32, t.sin() as f32]
    })).collect()
}

fn host_linear(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).zip(b).map(|(row, bi)| row.iter().zip(x).map(|(a, c)| *a as f64 * *c as f64).sum::<f64>() as f32 + bi).collect()
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x /= 1.0 + (-*x).exp());
}

fn half_at(b: &DevBuf, n: usize) -> *mut c_void {
    b.ptr().cast::<u16>().wrapping_add(n).cast()
}

fn f_at(b: &DevBuf, n: usize) -> *mut f32 {
    b.fp().wrapping_add(n)
}

/// A pass's buffers, for up to `rows` rows
struct Tmp {
    h: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    /// float32: a projection's output (q | k | v at the widest)
    of: DevBuf,
    gp: DevBuf,
    act: DevBuf,
}

impl Tmp {
    fn new(gpu: &Arc<Gpu>, rows: usize, ffn: usize) -> Result<Tmp> {
        Ok(Tmp {
            h: DevBuf::new(gpu, rows * DIM * 2)?,
            qkv: DevBuf::new(gpu, rows * 3 * DIM * 2)?,
            att: DevBuf::new(gpu, rows * DIM * 2)?,
            of: DevBuf::f32(gpu, rows * 3 * DIM)?,
            gp: DevBuf::new(gpu, rows * 2 * ffn * 2)?,
            act: DevBuf::new(gpu, rows * ffn * 2)?,
        })
    }
}

impl Dit {
    pub fn load(st: &SafeTensors, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Dit> {
        let t0 = std::time::Instant::now();
        let gpu = nsd.gpu.clone();
        let w = Weights::new(st, &gpu);
        let perm = |name: &str| -> Result<DevBuf> {
            let v = w.host(name)?;
            DevBuf::from_f32(&gpu, &(0..v.len()).map(|j| v[rope_perm(j)]).collect::<Vec<_>>())
        };
        let ffn = |p: &str| -> Result<Ffn> {
            let f = Ffn { w13: w.mat(&format!("{p}.w13"), None)?, w2: w.mat(&format!("{p}.w2"), None)? };
            if f.w13.n != 2 * f.w2.k || f.w2.n != DIM || f.w13.k != DIM {
                return Err(Error(format!("{p}: [{}, {}] and [{}, {}] are not a gated MLP of {DIM}", f.w13.n, f.w13.k, f.w2.n, f.w2.k)));
            }
            Ok(f)
        };
        // q alone and the text's (or its own rows') k | v: no positions, so no reordering
        let apart = |p: &str| -> Result<Attention> {
            Ok(Attention {
                q: w.mat(&format!("{p}.to_q"), None)?,
                kv: Some(w.mat(&format!("{p}.to_kv"), None)?),
                o: w.mat(&format!("{p}.to_out"), None)?,
                norm_q: w.vec(&format!("{p}.norm_q.weight"))?,
                norm_k: w.vec(&format!("{p}.norm_k.weight"))?,
            })
        };
        let block = |p: &str, inject: bool| -> Result<Block> {
            Ok(Block {
                att: Attention {
                    q: w.mat(&format!("{p}.attention.qkv"), Some(&qkv_row))?,
                    kv: None,
                    o: w.mat(&format!("{p}.attention.out"), None)?,
                    norm_q: perm(&format!("{p}.attention.q_norm.weight"))?,
                    norm_k: perm(&format!("{p}.attention.k_norm.weight"))?,
                },
                ffn: ffn(&format!("{p}.feed_forward"))?,
                n1: w.vec(&format!("{p}.attention_norm1.weight"))?,
                n2: w.vec(&format!("{p}.attention_norm2.weight"))?,
                f1: w.vec(&format!("{p}.ffn_norm1.weight"))?,
                f2: w.vec(&format!("{p}.ffn_norm2.weight"))?,
                ada: (w.vec(&format!("{p}.adaLN_modulation.0.weight"))?, w.vec(&format!("{p}.adaLN_modulation.0.bias"))?),
                inject: if inject {
                    let g = w.host(&format!("{p}.cross_attn_gate"))?;
                    let g = g.first().ok_or_else(|| Error(format!("{p}: an empty cross_attn_gate")))?.tanh();
                    Some(Inject {
                        att: apart(&format!("{p}.cross_attention"))?,
                        n1: w.vec(&format!("{p}.cross_attn_norm1.weight"))?,
                        n2: w.vec(&format!("{p}.cross_attn_norm2.weight"))?,
                        gate: DevBuf::from_f32(&gpu, &vec![g; DIM])?,
                    })
                } else {
                    None
                },
            })
        };
        let count = |pre: &str, post: &str| (0..).take_while(|i| st.tensor(&format!("{pre}.{i}.{post}")).is_some()).count();
        let (nl, nr, np) = (count("layers", "attention.qkv.weight"), count("noise_refiner", "attention.qkv.weight"), count("perceiver.layers", "ffn.w2.weight"));
        if (nl, nr, np) != (44, 2, 2) {
            return Err(Error(format!("{}: {nl} blocks, {nr} refiners, {np} perceiver layers, not RMBG-3.0's 44, 2, 2 (rmbg3_int8_convrot.safetensors)", st.path.display())));
        }
        let pair = |n: &str| -> Result<(Vec<f32>, Vec<f32>)> { Ok((w.host(&format!("{n}.weight"))?, w.host(&format!("{n}.bias"))?)) };
        let mut dit = Dit {
            gpu: gpu.clone(),
            x_w: w.vec("x_embedder.weight")?,
            x_b: w.vec("x_embedder.bias")?,
            t1: pair("t_embedder.mlp.0")?,
            t2: pair("t_embedder.mlp.2")?,
            refiner: (0..nr).map(|i| block(&format!("noise_refiner.{i}"), false)).collect::<Result<_>>()?,
            layers: (0..nl).map(|i| block(&format!("layers.{i}"), INJECT.contains(&i))).collect::<Result<_>>()?,
            queries: w.host("perceiver.latent_queries")?,
            perceiver: (0..np).map(|i| {
                let p = format!("perceiver.layers.{i}");
                Ok(Perceiver {
                    cross: apart(&format!("{p}.cross_attention"))?,
                    own: apart(&format!("{p}.self_attention"))?,
                    ffn: ffn(&format!("{p}.ffn"))?,
                    cn: w.vec(&format!("{p}.cross_attn_norm.weight"))?,
                    sn: w.vec(&format!("{p}.self_attn_norm.weight"))?,
                    fnorm: w.vec(&format!("{p}.ffn_norm.weight"))?,
                })
            }).collect::<Result<_>>()?,
            norm_out: w.vec("perceiver.norm_out.weight")?,
            final_ada: pair("final_layer.adaLN_modulation.1")?,
            final_w: w.vec("final_layer.linear.weight")?,
            final_b: w.vec("final_layer.linear.bias")?,
            bytes: 0,
        };
        dit.bytes = w.bytes.get();
        log(format!("rmbg3 dit: {nl} blocks ({:.2} GiB, int8) on {} in {:.1} s", dit.bytes as f64 / (1u64 << 30) as f64, gpu.name, t0.elapsed().as_secs_f64()));
        Ok(dit)
    }

    fn ffn_width(&self) -> usize {
        self.layers[0].ffn.w2.k
    }

    /// The modulations at timestep `t` (the noise level times 1,000)
    pub fn mods(&self, nsd: &Nsd, t: f64) -> Result<Mods> {
        let mut e = vec![0f32; ADALN];
        for i in 0..ADALN / 2 {
            let a = t * (-(10000f64).ln() * i as f64 / (ADALN / 2) as f64).exp();
            e[i] = a.cos() as f32;
            e[ADALN / 2 + i] = a.sin() as f32;
        }
        let mut h = host_linear(&self.t1.0, &self.t1.1, &e);
        silu(&mut h);
        let mut emb = host_linear(&self.t2.0, &self.t2.1, &h);
        let gpu = &self.gpu;
        let ed = DevBuf::from_f32(gpu, &emb)?;
        let one = |b: &Block| -> Result<Mod> {
            let out = DevBuf::f32(gpu, 4 * DIM)?;
            nsd.linear(ed.ptr(), Dt::F32, 1, ADALN, b.ada.0.ptr(), 4 * DIM, b.ada.1.ptr(), out.ptr(), Dt::F32)?;
            nsd.wait()?;
            let v = out.to_f32()?;
            let tanh = |x: &[f32]| x.iter().map(|v| v.tanh()).collect::<Vec<f32>>();
            Ok(Mod([DevBuf::from_f32(gpu, &v[..DIM])?, DevBuf::from_f32(gpu, &tanh(&v[DIM..2 * DIM]))?, DevBuf::from_f32(gpu, &v[2 * DIM..3 * DIM])?,
                    DevBuf::from_f32(gpu, &tanh(&v[3 * DIM..]))?]))
        };
        let (refiner, layers) = (self.refiner.iter().map(one).collect::<Result<_>>()?, self.layers.iter().map(one).collect::<Result<_>>()?);
        silu(&mut emb);
        Ok(Mods { refiner, layers, final_scale: DevBuf::from_f32(gpu, &host_linear(&self.final_ada.0, &self.final_ada.1, &emb))? })
    }

    /// t.h [m, DIM] half = rmsnorm(x [m, DIM] float32)
    fn norm(&self, x: &DevBuf, m: usize, w: &DevBuf, t: &Tmp) -> Result<()> {
        // SAFETY: x holds m x DIM floats, t.h as many halves, w DIM floats.
        check(unsafe { (zk::api()?.rms_mod)(self.gpu.raw(), x.fp(), m as i64, DIM as i64, w.fp(), EPS, std::ptr::null(), t.h.ptr()) }, "norm")
    }

    /// `n` float32 values of t.of into half at `out`, scaled into half's range
    fn to_half(&self, t: &Tmp, m: usize, n: usize, out: *mut c_void) -> Result<()> {
        // SAFETY: t.of holds m x n floats (n at most 3 DIM), out m x n halves.
        check(unsafe { (zk::api()?.to_half_rows)(self.gpu.raw(), t.of.fp(), m as i64, n as i64, ACT_SCALE, out, n as i64) }, "to half")
    }

    /// k | v of `src` (half [n, kv.k]) as the attention reads them: half [n, 2 DIM] scaled by ACT_SCALE, k normed
    fn kv_of(&self, nsd: &Nsd, a: &Attention, src: *const c_void, n: usize, t: &Tmp) -> Result<DevBuf> {
        let kv = a.kv.as_ref().ok_or_else(|| Error("an attention without its own k | v".into()))?;
        kv.apply(nsd, src, n, t.of.ptr(), Dt::F32)?;
        let out = DevBuf::new(&self.gpu, n * 2 * DIM * 2)?;
        self.to_half(t, n, 2 * DIM, out.ptr())?;
        nsd.rms_rope(out.ptr(), Dt::F16, n, HEADS, HEAD, 2 * DIM, a.norm_k.ptr(), EPS * ACT_SCALE * ACT_SCALE, std::ptr::null(), 0)?;
        Ok(out)
    }

    /// t.of [m, DIM] float32 = the attention of t.h's rows over `kv` [n, 2 DIM] (`kv_of`), no positions
    fn cross(&self, nsd: &Nsd, a: &Attention, m: usize, kv: &DevBuf, n: usize, t: &Tmp) -> Result<()> {
        a.q.apply(nsd, t.h.ptr(), m, t.of.ptr(), Dt::F32)?;
        self.to_half(t, m, DIM, t.qkv.ptr())?;
        nsd.rms_rope(t.qkv.ptr(), Dt::F16, m, HEADS, HEAD, DIM, a.norm_q.ptr(), EPS * ACT_SCALE * ACT_SCALE, std::ptr::null(), 0)?;
        nsd.flash_attention(t.qkv.ptr(), m, DIM, kv.ptr(), half_at(kv, DIM), n, 2 * DIM, HEADS, HEADS, t.att.ptr())?;
        self.out(nsd, a, m, t)
    }

    fn out(&self, nsd: &Nsd, a: &Attention, m: usize, t: &Tmp) -> Result<()> {
        a.o.apply(nsd, t.att.ptr(), m, t.of.ptr(), Dt::F32)?;
        nsd.scale(t.of.ptr(), m * DIM, 1.0 / ACT_SCALE)
    }

    /// t.of [m, DIM] float32 = w2(silu(w1 h) * w3 h) of t.h's rows
    fn ffn(&self, nsd: &Nsd, f: &Ffn, m: usize, t: &Tmp) -> Result<()> {
        f.w13.apply(nsd, t.h.ptr(), m, t.gp.ptr(), Dt::F16)?;
        // the gated product leaves half's range in Z-Image's MLPs: scaled down, multiplied back after w2
        zk::swiglu(&self.gpu, t.gp.ptr(), m, f.w2.k, t.act.ptr())?;
        f.w2.apply(nsd, t.act.ptr(), m, t.of.ptr(), Dt::F32)?;
        nsd.scale(t.of.ptr(), m * DIM, 1.0 / ACT_SCALE)
    }

    /// t.h = rmsnorm(x) * (1 + scale), a run at a time (`which`: 0 the attention's, 2 the MLP's)
    fn norm_runs(&self, x: &DevBuf, w: &DevBuf, runs: &[Run], noisy: &Mod, clean: &Mod, which: usize, t: &Tmp) -> Result<()> {
        for r in runs {
            let s = &(if r.noisy { noisy } else { clean }).0[which];
            // SAFETY: the run's rows are inside x and t.h; w and s hold DIM floats.
            check(unsafe { (zk::api()?.rms_mod)(self.gpu.raw(), f_at(x, r.at * DIM), r.n as i64, DIM as i64, w.fp(), EPS, s.fp(), half_at(&t.h, r.at * DIM)) }, "norm")?;
        }
        Ok(())
    }

    /// x += gate * rmsnorm(t.of), a run at a time
    fn add_runs(&self, x: &DevBuf, m: usize, w: &DevBuf, runs: &[Run], noisy: &Mod, clean: &Mod, which: usize, t: &Tmp) -> Result<()> {
        self.norm(&t.of, m, w, t)?;
        for r in runs {
            let g = &(if r.noisy { noisy } else { clean }).0[which];
            // SAFETY: as above.
            check(unsafe { (zk::api()?.gate_add)(self.gpu.raw(), f_at(x, r.at * DIM), r.n as i64, DIM as i64, half_at(&t.h, r.at * DIM), g.fp()) }, "gate")?;
        }
        Ok(())
    }

    /// One block over x float32 [m, DIM] in place; `text`: the injection's k | v and its rows
    #[allow(clippy::too_many_arguments)]
    fn block(&self, nsd: &Nsd, b: &Block, x: &DevBuf, m: usize, cs: &DevBuf, runs: &[Run], noisy: &Mod, clean: &Mod, text: Option<(&DevBuf, usize)>, t: &Tmp) -> Result<()> {
        self.norm_runs(x, &b.n1, runs, noisy, clean, 0, t)?;
        b.att.q.apply(nsd, t.h.ptr(), m, t.of.ptr(), Dt::F32)?;
        self.to_half(t, m, 3 * DIM, t.qkv.ptr())?;
        // (the norm of q s with eps s^2 is the norm of q with eps: the scale into half's range is exact)
        let eps = EPS * ACT_SCALE * ACT_SCALE;
        nsd.rms_rope(t.qkv.ptr(), Dt::F16, m, HEADS, HEAD, 3 * DIM, b.att.norm_q.ptr(), eps, cs.ptr(), HEAD)?;
        nsd.rms_rope(half_at(&t.qkv, DIM), Dt::F16, m, HEADS, HEAD, 3 * DIM, b.att.norm_k.ptr(), eps, cs.ptr(), HEAD)?;
        nsd.flash_attention(t.qkv.ptr(), m, 3 * DIM, half_at(&t.qkv, DIM), half_at(&t.qkv, 2 * DIM), m, 3 * DIM, HEADS, HEADS, t.att.ptr())?;
        self.out(nsd, &b.att, m, t)?;
        self.add_runs(x, m, &b.n2, runs, noisy, clean, 1, t)?;
        if let (Some(i), Some((kv, n))) = (&b.inject, text) {
            self.norm(x, m, &i.n1, t)?;
            self.cross(nsd, &i.att, m, kv, n, t)?;
            self.norm(&t.of, m, &i.n2, t)?;
            // SAFETY: x holds m x DIM floats, t.h as many halves, the gate DIM floats.
            check(unsafe { (zk::api()?.gate_add)(self.gpu.raw(), x.fp(), m as i64, DIM as i64, t.h.ptr(), i.gate.fp()) }, "gate")?;
        }
        self.norm_runs(x, &b.f1, runs, noisy, clean, 2, t)?;
        self.ffn(nsd, &b.ffn, m, t)?;
        self.add_runs(x, m, &b.f2, runs, noisy, clean, 3, t)
    }

    /// The text encoder's bundles (6 of [tokens, 7680] float32: the perceiver's, then the injection blocks') as the
    /// blocks read them
    pub fn text(&self, nsd: &Nsd, bundles: &[Vec<f32>]) -> Result<Text> {
        let gpu = &self.gpu;
        let n = bundles.first().map_or(0, |b| b.len() / TEXT);
        if bundles.len() != 1 + INJECT.len() || n == 0 || bundles.iter().any(|b| b.len() != n * TEXT) {
            return Err(Error(format!("{} text bundles; {} of [tokens, {TEXT}] are read", bundles.len(), 1 + INJECT.len())));
        }
        let gists = gist_count(n);
        let t = Tmp::new(gpu, gists.max(n), self.ffn_width())?;
        let half = |v: &[f32]| -> Result<DevBuf> {
            let f = DevBuf::from_f32(gpu, v)?;
            let out = DevBuf::new(gpu, v.len() * 2)?;
            nsd.dequant(f.ptr(), 0, v.len(), out.ptr(), Dt::F16)?;
            nsd.wait()?;
            Ok(out)
        };
        let first = half(&bundles[0])?;
        let x = DevBuf::from_f32(gpu, &self.queries[..gists * DIM])?;
        let add = || -> Result<()> {
            // SAFETY: both hold gists x DIM floats.
            check(unsafe { (zk::api()?.axpy)(gpu.raw(), x.fp(), t.of.fp(), (gists * DIM) as i64, 1.0) }, "residual")
        };
        for p in &self.perceiver {
            let kv = self.kv_of(nsd, &p.cross, first.ptr(), n, &t)?;
            self.norm(&x, gists, &p.cn, &t)?;
            self.cross(nsd, &p.cross, gists, &kv, n, &t)?;
            add()?;
            self.norm(&x, gists, &p.sn, &t)?;
            let own = self.kv_of(nsd, &p.own, t.h.ptr(), gists, &t)?;
            self.cross(nsd, &p.own, gists, &own, gists, &t)?;
            add()?;
            self.norm(&x, gists, &p.fnorm, &t)?;
            self.ffn(nsd, &p.ffn, gists, &t)?;
            add()?;
            nsd.wait()?;
        }
        self.norm(&x, gists, &self.norm_out, &t)?;
        // SAFETY: gists x DIM halves in, as many floats out.
        check(unsafe { (zk::api()?.to_float)(gpu.raw(), t.h.ptr(), x.fp(), (gists * DIM) as i64) }, "gist")?;
        let mut kv = Vec::new();
        for (i, b) in INJECT.iter().zip(&bundles[1..]) {
            let inj = self.layers[*i].inject.as_ref().ok_or_else(|| Error(format!("block {i} reads no text")))?;
            let src = half(b)?;
            kv.push(self.kv_of(nsd, &inj.att, src.ptr(), n, &t)?);
            nsd.wait()?;
        }
        Ok(Text { gist: x, gists, tokens: n, kv })
    }

    /// The velocity [hh * ww, 128] float32 for the noisy matte's patches `lat` beside the picture's patches `pic`
    /// (float32 [hh * ww, 128] both), at a step's modulations and timestep 0's
    #[allow(clippy::too_many_arguments)]
    pub fn velocity(&self, nsd: &Nsd, text: &Text, lat: &DevBuf, pic: &DevBuf, hw: (usize, usize), noisy: &Mods, clean: &Mods, mut grabs: Option<&mut Grabs>) -> Result<DevBuf> {
        let gpu = &self.gpu;
        let n = hw.0 * hw.1;
        let g = text.gists;
        let s = g + 2 * n;
        let x = DevBuf::f32(gpu, s * DIM)?;
        // the picture's two parts in their places after the gist's; the refiner runs over them alone
        for (i, p) in [lat, pic].into_iter().enumerate() {
            nsd.linear(p.ptr(), Dt::F32, n, PATCH_IN, self.x_w.ptr(), DIM, self.x_b.ptr(), f_at(&x, (g + i * n) * DIM).cast(), Dt::F32)?;
        }
        let at = |frame: i64| (0..n).map(move |i| [frame, (i / hw.1) as i64, (i % hw.1) as i64]);
        let idx: Vec<[i64; 3]> = (0..g).map(|j| [1 + j as i64, 0, 0]).chain(at(MATTE_FRAME)).chain(at(MATTE_FRAME + 1)).collect();
        let cs = DevBuf::from_f32(gpu, &rope_table(&idx))?;
        let t = Tmp::new(gpu, s, self.ffn_width())?;
        let images = x.view(g * DIM * 4, 2 * n * DIM * 4)?;
        let cs_images = cs.view(g * HEAD * 4, 2 * n * HEAD * 4)?;
        let runs = [Run { at: 0, n, noisy: true }, Run { at: n, n, noisy: false }];
        for (i, b) in self.refiner.iter().enumerate() {
            self.block(nsd, b, &images, 2 * n, &cs_images, &runs, &noisy.refiner[i], &clean.refiner[i], None, &t)?;
        }
        if let Some(gr) = grabs.as_deref_mut() {
            nsd.wait()?;
            gr.push(("nr_out".into(), images.to_f32()?));
        }
        x.copy_within(0, &text.gist, 0, g * DIM * 4)?;
        let runs = [Run { at: 0, n: g, noisy: false }, Run { at: g, n, noisy: true }, Run { at: g + n, n, noisy: false }];
        for (i, b) in self.layers.iter().enumerate() {
            let inj = INJECT.iter().position(|l| *l == i).map(|j| (&text.kv[j], text.tokens));
            self.block(nsd, b, &x, s, &cs, &runs, &noisy.layers[i], &clean.layers[i], inj, &t)?;
            if let Some(gr) = grabs.as_deref_mut().filter(|_| [0, 5, 6, 14, 30, 43].contains(&i)) {
                nsd.wait()?;
                gr.push((format!("l{i:02}_out"), x.to_f32()?));
            }
        }
        // SAFETY: the noisy rows, n x DIM each way; the scale DIM floats.
        check(unsafe { (zk::api()?.ln_mod)(gpu.raw(), f_at(&x, g * DIM), n as i64, DIM as i64, 1e-6, noisy.final_scale.fp(), t.h.ptr()) }, "final norm")?;
        check(unsafe { (zk::api()?.to_float)(gpu.raw(), t.h.ptr(), t.of.fp(), (n * DIM) as i64) }, "to float")?;
        let v = DevBuf::f32(gpu, n * PATCH_IN)?;
        nsd.linear(t.of.ptr(), Dt::F32, n, DIM, self.final_w.ptr(), PATCH_IN, self.final_b.ptr(), v.ptr(), Dt::F32)?;
        nsd.wait()?;
        Ok(v)
    }
}

/// Latents [32, h, w] (h, w even) as patches [h/2 * w/2, 128]: feature c * 4 + dy * 2 + dx
pub fn patchify(lat: &[f32], h: usize, w: usize) -> Vec<f32> {
    let (hh, ww) = (h / 2, w / 2);
    let mut out = vec![0f32; hh * ww * PATCH_IN];
    for (i, v) in out.iter_mut().enumerate() {
        let (p, f) = (i / PATCH_IN, i % PATCH_IN);
        let (c, dy, dx) = (f / 4, f / 2 % 2, f % 2);
        *v = lat[c * h * w + (p / ww * 2 + dy) * w + p % ww * 2 + dx];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gist_counts_are_the_references() {
        assert_eq!(gist_count(10), 256);
        assert_eq!(gist_count(256), 256);
        assert_eq!(gist_count(257), 320);
        assert_eq!(gist_count(650), 320);
        assert_eq!(gist_count(2048), 512);
        assert_eq!(gist_count(9000), 512);
    }

    #[test]
    fn patches_hold_a_channels_four_pixels_together() {
        let (h, w) = (4, 6);
        let lat: Vec<f32> = (0..32 * h * w).map(|i| i as f32).collect();
        let p = patchify(&lat, h, w);
        // patch (1, 2), channel 3, pixel (1, 0) of it: row 3, column 4
        assert_eq!(p[(3 + 2) * PATCH_IN + 3 * 4 + 2], (3 * h * w + 3 * w + 4) as f32);
    }

    #[test]
    fn positions_turn_their_own_axes_pairs() {
        let cs = rope_table(&[[3, 0, 0], [0, 5, 0]]);
        assert_eq!(cs.len(), 2 * HEAD);
        assert!((cs[0] - 3f32.cos()).abs() < 1e-6 && (cs[1] - 3f32.sin()).abs() < 1e-6);
        assert!((cs[2 * 16] - 1.0).abs() < 1e-6);
        assert!((cs[HEAD + 2 * 16] - 5f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn q_and_k_rows_are_reordered_and_v_is_not() {
        assert_eq!((qkv_row(0), qkv_row(1), qkv_row(64), qkv_row(HEAD + 65)), (0, 2, 1, HEAD + 3));
        assert_eq!(qkv_row(2 * DIM + 5), 2 * DIM + 5);
    }
}
