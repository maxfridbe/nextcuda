//! The transformer: Cosmos3's packed mixture-of-transformers (diffusers' transformer_cosmos3.py
//! `Cosmos3OmniTransformer`, Edge's Nemotron-dense backbone): 28 layers of 2,048 features, 16 query heads over 8
//! key/value heads of 128, squared-ReLU MLPs of 9,216, every layer twice - an understanding pathway for the text and a
//! generation pathway for the latent tokens, each with its own weights.
//!
//! ```text
//!   und (text, causal):  x += to_out(attn_causal(rope(to_q(n)), rope(to_k(n)), to_v(n))),  n = rms(x)
//!                        x += down(relu(up(rms(x)))^2)
//!   gen (latents, full): x += to_add_out(attn([rope(norm_q(add_q(n)))], [K_und ; rope(norm_k(add_k(n)))], [V_und ; add_v(n)]))
//!                        x += down_gen(relu(up_gen(rms_gen(x)))^2)
//!   K_und = rope(k_norm_und_for_gen(to_k(n_und))) per layer, V_und = to_v(n_und)
//! ```
//!
//! The text never attends to the latents, so its pathway's keys and values for the generation are the same at every
//! step and in both guidance passes of a prompt: `prefill` runs the text once and keeps them (`Prefix`), and a step
//! runs only the generation pathway over the latent tokens. The reference reruns the text every pass.
//!
//! Inputs of the generation pathway: the latents' 2 x 2 patches (192 = 48 x 4 features, (p, q, c) order) through
//! proj_in, plus the timestep's embedding (a 256-wide sinusoid of t / 1000 through two float32 linears) on the noisy
//! frames' tokens; out: norm_moe_gen, proj_out on the noisy frames' rows. Everything bfloat16, as the reference runs it.

use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::{none, Dt, Nsd};

use crate::ffi;
use crate::pool::{PBuf, Pool};
use crate::weights::{self, Weights};

pub const DIM: usize = 2048;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 8;
pub const HEAD: usize = 128;
pub const KV: usize = KV_HEADS * HEAD;
pub const FFN: usize = 9216;
pub const LAYERS: usize = 28;
pub const LATENT: usize = 48;
pub const PATCH: usize = 2;
pub const PATCH_IN: usize = LATENT * PATCH * PATCH;
pub const EPS: f32 = 1e-5;
pub const VOCAB: usize = 131072;
pub const ACTION_DIM: usize = 64;
pub const DOMAINS: usize = 32;
pub const TIMESTEP_SCALE: f32 = 0.001;

/// A bfloat16 matrix [n, k] on the card, with its float32 bias
pub struct Lin {
    pub w: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
}

impl Lin {
    fn load(wt: &Weights, gpu: &Arc<Gpu>, name: &str, bias: Option<&str>) -> Result<Lin> {
        let s = wt.shape(name)?;
        if s.len() != 2 {
            return Err(Error(format!("{name}: shape {s:?}")));
        }
        let b = match bias {
            Some(b) => Some(wt.f32_dev(gpu, b)?),
            None => None,
        };
        Ok(Lin { w: wt.bf16(gpu, name)?, b, n: s[0] as usize, k: s[1] as usize })
    }

    /// out [m, n] (out_dt) = x [m, k] bfloat16 . w^T + b
    pub fn apply(&self, nsd: &Nsd, x: *const std::ffi::c_void, m: usize, out: *mut std::ffi::c_void, out_dt: Dt) -> Result<()> {
        let b: *const std::ffi::c_void = self.b.as_ref().map_or(std::ptr::null(), |b| b.ptr());
        nsd.linear(x, Dt::BF16, m, self.k, self.w.ptr(), self.n, b, out, out_dt)
    }

    pub fn bytes(&self) -> u64 {
        self.w.len as u64 + self.b.as_ref().map_or(0, |b| b.len as u64)
    }
}

/// One pathway's half of a layer
pub struct Half {
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub o: Lin,
    pub up: Lin,
    pub down: Lin,
    pub n1: DevBuf,
    pub n2: DevBuf,
}

pub struct Layer {
    pub und: Half,
    pub gen: Half,
    pub norm_q_gen: DevBuf,
    pub norm_k_gen: DevBuf,
    pub k_norm_und_for_gen: DevBuf,
}

/// The action heads (Edge has them): per embodiment domain a [64 -> 2048] and a [2048 -> 64] linear, and the
/// modality's embedding
pub struct ActionHeads {
    /// fc rows [32, 64 * 2048] (each domain's [in 64, out 2048] row-major), bias [32, 2048]
    pub in_fc: Vec<u8>,
    pub in_b: Vec<f32>,
    pub out_fc: Vec<u8>,
    pub out_b: Vec<f32>,
    pub embed: Vec<f32>,
}

pub struct Dit {
    pub gpu: Arc<Gpu>,
    pub pool: Arc<Pool>,
    pub layers: Vec<Layer>,
    pub norm_und: DevBuf,
    pub norm_gen: DevBuf,
    pub proj_in: Lin,
    pub proj_out: Lin,
    /// the timestep embedder, float32 on the host: linear_1 [2048, 256] + b, linear_2 [2048, 2048] + b
    t1: (Vec<f32>, Vec<f32>),
    t2: (Vec<f32>, Vec<f32>),
    pub wt: Weights,
    pub actions: Option<ActionHeads>,
    pub bytes: u64,
}

/// The text's pathway once a prompt: each layer's keys (as the generation sees them, roped) and values, bfloat16
/// [rows, 1024]; and the text's last hidden rows when asked (the reasoner's)
pub struct Prefix {
    pub rows: usize,
    pub k: Vec<DevBuf>,
    pub v: Vec<DevBuf>,
    /// where the vision tokens' t starts (the text's last + 1 + 15,000)
    pub vision_offset: f32,
    pub last: Option<DevBuf>,
}

/// The generation pathway's tokens for a pass: their positions' rotation table and where the noisy rows are
pub struct GenLayout {
    pub rows: usize,
    pub cs: DevBuf,
    /// the rows that are noisy (get the timestep's embedding, give a velocity): [row0, row0 + n)
    pub noisy: (usize, usize),
}

/// Intermediates kept for a check (the gen rows after layers 0, 13, 27 and the final norm)
#[derive(Default)]
pub struct Taps {
    pub want: bool,
    pub gen_in: Vec<f32>,
    pub layers: Vec<(usize, Vec<f32>)>,
    pub norm: Vec<f32>,
    pub und_k0: Vec<f32>,
    pub t_emb: Vec<f32>,
    /// the first step's velocities [48, t, h, w]: the prompt's, the negative's, the guided one
    pub v_cond: Vec<f32>,
    pub v_uncond: Vec<f32>,
    pub v: Vec<f32>,
    /// the starting latents (the held frames' latents, noise elsewhere)
    pub start: Vec<f32>,
    /// the latents after each step (`steps`: kept when the check asks)
    pub steps: Vec<Vec<f32>>,
    pub keep_steps: bool,
}

fn f32_dev(wt: &Weights, gpu: &Arc<Gpu>, name: &str) -> Result<DevBuf> {
    wt.f32_dev(gpu, name)
}

impl Half {
    fn load(wt: &Weights, gpu: &Arc<Gpu>, l: usize, gen: bool) -> Result<Half> {
        let p = format!("layers.{l}.");
        let a = format!("{p}self_attn.");
        let (q, k, v, o) = if gen { ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out") } else { ("to_q", "to_k", "to_v", "to_out") };
        let (mlp, n1, n2) = if gen {
            ("mlp_moe_gen", "input_layernorm_moe_gen", "post_attention_layernorm_moe_gen")
        } else {
            ("mlp", "input_layernorm", "post_attention_layernorm")
        };
        Ok(Half {
            q: Lin::load(wt, gpu, &format!("{a}{q}.weight"), None)?,
            k: Lin::load(wt, gpu, &format!("{a}{k}.weight"), None)?,
            v: Lin::load(wt, gpu, &format!("{a}{v}.weight"), None)?,
            o: Lin::load(wt, gpu, &format!("{a}{o}.weight"), None)?,
            up: Lin::load(wt, gpu, &format!("{p}{mlp}.up_proj.weight"), None)?,
            down: Lin::load(wt, gpu, &format!("{p}{mlp}.down_proj.weight"), None)?,
            n1: f32_dev(wt, gpu, &format!("{p}{n1}.weight"))?,
            n2: f32_dev(wt, gpu, &format!("{p}{n2}.weight"))?,
        })
    }

    fn bytes(&self) -> u64 {
        [&self.q, &self.k, &self.v, &self.o, &self.up, &self.down].iter().map(|l| l.bytes()).sum()
    }
}

/// Work buffers for a pass of `m` rows over `kv` key rows
struct Work {
    x: PBuf,
    n: PBuf,
    q: PBuf,
    k: PBuf,
    v: PBuf,
    a: PBuf,
    h: PBuf,
}

impl Work {
    fn new(pool: &Arc<Pool>, m: usize, kv: usize) -> Result<Work> {
        Ok(Work {
            x: pool.get(m * DIM * 2)?,
            n: pool.get(m * DIM * 2)?,
            q: pool.get(m * DIM * 2)?,
            k: pool.get(kv * KV * 2)?,
            v: pool.get(kv * KV * 2)?,
            a: pool.get(m * DIM * 2)?,
            h: pool.get(m * FFN * 2)?,
        })
    }
}

/// The 256-wide sinusoid of a timestep (diffusers' get_timestep_embedding: flip_sin_to_cos, shift 0), float32
pub fn sinusoid(t: f32) -> Vec<f32> {
    let half = 128;
    let mut e = vec![0f32; 256];
    let l = (10000f64).ln() as f32;
    for i in 0..half {
        let ex = -l * (i as f32) / (half as f32);
        let a = t * ex.exp();
        e[i] = a.cos();
        e[half + i] = a.sin();
    }
    e
}

fn matvec(w: &[f32], b: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    (0..n)
        .map(|r| {
            let row = &w[r * k..(r + 1) * k];
            let mut s = 0f32;
            for (a, c) in row.iter().zip(x) {
                s += a * c;
            }
            s + b[r]
        })
        .collect()
}

impl Dit {
    /// The transformer from the checkpoint's transformer/ folder, onto `gpu` (bfloat16, 5.6 GB with both pathways)
    pub fn load(dir: &std::path::Path, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Dit> {
        let t0 = std::time::Instant::now();
        let wt = Weights::open(dir)?;
        let mut layers = Vec::with_capacity(LAYERS);
        let mut bytes = 0u64;
        for l in 0..LAYERS {
            let und = Half::load(&wt, gpu, l, false)?;
            let gen = Half::load(&wt, gpu, l, true)?;
            bytes += und.bytes() + gen.bytes();
            let a = format!("layers.{l}.self_attn.");
            layers.push(Layer {
                und,
                gen,
                norm_q_gen: f32_dev(&wt, gpu, &format!("{a}norm_added_q.weight"))?,
                norm_k_gen: f32_dev(&wt, gpu, &format!("{a}norm_added_k.weight"))?,
                k_norm_und_for_gen: f32_dev(&wt, gpu, &format!("{a}k_norm_und_for_gen.weight"))?,
            });
        }
        let proj_in = Lin::load(&wt, gpu, "proj_in.weight", Some("proj_in.bias"))?;
        let proj_out = Lin::load(&wt, gpu, "proj_out.weight", Some("proj_out.bias"))?;
        bytes += proj_in.bytes() + proj_out.bytes();
        let t1 = (wt.f32("time_embedder.linear_1.weight")?, wt.f32("time_embedder.linear_1.bias")?);
        let t2 = (wt.f32("time_embedder.linear_2.weight")?, wt.f32("time_embedder.linear_2.bias")?);
        let actions = if wt.has("action_proj_in.fc.weight") {
            Some(ActionHeads {
                in_fc: wt.raw("action_proj_in.fc.weight")?.0,
                in_b: wt.f32("action_proj_in.bias.weight")?,
                out_fc: wt.raw("action_proj_out.fc.weight")?.0,
                out_b: wt.f32("action_proj_out.bias.weight")?,
                embed: wt.f32("action_modality_embed")?,
            })
        } else {
            None
        };
        let d = Dit {
            gpu: gpu.clone(),
            pool: Pool::new(gpu),
            layers,
            norm_und: f32_dev(&wt, gpu, "norm.weight")?,
            norm_gen: f32_dev(&wt, gpu, "norm_moe_gen.weight")?,
            proj_in,
            proj_out,
            t1,
            t2,
            wt,
            actions,
            bytes,
        };
        log(format!("cosmos3: transformer on {} ({:.2} GiB) in {:.1} s", gpu.name, bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64()));
        Ok(d)
    }

    /// The timestep's embedding (float32 [2048]) for the integer timestep `t` as the pipeline passes it
    pub fn t_embed(&self, t: f32) -> Vec<f32> {
        let s = sinusoid(t * TIMESTEP_SCALE);
        let h = matvec(&self.t1.0, &self.t1.1, &s, DIM, 256);
        let h: Vec<f32> = h.iter().map(|x| x / (1.0 + (-x).exp())).collect();
        matvec(&self.t2.0, &self.t2.1, &h, DIM, DIM)
    }

    /// The text's embedding rows (bfloat16 [n, 2048]) read from the checkpoint's table
    fn embed(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(ids.len() * DIM * 2);
        for &id in ids {
            if id as usize >= VOCAB {
                return Err(Error(format!("token {id} past the vocabulary")));
            }
            out.extend(self.wt.rows("embed_tokens.weight", id as usize, 1)?);
        }
        Ok(out)
    }

    /// The text pathway over the prompt `ids` (positions 0 .. n on every axis): each layer's keys and values for the
    /// generation. `last`: keep the final norm's rows too (the reasoner).
    pub fn prefill(&self, nsd: &Nsd, ids: &[u32], last: bool, taps: &mut Taps) -> Result<Prefix> {
        let g = &self.gpu;
        let m = ids.len();
        if m == 0 {
            return Err(Error("an empty prompt".into()));
        }
        let pos = crate::rope::text(m);
        let cs = DevBuf::from_f32(g, &crate::rope::table(&pos))?;
        let w = Work::new(&self.pool, m, m)?;
        w.x.write(0, &self.embed(ids)?)?;
        let mut ks = Vec::with_capacity(LAYERS);
        let mut vs = Vec::with_capacity(LAYERS);
        for (li, l) in self.layers.iter().enumerate() {
            let u = &l.und;
            nsd.rms_norm_mod(w.x.ptr(), Dt::BF16, m, DIM, u.n1.ptr(), EPS, none(), none(), none(), w.n.ptr(), Dt::BF16)?;
            u.q.apply(nsd, w.n.ptr(), m, w.q.ptr(), Dt::BF16)?;
            u.k.apply(nsd, w.n.ptr(), m, w.k.ptr(), Dt::BF16)?;
            u.v.apply(nsd, w.n.ptr(), m, w.v.ptr(), Dt::BF16)?;
            // the generation's view of the keys: k_norm_und_for_gen, then the rotation (from the unroped keys)
            let kg = DevBuf::new(g, m * KV * 2)?;
            kg.copy_within(0, &w.k, 0, m * KV * 2)?;
            nsd.rms_rope(kg.ptr(), Dt::BF16, m, KV_HEADS, HEAD, KV, l.k_norm_und_for_gen.ptr(), EPS, cs.ptr(), HEAD)?;
            nsd.rope(w.q.ptr(), Dt::BF16, m, HEADS, HEAD, DIM, cs.ptr(), HEAD)?;
            nsd.rope(w.k.ptr(), Dt::BF16, m, KV_HEADS, HEAD, KV, cs.ptr(), HEAD)?;
            ffi::flash(g, w.q.ptr(), m, DIM, w.k.ptr(), w.v.ptr(), m, KV, HEADS, KV_HEADS, true, 0, w.a.ptr())?;
            let vk = DevBuf::new(g, m * KV * 2)?;
            vk.copy_within(0, &w.v, 0, m * KV * 2)?;
            if taps.want && li == 0 {
                taps.und_k0 = weights::read_bf16(&kg, m * KV)?;
            }
            ks.push(kg);
            vs.push(vk);
            // the rest of the text's layer only feeds its later layers (and the reasoner); the last layer's MLP only
            // the reasoner
            if li + 1 == LAYERS && !last {
                break;
            }
            u.o.apply(nsd, w.a.ptr(), m, w.n.ptr(), Dt::BF16)?;
            ffi::add(g, w.x.ptr(), w.n.ptr(), m * DIM)?;
            nsd.rms_norm_mod(w.x.ptr(), Dt::BF16, m, DIM, u.n2.ptr(), EPS, none(), none(), none(), w.n.ptr(), Dt::BF16)?;
            u.up.apply(nsd, w.n.ptr(), m, w.h.ptr(), Dt::BF16)?;
            ffi::relu2(g, w.h.ptr(), m * FFN)?;
            u.down.apply(nsd, w.h.ptr(), m, w.n.ptr(), Dt::BF16)?;
            ffi::add(g, w.x.ptr(), w.n.ptr(), m * DIM)?;
        }
        let last = if last {
            let o = DevBuf::new(g, m * DIM * 2)?;
            nsd.rms_norm_mod(w.x.ptr(), Dt::BF16, m, DIM, self.norm_und.ptr(), EPS, none(), none(), none(), o.ptr(), Dt::BF16)?;
            Some(o)
        } else {
            None
        };
        g.sync()?;
        // _prepare_text_segment: the text's next offset (n) + the modality margin
        Ok(Prefix { rows: m, k: ks, v: vs, vision_offset: m as f32 + crate::rope::MODALITY_MARGIN, last })
    }

    /// The generation pathway once: `tokens` bfloat16 [rows, 2048] (the latents' patches through proj_in, any action
    /// rows after them) with the timestep's embedding already on the noisy rows; returns the final norm's rows
    /// (bfloat16 [rows, 2048]) for the heads to read
    pub fn gen_pass(&self, nsd: &Nsd, pre: &Prefix, tokens: &DevBuf, lay: &GenLayout, taps: &mut Taps) -> Result<PBuf> {
        let g = &self.gpu;
        let m = lay.rows;
        let kv = pre.rows + m;
        let w = Work::new(&self.pool, m, kv)?;
        w.x.copy_within(0, tokens, 0, m * DIM * 2)?;
        if taps.want {
            taps.gen_in = weights::read_bf16(&w.x, m * DIM)?;
        }
        let kb = pre.rows * KV * 2;
        for (li, l) in self.layers.iter().enumerate() {
            let h = &l.gen;
            nsd.rms_norm_mod(w.x.ptr(), Dt::BF16, m, DIM, h.n1.ptr(), EPS, none(), none(), none(), w.n.ptr(), Dt::BF16)?;
            h.q.apply(nsd, w.n.ptr(), m, w.q.ptr(), Dt::BF16)?;
            // the text's keys and values first, the latents' after them
            w.k.copy_within(0, &pre.k[li], 0, kb)?;
            w.v.copy_within(0, &pre.v[li], 0, kb)?;
            // SAFETY: offsets inside the buffers (kv rows of KV values each)
            let (kg, vg) = unsafe { (w.k.ptr().cast::<u8>().add(kb).cast(), w.v.ptr().cast::<u8>().add(kb).cast()) };
            h.k.apply(nsd, w.n.ptr(), m, kg, Dt::BF16)?;
            h.v.apply(nsd, w.n.ptr(), m, vg, Dt::BF16)?;
            nsd.rms_rope(w.q.ptr(), Dt::BF16, m, HEADS, HEAD, DIM, l.norm_q_gen.ptr(), EPS, lay.cs.ptr(), HEAD)?;
            nsd.rms_rope(kg, Dt::BF16, m, KV_HEADS, HEAD, KV, l.norm_k_gen.ptr(), EPS, lay.cs.ptr(), HEAD)?;
            ffi::flash(g, w.q.ptr(), m, DIM, w.k.ptr(), w.v.ptr(), kv, KV, HEADS, KV_HEADS, false, 0, w.a.ptr())?;
            h.o.apply(nsd, w.a.ptr(), m, w.n.ptr(), Dt::BF16)?;
            ffi::add(g, w.x.ptr(), w.n.ptr(), m * DIM)?;
            nsd.rms_norm_mod(w.x.ptr(), Dt::BF16, m, DIM, h.n2.ptr(), EPS, none(), none(), none(), w.n.ptr(), Dt::BF16)?;
            h.up.apply(nsd, w.n.ptr(), m, w.h.ptr(), Dt::BF16)?;
            ffi::relu2(g, w.h.ptr(), m * FFN)?;
            h.down.apply(nsd, w.h.ptr(), m, w.n.ptr(), Dt::BF16)?;
            ffi::add(g, w.x.ptr(), w.n.ptr(), m * DIM)?;
            if taps.want && (li == 0 || li == 13 || li == 27) {
                taps.layers.push((li, weights::read_bf16(&w.x, m * DIM)?));
            }
        }
        let out = self.pool.get(m * DIM * 2)?;
        nsd.rms_norm_mod(w.x.ptr(), Dt::BF16, m, DIM, self.norm_gen.ptr(), EPS, none(), none(), none(), out.ptr(), Dt::BF16)?;
        if taps.want {
            taps.norm = weights::read_bf16(&out, m * DIM)?;
        }
        Ok(out)
    }

    /// The latents' patch tokens through proj_in: `patches` float32 [n, 192] -> bfloat16 [n, 2048] into `out` at row 0
    pub fn embed_patches(&self, nsd: &Nsd, patches: &[f32], out: &DevBuf) -> Result<()> {
        let n = patches.len() / PATCH_IN;
        let p = self.pool.get(patches.len() * 2)?;
        p.write(0, &weights::to_bf16_bytes(patches))?;
        self.proj_in.apply(nsd, p.ptr(), n, out.ptr(), Dt::BF16)
    }

    /// proj_out over `n` rows from row `row0` of the final norm's: float32 [n, 192]
    pub fn velocity_rows(&self, nsd: &Nsd, h: &DevBuf, row0: usize, n: usize) -> Result<Vec<f32>> {
        let o = self.pool.get(n * PATCH_IN * 2)?;
        // SAFETY: rows [row0, row0 + n) of h
        let src = unsafe { h.ptr().cast::<u8>().add(row0 * DIM * 2).cast::<std::ffi::c_void>() };
        self.proj_out.apply(nsd, src, n, o.ptr(), Dt::BF16)?;
        weights::read_bf16(&o, n * PATCH_IN)
    }

    /// The actions [n, 64] float32 through a domain's input head, plus the action modality's embedding, into rows
    /// [row0, row0 + n) of `out` (bfloat16)
    pub fn embed_actions(&self, nsd: &Nsd, head: &Lin, embed: &[f32], acts: &[f32], out: &DevBuf, row0: usize) -> Result<()> {
        let n = acts.len() / ACTION_DIM;
        let p = self.pool.get(acts.len() * 2)?;
        p.write(0, &weights::to_bf16_bytes(acts))?;
        // SAFETY: rows [row0, row0 + n) of out
        let dst = unsafe { out.ptr().cast::<u8>().add(row0 * DIM * 2).cast() };
        head.apply(nsd, p.ptr(), n, dst, Dt::BF16)?;
        self.add_t(out, row0, n, embed)
    }

    /// A domain's output head over rows [row0, row0 + n) of the final norm's: float32 [n, 64]
    pub fn action_rows(&self, nsd: &Nsd, head: &Lin, h: &DevBuf, row0: usize, n: usize) -> Result<Vec<f32>> {
        let o = self.pool.get(n * ACTION_DIM * 2)?;
        // SAFETY: rows [row0, row0 + n) of h
        let src = unsafe { h.ptr().cast::<u8>().add(row0 * DIM * 2).cast::<std::ffi::c_void>() };
        head.apply(nsd, src, n, o.ptr(), Dt::BF16)?;
        weights::read_bf16(&o, n * ACTION_DIM)
    }

    /// The timestep's embedding added to the noisy rows of `x` (bfloat16 [rows, 2048])
    pub fn add_t(&self, x: &DevBuf, row0: usize, n: usize, temb: &[f32]) -> Result<()> {
        let t = self.pool.get(temb.len() * 4)?;
        // SAFETY: plain floats as bytes
        t.write(0, unsafe { std::slice::from_raw_parts(temb.as_ptr().cast::<u8>(), temb.len() * 4) })?;
        ffi::add_vec(&self.gpu, x.ptr(), DIM, row0, n, t.fp())
    }

    /// One domain's action input head as a matrix nsd's linear takes: bfloat16 [2048, 64] (transposed from the
    /// table's [64, 2048]) and its bias
    pub fn action_in(&self, domain: usize) -> Result<Lin> {
        let a = self.actions.as_ref().ok_or("this checkpoint has no action heads")?;
        let w = transpose_bf16(&a.in_fc[domain * ACTION_DIM * DIM * 2..(domain + 1) * ACTION_DIM * DIM * 2], ACTION_DIM, DIM);
        let wd = DevBuf::new(&self.gpu, w.len())?;
        wd.write(0, &w)?;
        Ok(Lin { w: wd, b: Some(DevBuf::from_f32(&self.gpu, &a.in_b[domain * DIM..(domain + 1) * DIM])?), n: DIM, k: ACTION_DIM })
    }

    /// One domain's action output head: bfloat16 [64, 2048] (from the table's [2048, 64]) and its bias
    pub fn action_out(&self, domain: usize) -> Result<Lin> {
        let a = self.actions.as_ref().ok_or("this checkpoint has no action heads")?;
        let w = transpose_bf16(&a.out_fc[domain * ACTION_DIM * DIM * 2..(domain + 1) * ACTION_DIM * DIM * 2], DIM, ACTION_DIM);
        let wd = DevBuf::new(&self.gpu, w.len())?;
        wd.write(0, &w)?;
        Ok(Lin { w: wd, b: Some(DevBuf::from_f32(&self.gpu, &a.out_b[domain * ACTION_DIM..(domain + 1) * ACTION_DIM])?), n: ACTION_DIM, k: DIM })
    }
}

/// [r, c] bfloat16 bytes -> [c, r]
fn transpose_bf16(b: &[u8], r: usize, c: usize) -> Vec<u8> {
    let mut o = vec![0u8; b.len()];
    for i in 0..r {
        for j in 0..c {
            let s = (i * c + j) * 2;
            let d = (j * r + i) * 2;
            o[d] = b[s];
            o[d + 1] = b[s + 1];
        }
    }
    o
}

/// Latents [48, t, h, w] float32 -> patch tokens [t (h/2) (w/2), 192] in the reference's (p, q, c) order (h and w
/// even here; the pipeline's sizes are multiples of 32)
pub fn patchify(lat: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / PATCH, w / PATCH);
    let mut o = vec![0f32; t * hp * wp * PATCH_IN];
    for f in 0..t {
        for y in 0..hp {
            for x in 0..wp {
                let row = ((f * hp + y) * wp + x) * PATCH_IN;
                for p in 0..PATCH {
                    for q in 0..PATCH {
                        for c in 0..LATENT {
                            o[row + (p * PATCH + q) * LATENT + c] = lat[((c * t + f) * h + y * PATCH + p) * w + x * PATCH + q];
                        }
                    }
                }
            }
        }
    }
    o
}

/// The inverse for `frames` latent frames from frame `f0` on: tokens [frames (h/2) (w/2), 192] into lat [48, t, h, w]
pub fn unpatchify_into(tok: &[f32], lat: &mut [f32], t: usize, h: usize, w: usize, f0: usize, frames: usize) {
    let (hp, wp) = (h / PATCH, w / PATCH);
    for fi in 0..frames {
        let f = f0 + fi;
        for y in 0..hp {
            for x in 0..wp {
                let row = ((fi * hp + y) * wp + x) * PATCH_IN;
                for p in 0..PATCH {
                    for q in 0..PATCH {
                        for c in 0..LATENT {
                            lat[((c * t + f) * h + y * PATCH + p) * w + x * PATCH + q] = tok[row + (p * PATCH + q) * LATENT + c];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patchify_round_trip() {
        let (t, h, w) = (2, 4, 6);
        let lat: Vec<f32> = (0..LATENT * t * h * w).map(|i| i as f32).collect();
        let p = patchify(&lat, t, h, w);
        let mut back = vec![0f32; lat.len()];
        unpatchify_into(&p, &mut back, t, h, w, 0, t);
        assert_eq!(lat, back);
        // the first token's features: (p, q, c) = (0, 0, c) at pixel (0, 0) of frame 0
        assert_eq!(p[1], lat[t * h * w]);
    }
}
