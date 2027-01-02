//! The text encoder: Qwen3-VL-4B from Bria's int8 file, reading one fixed instruction around the picture (so its
//! output changes with every picture). Its first 35 of 36 layers on one card - the last bundle reads the state after
//! layer 35 - with the vision tower (bfloat16 in the same file, the foundation's `qwen3vl_vision`) beside them.
//!
//! ```text
//!   layer: h = rmsnorm(x); q = h Wq [32 x 128], k, v = h Wk, h Wv [8 x 128]; q, k normed a head, M-RoPE (theta 5e6)
//!          x += attention(q, k, v) Wo (causal);  h = rmsnorm(x);  x += (silu(h Wgate) * (h Wup)) Wdown
//!          after layers 0, 1, 2: the vision tower's deepstack features on the picture's rows
//! ```
//!
//! What leaves it: six bundles of three layers' states side by side, each state scaled to unit RMS a token.

use std::path::Path;
use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::{none, Dt, Nsd};
use nextcuda_h3::qwen3vl_vision::{patches, Vision, MERGE, PATCH};
use nextcuda_h3::tokenizer::Tokenizer;
use nextcuda_h3::vision::{positions, rope_table, Seen, IMAGE_PAD};
use nextcuda_zimage::ffi::{self as zk, ACT_SCALE};

use crate::mat::{self, Mat, Weights};

pub const HIDDEN: usize = 2560;
const HQ: usize = 32;
const HKV: usize = 8;
const HEAD: usize = 128;
const FFN: usize = 9728;
const LAYERS: usize = 35;
const EPS: f32 = 1e-6;
const THETA: f32 = 5_000_000.0;

/// The layers each bundle is made of: the perceiver's, then the injection blocks' (TEXT_ENCODER_OUT_LAYERS)
pub const BUNDLES: [[usize; 3]; 6] = [[9, 20, 31], [5, 16, 27], [7, 18, 29], [9, 20, 31], [11, 22, 33], [13, 24, 35]];

/// What the model was trained to be told (RMBG-3.0's card), inside Fibo 2.0's edit prompt and Qwen's template; the
/// vision block stands between the two halves
pub const BEFORE: &str = "<|im_start|>user\n{\"image\":\"<|vision_start|>";
pub const AFTER: &str = "<|vision_end|>\",\"edit_instruction\":\"Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. \
Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.\"}<|im_end|>\n<|im_start|>assistant\n";

struct Layer {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
    n1: DevBuf,
    n2: DevBuf,
    qn: DevBuf,
    kn: DevBuf,
}

pub struct Encoder {
    gpu: Arc<Gpu>,
    layers: Vec<Layer>,
    tower: Vision,
    before: (Vec<u32>, Vec<f32>),
    after: (Vec<u32>, Vec<f32>),
    pub bytes: u64,
}

fn he(e: nextcuda_h3::Error) -> Error {
    Error(e.0)
}

impl Encoder {
    /// `tok`: the directory of Qwen's `vocab.json`, `merges.txt` and `tokenizer_config.json`
    pub fn load(file: &Path, tok: &Path, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Encoder> {
        let t0 = std::time::Instant::now();
        let gpu = nsd.gpu.clone();
        let st = mat::open(file)?;
        let w = Weights::new(&st, &gpu);
        let root = "model.language_model";
        let layers = (0..LAYERS).map(|i| {
            let p = format!("{root}.layers.{i}");
            let m = |n: &str, rows: usize, k: usize| -> Result<Mat> {
                let m = w.mat(&format!("{p}.{n}"), None)?;
                if (m.n, m.k) != (rows, k) {
                    return Err(Error(format!("{p}.{n}: [{}, {}], not Qwen3-VL-4B's [{rows}, {k}]", m.n, m.k)));
                }
                Ok(m)
            };
            Ok(Layer {
                q: m("self_attn.q_proj", HQ * HEAD, HIDDEN)?,
                k: m("self_attn.k_proj", HKV * HEAD, HIDDEN)?,
                v: m("self_attn.v_proj", HKV * HEAD, HIDDEN)?,
                o: m("self_attn.o_proj", HIDDEN, HQ * HEAD)?,
                gate: m("mlp.gate_proj", FFN, HIDDEN)?,
                up: m("mlp.up_proj", FFN, HIDDEN)?,
                down: m("mlp.down_proj", HIDDEN, FFN)?,
                n1: w.vec(&format!("{p}.input_layernorm.weight"))?,
                n2: w.vec(&format!("{p}.post_attention_layernorm.weight"))?,
                qn: w.vec(&format!("{p}.self_attn.q_norm.weight"))?,
                kn: w.vec(&format!("{p}.self_attn.k_norm.weight"))?,
            })
        }).collect::<Result<Vec<_>>>()?;
        let tower = Vision::load_from(&st, "model.visual.", &gpu, log)?;
        let tok = Tokenizer::load_qwen(tok).map_err(he)?;
        let half = |s: &str| -> Result<(Vec<u32>, Vec<f32>)> {
            let ids = tok.encode(s).map_err(he)?;
            let rows = mat::rows(&st, &format!("{root}.embed_tokens"), &ids)?;
            Ok((ids, rows))
        };
        let (before, after) = (half(BEFORE)?, half(AFTER)?);
        let bytes = w.bytes.get();
        log(format!("rmbg3 encoder: Qwen3-VL-4B, {LAYERS} of 36 layers ({:.2} GiB, int8) and its vision tower on {} in {:.1} s", bytes as f64 / (1u64 << 30) as f64, gpu.name,
                    t0.elapsed().as_secs_f64()));
        Ok(Encoder { gpu, layers, tower, before, after, bytes })
    }

    /// The ids for a picture of `n` vision tokens
    pub fn ids(&self, n: usize) -> Vec<u32> {
        [self.before.0.as_slice(), &vec![IMAGE_PAD; n], self.after.0.as_slice()].concat()
    }

    /// The six bundles [tokens, 7680] for a picture: RGB [h, w, 3] in 0..255, sides multiples of 32
    pub fn encode(&self, nsd: &Nsd, rgb: &[f32], h: usize, w: usize) -> Result<Vec<Vec<f32>>> {
        let states = self.states(nsd, rgb, h, w)?;
        let n = states[0].1.len() / HIDDEN;
        let of = |l: usize| &states.iter().find(|s| s.0 == l).expect("a bundle's layer is tapped").1;
        Ok(BUNDLES.iter().map(|b| {
            let mut out = Vec::with_capacity(n * 3 * HIDDEN);
            for t in 0..n {
                for l in b {
                    out.extend_from_slice(&of(*l)[t * HIDDEN..(t + 1) * HIDDEN]);
                }
            }
            out
        }).collect())
    }

    /// The states the bundles are made of: (layers run, [tokens, 2560] scaled to unit RMS a token), in order
    pub fn states(&self, nsd: &Nsd, rgb: &[f32], h: usize, w: usize) -> Result<Vec<(usize, Vec<f32>)>> {
        let gpu = &self.gpu;
        let (px, grid) = patches(rgb, h, w)?;
        let s = self.tower.see_patches(nsd, &px, grid)?;
        nsd.wait()?;
        let at = self.before.0.len();
        let n = s.n;
        if n * MERGE * MERGE * PATCH * PATCH != h * w || s.deep.len() != 3 {
            return Err(Error(format!("the vision tower gave {n} tokens and {} deepstack levels for {w}x{h}", s.deep.len())));
        }
        let x0 = [self.before.1.as_slice(), &s.tokens.to_f32()?, self.after.1.as_slice()].concat();
        let l = x0.len() / HIDDEN;
        let seen = [Seen { at, grid: (grid.0 / MERGE, grid.1 / MERGE), tokens: Vec::new(), deep: Vec::new() }];
        let cs = DevBuf::from_f32(gpu, &rope_table(&positions(l, &seen), HEAD, THETA))?;
        let x = DevBuf::from_f32(gpu, &x0)?;
        let b = |n: usize| DevBuf::new(gpu, l * n * 2);
        let (hb, q, k, v, att, gu, act) = (b(HIDDEN)?, b(HQ * HEAD)?, b(HKV * HEAD)?, b(HKV * HEAD)?, b(HQ * HEAD)?, b(2 * FFN)?, b(FFN)?);
        let o = DevBuf::f32(gpu, l * FFN)?;
        let half = |n: usize, out: *mut std::ffi::c_void, ld: usize| -> Result<()> {
            // SAFETY: o holds l x n floats, out l rows of n halves, ld apart.
            zk::check(unsafe { (zk::api()?.to_half_rows)(gpu.raw(), o.fp(), l as i64, n as i64, 1.0, out, ld as i64) }, "gate | up")
        };
        let taps: std::collections::BTreeSet<usize> = BUNDLES.iter().flatten().copied().collect();
        let mut got = Vec::new();
        for (i, y) in self.layers.iter().enumerate() {
            nsd.rms_norm_mod(x.ptr(), Dt::F32, l, HIDDEN, y.n1.ptr(), EPS, none(), none(), none(), hb.ptr(), Dt::F16)?;
            y.q.apply(nsd, hb.ptr(), l, q.ptr(), Dt::F16)?;
            y.k.apply(nsd, hb.ptr(), l, k.ptr(), Dt::F16)?;
            y.v.apply(nsd, hb.ptr(), l, v.ptr(), Dt::F16)?;
            nsd.rms_rope(q.ptr(), Dt::F16, l, HQ, HEAD, HQ * HEAD, y.qn.ptr(), EPS, cs.ptr(), HEAD)?;
            nsd.rms_rope(k.ptr(), Dt::F16, l, HKV, HEAD, HKV * HEAD, y.kn.ptr(), EPS, cs.ptr(), HEAD)?;
            nsd.attention_causal(q.ptr(), k.ptr(), v.ptr(), Dt::F16, l, HQ, HKV, HEAD, HQ * HEAD, HKV * HEAD, att.ptr())?;
            y.o.apply(nsd, att.ptr(), l, o.ptr(), Dt::F32)?;
            nsd.gate_add(x.ptr(), Dt::F32, l, HIDDEN, o.ptr(), Dt::F32, none(), none())?;
            nsd.rms_norm_mod(x.ptr(), Dt::F32, l, HIDDEN, y.n2.ptr(), EPS, none(), none(), none(), hb.ptr(), Dt::F16)?;
            y.gate.apply(nsd, hb.ptr(), l, o.ptr(), Dt::F32)?;
            half(FFN, gu.ptr(), 2 * FFN)?;
            y.up.apply(nsd, hb.ptr(), l, o.ptr(), Dt::F32)?;
            half(FFN, gu.ptr().cast::<u16>().wrapping_add(FFN).cast(), 2 * FFN)?;
            // the gated product in half's range, multiplied back after the last matrix
            zk::swiglu(gpu, gu.ptr(), l, FFN, act.ptr())?;
            y.down.apply(nsd, act.ptr(), l, o.ptr(), Dt::F32)?;
            nsd.scale(o.ptr(), l * HIDDEN, 1.0 / ACT_SCALE)?;
            nsd.gate_add(x.ptr(), Dt::F32, l, HIDDEN, o.ptr(), Dt::F32, none(), none())?;
            if let Some(d) = s.deep.get(i) {
                let rows = x.view(at * HIDDEN * 4, n * HIDDEN * 4)?;
                nsd.gate_add(rows.ptr(), Dt::F32, n, HIDDEN, d.ptr(), Dt::F32, none(), none())?;
            }
            if taps.contains(&(i + 1)) {
                nsd.wait()?;
                got.push((i + 1, unit_rows(x.to_f32()?)));
            }
        }
        nsd.wait()?;
        Ok(got)
    }
}

/// Each token's state scaled to unit RMS
fn unit_rows(mut v: Vec<f32>) -> Vec<f32> {
    for r in v.chunks_exact_mut(HIDDEN) {
        let m = r.iter().map(|x| *x as f64 * *x as f64).sum::<f64>() / HIDDEN as f64;
        let s = (1.0 / (m + 1e-6).sqrt()) as f32;
        r.iter_mut().for_each(|x| *x *= s);
    }
    v
}
