//! The reasoner: Cosmos3-Edge read as the vision-language model it is beside the generator (transformers'
//! `Cosmos3EdgeForConditionalGeneration`): the transformer's understanding pathway is its language model (28 layers,
//! the same weights the generator's text pathway uses), with the final norm and lm_head, and a SigLIP2 vision tower
//! (27 layers of 1,152, 16 heads of 72, patches of 16 px) whose 2 x 2 patch groups a projector (LayerNorm, 4,608 ->
//! 11,520 -> GELU -> 2,048) turns into the language model's image tokens.
//!
//! ```text
//!   picture -> smart_resize (sides multiples of 32, 65,536 to 16.7M pixels, bicubic) -> [-1, 1] -> 16 x 16 patches in
//!     block-major 2 x 2 order -> patch linear + the learned 16 x 16 position grid resized to the picture's (bilinear,
//!     antialiased) -> 27 encoder layers (LayerNorm, attention, LayerNorm, GELU-tanh MLP) -> post LayerNorm -> projector
//!   prompt: \n<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|> x N<|vision_end|>{text}
//!           <|im_end|>\n<|im_start|>assistant\n<think>\n   (thinking off: <think></think>)
//!   positions (Qwen2-VL's get_rope_index): text j at (j, j, j); the image's token (r, c) at (s, s + r, s + c), s its
//!   first index; the text after it from the largest + 1
//! ```
//!
//! Then the language model decodes with a KV cache until <|im_end|> or the token budget.

use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::{none, Dt, Nsd};
use nextcuda_diffusion::Picture;
use nextcuda_tok::Tokenizer;

use crate::dit::{Dit, Lin, DIM, EPS, FFN, HEAD, HEADS, KV, KV_HEADS, LAYERS};
use crate::ffi;
use crate::prompt::{IM_END, IM_START, THINK, VISION_START};
use crate::weights::{self, Weights};

pub const VISION_END: u32 = 21;
pub const IMAGE_PAD: u32 = 19;
pub const THINK_END: u32 = 13;
const V_DIM: usize = 1152;
const V_HEADS: usize = 16;
const V_FFN: usize = 4304;
const V_LAYERS: usize = 27;
const V_EPS: f32 = 1e-6;
const PATCH: usize = 16;
const MERGE: usize = 2;
const POS_GRID: usize = 16;
const PROJ_HIDDEN: usize = 11520;
const MIN_PIXELS: f64 = 65536.0;
const MAX_PIXELS: f64 = 16_777_216.0;

struct VLayer {
    ln1: (DevBuf, DevBuf),
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    ln2: (DevBuf, DevBuf),
    fc1: Lin,
    fc2: Lin,
}

pub struct Reasoner {
    gpu: Arc<Gpu>,
    patch: Lin,
    /// the learned 16 x 16 position grid, float32 [256, 1152]
    pos: Vec<f32>,
    layers: Vec<VLayer>,
    post: (DevBuf, DevBuf),
    pnorm: (DevBuf, DevBuf),
    fc1: Lin,
    fc2: Lin,
    lm_head: Lin,
}

fn lin(wt: &Weights, gpu: &Arc<Gpu>, p: &str, bias: bool) -> Result<Lin> {
    let s = wt.shape(&format!("{p}.weight"))?;
    Ok(Lin {
        w: wt.bf16(gpu, &format!("{p}.weight"))?,
        b: if bias { Some(wt.f32_dev(gpu, &format!("{p}.bias"))?) } else { None },
        n: s[0] as usize,
        k: s[1..].iter().product::<u64>() as usize,
    })
}

fn ln(wt: &Weights, gpu: &Arc<Gpu>, p: &str) -> Result<(DevBuf, DevBuf)> {
    Ok((wt.f32_dev(gpu, &format!("{p}.weight"))?, wt.f32_dev(gpu, &format!("{p}.bias"))?))
}

/// The resized sides (Glm4v's smart_resize with factor 32, one frame)
pub fn smart_resize(h: usize, w: usize) -> (usize, usize) {
    let f = (PATCH * MERGE) as f64;
    let (mut h, mut w) = (h as f64, w as f64);
    if h < f || w < f {
        let s = (f / h).max(f / w);
        h = (h * s).trunc();
        w = (w * s).trunc();
    }
    let rnd = |x: f64| {
        // Python's round: halves to even
        let r = x.round();
        if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - x.signum() } else { r }
    };
    let (mut hb, mut wb) = (rnd(h / f) * f, rnd(w / f) * f);
    if hb * wb > MAX_PIXELS {
        let beta = (h * w / MAX_PIXELS).sqrt();
        hb = f.max((h / beta / f).floor() * f);
        wb = f.max((w / beta / f).floor() * f);
    } else if hb * wb < MIN_PIXELS {
        let beta = (MIN_PIXELS / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    (hb as usize, wb as usize)
}

/// Antialiased bilinear resampling along one axis (PyTorch's interpolate(antialias=True), PIL's triangle filter):
/// for each output index, the weights over the input
fn aa_weights(n_in: usize, n_out: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = n_in as f64 / n_out as f64;
    let support = if scale > 1.0 { scale } else { 1.0 };
    (0..n_out)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5).floor().max(0.0)) as usize;
            let hi = ((center + support + 0.5).floor() as usize).min(n_in);
            let mut w: Vec<f64> = (lo..hi).map(|j| (1.0 - ((j as f64 + 0.5 - center) / support).abs()).max(0.0)).collect();
            let t: f64 = w.iter().sum();
            if t > 0.0 {
                w.iter_mut().for_each(|x| *x /= t);
            }
            (lo, w.into_iter().map(|x| x as f32).collect())
        })
        .collect()
}

impl Reasoner {
    /// The vision tower and projector (vision_encoder/), and lm_head from the transformer's shards
    pub fn load(dir: &std::path::Path, dit: &Dit, gpu: &Arc<Gpu>) -> Result<Reasoner> {
        let wt = Weights::open(&dir.join("vision_encoder"))?;
        let p = "model.visual";
        let mut layers = Vec::with_capacity(V_LAYERS);
        for l in 0..V_LAYERS {
            let q = format!("{p}.encoder.layers.{l}");
            layers.push(VLayer {
                ln1: ln(&wt, gpu, &format!("{q}.layer_norm1"))?,
                q: lin(&wt, gpu, &format!("{q}.self_attn.q_proj"), true)?,
                k: lin(&wt, gpu, &format!("{q}.self_attn.k_proj"), true)?,
                v: lin(&wt, gpu, &format!("{q}.self_attn.v_proj"), true)?,
                o: lin(&wt, gpu, &format!("{q}.self_attn.out_proj"), true)?,
                ln2: ln(&wt, gpu, &format!("{q}.layer_norm2"))?,
                fc1: lin(&wt, gpu, &format!("{q}.mlp.fc1"), true)?,
                fc2: lin(&wt, gpu, &format!("{q}.mlp.fc2"), true)?,
            });
        }
        let patch = lin(&wt, gpu, &format!("{p}.embeddings.patch_embedding"), true)?;
        if patch.k != PATCH * PATCH * 3 {
            return Err(Error(format!("vision_encoder: a patch embedding of {} inputs, not 768", patch.k)));
        }
        Ok(Reasoner {
            gpu: gpu.clone(),
            patch,
            pos: wt.f32(&format!("{p}.embeddings.position_embedding.weight"))?,
            layers,
            post: ln(&wt, gpu, &format!("{p}.post_layernorm"))?,
            pnorm: ln(&wt, gpu, "model.projector.norm")?,
            fc1: lin(&wt, gpu, "model.projector.linear_fc1", true)?,
            fc2: lin(&wt, gpu, "model.projector.linear_fc2", true)?,
            lm_head: lin(&dit.wt, gpu, "lm_head", false)?,
        })
    }

    /// A picture's image tokens: bfloat16 [n, 2048] on the card, and the merged grid (rows, columns)
    pub fn see(&self, nsd: &Nsd, pic: &Picture) -> Result<(DevBuf, usize, usize)> {
        let g = &self.gpu;
        let p = pic.rgb();
        let (h, w) = smart_resize(p.height as usize, p.width as usize);
        let r = if (p.width as usize, p.height as usize) == (w, h) { p } else { p.resize_bicubic(w as u32, h as u32) };
        let (gh, gw) = (h / PATCH, w / PATCH);
        let n = gh * gw;
        // patches in block-major 2 x 2 order, each (py, px, c)
        let mut x = vec![0f32; n * PATCH * PATCH * 3];
        let mut row = 0;
        for by in 0..gh / MERGE {
            for bx in 0..gw / MERGE {
                for my in 0..MERGE {
                    for mx in 0..MERGE {
                        let (py0, px0) = ((by * MERGE + my) * PATCH, (bx * MERGE + mx) * PATCH);
                        for py in 0..PATCH {
                            for px in 0..PATCH {
                                for c in 0..3 {
                                    x[row * 768 + (py * PATCH + px) * 3 + c] = r.data[((py0 + py) * w + px0 + px) * 3 + c] as f32 / 127.5 - 1.0;
                                }
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
        // the position grid resized to (gh, gw), in the same block-major order
        let (wy, wx) = (aa_weights(POS_GRID, gh), aa_weights(POS_GRID, gw));
        let mut tmp = vec![0f32; POS_GRID * gw * V_DIM];
        for y in 0..POS_GRID {
            for (ox, (x0, ws)) in wx.iter().enumerate() {
                let o = &mut tmp[(y * gw + ox) * V_DIM..(y * gw + ox + 1) * V_DIM];
                for (k, wv) in ws.iter().enumerate() {
                    let s = &self.pos[(y * POS_GRID + x0 + k) * V_DIM..(y * POS_GRID + x0 + k + 1) * V_DIM];
                    o.iter_mut().zip(s).for_each(|(a, b)| *a += wv * b);
                }
            }
        }
        let mut grid = vec![0f32; gh * gw * V_DIM];
        for (oy, (y0, ws)) in wy.iter().enumerate() {
            for ox in 0..gw {
                let o = &mut grid[(oy * gw + ox) * V_DIM..(oy * gw + ox + 1) * V_DIM];
                for (k, wv) in ws.iter().enumerate() {
                    let s = &tmp[((y0 + k) * gw + ox) * V_DIM..((y0 + k) * gw + ox + 1) * V_DIM];
                    o.iter_mut().zip(s).for_each(|(a, b)| *a += wv * b);
                }
            }
        }
        let mut pos = vec![0f32; n * V_DIM];
        let mut row = 0;
        for by in 0..gh / MERGE {
            for bx in 0..gw / MERGE {
                for my in 0..MERGE {
                    for mx in 0..MERGE {
                        let src = ((by * MERGE + my) * gw + bx * MERGE + mx) * V_DIM;
                        // (bfloat16, as the checkpoint's grid is)
                        for c in 0..V_DIM {
                            pos[row * V_DIM + c] = weights::bf16_round(grid[src + c]);
                        }
                        row += 1;
                    }
                }
            }
        }
        let xd = weights::upload_bf16(g, &x)?;
        let hs = DevBuf::new(g, n * V_DIM * 2)?;
        self.patch.apply(nsd, xd.ptr(), n, hs.ptr(), Dt::BF16)?;
        let pd = weights::upload_bf16(g, &pos)?;
        ffi::add(g, hs.ptr(), pd.ptr(), n * V_DIM)?;
        // the encoder
        let t = DevBuf::new(g, n * V_DIM * 2)?;
        let (q, k, v, a) = (DevBuf::new(g, n * V_DIM * 2)?, DevBuf::new(g, n * V_DIM * 2)?, DevBuf::new(g, n * V_DIM * 2)?, DevBuf::new(g, n * V_DIM * 2)?);
        let m = DevBuf::new(g, n * V_FFN * 2)?;
        for l in &self.layers {
            nsd.layer_norm(hs.ptr(), Dt::BF16, n, V_DIM, l.ln1.0.ptr(), l.ln1.1.ptr(), V_EPS, t.ptr(), Dt::BF16)?;
            l.q.apply(nsd, t.ptr(), n, q.ptr(), Dt::BF16)?;
            l.k.apply(nsd, t.ptr(), n, k.ptr(), Dt::BF16)?;
            l.v.apply(nsd, t.ptr(), n, v.ptr(), Dt::BF16)?;
            nsd.attention_qk(q.ptr(), n, V_DIM, k.ptr(), v.ptr(), n, V_DIM, Dt::BF16, V_HEADS, V_DIM / V_HEADS, a.ptr(), Dt::BF16)?;
            l.o.apply(nsd, a.ptr(), n, t.ptr(), Dt::BF16)?;
            ffi::add(g, hs.ptr(), t.ptr(), n * V_DIM)?;
            nsd.layer_norm(hs.ptr(), Dt::BF16, n, V_DIM, l.ln2.0.ptr(), l.ln2.1.ptr(), V_EPS, t.ptr(), Dt::BF16)?;
            l.fc1.apply(nsd, t.ptr(), n, m.ptr(), Dt::BF16)?;
            nsd.gelu(m.ptr(), Dt::BF16, n * V_FFN, true)?;
            l.fc2.apply(nsd, m.ptr(), n, t.ptr(), Dt::BF16)?;
            ffi::add(g, hs.ptr(), t.ptr(), n * V_DIM)?;
        }
        nsd.layer_norm(hs.ptr(), Dt::BF16, n, V_DIM, self.post.0.ptr(), self.post.1.ptr(), V_EPS, t.ptr(), Dt::BF16)?;
        // the projector: LayerNorm per patch, then each 2 x 2 group (4 consecutive rows) as one 4,608-wide row
        nsd.layer_norm(t.ptr(), Dt::BF16, n, V_DIM, self.pnorm.0.ptr(), self.pnorm.1.ptr(), V_EPS, hs.ptr(), Dt::BF16)?;
        let nt = n / (MERGE * MERGE);
        let h1 = DevBuf::new(g, nt * PROJ_HIDDEN * 2)?;
        self.fc1.apply(nsd, hs.ptr(), nt, h1.ptr(), Dt::BF16)?;
        nsd.gelu(h1.ptr(), Dt::BF16, nt * PROJ_HIDDEN, false)?;
        let out = DevBuf::new(g, nt * DIM * 2)?;
        self.fc2.apply(nsd, h1.ptr(), nt, out.ptr(), Dt::BF16)?;
        g.sync()?;
        Ok((out, gh / MERGE, gw / MERGE))
    }

    /// An answer: the picture (if any) and the question through the language model; `thinking` as the template's
    /// default. Returns (the whole reply, the answer after the thinking, prompt tokens, tokens written)
    #[allow(clippy::too_many_arguments)]
    pub fn answer(&self, dit: &Dit, nsd: &Nsd, tok: &Tokenizer, pic: Option<&Picture>, question: &str, max_tokens: usize, temperature: f32, top_p: f32,
                  seed: u64, thinking: bool, on_token: &mut dyn FnMut(&str), mut taps: Option<&mut ReasonTaps>) -> Result<(String, String, usize, usize)> {
        let g = &self.gpu;
        // the prompt's ids, the image's span marked
        let mut ids = tok.encode_ordinary("\n");
        ids.push(IM_START);
        ids.extend(tok.encode_ordinary("system\n"));
        ids.push(IM_END);
        ids.extend(tok.encode_ordinary("\n"));
        ids.push(IM_START);
        ids.extend(tok.encode_ordinary("user\n"));
        let img = match pic {
            Some(p) => Some(self.see(nsd, p)?),
            None => None,
        };
        let mut img_at = None;
        if let Some((_, gh, gw)) = &img {
            ids.push(VISION_START);
            img_at = Some(ids.len());
            ids.extend(std::iter::repeat_n(IMAGE_PAD, gh * gw));
            ids.push(VISION_END);
        }
        ids.extend(tok.encode_ordinary(question));
        ids.push(IM_END);
        ids.extend(tok.encode_ordinary("\n"));
        ids.push(IM_START);
        ids.extend(tok.encode_ordinary("assistant\n"));
        ids.push(THINK);
        if thinking {
            ids.extend(tok.encode_ordinary("\n"));
        } else {
            ids.push(THINK_END);
        }
        // positions: text sequential; the image's grid from its first index
        let mut pos: Vec<[f32; 3]> = Vec::with_capacity(ids.len());
        let mut next = 0f32;
        let mut i = 0;
        while i < ids.len() {
            if Some(i) == img_at {
                let (_, gh, gw) = img.as_ref().unwrap();
                let s = next;
                for r in 0..*gh {
                    for c in 0..*gw {
                        pos.push([s, s + r as f32, s + c as f32]);
                    }
                }
                next = s + (*gh.max(gw)) as f32;
                i += gh * gw;
                continue;
            }
            pos.push([next; 3]);
            next += 1.0;
            i += 1;
        }
        let n = ids.len();
        let ctx = n + max_tokens + 1;
        // the embeddings: the table's rows, the image's tokens in their place
        let x = DevBuf::new(g, n * DIM * 2)?;
        let mut emb = Vec::with_capacity(n * DIM * 2);
        for &id in &ids {
            emb.extend(dit.wt.rows("embed_tokens.weight", id as usize, 1)?);
        }
        x.write(0, &emb)?;
        if let (Some((it, _, _)), Some(at)) = (&img, img_at) {
            x.copy_within(at * DIM * 2, it, 0, it.len)?;
        }
        // the KV cache: per layer [ctx, 1024] keys (roped) and values
        let kc: Vec<DevBuf> = (0..LAYERS).map(|_| DevBuf::new(g, ctx * KV * 2)).collect::<Result<_>>()?;
        let vc: Vec<DevBuf> = (0..LAYERS).map(|_| DevBuf::new(g, ctx * KV * 2)).collect::<Result<_>>()?;
        let logits = self.run(dit, nsd, &x, n, 0, &crate::rope::table(&pos), &kc, &vc)?;
        if let Some(t) = taps.as_deref_mut() {
            t.ids = ids.clone();
            t.logits0 = logits.clone();
            if let Some((it, gh, gw)) = &img {
                t.image = weights::read_bf16(it, gh * gw * DIM)?;
            }
        }
        let mut rng = Rng(seed ^ 0x2545_f491_4f6c_dd1d);
        let mut out_ids: Vec<u32> = Vec::new();
        let mut tok_id = sample(&logits, temperature, top_p, &mut rng);
        let mut at = n;
        let mut p_next = next;
        let mut text = String::new();
        while out_ids.len() < max_tokens {
            if tok_id == IM_END {
                break;
            }
            out_ids.push(tok_id);
            let piece = tok.decode(&[tok_id]);
            on_token(&piece);
            text.push_str(&piece);
            // one token through the model
            let e = dit.wt.rows("embed_tokens.weight", tok_id as usize, 1)?;
            let xd = DevBuf::new(g, DIM * 2)?;
            xd.write(0, &e)?;
            let l = self.run(dit, nsd, &xd, 1, at, &crate::rope::table(&[[p_next; 3]]), &kc, &vc)?;
            at += 1;
            p_next += 1.0;
            tok_id = sample(&l, temperature, top_p, &mut rng);
        }
        if let Some(t) = taps {
            t.tokens = out_ids.clone();
        }
        let full = tok.decode(&out_ids);
        let answer = match full.split_once("</think>") {
            Some((_, a)) => a.trim().to_string(),
            None => full.trim().to_string(),
        };
        let _ = text;
        Ok((full, answer, n, out_ids.len()))
    }

    /// `m` rows (x bfloat16 [m, 2048]) at cache rows [at, at + m) through the language model; the last row's logits
    #[allow(clippy::too_many_arguments)]
    fn run(&self, dit: &Dit, nsd: &Nsd, x: &DevBuf, m: usize, at: usize, cs: &[f32], kc: &[DevBuf], vc: &[DevBuf]) -> Result<Vec<f32>> {
        let g = &self.gpu;
        let cs = DevBuf::from_f32(g, cs)?;
        let (nb, q, a, h) = (DevBuf::new(g, m * DIM * 2)?, DevBuf::new(g, m * DIM * 2)?, DevBuf::new(g, m * DIM * 2)?, DevBuf::new(g, m * FFN * 2)?);
        let kv_end = at + m;
        for (li, l) in dit.layers.iter().enumerate() {
            let u = &l.und;
            nsd.rms_norm_mod(x.ptr(), Dt::BF16, m, DIM, u.n1.ptr(), EPS, none(), none(), none(), nb.ptr(), Dt::BF16)?;
            u.q.apply(nsd, nb.ptr(), m, q.ptr(), Dt::BF16)?;
            // SAFETY: rows [at, at + m) of the layer's cache
            let (kd, vd) = unsafe { (kc[li].ptr().cast::<u8>().add(at * KV * 2).cast(), vc[li].ptr().cast::<u8>().add(at * KV * 2).cast()) };
            u.k.apply(nsd, nb.ptr(), m, kd, Dt::BF16)?;
            u.v.apply(nsd, nb.ptr(), m, vd, Dt::BF16)?;
            nsd.rope(q.ptr(), Dt::BF16, m, HEADS, HEAD, DIM, cs.ptr(), HEAD)?;
            nsd.rope(kd, Dt::BF16, m, KV_HEADS, HEAD, KV, cs.ptr(), HEAD)?;
            ffi::flash(g, q.ptr(), m, DIM, kc[li].ptr(), vc[li].ptr(), kv_end, KV, HEADS, KV_HEADS, true, at, a.ptr())?;
            u.o.apply(nsd, a.ptr(), m, nb.ptr(), Dt::BF16)?;
            ffi::add(g, x.ptr(), nb.ptr(), m * DIM)?;
            nsd.rms_norm_mod(x.ptr(), Dt::BF16, m, DIM, u.n2.ptr(), EPS, none(), none(), none(), nb.ptr(), Dt::BF16)?;
            u.up.apply(nsd, nb.ptr(), m, h.ptr(), Dt::BF16)?;
            ffi::relu2(g, h.ptr(), m * FFN)?;
            u.down.apply(nsd, h.ptr(), m, nb.ptr(), Dt::BF16)?;
            ffi::add(g, x.ptr(), nb.ptr(), m * DIM)?;
        }
        // the last row: the final norm, lm_head
        // SAFETY: the last of m rows
        let last = unsafe { x.ptr().cast::<u8>().add((m - 1) * DIM * 2).cast::<std::ffi::c_void>() };
        nsd.rms_norm_mod(last, Dt::BF16, 1, DIM, dit.norm_und.ptr(), EPS, none(), none(), none(), nb.ptr(), Dt::BF16)?;
        let lg = DevBuf::f32(g, self.lm_head.n)?;
        self.lm_head.apply(nsd, nb.ptr(), 1, lg.ptr(), Dt::F32)?;
        lg.to_f32()
    }
}

/// What a check reads of an answer
#[derive(Default)]
pub struct ReasonTaps {
    pub ids: Vec<u32>,
    pub image: Vec<f32>,
    pub logits0: Vec<f32>,
    pub tokens: Vec<u32>,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Greedy at temperature 0, else top-p sampling of softmax(logits / temperature)
fn sample(logits: &[f32], temperature: f32, top_p: f32, rng: &mut Rng) -> u32 {
    if temperature <= 0.0 {
        return logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
    }
    let mx = logits.iter().copied().fold(f32::MIN, f32::max);
    let mut p: Vec<(u32, f64)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, (((l - mx) / temperature) as f64).exp())).collect();
    p.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = p.iter().map(|x| x.1).sum();
    let mut keep = 0;
    let mut acc = 0.0;
    for (i, x) in p.iter().enumerate() {
        acc += x.1 / total;
        keep = i + 1;
        if acc >= top_p as f64 {
            break;
        }
    }
    let t: f64 = p[..keep].iter().map(|x| x.1).sum();
    let mut u = rng.next() * t;
    for x in &p[..keep] {
        if u < x.1 {
            return x.0;
        }
        u -= x.1;
    }
    p[0].0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_as_glm4v() {
        assert_eq!(smart_resize(480, 832), (480, 832));
        // below the minimum area: scaled up to at least 65,536 pixels, sides multiples of 32
        assert_eq!(smart_resize(100, 100), (256, 256));
        assert_eq!(smart_resize(500, 333), (512, 320));
    }

    #[test]
    fn resampling_weights_sum_to_one() {
        for (n_in, n_out) in [(16, 30), (16, 8), (16, 16)] {
            for (_, w) in aa_weights(n_in, n_out) {
                assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            }
        }
    }
}
