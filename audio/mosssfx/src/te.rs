//! The text encoder: Qwen3-1.7B (transformers' Qwen3ForCausalLM, the pipeline's Qwen3TextEncoder) from the backbone
//! GGUF, its last hidden state (after the final norm: `hidden_states[-1]`) the DiT's text. 28 pre-norm layers: 16
//! query heads over 8 key / value heads of 128, a per-head RMS norm of q and k and rotary positions (theta 1e6), a
//! SwiGLU MLP of 6,144; causal attention over the prompt from position 0. The embedding table is read on the host (a
//! row a token). The pipeline pads the prompt to 512 tokens behind a mask and zeroes the rows past it, so the rows of
//! the prompt itself are all that is computed here (right padding never reaches them under the causal mask).
#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use nextcuda_audio::{Error, Result};
use nextcuda_core::{DevBuf, Gpu};
use nextcuda_diffusion::kernels::{none, Dt};
use nextcuda_gguf::Gguf;

use crate::nn::{bf, read_f32, Lin, Loader, Ops, Scratch, M, P};

/// every Qwen3 head
pub const HD: usize = 128;
const EPS: f32 = 1e-6;

pub struct Layer {
    ln1: DevBuf,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    qn: DevBuf,
    kn: DevBuf,
    ln2: DevBuf,
    /// gate and up side by side [2I, H]
    gu: Lin,
    down: Lin,
}

pub struct Qwen3 {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub theta: f64,
    pub vocab: usize,
    /// the token embeddings, bfloat16 bits [vocab, hidden] (on the host)
    emb: Vec<u16>,
    layers: Vec<Layer>,
    norm: DevBuf,
    pub bytes: u64,
}

/// The rotary table (cos, sin) for positions [0, n) of a head of 128, as transformers' default rotary: inv_freq =
/// theta^(-2i / 128) in float32, the angle position x inv_freq in float32
pub fn rope_table(n: usize, theta: f64) -> Vec<f32> {
    let half = HD / 2;
    let inv: Vec<f32> = (0..half).map(|i| (1.0 / theta.powf(2.0 * i as f64 / HD as f64)) as f32).collect();
    let mut cs = Vec::with_capacity(n * half * 2);
    for p in 0..n {
        for f in &inv {
            let a = (p as f32) * *f;
            cs.push(a.cos());
            cs.push(a.sin());
        }
    }
    cs
}

impl Qwen3 {
    pub fn load(g: &Gguf, gpu: &Arc<Gpu>) -> Result<Qwen3> {
        if g.architecture() != "qwen3" {
            return Err(Error(format!("{}: architecture {} (a Qwen3 backbone expected)", g.paths[0].display(), g.architecture())));
        }
        let num = |k: &str| g.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| Error(format!("the backbone: no {k}")));
        let (hidden, layers_n, heads, kv_heads) = (num("embedding_length")?, num("block_count")?, num("attention.head_count")?, num("attention.head_count_kv")?);
        if g.arch_meta("attention.key_length").and_then(|v| v.as_u64()).is_some_and(|d| d as usize != HD) {
            return Err(Error("the backbone: heads not of 128".into()));
        }
        let theta = g.arch_meta("rope.freq_base").and_then(|v| v.as_f64()).unwrap_or(1_000_000.0);
        let l = Loader::new(g, gpu);
        let shape = l.shape("token_embd.weight")?;
        if shape.len() != 2 || shape[1] != hidden {
            return Err(Error(format!("token_embd {shape:?}, not [vocab, {hidden}]")));
        }
        let raw = l.bf_raw("token_embd.weight")?;
        let emb = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let mut layers = Vec::new();
        for i in 0..layers_n {
            let p = format!("blk.{i}");
            let gate = l.bf_raw(&format!("{p}.ffn_gate.weight"))?;
            let up = l.bf_raw(&format!("{p}.ffn_up.weight"))?;
            let sh = l.shape(&format!("{p}.ffn_gate.weight"))?;
            let mut gu = gate;
            gu.extend_from_slice(&up);
            layers.push(Layer {
                ln1: l.float(&format!("{p}.attn_norm.weight"))?,
                q: l.lin(&format!("{p}.attn_q"), false)?,
                k: l.lin(&format!("{p}.attn_k"), false)?,
                v: l.lin(&format!("{p}.attn_v"), false)?,
                o: l.lin(&format!("{p}.attn_output"), false)?,
                qn: l.float(&format!("{p}.attn_q_norm.weight"))?,
                kn: l.float(&format!("{p}.attn_k_norm.weight"))?,
                ln2: l.float(&format!("{p}.ffn_norm.weight"))?,
                gu: Lin { w: l.upload(&gu)?, b: None, n: 2 * sh[0], k: sh[1] },
                down: l.lin(&format!("{p}.ffn_down"), false)?,
            });
        }
        let norm = l.float("output_norm.weight")?;
        Ok(Qwen3 { hidden, heads, kv_heads, theta, vocab: shape[0], emb, layers, norm, bytes: l.bytes.get() })
    }

    /// the embeddings of `ids` as floats [n, hidden]
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let h = self.hidden;
        let mut x = Vec::with_capacity(ids.len() * h);
        for &t in ids {
            let t = t as usize;
            if t >= self.vocab {
                return Err(Error(format!("token {t} past the vocabulary ({})", self.vocab)));
            }
            x.extend(self.emb[t * h..(t + 1) * h].iter().map(|b| bf(*b)));
        }
        Ok(x)
    }

    fn layer(&self, ops: &Ops, s: &mut Scratch, l: &Layer, x: M, m: usize, cs: P) -> Result<()> {
        let c = self.hidden;
        let (qw, kw, i2) = (self.heads * HD, self.kv_heads * HD, l.gu.n);
        let g = &ops.gpu;
        let h = s.get(g, "th", m * c * 2)?;
        let q = s.get(g, "tq", m * qw * 2)?;
        let kk = s.get(g, "tk", m * kw * 2)?;
        let v = s.get(g, "tv", m * kw * 2)?;
        let o = s.get(g, "to", m * qw * 2)?;
        let y = s.get(g, "ty", m * c * 2)?;
        let gu = s.get(g, "tgu", m * i2 * 2)?;
        let ff = s.get(g, "tff", m * (i2 / 2) * 2)?;
        let nsd = &ops.nsd;
        nsd.rms_norm_mod(x, Dt::F32, m, c, l.ln1.ptr(), EPS, none(), none(), none(), h, Dt::BF16)?;
        ops.linear(h, m, &l.q, q, Dt::BF16)?;
        ops.linear(h, m, &l.k, kk, Dt::BF16)?;
        ops.linear(h, m, &l.v, v, Dt::BF16)?;
        nsd.rms_rope(q, Dt::BF16, m, self.heads, HD, qw, l.qn.ptr(), EPS, cs, HD)?;
        nsd.rms_rope(kk, Dt::BF16, m, self.kv_heads, HD, kw, l.kn.ptr(), EPS, cs, HD)?;
        nsd.attention_causal(q, kk, v, Dt::BF16, m, self.heads, self.kv_heads, HD, qw, kw, o)?;
        ops.linear(o, m, &l.o, y, Dt::BF16)?;
        ops.add(x, y, m, c, none())?;
        nsd.rms_norm_mod(x, Dt::F32, m, c, l.ln2.ptr(), EPS, none(), none(), none(), h, Dt::BF16)?;
        ops.linear(h, m, &l.gu, gu, Dt::BF16)?;
        nsd.swiglu(gu, Dt::BF16, m, i2 / 2, ff, Dt::BF16)?;
        ops.linear(ff, m, &l.down, y, Dt::BF16)?;
        ops.add(x, y, m, c, none())
    }

    /// The last hidden state of `ids` (causal, positions from 0, the final norm applied), float32 [n, hidden] on the host
    pub fn encode(&self, ops: &Ops, s: &mut Scratch, ids: &[u32]) -> Result<Vec<f32>> {
        let (m, c) = (ids.len(), self.hidden);
        if m == 0 {
            return Ok(Vec::new());
        }
        let x = ops.put_f32(s, "tx", &self.embed(ids)?)?;
        let cs = ops.put_f32(s, "tcs", &rope_table(m, self.theta))?;
        for l in &self.layers {
            self.layer(ops, s, l, x, m, cs)?;
        }
        let out = s.get(&ops.gpu, "tout", m * c * 4)?;
        ops.nsd.rms_norm_mod(x, Dt::F32, m, c, self.norm.ptr(), EPS, none(), none(), none(), out, Dt::F32)?;
        read_f32(s.buf("tout"), m * c)
    }
}
