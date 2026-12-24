//! The denoiser: MOSS-SoundEffect's WanAudioModel (diffsynth's Wan 2.1 DiT made one-dimensional), 30 blocks of 1,536
//! features (12 heads x 128), its weights in bfloat16 on the card from the extras GGUF.
//!
//! ```text
//!   t:      sinusoid(256) of the timestep -> linear, SiLU, linear (t) -> SiLU, linear -> 6 x 1536 (t_mod)   (float32)
//!   text:   the encoder's 512 rows -> linear, GELU (tanh), linear; each block's cross keys and values made once
//!   tokens: the latents [T, 128] -> the patch embedding (a 1 x 1 convolution) -> [T, 1536]
//!   block:  x += g1 o(attention(rope(rms(q h)), rope(rms(k h)), v h)),   h = LN(x) (1 + s1) + b1
//!           x += o(attention(rms(q LN3(x)), the text's k, v))
//!           x += g2 W2 gelu_tanh(W1 h),                                h = LN(x) (1 + s2) + b2
//!   head:   LN(x) (1 + scale) + shift (the head's modulation + t) -> linear -> [T, 128]
//! ```
//!
//! (b1, s1, g1, b2, s2, g2) are the block's modulation plus t_mod, float32. The q and k norms are RMS norms over all
//! 1,536 features. The rotary positions are 1-D over the tokens (theta 10,000, every pair of the head's 128 features,
//! the angles in float64 as `precompute_freqs_cis`); the reference pairs features (2i, 2i + 1) and the shared kernel
//! rotates (i, 64 + i), so q's and k's rows (their biases, their norms' weights) are permuted at load - the scores are
//! the same. The cross-attention reads all 512 text rows, the zero rows past the prompt too (no mask), as the
//! reference does.
#![allow(clippy::too_many_arguments)]

use std::sync::Arc;

use nextcuda_audio::{Error, Result};
use nextcuda_core::{DevBuf, Gpu};
use nextcuda_diffusion::kernels::{none, Dt};
use nextcuda_gguf::Gguf;

use crate::nn::{read_bf, Lin, Loader, Ops, Scratch, M, P};

pub const HEAD: usize = 128;
/// the text rows the DiT reads (the prompter's text_len)
pub const TEXT_ROWS: usize = 512;

#[derive(Clone, Debug)]
pub struct Config {
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub in_dim: usize,
    pub text_dim: usize,
    pub freq_dim: usize,
    pub eps: f32,
}

impl Config {
    pub fn read(g: &Gguf) -> Result<Config> {
        let n = |k: &str| g.meta(&format!("moss.dit.{k}")).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| Error(format!("the extras: no moss.dit.{k}")));
        let c = Config { dim: n("dim")?, layers: n("n_layers")?, heads: n("n_heads")?, ffn: n("ffn_dim")?, in_dim: n("in_dim")?, text_dim: n("text_dim")?,
                         freq_dim: n("freq_dim")?, eps: g.meta("moss.dit.eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32 };
        if c.dim != c.heads * HEAD || n("out_dim")? != c.in_dim || n("patch_size").unwrap_or(1) != 1 {
            return Err(Error(format!("the extras: a DiT of {} features in {} heads, {} in / {:?} out (heads of 128, as many out as in expected)",
                                     c.dim, c.heads, c.in_dim, n("out_dim").ok())));
        }
        Ok(c)
    }
}

struct Block {
    /// the block's modulation [6, dim] (bfloat16 values), on the host: t_mod is added each step
    modulation: Vec<f32>,
    sq: Lin,
    sk: Lin,
    sv: Lin,
    so: Lin,
    snq: DevBuf,
    snk: DevBuf,
    cq: Lin,
    ck: Lin,
    cv: Lin,
    co: Lin,
    cnq: DevBuf,
    cnk: DevBuf,
    n3w: DevBuf,
    n3b: DevBuf,
    f1: Lin,
    f2: Lin,
}

/// One prompt's text as the blocks read it: each block's cross keys and values [512, dim] (bfloat16)
pub struct Text {
    kv: Vec<(DevBuf, DevBuf)>,
}

pub struct Dit {
    pub cfg: Config,
    /// the time embedding (host, float32: the reference runs it in float32): [dim, freq], [dim], [dim, dim], [dim]
    t1: (Vec<f32>, Vec<f32>),
    t2: (Vec<f32>, Vec<f32>),
    /// the time projection [6 dim, dim], [6 dim]
    tp: (Vec<f32>, Vec<f32>),
    txt1: Lin,
    txt2: Lin,
    patch: Lin,
    blocks: Vec<Block>,
    /// the head's modulation [2, dim] (host)
    head_mod: Vec<f32>,
    head: Lin,
    pub bytes: u64,
}

/// the rows of a q / k projection in the shared kernel's pairing: in each head, feature 2i to i and 2i + 1 to 64 + i
fn rope_perm(heads: usize) -> Vec<usize> {
    let mut p = Vec::with_capacity(heads * HEAD);
    for h in 0..heads {
        for half in 0..2 {
            for i in 0..HEAD / 2 {
                p.push(h * HEAD + 2 * i + half);
            }
        }
    }
    p
}

/// y = W x + b on the host (W [n, k] row-major)
fn matvec(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    let k = x.len();
    b.iter().enumerate().map(|(r, bias)| {
        let row = &w[r * k..(r + 1) * k];
        row.iter().zip(x).map(|(a, c)| a * c).sum::<f32>() + bias
    }).collect()
}

fn silu(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| x / (1.0 + (-x).exp())).collect()
}

/// The rotary table for T tokens (cos, sin per token and pair, float32 from float64 angles: precompute_freqs_cis(128))
pub fn rope_table(t: usize) -> Vec<f32> {
    let half = HEAD / 2;
    let freqs: Vec<f64> = (0..half).map(|i| 1.0 / 10000f64.powf((2 * i) as f64 / HEAD as f64)).collect();
    let mut cs = Vec::with_capacity(t * half * 2);
    for p in 0..t {
        for f in &freqs {
            let a = p as f64 * f;
            cs.push(a.cos() as f32);
            cs.push(a.sin() as f32);
        }
    }
    cs
}

impl Dit {
    pub fn load(g: &Gguf, gpu: &Arc<Gpu>) -> Result<Dit> {
        let cfg = Config::read(g)?;
        let l = Loader::new(g, gpu);
        let perm = rope_perm(cfg.heads);
        let norm_perm = |name: &str| -> Result<DevBuf> {
            let w = l.host(name)?;
            l.floats(&perm.iter().map(|&r| w[r]).collect::<Vec<_>>())
        };
        let mut blocks = Vec::new();
        for i in 0..cfg.layers {
            let p = format!("moss.dit.blk.{i}");
            let modulation = l.host(&format!("{p}.mod"))?;
            if modulation.len() != 6 * cfg.dim {
                return Err(Error(format!("{p}.mod: {} values, 6 x {} expected", modulation.len(), cfg.dim)));
            }
            blocks.push(Block {
                modulation,
                sq: l.lin_rows(&format!("{p}.sa.q"), &perm)?,
                sk: l.lin_rows(&format!("{p}.sa.k"), &perm)?,
                sv: l.lin(&format!("{p}.sa.v"), true)?,
                so: l.lin(&format!("{p}.sa.o"), true)?,
                snq: norm_perm(&format!("{p}.sa.norm_q.weight"))?,
                snk: norm_perm(&format!("{p}.sa.norm_k.weight"))?,
                cq: l.lin(&format!("{p}.ca.q"), true)?,
                ck: l.lin(&format!("{p}.ca.k"), true)?,
                cv: l.lin(&format!("{p}.ca.v"), true)?,
                co: l.lin(&format!("{p}.ca.o"), true)?,
                cnq: l.float(&format!("{p}.ca.norm_q.weight"))?,
                cnk: l.float(&format!("{p}.ca.norm_k.weight"))?,
                n3w: l.float(&format!("{p}.norm3.weight"))?,
                n3b: l.float(&format!("{p}.norm3.bias"))?,
                f1: l.lin(&format!("{p}.ffn.1"), true)?,
                f2: l.lin(&format!("{p}.ffn.2"), true)?,
            });
        }
        let hostlin = |p: &str| -> Result<(Vec<f32>, Vec<f32>)> { Ok((l.host(&format!("{p}.weight"))?, l.host(&format!("{p}.bias"))?)) };
        let head_mod = l.host("moss.dit.mod")?;
        let patch = l.lin("moss.dit.patch", true)?;
        if patch.k != cfg.in_dim || patch.n != cfg.dim {
            return Err(Error(format!("moss.dit.patch: [{}, {}], not [{}, {}]", patch.n, patch.k, cfg.dim, cfg.in_dim)));
        }
        Ok(Dit { t1: hostlin("moss.dit.t_emb.1")?, t2: hostlin("moss.dit.t_emb.2")?, tp: hostlin("moss.dit.t_proj")?, txt1: l.lin("moss.dit.txt_emb.1", true)?,
                 txt2: l.lin("moss.dit.txt_emb.2", true)?, patch, blocks, head_mod, head: l.lin("moss.dit.head", true)?, bytes: l.bytes.get(), cfg })
    }

    /// The time embedding t [dim] and its projection t_mod [6, dim] of a timestep (float32, as the reference's
    /// autocast("cuda", float32) has them)
    pub fn time(&self, timestep: f32) -> (Vec<f32>, Vec<f32>) {
        let half = self.cfg.freq_dim / 2;
        // sinusoidal_embedding_1d: the angles in float64, [cos | sin], then float32
        let mut s = vec![0f32; self.cfg.freq_dim];
        for i in 0..half {
            let a = timestep as f64 * 10000f64.powf(-(i as f64) / half as f64);
            s[i] = a.cos() as f32;
            s[half + i] = a.sin() as f32;
        }
        let h = silu(&matvec(&self.t1.0, &self.t1.1, &s));
        let t = matvec(&self.t2.0, &self.t2.1, &h);
        let tm = matvec(&self.tp.0, &self.tp.1, &silu(&t));
        (t, tm)
    }

    /// A prompt's text rows [512, text_dim] (float32; the encoder's output, zeros past the prompt) as the blocks read it
    pub fn text(&self, ops: &Ops, s: &mut Scratch, ctx: &[f32]) -> Result<Text> {
        let (d, rows) = (self.cfg.dim, ctx.len() / self.cfg.text_dim);
        // the encoder's output is bfloat16 in the reference
        let x = ops.put_bf(s, "cx", ctx)?;
        let h = s.get(&ops.gpu, "ch", rows * d * 2)?;
        ops.linear(x, rows, &self.txt1, h, Dt::BF16)?;
        ops.nsd.gelu(h, Dt::BF16, rows * d, true)?;
        let c = s.get(&ops.gpu, "cc", rows * d * 2)?;
        ops.linear(h, rows, &self.txt2, c, Dt::BF16)?;
        let mut kv = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            let k = DevBuf::new(&ops.gpu, rows * d * 2)?;
            let v = DevBuf::new(&ops.gpu, rows * d * 2)?;
            ops.linear(c, rows, &b.ck, k.ptr(), Dt::BF16)?;
            ops.nsd.rms_norm_mod(k.ptr(), Dt::BF16, rows, d, b.cnk.ptr(), self.cfg.eps, none(), none(), none(), k.ptr(), Dt::BF16)?;
            ops.linear(c, rows, &b.cv, v.ptr(), Dt::BF16)?;
            kv.push((k, v));
        }
        Ok(Text { kv })
    }

    /// the text embedding's output (the check's)
    pub fn text_rows(&self, s: &Scratch, rows: usize) -> Result<Vec<f32>> {
        read_bf(s.buf("cc"), rows * self.cfg.dim)
    }

    /// Each block's (shift, scale, gate) x 2 for this step's t_mod: [layers, 6, dim] float32 on the card, then the
    /// head's (shift, scale) [2, dim]
    pub fn modulations(&self, ops: &Ops, s: &mut Scratch, t: &[f32], tmod: &[f32]) -> Result<M> {
        let d = self.cfg.dim;
        let mut all = Vec::with_capacity((self.blocks.len() * 6 + 2) * d);
        for b in &self.blocks {
            all.extend(b.modulation.iter().zip(tmod).map(|(m, x)| m + x));
        }
        for j in 0..2 {
            all.extend((0..d).map(|i| self.head_mod[j * d + i] + t[i]));
        }
        ops.put_f32(s, "mods", &all)
    }

    /// The DiT's output [T, 128] (bfloat16 values as floats) for latents [T, 128] (frames-major), a prompt's text and
    /// this step's modulations (`modulations`). `trace`: block 0's and the last block's outputs and the tokens (the
    /// check's)
    pub fn forward(&self, ops: &Ops, s: &mut Scratch, lat: &[f32], text: &Text, mods: M, trace: Option<&mut Vec<Vec<f32>>>) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (d, t) = (c.dim, lat.len() / c.in_dim);
        let g = &ops.gpu;
        let nsd = &ops.nsd;
        let xin = ops.put_bf(s, "dxin", lat)?;
        let x = s.get(g, "dx", t * d * 4)?;
        let h = s.get(g, "dh", t * d * 2)?;
        let q = s.get(g, "dq", t * d * 2)?;
        let k = s.get(g, "dk", t * d * 2)?;
        let v = s.get(g, "dv", t * d * 2)?;
        let o = s.get(g, "do", t * d * 2)?;
        let y = s.get(g, "dy", t * d * 2)?;
        let f = s.get(g, "df", t * c.ffn * 2)?;
        let cs = ops.put_f32(s, "dcs", &rope_table(t))?;
        // the patch embedding (bfloat16 out, as the reference's autocast) into the float32 stream
        ops.linear(xin, t, &self.patch, y, Dt::BF16)?;
        s.buf("dx").fill(0)?;
        ops.add(x, y, t, d, none())?;
        let mut tr = trace;
        if let Some(tr) = tr.as_deref_mut() {
            tr.push(read_bf(s.buf("dy"), t * d)?);
        }
        let m = |i: usize, j: usize| -> P { mods.cast::<u8>().wrapping_add(((i * 6 + j) * d) * 4).cast() };
        for (i, b) in self.blocks.iter().enumerate() {
            // self-attention
            ops.ln_mod(x, t, d, c.eps, m(i, 1), m(i, 0), h)?;
            ops.linear(h, t, &b.sq, q, Dt::BF16)?;
            ops.linear(h, t, &b.sk, k, Dt::BF16)?;
            ops.linear(h, t, &b.sv, v, Dt::BF16)?;
            nsd.rms_norm_mod(q, Dt::BF16, t, d, b.snq.ptr(), c.eps, none(), none(), none(), q, Dt::BF16)?;
            nsd.rms_norm_mod(k, Dt::BF16, t, d, b.snk.ptr(), c.eps, none(), none(), none(), k, Dt::BF16)?;
            nsd.rope(q, Dt::BF16, t, c.heads, HEAD, d, cs, HEAD)?;
            nsd.rope(k, Dt::BF16, t, c.heads, HEAD, d, cs, HEAD)?;
            nsd.attention(q, k, v, Dt::BF16, t, c.heads, HEAD, d, o, Dt::BF16)?;
            ops.linear(o, t, &b.so, y, Dt::BF16)?;
            ops.add(x, y, t, d, m(i, 2))?;
            // cross-attention over the text
            nsd.layer_norm(x, Dt::F32, t, d, b.n3w.ptr(), b.n3b.ptr(), c.eps, h, Dt::BF16)?;
            ops.linear(h, t, &b.cq, q, Dt::BF16)?;
            nsd.rms_norm_mod(q, Dt::BF16, t, d, b.cnq.ptr(), c.eps, none(), none(), none(), q, Dt::BF16)?;
            let (tk, tv) = &text.kv[i];
            nsd.attention_qk(q, t, d, tk.ptr(), tv.ptr(), TEXT_ROWS, d, Dt::BF16, c.heads, HEAD, o, Dt::BF16)?;
            ops.linear(o, t, &b.co, y, Dt::BF16)?;
            ops.add(x, y, t, d, none())?;
            // the MLP
            ops.ln_mod(x, t, d, c.eps, m(i, 4), m(i, 3), h)?;
            ops.linear(h, t, &b.f1, f, Dt::BF16)?;
            nsd.gelu(f, Dt::BF16, t * c.ffn, true)?;
            ops.linear(f, t, &b.f2, y, Dt::BF16)?;
            ops.add(x, y, t, d, m(i, 5))?;
            if let Some(tr) = tr.as_deref_mut() {
                if i == 0 || i + 1 == self.blocks.len() {
                    tr.push(crate::nn::read_f32(s.buf("dx"), t * d)?);
                }
            }
        }
        // the head: (shift, scale) after the blocks' modulations
        let n = self.blocks.len();
        ops.ln_mod(x, t, d, c.eps, m(n, 1), m(n, 0), h)?;
        let out = s.get(g, "dout", t * c.in_dim * 2)?;
        ops.linear(h, t, &self.head, out, Dt::BF16)?;
        read_bf(s.buf("dout"), t * c.in_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rope_permutation_pairs_halves() {
        let p = rope_perm(2);
        assert_eq!(&p[..3], &[0, 2, 4]);
        assert_eq!(p[64], 1);
        assert_eq!(p[127], 127);
        assert_eq!(p[128], 128);
        assert_eq!(p[192], 129);
    }

    #[test]
    fn the_rope_table_is_precompute_freqs_cis() {
        let cs = rope_table(2);
        assert_eq!((cs[0], cs[1]), (1.0, 0.0));
        assert!((cs[128] - 1f32.cos()).abs() < 1e-7 && (cs[129] - 1f32.sin()).abs() < 1e-7);
    }
}
