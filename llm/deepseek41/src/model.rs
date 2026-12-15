//! DeepSeek-V4.1-Flash (`deepseek41`, llama.cpp's GGUF form): 40 layers of hidden 5120 (docs/ports/deepseek41.md).
//!
//! ```text
//!   every layer:  four hyper-connection streams, the pre-mix of a half applied one half later (attention takes the
//!                 previous FFN mix's pre, the FFN the attention mix's); Engram before layers 1 and 14 (a hashed n-gram
//!                 table of 768M rows of 256, 24 rows a token, gated into the streams)
//!   attention:    64 heads of 512 against one shared key = value row (rope on its last 64 dims), a sink a head; keys:
//!                 a raw window of 128 rows, and on layers 2-39 compressed rows (2 tokens a row on 2-19, 1 on 20-39)
//!                 written by four source layers (2, 8, 14, 20) and picked by a lightning indexer (32 heads of 128,
//!                 top 512; layers 24-36 only inside the 2048 blocks of 8 that layer 20 chose); output in 8 groups
//!   feed-forward: 384 routed experts of 2304 (6 a token, sqrt-softplus scores, a selection bias, weights x 1.5) and
//!                 a shared one, SwiGLU clamped at 10
//! ```
//!
//! The tensor names are llama.cpp's (PR 30817, src/models/deepseek41.cpp); the drafter (DSpark, architecture `dflash`)
//! is a file of its own beside the shards.

use std::path::{Path, PathBuf};

use nextcuda_gguf::{GType, Gguf, Tensor, Value};

use crate::{e, ModelResult as Result};

pub const ARCH: &str = "deepseek41";

/// The Engram's constants (`ple.*`, `engram.*`)
#[derive(Clone, Debug)]
pub struct Engram {
    /// the layers it runs before (one module each, in order)
    pub layers: Vec<usize>,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    /// a table row's width
    pub dim: usize,
    /// [module][ngram]
    pub mult: Vec<u64>,
    /// [module][column]: absolute rows of the table, and each column's prime
    pub offsets: Vec<u32>,
    pub vocab: Vec<u32>,
    pub pad_id: u32,
    /// token -> the id the hash takes (negative: dead)
    pub token_map: Vec<i64>,
}

impl Engram {
    /// columns (rows of the table) a token reads in one module: (ngram - 1) x heads
    pub fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }
    /// which module runs before layer `il`
    pub fn module(&self, il: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == il)
    }
}

/// The hyper-parameters
#[derive(Clone, Debug)]
pub struct Hp {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    /// a head's width (key = value = 512) and the rotated dims at its end
    pub head_dim: usize,
    pub rope_dims: usize,
    pub q_lora: usize,
    pub window: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    /// per layer: 0 (window only), 2 or 1 tokens a compressed row
    pub ratios: Vec<usize>,
    pub kv_sources: Vec<usize>,
    pub idx_sources: Vec<usize>,
    pub cand_source: Option<usize>,
    pub cand_blocks: usize,
    pub cand_block: usize,
    pub eps: f32,
    pub hc: usize,
    pub hc_iters: usize,
    pub hc_eps: f32,
    pub rope_base: f32,
    pub comp_rope_base: f32,
    pub yarn_factor: f32,
    pub yarn_orig_ctx: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub ffn_expert: usize,
    pub n_shared: usize,
    pub expert_scale: f32,
    pub gating: u64,
    pub clamp: Vec<f32>,
    pub clamp_shared: Vec<f32>,
    pub ctx_train: usize,
    pub bos: u32,
    pub eos: u32,
    pub engram: Option<Engram>,
}

/// One layer's place in the cross-layer scheme (docs/ports/deepseek41.md, section 0)
#[derive(Clone, Debug)]
pub struct Layer {
    pub il: usize,
    pub ratio: usize,
    /// the layer whose compressed rows it reads (its own when it writes them)
    pub kv_src: Option<usize>,
    /// the layer whose top-k it uses (its own when it scores)
    pub topk_src: Option<usize>,
    /// writes compressed rows (a compressor; with a gate when the ratio is 2)
    pub compressor: bool,
    /// scores with the indexer (its own q_b and proj)
    pub indexer: bool,
    /// picks the candidate blocks the later indexers score inside
    pub cand_source: bool,
    /// scores only inside the candidate source's blocks
    pub use_cand: bool,
    /// Engram module before it
    pub engram: Option<usize>,
    /// the routed experts' types: gate (= up) and down
    pub gate_ty: GType,
    pub down_ty: GType,
}

fn arr(f: &Gguf, k: &str) -> Option<Vec<Value>> {
    f.arch_meta(k).and_then(Value::as_array).map(|a| a.to_vec())
}
fn u(f: &Gguf, k: &str) -> Result<usize> {
    f.arch_meta(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| e(format!("{ARCH}.{k} is missing")))
}
fn fl(f: &Gguf, k: &str) -> Result<f32> {
    f.arch_meta(k).and_then(Value::as_f64).map(|v| v as f32).ok_or_else(|| e(format!("{ARCH}.{k} is missing")))
}
fn us(f: &Gguf, k: &str) -> Result<Vec<usize>> {
    arr(f, k).ok_or_else(|| e(format!("{ARCH}.{k} is missing")))?.iter().map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| e(format!("{ARCH}.{k}: not integers")))).collect()
}
fn fls(f: &Gguf, k: &str) -> Result<Vec<f32>> {
    arr(f, k).ok_or_else(|| e(format!("{ARCH}.{k} is missing")))?.iter().map(|v| v.as_f64().map(|x| x as f32).ok_or_else(|| e(format!("{ARCH}.{k}: not numbers")))).collect()
}

impl Hp {
    pub fn of(f: &Gguf) -> Result<Hp> {
        if f.architecture() != ARCH {
            return Err(e(format!("architecture {:?}, not {ARCH}", f.architecture())));
        }
        let n_layer = u(f, "block_count")?;
        let mut ratios = us(f, "attention.compress_ratios")?;
        if ratios.len() < n_layer {
            return Err(e(format!("compress_ratios has {} entries for {n_layer} layers", ratios.len())));
        }
        // (entries past the layers belong to MTP layers the file does not have)
        ratios.truncate(n_layer);
        let n_vocab = f.tensor("token_embd.weight").map(|t| t.shape[0] as usize).ok_or_else(|| e("token_embd.weight is missing"))?;
        let engram = match f.arch_meta("ple.layers") {
            Some(_) => {
                let mult = arr(f, "ple.layer_multipliers").ok_or_else(|| e("ple.layer_multipliers is missing"))?.iter().map(|v| v.as_u64().unwrap_or(0)).collect();
                let offsets = us(f, "ple.head_offsets")?.into_iter().map(|v| v as u32).collect();
                let vocab = us(f, "ple.head_vocab_sizes")?.into_iter().map(|v| v as u32).collect();
                let token_map = arr(f, "engram.token_map").ok_or_else(|| e("engram.token_map is missing"))?.iter().map(|v| v.as_i64().unwrap_or(-1)).collect();
                Some(Engram {
                    layers: us(f, "ple.layers")?,
                    ngram: u(f, "ple.ngram_size")?,
                    heads_per_ngram: u(f, "ple.heads_per_ngram")?,
                    dim: u(f, "embedding_length_per_layer_input")?,
                    mult,
                    offsets,
                    vocab,
                    pad_id: u(f, "engram.pad_token_id")? as u32,
                    token_map,
                })
            }
            None => None,
        };
        let tok = |k: &str, d: u32| f.meta(k).and_then(Value::as_u64).map_or(d, |v| v as u32);
        Ok(Hp {
            n_layer,
            n_embd: u(f, "embedding_length")?,
            n_vocab,
            n_head: u(f, "attention.head_count")?,
            head_dim: u(f, "attention.key_length")?,
            rope_dims: u(f, "rope.dimension_count")?,
            q_lora: u(f, "attention.q_lora_rank")?,
            window: u(f, "attention.sliding_window")?,
            idx_heads: u(f, "attention.indexer.head_count")?,
            idx_dim: u(f, "attention.indexer.key_length")?,
            idx_top_k: u(f, "attention.indexer.top_k")?,
            o_groups: u(f, "attention.output_group_count")?,
            o_lora: u(f, "attention.output_lora_rank")?,
            ratios,
            kv_sources: us(f, "attention.kv_source_layers")?,
            idx_sources: us(f, "attention.indexer.source_layers")?,
            cand_source: f.arch_meta("attention.indexer.candidate_source_layer").and_then(Value::as_u64).map(|v| v as usize),
            cand_blocks: f.arch_meta("attention.indexer.candidate_top_k_blocks").and_then(Value::as_u64).unwrap_or(2048) as usize,
            cand_block: f.arch_meta("attention.indexer.candidate_block_size").and_then(Value::as_u64).unwrap_or(8) as usize,
            eps: fl(f, "attention.layer_norm_rms_epsilon")?,
            hc: u(f, "hyper_connection.count")?,
            hc_iters: u(f, "hyper_connection.sinkhorn_iterations")?,
            hc_eps: fl(f, "hyper_connection.epsilon")?,
            rope_base: fl(f, "rope.freq_base")?,
            comp_rope_base: fl(f, "attention.compress_rope_freq_base")?,
            yarn_factor: fl(f, "rope.scaling.factor")?,
            yarn_orig_ctx: u(f, "rope.scaling.original_context_length")?,
            yarn_beta_fast: fl(f, "rope.scaling.yarn_beta_fast")?,
            yarn_beta_slow: fl(f, "rope.scaling.yarn_beta_slow")?,
            n_expert: u(f, "expert_count")?,
            n_used: u(f, "expert_used_count")?,
            ffn_expert: u(f, "expert_feed_forward_length")?,
            n_shared: u(f, "expert_shared_count")?,
            expert_scale: fl(f, "expert_weights_scale")?,
            gating: u(f, "expert_gating_func")? as u64,
            clamp: fls(f, "swiglu_clamp_exp")?,
            clamp_shared: fls(f, "swiglu_clamp_shexp")?,
            ctx_train: u(f, "context_length")?,
            bos: tok("tokenizer.ggml.bos_token_id", 0),
            eos: tok("tokenizer.ggml.eos_token_id", 1),
            engram,
        })
    }

    /// The layers' places in the scheme, and their experts' types
    pub fn layers(&self, f: &Gguf) -> Result<Vec<Layer>> {
        (0..self.n_layer).map(|il| {
            let ratio = self.ratios[il];
            let last = |v: &[usize]| if ratio == 0 { None } else { v.iter().copied().filter(|&s| s <= il).max() };
            let ty = |n: &str| f.tensor(&format!("blk.{il}.ffn_{n}_exps.weight")).map(|t| t.ty).ok_or_else(|| e(format!("blk.{il}.ffn_{n}_exps.weight is missing")));
            let (gate_ty, up_ty, down_ty) = (ty("gate")?, ty("up")?, ty("down")?);
            if gate_ty != up_ty {
                return Err(e(format!("layer {il}: gate {} and up {} differ (one type is assumed for both)", gate_ty.name(), up_ty.name())));
            }
            let kv_src = last(&self.kv_sources);
            let topk_src = last(&self.idx_sources);
            let cand_source = self.cand_source == Some(il);
            Ok(Layer {
                il,
                ratio,
                kv_src,
                topk_src,
                compressor: kv_src == Some(il),
                indexer: topk_src == Some(il),
                cand_source,
                use_cand: topk_src == Some(il) && self.cand_source.is_some_and(|c| il > c),
                engram: self.engram.as_ref().and_then(|g| g.module(il)),
                gate_ty,
                down_ty,
            })
        }).collect()
    }

    /// The rope of a layer: (base, freq_scale, ext_factor, attn_factor) as llama.cpp gives ggml_rope_ext
    /// (src/models/deepseek41.cpp:596-611): ratio 0 plain, else the compressed base with YaRN, its magnitude cancelled
    pub fn rope(&self, ratio: usize) -> Rope {
        let n = self.rope_dims;
        if ratio == 0 {
            return Rope::new(n, self.rope_base, 1.0, 0.0, 1.0, self.yarn_orig_ctx, self.yarn_beta_fast, self.yarn_beta_slow);
        }
        let fs = 1.0 / self.yarn_factor;
        let attn = 1.0 / (1.0 + 0.1 * (1.0 / fs).ln());
        Rope::new(n, self.comp_rope_base, fs, 1.0, attn, self.yarn_orig_ctx, self.yarn_beta_fast, self.yarn_beta_slow)
    }
}

/// ggml's rope parameters for ns_llm_deepseek41_rope (float as ggml computes them)
#[derive(Clone, Copy, Debug)]
pub struct Rope {
    pub n_dims: usize,
    pub theta_scale: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub corr: [f32; 2],
    pub mscale: f32,
}

impl Rope {
    #[allow(clippy::too_many_arguments)]
    pub fn new(n_dims: usize, base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, orig_ctx: usize, beta_fast: f32, beta_slow: f32) -> Rope {
        // ggml.c's ggml_rope_yarn_corr_dims, truncated
        let dim = |rot: f32| n_dims as f32 * (orig_ctx as f32 / (rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln());
        let corr = [dim(beta_fast).floor().max(0.0), dim(beta_slow).ceil().min(n_dims as f32 - 1.0)];
        Rope { n_dims, theta_scale: base.powf(-2.0 / n_dims as f32), freq_scale, ext_factor, corr, mscale: attn_factor }
    }
}

/// The drafter beside the shards (`*-DSpark.gguf`), or NS_DS41_DRAFTER's
pub fn drafter_path(f: &Gguf) -> Option<PathBuf> {
    if let Some(p) = std::env::var("NS_DS41_DRAFTER").ok().filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let dir = f.paths.first()?.parent()?;
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|x| x.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".gguf") && n.to_lowercase().contains("dspark"))).collect();
    v.sort();
    v.into_iter().next()
}

/// The drafter's geometry (architecture `dflash`, DSpark: L/src/models/dspark.cpp)
#[derive(Clone, Debug)]
pub struct Drafter {
    pub path: PathBuf,
    pub blocks: usize,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub n_expert: usize,
    pub n_used: usize,
    pub mask_token: u32,
    pub expert_ty: GType,
    /// bytes: routed experts, the rest
    pub expert_bytes: u64,
    pub other_bytes: u64,
}

impl Drafter {
    pub fn open(path: &Path) -> Result<Drafter> {
        let f = Gguf::open(path).map_err(|x| e(x.0))?;
        if f.architecture() != "dflash" {
            return Err(e(format!("{}: architecture {:?}, not dflash", path.display(), f.architecture())));
        }
        if f.tensor("markov_w1.weight").is_none() && !f.tensors.iter().any(|t| t.name.starts_with("markov_w1")) {
            return Err(e(format!("{}: no markov_w1: a DFlash file, not DSpark", path.display())));
        }
        let m = |k: &str| f.arch_meta(k).and_then(Value::as_u64).map(|v| v as usize);
        let tl = f.arch_meta("target_layers").or_else(|| f.arch_meta("dspark.target_layers")).and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|v| v as usize).collect()).unwrap_or_default();
        let exp: Vec<&Tensor> = f.tensors.iter().filter(|t| t.name.contains("_exps")).collect();
        let expert_bytes = exp.iter().map(|t| t.bytes).sum();
        Ok(Drafter {
            path: path.to_path_buf(),
            blocks: m("block_count").unwrap_or(0),
            block_size: m("block_size").or_else(|| m("dspark.block_size")).unwrap_or(0),
            target_layers: tl,
            n_expert: m("expert_count").unwrap_or(0),
            n_used: m("expert_used_count").unwrap_or(0),
            // (the file has it with the tokenizer's ids)
            mask_token: m("mask_token_id").or_else(|| f.meta("tokenizer.ggml.mask_token_id").and_then(Value::as_u64).map(|v| v as usize)).unwrap_or(0) as u32,
            expert_ty: exp.first().map_or(GType::F32, |t| t.ty),
            expert_bytes,
            other_bytes: f.total_bytes() - expert_bytes,
        })
    }
}

/// The tensors every layer must have, with their shapes (outermost first), and what each layer's role adds
pub fn check(f: &Gguf, hp: &Hp, layers: &[Layer]) -> Vec<String> {
    let mut bad = Vec::new();
    let (c, h, d, ql) = (hp.n_embd as u64, hp.n_head as u64, hp.head_dim as u64, hp.q_lora as u64);
    let (e_, ff, og, ol) = (hp.n_expert as u64, hp.ffn_expert as u64, hp.o_groups as u64, hp.o_lora as u64);
    let (ih, id) = (hp.idx_heads as u64, hp.idx_dim as u64);
    let hcm = (hp.hc * 2 + hp.hc * hp.hc) as u64;
    let want = |bad: &mut Vec<String>, n: &str, shape: &[u64]| match f.tensor(n) {
        None => bad.push(format!("{n} is missing")),
        Some(t) if t.shape != shape => bad.push(format!("{n}: shape {:?}, expected {shape:?}", t.shape)),
        _ => {}
    };
    want(&mut bad, "token_embd.weight", &[hp.n_vocab as u64, c]);
    want(&mut bad, "output.weight", &[hp.n_vocab as u64, c]);
    want(&mut bad, "output_norm.weight", &[c]);
    for l in layers {
        let b = |n: &str| format!("blk.{}.{n}.weight", l.il);
        for (n, s) in [("attn_norm", vec![c]), ("attn_q_a", vec![ql, c]), ("attn_q_a_norm", vec![ql]), ("attn_q_b", vec![h * d, ql]), ("attn_kv", vec![d, c]),
                       ("attn_kv_a_norm", vec![d]), ("attn_sinks", vec![h]), ("attn_output_a", vec![og * ol, h * d / og]), ("attn_output_b", vec![c, og * ol]),
                       ("ffn_norm", vec![c]), ("ffn_gate_inp", vec![e_, c]), ("ffn_gate_exps", vec![e_, ff, c]), ("ffn_up_exps", vec![e_, ff, c]),
                       ("ffn_down_exps", vec![e_, c, ff]), ("ffn_gate_shexp", vec![ff, c]), ("ffn_up_shexp", vec![ff, c]), ("ffn_down_shexp", vec![c, ff]),
                       ("hc_attn_fn", vec![hcm, hp.hc as u64 * c]), ("hc_attn_base", vec![hcm]), ("hc_attn_scale", vec![3]),
                       ("hc_ffn_fn", vec![hcm, hp.hc as u64 * c]), ("hc_ffn_base", vec![hcm]), ("hc_ffn_scale", vec![3])] {
            want(&mut bad, &b(n), &s);
        }
        want(&mut bad, &format!("blk.{}.exp_probs_b.bias", l.il), &[e_]);
        if l.compressor {
            want(&mut bad, &b("attn_compressor_kv"), &[d, c]);
            want(&mut bad, &b("attn_compressor_norm"), &[d]);
            if l.ratio > 1 {
                want(&mut bad, &b("attn_compressor_gate"), &[d, c]);
            }
            want(&mut bad, &b("indexer.attn_k"), &[id, d]);
            want(&mut bad, &b("indexer.k_norm"), &[id]);
        }
        if l.indexer {
            want(&mut bad, &b("indexer.attn_q_b"), &[ih * id, ql]);
            want(&mut bad, &b("indexer.proj"), &[ih, c]);
        }
        if let (Some(_), Some(g)) = (l.engram, hp.engram.as_ref()) {
            want(&mut bad, &b("engram_kv"), &[(hp.hc as u64 + 1) * c, (g.cols() * g.dim) as u64]);
            want(&mut bad, &b("engram_gate"), &[hp.hc as u64, c]);
        }
    }
    if let Some(g) = &hp.engram {
        match f.tensor("per_layer_token_embd.weight") {
            None => bad.push("per_layer_token_embd.weight (the Engram table) is missing".into()),
            Some(t) => {
                let rows = g.offsets.iter().zip(&g.vocab).map(|(o, v)| *o as u64 + *v as u64).max().unwrap_or(0);
                if t.shape.len() != 2 || t.shape[1] != g.dim as u64 || t.shape[0] < rows {
                    bad.push(format!("per_layer_token_embd.weight: shape {:?}, the hash reaches row {rows} of {}", t.shape, g.dim));
                }
            }
        }
        if g.mult.len() != g.layers.len() * g.ngram || g.offsets.len() != g.layers.len() * g.cols() || g.vocab.len() != g.offsets.len() {
            bad.push(format!("Engram constants: {} multipliers, {} offsets, {} primes for {} modules", g.mult.len(), g.offsets.len(), g.vocab.len(), g.layers.len()));
        }
    }
    if hp.gating != 4 {
        bad.push(format!("expert_gating_func {} (only 4, sqrt-softplus, is this model's)", hp.gating));
    }
    if hp.hc != 4 {
        bad.push(format!("{} hyper-connection streams (the kernels take 4)", hp.hc));
    }
    bad
}

/// The bytes of one expert (gate, up and down) of a layer
pub fn expert_bytes(hp: &Hp, l: &Layer) -> u64 {
    let n = (hp.ffn_expert * hp.n_embd) as u64;
    2 * l.gate_ty.bytes(n).unwrap_or(0) + l.down_ty.bytes(n).unwrap_or(0)
}

/// Where a tensor's bytes live in the plan
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// the routed experts (RAM / drive, a cache in VRAM)
    Experts,
    /// the Engram table (the drive, 24 rows of a token read)
    Engram,
    /// the token embedding (host memory: a row a token)
    Embed,
    /// the rest: on the card
    Dense,
}

pub fn class(t: &Tensor) -> Class {
    if t.name.contains("_exps") {
        Class::Experts
    } else if t.name == "per_layer_token_embd.weight" {
        Class::Engram
    } else if t.name == "token_embd.weight" {
        Class::Embed
    } else {
        Class::Dense
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_corr_dims_are_the_specs() {
        // docs/ports/deepseek41.md 1.4: base 160000, 64 dims, orig 65536, beta 32 / 1: lo 15, hi 25
        let r = Rope::new(64, 160000.0, 1.0 / 16.0, 1.0, 1.0 / (1.0 + 0.1 * 16f32.ln()), 65536, 32.0, 1.0);
        assert_eq!(r.corr, [15.0, 25.0]);
        // the YaRN magnitude cancelled to about 1
        assert!(((r.mscale * (1.0 + 0.1 * 16f32.ln())) - 1.0).abs() < 1e-6);
    }
}
