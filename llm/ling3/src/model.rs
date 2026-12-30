//! Ling-3.3-flash (`bailingmoe3`): 72 layers of hidden 4096 (docs/ports/ling33.md).
//!
//! ```text
//!   attention:    Kimi Delta Attention on seven layers of eight (64 heads of 128 with short convolutions, a decay a channel, a beta a
//!                 head, a state of 128 x 128 a head); on every eighth compressed sparse attention: MLA (q rank 1536, a latent of 512 and
//!                 a rotated key of 64 a position, a gate a head) over the 512 blocks of 4 positions an indexer picks
//!   feed-forward: dense on layers 0-3; then 512 routed experts of 1280 (8 a token, from the best 4 of 8 groups, sigmoid scores with a
//!                 selection bias) and a shared one
//! ```
//!
//! The tensor names are llama.cpp's (src/models/bailingmoe3.cpp).

use nextcuda_gguf::{GType, Gguf, Tensor, Value};

use crate::{e, ModelResult as Result};

pub const ARCH: &str = "bailingmoe3";

/// The hyper-parameters
#[derive(Clone, Debug)]
pub struct Hp {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub eps: f32,
    pub ctx_train: usize,
    /// per layer: compressed sparse attention (else KDA)
    pub csa: Vec<bool>,
    /// KDA
    pub kda_dim: usize,
    pub kda_conv: usize,
    pub kda_low: f32,
    /// MLA: ranks, a head's plain and rotated query, its value
    pub q_lora: usize,
    pub kv_lora: usize,
    pub nope: usize,
    pub rot: usize,
    pub v_dim: usize,
    pub rope_base: f32,
    /// the rotated query and key are stored as halves (a file of the vision model, `rope.dimension_sections`), not as adjacent pairs
    pub halves: bool,
    /// the indexer
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top: usize,
    pub idx_pool: usize,
    pub ln_eps: f32,
    /// feed-forward
    pub n_dense: usize,
    pub ffn_dense: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub ffn_expert: usize,
    pub ffn_shared: usize,
    pub groups: usize,
    pub groups_used: usize,
    pub expert_scale: f32,
    /// the bounds of the gated middle a layer (infinite: none)
    pub clamp: Vec<f32>,
    pub clamp_shared: Vec<f32>,
}

fn uint(f: &Gguf, k: &str) -> Result<usize> {
    f.arch_meta(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| e(format!("metadata {ARCH}.{k} is missing")))
}
fn float(f: &Gguf, k: &str) -> Result<f32> {
    f.arch_meta(k).and_then(Value::as_f64).map(|v| v as f32).ok_or_else(|| e(format!("metadata {ARCH}.{k} is missing")))
}

impl Hp {
    pub fn of(f: &Gguf) -> Result<Hp> {
        let blocks = uint(f, "block_count")?;
        let n_layer = blocks - uint(f, "nextn_predict_layers").unwrap_or(0).min(blocks);
        if uint(f, "attention.indexer.kpool").unwrap_or(0) == 0 {
            return Err(e("a Ling 3.0 - 3.2 file (no attention.indexer.kpool: full latent attention): this engine runs 3.3's compressed sparse attention only"));
        }
        let kv = f.arch_meta("attention.head_count_kv").and_then(Value::as_array).ok_or_else(|| e("attention.head_count_kv gives no layer pattern"))?;
        let csa: Vec<bool> = (0..n_layer).map(|i| kv.get(i).and_then(Value::as_u64).unwrap_or(0) != 0).collect();
        let bound = |k: &str| -> Vec<f32> {
            let a = f.arch_meta(k).and_then(Value::as_array);
            (0..n_layer).map(|i| a.and_then(|a| a.get(i)).and_then(Value::as_f64).filter(|v| *v > 1e-6).map_or(f32::INFINITY, |v| v as f32)).collect()
        };
        let q = uint(f, "attention.key_length_mla")?;
        let rot = uint(f, "rope.dimension_count")?;
        let hp = Hp {
            n_layer,
            n_embd: uint(f, "embedding_length")?,
            n_vocab: uint(f, "vocab_size")?,
            n_head: uint(f, "attention.head_count")?,
            eps: float(f, "attention.layer_norm_rms_epsilon")?,
            ctx_train: uint(f, "context_length").unwrap_or(0),
            csa,
            kda_dim: uint(f, "kda.head_dim")?,
            kda_conv: uint(f, "ssm.conv_kernel")?,
            kda_low: float(f, "kda.gate_lower_bound")?,
            q_lora: uint(f, "attention.q_lora_rank")?,
            kv_lora: uint(f, "attention.kv_lora_rank")?,
            nope: q.checked_sub(rot).ok_or_else(|| e("key_length_mla is below the rotated dimensions"))?,
            rot,
            v_dim: uint(f, "attention.value_length_mla")?,
            rope_base: float(f, "rope.freq_base")?,
            halves: f.arch_meta("rope.dimension_sections").and_then(Value::as_array).is_some_and(|a| a.iter().any(|v| v.as_u64().unwrap_or(0) > 0)),
            idx_heads: uint(f, "attention.indexer.head_count")?,
            idx_dim: uint(f, "attention.indexer.key_length")?,
            idx_top: uint(f, "attention.indexer.top_k")?,
            idx_pool: uint(f, "attention.indexer.kpool")?,
            ln_eps: float(f, "attention.layer_norm_epsilon")?,
            n_dense: uint(f, "leading_dense_block_count")?,
            ffn_dense: uint(f, "feed_forward_length")?,
            n_expert: uint(f, "expert_count")?,
            n_used: uint(f, "expert_used_count")?,
            ffn_expert: uint(f, "expert_feed_forward_length")?,
            ffn_shared: uint(f, "expert_shared_feed_forward_length")?,
            groups: uint(f, "expert_group_count").unwrap_or(1).max(1),
            groups_used: uint(f, "expert_group_used_count").unwrap_or(1).max(1),
            expert_scale: float(f, "expert_weights_scale")?,
            clamp: bound("swiglu_clamp_exp"),
            clamp_shared: bound("swiglu_clamp_shexp"),
        };
        // what the kernels are written for
        let want = [(hp.kda_dim, 128, "kda.head_dim"), (hp.kv_lora, 512, "attention.kv_lora_rank"), (hp.nope, 128, "the query's plain part"), (hp.rot, 64, "rope.dimension_count"),
                    (hp.idx_dim, 128, "attention.indexer.key_length"), (hp.idx_pool, 4, "attention.indexer.kpool")];
        if let Some(w) = want.iter().find(|w| w.0 != w.1) {
            return Err(e(format!("{} is {}: the kernels take {}", w.2, w.0, w.1)));
        }
        if hp.idx_top != 2048 || uint(f, "expert_gating_func")? != 2 || hp.n_dense >= n_layer || !hp.n_expert.is_multiple_of(hp.groups) {
            return Err(e("an indexer of other than 2048 positions, a router that is not a sigmoid, or no routed layer"));
        }
        Ok(hp)
    }

    /// KDA's width: heads x their dimension
    pub fn kw(&self) -> usize {
        self.n_head * self.kda_dim
    }
    pub fn moe(&self, il: usize) -> bool {
        il >= self.n_dense
    }

    /// The tensors of layer `il` that go to the card, by name (after `blk.N.`) and shape (outermost first)
    pub fn dense_tensors(&self, il: usize) -> Vec<(&'static str, Vec<usize>)> {
        let (c, h, kw) = (self.n_embd, self.n_head, self.kw());
        let mut v = vec![("attn_norm.weight", vec![c]), ("ffn_norm.weight", vec![c])];
        if self.csa[il] {
            v.extend([
                ("attn_q_a.weight", vec![self.q_lora, c]),
                ("attn_q_a_norm.weight", vec![self.q_lora]),
                ("attn_q_b.weight", vec![h * (self.nope + self.rot), self.q_lora]),
                ("attn_kv_a_mqa.weight", vec![self.kv_lora + self.rot, c]),
                ("attn_kv_a_norm.weight", vec![self.kv_lora]),
                ("attn_k_b.weight", vec![h, self.kv_lora, self.nope]),
                ("attn_v_b.weight", vec![h, self.v_dim, self.kv_lora]),
                ("attn_gate.weight", vec![h, c]),
                ("attn_output.weight", vec![c, h * self.v_dim]),
                ("indexer.attn_q_b.weight", vec![self.idx_heads * self.idx_dim, self.q_lora]),
                ("indexer.attn_k.weight", vec![self.idx_dim, c]),
                ("indexer.k_norm.weight", vec![self.idx_dim]),
                ("indexer.k_norm.bias", vec![self.idx_dim]),
                ("indexer.proj.weight", vec![self.idx_heads, c]),
                ("indexer_compressor_gate.weight", vec![self.idx_dim, c]),
                ("indexer_compressor_ape.weight", vec![self.idx_pool, self.idx_dim]),
            ]);
        } else {
            v.extend([
                ("attn_q.weight", vec![kw, c]),
                ("attn_k.weight", vec![kw, c]),
                ("attn_v.weight", vec![kw, c]),
                ("ssm_conv1d_q.weight", vec![1, kw, 1, self.kda_conv]),
                ("ssm_conv1d_k.weight", vec![1, kw, 1, self.kda_conv]),
                ("ssm_conv1d_v.weight", vec![1, kw, 1, self.kda_conv]),
                ("ssm_f_a.weight", vec![kw, c]),
                ("ssm_g_a.weight", vec![kw, c]),
                ("ssm_beta.weight", vec![h, c]),
                ("ssm_a", vec![h, 1]),
                ("ssm_dt.bias", vec![kw]),
                ("ssm_norm.weight", vec![self.kda_dim]),
                ("attn_output.weight", vec![c, kw]),
            ]);
        }
        if self.moe(il) {
            let s = self.ffn_shared;
            v.extend([("ffn_gate_inp.weight", vec![self.n_expert, c]), ("ffn_gate_shexp.weight", vec![s, c]), ("ffn_up_shexp.weight", vec![s, c]), ("ffn_down_shexp.weight", vec![c, s])]);
        } else {
            let s = self.ffn_dense;
            v.extend([("ffn_gate.weight", vec![s, c]), ("ffn_up.weight", vec![s, c]), ("ffn_down.weight", vec![c, s])]);
        }
        v
    }

    /// Every tensor there and of its shape; no other in the file. All problems, not the first
    pub fn check(&self, f: &Gguf) -> Vec<String> {
        let mut errs = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut one = |name: String, want: &[usize]| {
            match f.tensor(&name) {
                None => errs.push(format!("{name} is missing")),
                Some(t) => {
                    // (dimensions of 1 in front come and go with the writer)
                    let trim = |s: &[u64]| s.iter().map(|v| *v as usize).skip_while(|v| *v == 1).collect::<Vec<_>>();
                    let w: Vec<usize> = want.iter().copied().skip_while(|v| *v == 1).collect();
                    if trim(&t.shape) != w {
                        errs.push(format!("{name}: shape {:?}, the engine needs {want:?}", t.shape));
                    }
                }
            }
            seen.insert(name);
        };
        let (c, x, ff) = (self.n_embd, self.n_expert, self.ffn_expert);
        one("token_embd.weight".into(), &[self.n_vocab, c]);
        one("output.weight".into(), &[self.n_vocab, c]);
        one("output_norm.weight".into(), &[c]);
        for il in 0..self.n_layer {
            for (n, s) in self.dense_tensors(il) {
                one(format!("blk.{il}.{n}"), &s);
            }
            if self.moe(il) {
                one(format!("blk.{il}.exp_probs_b.bias"), &[x]);
                one(format!("blk.{il}.ffn_gate_exps.weight"), &[x, ff, c]);
                one(format!("blk.{il}.ffn_up_exps.weight"), &[x, ff, c]);
                one(format!("blk.{il}.ffn_down_exps.weight"), &[x, c, ff]);
            }
        }
        for t in &f.tensors {
            if !seen.contains(&t.name) {
                errs.push(format!("{}: in the file, not a tensor this engine knows ({:?} {})", t.name, t.shape, t.ty.name()));
            }
        }
        for il in self.n_dense..self.n_layer {
            for n in ["gate", "up", "down"] {
                if let Some(t) = f.tensor(&format!("blk.{il}.ffn_{n}_exps.weight")) {
                    if !crate::cpu::supports(t.ty.code() as i32) {
                        errs.push(format!("{}: {} has no product here (IQ2_XXS, IQ2_XS, IQ2_S)", t.name, t.ty.name()));
                    }
                }
            }
            let ty = |n: &str| f.tensor(&format!("blk.{il}.ffn_{n}_exps.weight")).map(|t| t.ty);
            if ty("gate") != ty("up") {
                errs.push(format!("blk.{il}: gate and up experts of two types"));
            }
        }
        errs
    }

    /// Layer il's experts' types: gate (= up) and down
    pub fn expert_types(&self, f: &Gguf, il: usize) -> Result<(GType, GType)> {
        let ty = |n: &str| f.tensor(&format!("blk.{il}.ffn_{n}_exps.weight")).map(|t| t.ty).ok_or_else(|| e(format!("blk.{il}.ffn_{n}_exps.weight is missing")));
        Ok((ty("gate")?, ty("down")?))
    }
}

/// What a tensor is, for the memory plan
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// on the card
    Dense,
    /// the token table: in RAM, rows as wanted
    Embed,
    Experts,
}

pub fn class(t: &Tensor) -> Class {
    if t.name == "token_embd.weight" {
        Class::Embed
    } else if t.name.contains("_exps.") {
        Class::Experts
    } else {
        Class::Dense
    }
}
