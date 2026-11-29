//! The frozen backbone: Qwen3.5-4B's language model (llama.cpp's GGUF, nextcuda's own Qwen3.5 core) with Jeveration's
//! rank-256 LoRAs on every projection (attention q k v o, DeltaNet qkv z out, the MLPs' gate up down), and its one
//! pass: the prompt in the chat template, then the 128 decision rows, which see each other both ways in the
//! full-attention layers (`Qwen35::forward_tail`). Its output: the decision rows' final normed states [128, 2560].
//!
//! ```text
//!   <|im_start|>user\nGenerate an image: {prompt, at most 128 tokens}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
//! ```

use std::path::Path;
use std::sync::{Arc, Mutex};

use nextcuda_core::{DevBuf, Gpu};
use nextcuda_gguf::Gguf;
use nextcuda_image::{Error, Result};
use nextcuda_qwen35::engine::{HostLora, Proj, Qwen35, Session};
use nextcuda_tok::Tokenizer;

use crate::weights::Src;

/// the prompt's longest cut (MAX_PROMPT_TOKENS)
pub const MAX_PROMPT: usize = 128;
const RANK: usize = 256;
/// the chat template around a prompt (add_generation_prompt, enable_thinking=False)
const HEAD: &str = "<|im_start|>user\nGenerate an image: ";
const TAIL: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
/// the session's rows: the template, the prompt and the decision rows with room
const CTX: usize = 512;

pub struct Backbone {
    engine: Qwen35<'static>,
    tok: Tokenizer,
    session: Mutex<Session>,
    pub lora_bytes: u64,
}

/// transformers' grouped value heads to llama.cpp's tiled order (`_reorder_v_heads`): the rows (or columns) of
/// `heads` heads of `dim` each, from head g r + v (g a key head, v of r) to v nk + g
fn tile_heads(x: &[f32], heads: usize, nk: usize, dim: usize, inner: usize) -> Vec<f32> {
    let r = heads / nk;
    let block = dim * inner;
    let mut out = vec![0f32; x.len()];
    for g in 0..nk {
        for v in 0..r {
            let from = (g * r + v) * block;
            let to = (v * nk + g) * block;
            out[to..to + block].copy_from_slice(&x[from..from + block]);
        }
    }
    out
}

impl Backbone {
    /// The model on `gpu` alone with the checkpoint's LoRAs (`s`: its "ema." tensors)
    pub fn load(file: &Path, s: &Src, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Backbone> {
        let f: &'static Gguf = Box::leak(Box::new(Gguf::open(file).map_err(|e| Error(e.0))?));
        if f.architecture() != "qwen35" {
            return Err(Error(format!("{}: a {} file; Jeveration's backbone is Qwen3.5-4B (qwen35)", file.display(), f.architecture())));
        }
        let tok = Tokenizer::from_gguf(f).map_err(Error)?;
        // a half attention cache (the pass is short; the reference's is bfloat16)
        nextcuda_qwen35::engine::set_kv_default("f16");
        let engine = Qwen35::load(f, std::slice::from_ref(gpu), false, (CTX, 1), log).map_err(|e| Error(e.0))?;
        let g = &engine.g;
        let (nk, nv, sd) = (g.k_heads, g.v_heads, g.state);
        let mut adds = Vec::new();
        for l in 0..g.layers {
            let p = format!("lm.layers.{l}.");
            let mut take = |name: &str, proj: Proj, rows: Option<usize>, cols: Option<usize>| -> Result<()> {
                let a_sh = s.shape(&format!("{p}{name}.lora_A"))?;
                let b_sh = s.shape(&format!("{p}{name}.lora_B"))?;
                if a_sh[0] != RANK || b_sh[1] != RANK {
                    return Err(Error(format!("{p}{name}: a LoRA of rank {} / {} (256 wanted)", a_sh[0], b_sh[1])));
                }
                let mut a = s.f32(&format!("{p}{name}.lora_A"))?;
                let mut b = s.f32(&format!("{p}{name}.lora_B"))?;
                // B's rows from `rows` on are value heads (qkv's v part, z); A's columns are value heads (out)
                if let Some(r0) = rows {
                    let tiled = tile_heads(&b[r0 * RANK..], nv, nk, sd, RANK);
                    b[r0 * RANK..].copy_from_slice(&tiled);
                }
                if let Some(c) = cols {
                    for row in a.chunks_exact_mut(c) {
                        let tiled = tile_heads(row, nv, nk, sd, 1);
                        row.copy_from_slice(&tiled);
                    }
                }
                adds.push((l, proj, HostLora { a, b, rank: RANK, scale: 1.0 }));
                Ok(())
            };
            if g.full(l) {
                take("self_attn.q_proj", Proj::Q, None, None)?;
                take("self_attn.k_proj", Proj::K, None, None)?;
                take("self_attn.v_proj", Proj::V, None, None)?;
                take("self_attn.o_proj", Proj::O, None, None)?;
            } else {
                take("linear_attn.in_proj_qkv", Proj::Qkv, Some(2 * nk * sd), None)?;
                take("linear_attn.in_proj_z", Proj::Z, Some(0), None)?;
                take("linear_attn.out_proj", Proj::Out, None, Some(nv * sd))?;
            }
            take("mlp.gate_proj", Proj::Gate, None, None)?;
            take("mlp.up_proj", Proj::Up, None, None)?;
            take("mlp.down_proj", Proj::Down, None, None)?;
        }
        let lora_bytes = engine.set_lora(adds).map_err(|e| Error(e.0))?;
        let session = engine.session(CTX).map_err(|e| Error(e.0))?;
        Ok(Backbone { engine, tok, session: Mutex::new(session), lora_bytes })
    }

    pub fn hidden(&self) -> usize {
        self.engine.g.n_embd
    }

    /// The template's ids for a prompt (the prompt cut to 128 tokens)
    pub fn ids(&self, prompt: &str) -> Vec<u32> {
        let mut ids = self.tok.encode(HEAD);
        let mut p = self.tok.encode_ordinary(prompt);
        p.truncate(MAX_PROMPT);
        ids.extend(p);
        ids.extend(self.tok.encode(TAIL));
        ids
    }

    /// The pass: the prompt's ids then the decision rows [n, hidden] -> the decision rows' final normed states (card)
    pub fn decide(&self, ids: &[u32], rows: &[f32]) -> Result<DevBuf> {
        let ne = self.hidden();
        let n = rows.len() / ne;
        let mut s = self.session.lock().unwrap_or_else(|p| p.into_inner());
        self.engine.reset_session(&mut s).map_err(|e| Error(e.0))?;
        let mut out: Option<DevBuf> = None;
        let total = ids.len() + n;
        let mut tap = |name: &str, b: &DevBuf| -> nextcuda_core::Result<()> {
            if name == "result_norm" {
                // the last n rows, copied out of the pass's arena
                let keep = DevBuf::new(b.gpu(), n * ne * 4)?;
                keep.copy_within(0, b, (total - n) * ne * 4, n * ne * 4)?;
                out = Some(keep);
            }
            Ok(())
        };
        self.engine.forward_tail(&mut s, ids, rows, &mut tap).map_err(|e| Error(e.0))?;
        out.ok_or_else(|| Error("the backbone's pass gave no result_norm rows".into()))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn value_heads_tile_as_llama_cpp() {
        // 4 value heads over 2 key heads (2 each), one value a head: grouped [g0v0, g0v1, g1v0, g1v1] -> tiled
        // [g0v0, g1v0, g0v1, g1v1]
        let x = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(super::tile_heads(&x, 4, 2, 1, 1), vec![0.0, 2.0, 1.0, 3.0]);
    }
}
