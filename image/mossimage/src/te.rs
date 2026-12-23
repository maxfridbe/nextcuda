//! The text encoder: Qwen3.5-9B (gated DeltaNet and gated full attention), its last hidden state after the final norm
//! for every token of the prompt in the chat template - the pipeline's `encode_prompt`. It is nextcuda's own Qwen3.5
//! model core (crates/qwen35) on its card, the rows read through its `result_norm` tap; the head's logits it makes beside
//! them are dropped.
//!
//! ```text
//!   <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n   (add_generation_prompt, enable_thinking)
//! ```
//!
//! A stand-in (the `te-key` file beside a smaller Qwen3.5 as the `text-encoder`): its rows mapped into the 9B's space
//! by a Plato key (a closed-form ridge map, PlatoKeys' format: `weight` [4096, d], `mu_x` [d], `mu_y` [4096]), as
//! ComfyUI-PlatoKeys' `apply_tensor` does with its defaults:
//!
//! ```text
//!   cond = mu_y + (rows - mu_x) weight^T          (the same template, the same tokens: one row a token)
//! ```
//!
//! Goghor/PlatoKeys' Qwen3.5-2B key: token cosine 0.898 to the 9B's rows (its calibration). The DiT is untouched.

use std::path::Path;
use std::sync::{Arc, Mutex};

use nextcuda_core::{Error, Gpu, Result};
use nextcuda_gguf::safetensors::SafeTensors;
use nextcuda_gguf::Gguf;
use nextcuda_qwen35::engine::{Qwen35, Session};
use nextcuda_tok::Tokenizer;

/// the hidden state's width
pub const HIDDEN: usize = 4096;
/// the pipeline's max_sequence_length
pub const MAX_TOKENS: usize = 4096;

/// A Plato key: a smaller encoder's rows into the 9B's (`weight` [HIDDEN, d], row-major float32)
pub struct Key {
    weight: Vec<f32>,
    mu_x: Vec<f32>,
    mu_y: Vec<f32>,
    pub d: usize,
}

impl Key {
    pub fn read(path: &Path) -> Result<Key> {
        let st = SafeTensors::open(path).map_err(|e| Error(format!("{}: {}", path.display(), e.0)))?;
        let w = st.need("weight").map_err(|e| Error(e.0))?;
        let (rows, d) = match w.shape[..] {
            [r, d] => (r as usize, d as usize),
            _ => return Err(Error(format!("{}: weight {:?}, a [{HIDDEN}, d] matrix (a one-layer key)", path.display(), w.shape))),
        };
        if rows != HIDDEN {
            return Err(Error(format!("{}: a key into {rows} wide rows, not MOSS-Image's {HIDDEN}", path.display())));
        }
        let f = |n: &str| st.f32(n).map_err(|e| Error(format!("{}: {}", path.display(), e.0)));
        let (weight, mu_x, mu_y) = (f("weight")?, f("mu_x")?, f("mu_y")?);
        if mu_x.len() != d || mu_y.len() != HIDDEN {
            return Err(Error(format!("{}: mu_x {} / mu_y {} values for a [{HIDDEN}, {d}] weight", path.display(), mu_x.len(), mu_y.len())));
        }
        Ok(Key { weight, mu_x, mu_y, d })
    }

    /// rows [n, d] -> [n, HIDDEN]
    pub fn map(&self, rows: &[f32]) -> Vec<f32> {
        let n = rows.len() / self.d;
        let mut out = vec![0f32; n * HIDDEN];
        let mut x = vec![0f32; self.d];
        for (r, o) in rows.chunks_exact(self.d).zip(out.chunks_exact_mut(HIDDEN)) {
            for ((xi, ri), mi) in x.iter_mut().zip(r).zip(&self.mu_x) {
                *xi = ri - mi;
            }
            for ((oj, wj), my) in o.iter_mut().zip(self.weight.chunks_exact(self.d)).zip(&self.mu_y) {
                *oj = my + wj.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
            }
        }
        out
    }
}

pub struct TextEncoder {
    engine: Qwen35<'static>,
    /// the stand-in's key (`te-key`): the engine's rows mapped into the 9B's
    key: Option<Key>,
    /// the engine's row width (HIDDEN, or the stand-in's)
    width: usize,
    tok: Tokenizer,
    session: Mutex<Session>,
    pub gpu: Arc<Gpu>,
}

/// The chat template's text for a prompt
pub fn template(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n")
}

impl TextEncoder {
    /// The model on `gpu` alone (its file kept open for the process: the engine reads its token rows from it); with
    /// `key`, a stand-in whose rows the key maps into the 9B's
    pub fn load(file: &Path, key: Option<&Path>, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<TextEncoder> {
        let f: &'static Gguf = Box::leak(Box::new(Gguf::open(file).map_err(|e| Error(e.0))?));
        if f.architecture() != "qwen35" {
            return Err(Error(format!("{}: a {} file; MOSS-Image's text encoder is Qwen3.5 (qwen35)", file.display(), f.architecture())));
        }
        let tok = Tokenizer::from_gguf(f).map_err(Error)?;
        let engine = Qwen35::load(f, std::slice::from_ref(gpu), false, (MAX_TOKENS, 1), log).map_err(|e| Error(e.0))?;
        let session = engine.session(MAX_TOKENS).map_err(|e| Error(e.0))?;
        let width = engine.g.n_embd;
        let key = match key {
            Some(p) => {
                let k = Key::read(p)?;
                if k.d != width {
                    return Err(Error(format!("{}: a key from {} wide rows; {} gives {width}", p.display(), k.d, file.display())));
                }
                log(format!("moss-image text encoder: a stand-in, {width} wide rows mapped into the 9B's {HIDDEN} by {}", p.display()));
                Some(k)
            }
            None if width != HIDDEN => return Err(Error(format!("{}: {width} wide rows, not {HIDDEN}: a smaller encoder needs its key (te-key)", file.display()))),
            None => None,
        };
        Ok(TextEncoder { engine, key, width, tok, session: Mutex::new(session), gpu: gpu.clone() })
    }

    /// The template's ids for a prompt (cut at 4096, as the pipeline's tokenizer call truncates)
    pub fn ids(&self, prompt: &str) -> Vec<u32> {
        let mut ids = self.tok.encode(&template(prompt));
        ids.truncate(MAX_TOKENS);
        ids
    }

    /// The last hidden state float32 [L, 4096] for the template's ids: a pass a chunk of the engine's rows, every row's
    /// normed state read from its tap
    pub fn encode_ids(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut s = self.session.lock().unwrap();
        self.engine.reset_session(&mut s).map_err(|e| Error(e.0))?;
        let mut out = Vec::with_capacity(ids.len() * self.width);
        for c in ids.chunks(self.engine.prefill_chunk().max(1)) {
            let mut rows: Option<Vec<f32>> = None;
            let mut tap = |name: &str, b: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> {
                if name == "result_norm" {
                    rows = Some(b.to_f32().map_err(|e| nextcuda_core::Error(e.0))?);
                }
                Ok(())
            };
            self.engine.forward_rows(&mut s, c, c.len(), &mut tap).map_err(|e| Error(e.0))?;
            let r = rows.ok_or_else(|| Error("the text encoder's pass gave no result_norm rows".into()))?;
            if r.len() != c.len() * self.width {
                return Err(Error(format!("result_norm: {} values for {} rows", r.len(), c.len())));
            }
            out.extend(r);
        }
        Ok(match &self.key {
            Some(k) => k.map(&out),
            None => out,
        })
    }

    pub fn encode(&self, prompt: &str) -> Result<Vec<f32>> {
        self.encode_ids(&self.ids(prompt))
    }
}
