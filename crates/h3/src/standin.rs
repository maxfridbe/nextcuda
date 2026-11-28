//! A stand-in text encoder: a smaller language model's hidden states mapped into the 32B encoder's space by a "Plato's
//! Key" (a closed-form ridge map, Hazy Research's Plato's Key; H3's keys and their method are ComfyUI-H3-Text-Encoders',
//! https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders, the keys https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3).
//! The denoiser is untouched: it reads [tokens, 5120] rows as it reads the 32B's.
//!
//! ```text
//!   rows  = the donor's hidden states at the key's layers, concatenated per token     [T, layers x d_donor]
//!   cond  = ((rows - donor_mean) R) scale + target_mean                                [T, 5120]
//!   cond[0] = the 32B's own token-0 row (its attention sink) when the mapped row is weak (rms under 50)
//! ```
//!
//! Two kinds of key, as the reference reads them (`nodes.py`, `_HFPlatosKeyCLIP.encode_from_tokens_scheduled`):
//! - one layer (`donor_layer`, -1: the last hidden state after the final norm), the donor's own tokens of the prompt
//!   (`pk_ridge`: Qwen3.5's tokens, no chat template, at most 512);
//! - several (`donor_layers`, transformers' `hidden_states` indices: 0 the token embeddings, i the input of layer i,
//!   the last the final norm's output), `alignment: forced_qwen_seg`: the prompt cut into Qwen's own tokens (Qwen2's
//!   byte-level BPE, MiniMax's `<d>` ... plain text), each piece encoded by the donor alone, the row of the piece's last
//!   donor token kept - one row a Qwen token. These keys carry a rank-32 LoRA on the donor's projections
//!   (`te_lora.layers.N.{self_attn.q_proj ... mlp.down_proj}`, `pk_lora`), added while it encodes.
//!
//! The donor is Qwen3.5 (crates/qwen35, nextcuda's own model core, a GGUF); it is loaded for the encode and dropped,
//! as the 32B is (a model a stage, nothing streamed). The map runs on the card as one product: `cond = rows W^T + b`
//! with `W = scale R^T` and `b = target_mean - scale (donor_mean R)`, folded once at load.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use nextcuda_gguf::safetensors::SafeTensors;
use nextcuda_gguf::Gguf;
use nextcuda_qwen35::engine::{HostLora, Proj, Qwen35, TAP_EMBD};

use crate::device::{Device, Tensor};
use crate::dtype::DType;
use crate::{Ctx, Error, Result};

/// The width of H3's conditioning (the 32B's hidden state)
pub const TARGET: usize = 5120;
/// The reference's tokenizer call for a one-layer key (`truncation=True, max_length=512`)
const MAX_TOKENS: usize = 512;
/// A mapped token 0 weaker than this (its rms) takes the 32B's sink row (the reference's `_inject_h3_token0_sink`; the
/// 32B's own is ~224)
const SINK_RMS: f32 = 50.0;

/// The stand-in's files: the donor model (a Qwen3.5 GGUF), its key, and the 32B's token-0 row
#[derive(Clone, Copy)]
pub struct StandIn<'a> {
    pub donor: &'a Path,
    pub key: &'a Path,
    pub sink: Option<&'a Path>,
}

impl StandIn<'_> {
    /// What the prompt cache keys a stand-in's conditioning on: each file's path, size and time
    pub fn identity(&self) -> String {
        let id = |p: &Path| {
            let m = std::fs::metadata(p).ok();
            format!("{}:{}:{:?}", p.display(), m.as_ref().map_or(0, |m| m.len()), m.and_then(|m| m.modified().ok()))
        };
        format!("standin {} {} {}", id(self.donor), id(self.key), self.sink.map(id).unwrap_or_default())
    }
}

/// A key, read and folded for the card
pub struct Key {
    /// [TARGET, d_in] = scale R^T
    w: Vec<f32>,
    /// [TARGET] = target_mean - scale (donor_mean R)
    bias: Vec<f32>,
    /// layers x the donor's width
    pub d_in: usize,
    /// transformers' hidden_states indices, in the order the key concatenates them
    pub layers: Vec<i64>,
    /// one row a Qwen token (`alignment: forced_qwen_seg`), else the donor's own tokens
    pub forced_seg: bool,
    /// the donor's LoRA, (layer, projection, A / B)
    pub lora: Vec<(usize, Proj, HostLora)>,
    /// the key's file name and its method, for the log
    pub about: String,
}

impl Key {
    pub fn open(path: &Path) -> Result<Key> {
        let st = SafeTensors::open(path).map_err(|e| Error(e.0)).ctx(path.display())?;
        let meta = &st.metadata;
        let r = st.need("R").map_err(|e| Error(e.0))?;
        if r.shape.len() != 2 || r.shape[1] as usize != TARGET {
            return Err(Error(format!("{}: R is {:?}; an H3 key maps into [.., {TARGET}]", path.display(), r.shape)));
        }
        let (d_in, d_t) = (r.shape[0] as usize, r.shape[1] as usize);
        let rm = st.f32("R").map_err(|e| Error(e.0))?;
        let scale = st.f32("scale").map_err(|e| Error(e.0))?.first().copied().unwrap_or(1.0);
        let dmean = st.f32("donor_mean").map_err(|e| Error(e.0))?;
        let tmean = st.f32("target_mean").map_err(|e| Error(e.0))?;
        if dmean.len() != d_in || tmean.len() != d_t {
            return Err(Error(format!("{}: means of {} and {} values for R [{d_in}, {d_t}]", path.display(), dmean.len(), tmean.len())));
        }
        // W = scale R^T, b = target_mean - scale (donor_mean R): the map as one product with a bias
        let mut w = vec![0f32; d_t * d_in];
        let mut acc = vec![0f64; d_t];
        for k in 0..d_in {
            let row = &rm[k * d_t..(k + 1) * d_t];
            let m = dmean[k] as f64;
            for (n, v) in row.iter().enumerate() {
                w[n * d_in + k] = scale * v;
                acc[n] += m * *v as f64;
            }
        }
        let bias = tmean.iter().zip(&acc).map(|(t, a)| (*t as f64 - scale as f64 * a) as f32).collect();
        let layers: Vec<i64> = match meta.get("donor_layers") {
            Some(l) => serde_json::from_str(l).ctx(format!("{}: donor_layers {l:?}", path.display()))?,
            None => vec![meta.get("donor_layer").or(meta.get("tap_layer")).and_then(|v| v.parse().ok()).unwrap_or(-1)],
        };
        let forced_seg = meta.get("alignment").is_some_and(|a| a == "forced_qwen_seg");
        if let Some(a) = meta.get("alignment").filter(|a| !a.is_empty() && *a != "forced_qwen_seg") {
            return Err(Error(format!("{}: alignment {a:?} (this port reads one-layer keys on the donor's tokens and forced_qwen_seg keys)", path.display())));
        }
        let lora = if meta.get("has_te_lora").is_some_and(|v| v == "true") { read_lora(&st, meta)? } else { Vec::new() };
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let about = format!("{name} ({}, layers {layers:?}{}{})", meta.get("method").map_or("ridge", |m| m.as_str()),
                            if forced_seg { ", Qwen-token rows" } else { "" },
                            if lora.is_empty() { String::new() } else { format!(", LoRA on {} projections", lora.len()) });
        Ok(Key { w, bias, d_in, layers, forced_seg, lora, about })
    }
}

/// The key's bundled donor LoRA: `te_lora.layers.N.<module>.lora_{A,B}`, scale alpha / rank
fn read_lora(st: &SafeTensors, meta: &std::collections::BTreeMap<String, String>) -> Result<Vec<(usize, Proj, HostLora)>> {
    let rank: f32 = meta.get("lora_rank").and_then(|v| v.parse().ok()).unwrap_or(32.0);
    let alpha: f32 = meta.get("lora_alpha").and_then(|v| v.parse().ok()).unwrap_or(rank);
    let scale = alpha / rank.max(1.0);
    let mut out = Vec::new();
    for t in st.tensors.iter().filter(|t| t.name.starts_with("te_lora.") && t.name.ends_with(".lora_A")) {
        let body = &t.name["te_lora.".len()..t.name.len() - ".lora_A".len()];
        let rest = body.strip_prefix("layers.").ok_or_else(|| Error(format!("{}: not a layer's", t.name)))?;
        let (l, module) = rest.split_once('.').ok_or_else(|| Error(format!("{}: no module", t.name)))?;
        let l: usize = l.parse().map_err(|_| Error(format!("{}: layer {l:?}", t.name)))?;
        let p = match module {
            "self_attn.q_proj" => Proj::Q,
            "self_attn.k_proj" => Proj::K,
            "self_attn.v_proj" => Proj::V,
            "self_attn.o_proj" => Proj::O,
            "mlp.gate_proj" => Proj::Gate,
            "mlp.up_proj" => Proj::Up,
            "mlp.down_proj" => Proj::Down,
            m => return Err(Error(format!("{}: a LoRA on {m} (this port takes the attention's and the MLP's projections)", t.name))),
        };
        let a = st.f32(&t.name).map_err(|e| Error(e.0))?;
        let b = st.f32(&format!("te_lora.{body}.lora_B")).map_err(|e| Error(e.0))?;
        out.push((l, p, HostLora { a, b, rank: t.shape[0] as usize, scale }));
    }
    Ok(out)
}

/// A hidden_states index -> the donor's tap that gives it (0: the embeddings; i: layer i - 1's output; the last: the
/// final norm's)
fn tap_name(i: i64, layers: usize) -> Result<String> {
    let n = layers as i64 + 1;
    let i = if i < 0 { i + n } else { i };
    Ok(match i {
        0 => TAP_EMBD.to_string(),
        i if i == n - 1 => "result_norm".to_string(),
        i if (1..n - 1).contains(&i) => format!("l_out-{}", i - 1),
        _ => return Err(Error(format!("hidden state {i} of a {layers}-layer donor"))),
    })
}

/// The rows the donor reads and which of them the key keeps: (donor ids, the rows kept, the ids those rows stand for)
fn donor_tokens(text: &str, key: &Key, donor: &nextcuda_tok::Tokenizer, qwen_dir: &Path) -> Result<(Vec<u32>, Vec<usize>, Vec<u32>)> {
    if !key.forced_seg {
        let mut ids = donor.encode(text);
        ids.truncate(MAX_TOKENS);
        let keep = (0..ids.len()).collect();
        return Ok((ids.clone(), keep, ids));
    }
    // Qwen's own tokens (no MiniMax additions: the reference's target tokenizer is ComfyUI's qwen25_tokenizer), each
    // piece through the donor alone; a piece the donor makes nothing of reads as a space
    let qtok = crate::tokenizer::Tokenizer::load_qwen(qwen_dir)?;
    let q = qtok.encode(text)?;
    let space = donor.encode(" ");
    let mut d = Vec::new();
    let mut keep = Vec::with_capacity(q.len());
    for piece in qtok.tokens_bytes(&q) {
        let mut sub = donor.encode(&String::from_utf8_lossy(&piece));
        if sub.is_empty() {
            sub = if space.is_empty() { vec![0] } else { space.clone() };
        }
        d.extend(sub);
        keep.push(d.len() - 1);
    }
    Ok((d, keep, q))
}

/// The stand-in's conditioning for a prompt's text: ([T, TARGET], the ids its rows stand for, seconds). The donor
/// loads on `dev`'s card for this encode and is dropped after; `qwen_dir`: H3's tokenizer directory (Qwen's files).
pub fn encode(dev: &Arc<Device>, si: &StandIn, text: &str, qwen_dir: &Path, cancel: &dyn Fn() -> bool, say: &mut dyn FnMut(String))
              -> Result<(Vec<f32>, Vec<u32>, f64)> {
    let t0 = Instant::now();
    let key = Key::open(si.key)?;
    let f = Gguf::open(si.donor).map_err(|e| Error(e.0)).ctx(si.donor.display())?;
    if f.architecture() != "qwen35" {
        return Err(Error(format!("{}: a {} file; the stand-in donor is Qwen3.5 (qwen35)", si.donor.display(), f.architecture())));
    }
    let tok = nextcuda_tok::Tokenizer::from_gguf(&f).map_err(Error)?;
    let (ids, keep, stands) = donor_tokens(text, &key, &tok, qwen_dir)?;
    if ids.is_empty() {
        return Err(Error("the stand-in encoder: an empty prompt".into()));
    }
    let gpu = nextcuda_core::Gpu::open(dev.index).map_err(|e| Error(e.0))?;
    let ctx_len = ids.len().next_multiple_of(256);
    let m = Qwen35::load(&f, std::slice::from_ref(&gpu), false, (ctx_len, 1), &mut |l| say(format!("donor  : {l}"))).map_err(|e| Error(e.0))?;
    let width = m.g.n_embd;
    if key.d_in != key.layers.len() * width {
        return Err(Error(format!("{}: {} inputs for {} layer(s) of a {width}-wide donor ({})", si.key.display(), key.d_in, key.layers.len(), si.donor.display())));
    }
    if !key.lora.is_empty() {
        let n = key.lora.len();
        let bytes = m.set_lora(key.lora).map_err(|e| Error(e.0))?;
        say(format!("donor  : LoRA on {n} projections ({:.0} MB)", bytes as f64 / 1e6));
    }
    let taps: Vec<String> = key.layers.iter().map(|i| tap_name(*i, m.g.layers)).collect::<Result<_>>()?;
    say(format!("te     : stand-in {} over {} ({} donor tokens -> {} rows, loaded in {:.1} s)", key.about, si.donor.display(), ids.len(), keep.len(),
                t0.elapsed().as_secs_f64()));
    // every row's states at each tap, a chunk at a time
    let mut at: Vec<Vec<f32>> = vec![Vec::with_capacity(ids.len() * width); taps.len()];
    let mut s = m.session(ctx_len).map_err(|e| Error(e.0))?;
    let t1 = Instant::now();
    for c in ids.chunks(m.prefill_chunk().max(1)) {
        if cancel() {
            return Err(Error("cancelled".into()));
        }
        let mut err = None;
        let mut tap = |name: &str, b: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> {
            if let Some(j) = taps.iter().position(|t| t == name) {
                let v = b.to_f32()?;
                if v.len() != c.len() * width {
                    err = Some(format!("{name}: {} values for {} rows", v.len(), c.len()));
                }
                at[j].extend(v);
            }
            Ok(())
        };
        m.hidden_rows(&mut s, c, &mut tap).map_err(|e| Error(e.0))?;
        if let Some(e) = err {
            return Err(Error(e));
        }
    }
    let donor_s = t1.elapsed().as_secs_f64();
    drop(s);
    drop(m);
    // the kept rows, the key's layers side by side
    let t = keep.len();
    let mut x = Vec::with_capacity(t * key.d_in);
    for r in &keep {
        for a in &at {
            x.extend_from_slice(&a[r * width..(r + 1) * width]);
        }
    }
    drop(at);
    // the map on the card: [t, d_in] x [TARGET, d_in]^T + b
    let lin = crate::ops::Linear {
        weight: Tensor::from_bytes(dev, DType::F32, &[TARGET, key.d_in], &f32_bytes(&key.w))?,
        bias: Some(Tensor::from_bytes(dev, DType::F32, &[TARGET], &f32_bytes(&key.bias))?),
    };
    let xt = Tensor::from_bytes(dev, DType::F32, &[t, key.d_in], &f32_bytes(&x))?;
    let out = Tensor::new(dev, DType::F32, &[t, TARGET])?;
    lin.forward(&xt, &out)?;
    let mut cond = out.to_f32()?;
    drop((lin, xt, out));
    if let Some(p) = si.sink {
        let rms = (cond[..TARGET].iter().map(|v| v * v).sum::<f32>() / TARGET as f32).sqrt();
        if rms < SINK_RMS {
            cond[..TARGET].copy_from_slice(&sink_row(p)?);
            say(format!("te     : token 0 (rms {rms:.1}) takes the 32B's sink row"));
        }
    }
    say(format!("encoded: {t} x {TARGET} by the stand-in in {:.1} s (the donor's pass {donor_s:.1} s)", t0.elapsed().as_secs_f64()));
    Ok((cond, stands, t0.elapsed().as_secs_f64()))
}

/// The 32B's token-0 row ([5120], key `token0_sink`)
fn sink_row(p: &Path) -> Result<Vec<f32>> {
    let st = SafeTensors::open(p).map_err(|e| Error(e.0)).ctx(p.display())?;
    let name = if st.tensor("token0_sink").is_some() { "token0_sink".to_string() } else { st.tensors.first().map(|t| t.name.clone()).unwrap_or_default() };
    let v = st.f32(&name).map_err(|e| Error(e.0)).ctx(p.display())?;
    if v.len() != TARGET {
        return Err(Error(format!("{}: {} values; the sink row is {TARGET}", p.display(), v.len())));
    }
    Ok(v)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_state_indices_name_the_donors_taps() {
        // a 32-layer donor: 33 hidden states, 0 the embeddings, -1 the final norm's output
        assert_eq!(tap_name(0, 32).unwrap(), TAP_EMBD);
        assert_eq!(tap_name(-1, 32).unwrap(), "result_norm");
        assert_eq!(tap_name(-2, 32).unwrap(), "l_out-30");
        assert_eq!(tap_name(-24, 32).unwrap(), "l_out-8");
        assert_eq!(tap_name(5, 32).unwrap(), "l_out-4");
        assert!(tap_name(-34, 32).is_err());
    }
}
