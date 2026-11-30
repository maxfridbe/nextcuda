//! The release's calibrated MTP head (`model-mtp.safetensors`: the native one-layer Qwen3.8 draft block, BF16,
//! retrained on the looped model's hidden states) as a draft block the qwen35 core loads: written once beside it as a
//! GGUF of `blk.<layers>.*` tensors (the matrices Q8_0, the norms float32), with no token embedding and no head of its
//! own - the core then shares the model's - and read with the last layer's rows before the output norm (`pre_norm`,
//! the release's `mtp_hidden_state_mode`).
//!
//! The norms are taken as stored, as the release's runtimes use them (speculative.py's `_fixup_mtp_rmsnorm_offsets`
//! adds 1 only to a norm whose mean is below 0.5, none of this file's; mlx-serve's mtp.zig folds 1 only when they are
//! more than 5 % negative, none are): its q / k norms and final norm are transformers' zero-centred values, kept so -
//! the head was calibrated with them that way.

use std::io::Write;
use std::path::{Path, PathBuf};

use nextcuda_core::{Error, Result};
use nextcuda_gguf::safetensors::SafeTensors;

/// The release file's tensors and their names in the core's draft block (`blk.L.` + this), Q8_0 or float32
const MAP: &[(&str, &str, bool)] = &[
    ("mtp.fc.weight", "nextn.eh_proj.weight", true),
    ("mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight", false),
    ("mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight", false),
    ("mtp.norm.weight", "nextn.shared_head_norm.weight", false),
    ("mtp.layers.0.input_layernorm.weight", "attn_norm.weight", false),
    ("mtp.layers.0.post_attention_layernorm.weight", "post_attention_norm.weight", false),
    ("mtp.layers.0.self_attn.q_proj.weight", "attn_q.weight", true),
    ("mtp.layers.0.self_attn.k_proj.weight", "attn_k.weight", true),
    ("mtp.layers.0.self_attn.v_proj.weight", "attn_v.weight", true),
    ("mtp.layers.0.self_attn.o_proj.weight", "attn_output.weight", true),
    ("mtp.layers.0.self_attn.q_norm.weight", "attn_q_norm.weight", false),
    ("mtp.layers.0.self_attn.k_norm.weight", "attn_k_norm.weight", false),
    ("mtp.layers.0.mlp.gate_proj.weight", "ffn_gate.weight", true),
    ("mtp.layers.0.mlp.up_proj.weight", "ffn_up.weight", true),
    ("mtp.layers.0.mlp.down_proj.weight", "ffn_down.weight", true),
];

/// The converted file's name beside the release's (its form's version in it: a change of form writes a new one)
pub fn gguf_of(src: &Path) -> PathBuf {
    src.with_file_name(format!("{}.nextcuda-q8_0-v1.gguf", src.file_stem().and_then(|s| s.to_str()).unwrap_or("model-mtp")))
}

/// The draft block's GGUF for the model's `layers` (its index), written beside `src` when it is not there yet
pub fn prepare(src: &Path, layers: usize, log: &mut dyn FnMut(String)) -> Result<PathBuf> {
    let out = gguf_of(src);
    if out.is_file() {
        return Ok(out);
    }
    let t0 = std::time::Instant::now();
    let st = SafeTensors::open(src).map_err(|e| Error(format!("the MTP head {}: {}", src.display(), e.0)))?;
    let mut tensors = Vec::new();
    for (from, to, quant) in MAP {
        let t = st.need(from).map_err(|e| Error(format!("{}: {}", src.display(), e.0)))?;
        let shape: Vec<u64> = t.shape.clone();
        let v = st.f32(from).map_err(|e| Error(e.0))?;
        let name = format!("blk.{layers}.{to}");
        tensors.push(if *quant {
            let cols = *shape.last().unwrap_or(&0) as usize;
            if shape.len() != 2 || cols % 32 != 0 {
                return Err(Error(format!("{from}: {shape:?}, a matrix of rows a multiple of 32 wanted")));
            }
            (name, 8u32, shape, q8_0(&v))
        } else {
            (name, 0u32, shape, v.iter().flat_map(|x| x.to_le_bytes()).collect())
        });
    }
    let tmp = out.with_extension("gguf.tmp");
    write_gguf(&tmp, &tensors).map_err(|e| Error(format!("{}: {e}", tmp.display())))?;
    std::fs::rename(&tmp, &out).map_err(|e| Error(format!("{}: {e}", out.display())))?;
    log(format!("qwen35loop: the calibrated MTP head {} written as {} (Q8_0) in {:.0} s", src.display(), out.display(), t0.elapsed().as_secs_f64()));
    Ok(out)
}

/// ggml's Q8_0: blocks of 32 - a half scale (largest magnitude / 127) and 32 int8 (value / scale, rounded)
fn q8_0(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() / 32 * 34);
    for b in v.chunks_exact(32) {
        let amax = b.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend(b.iter().map(|x| ((x * id).round() as i32).clamp(-127, 127) as i8 as u8));
    }
    out
}

/// float32 to IEEE half, rounded to nearest even (no NaN here; past the range: infinity)
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // a subnormal half: the implicit 1 shifted in, rounded to nearest even
        let m = m | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rest = m & ((1 << shift) - 1);
        if rest > half || (rest == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (m >> 13);
    let rest = m & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}

/// A GGUF (version 3) of these tensors: (name, ggml type, shape outermost first, bytes), aligned to 32, its
/// architecture named qwen35
fn write_gguf(path: &Path, tensors: &[(String, u32, Vec<u64>, Vec<u8>)]) -> std::io::Result<()> {
    let mut h: Vec<u8> = Vec::new();
    let s = |h: &mut Vec<u8>, x: &str| {
        h.extend_from_slice(&(x.len() as u64).to_le_bytes());
        h.extend_from_slice(x.as_bytes());
    };
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    h.extend_from_slice(&1u64.to_le_bytes());
    s(&mut h, "general.architecture");
    h.extend_from_slice(&8u32.to_le_bytes());
    s(&mut h, "qwen35");
    let mut off = 0u64;
    for (name, ty, shape, bytes) in tensors {
        s(&mut h, name);
        h.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for d in shape.iter().rev() {
            h.extend_from_slice(&d.to_le_bytes());
        }
        h.extend_from_slice(&ty.to_le_bytes());
        h.extend_from_slice(&off.to_le_bytes());
        off = (off + bytes.len() as u64).next_multiple_of(32);
    }
    h.resize(h.len().next_multiple_of(32), 0);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&h)?;
    for (_, _, _, bytes) in tensors {
        f.write_all(bytes)?;
        let pad = bytes.len().next_multiple_of(32) - bytes.len();
        f.write_all(&vec![0u8; pad])?;
    }
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_round_as_ieee() {
        for (x, h) in [(1.0f32, 0x3c00u16), (-2.0, 0xc000), (0.0, 0), (65504.0, 0x7bff), (1e-7, 0x0002), (0.333_333_34, 0x3555), (1e6, 0x7c00)] {
            assert_eq!(f32_to_f16(x), h, "{x}");
        }
    }

    #[test]
    fn a_written_gguf_reads_back() {
        let d = std::env::temp_dir().join(format!("qloop-mtp-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("t.gguf");
        let v: Vec<f32> = (0..64).map(|i| i as f32 - 31.5).collect();
        write_gguf(&p, &[("blk.64.attn_q.weight".into(), 8, vec![2, 32], q8_0(&v)), ("blk.64.attn_norm.weight".into(), 0, vec![3],
                          [1.0f32, 2.0, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect())]).unwrap();
        let g = nextcuda_gguf::Gguf::open(&p).unwrap();
        assert_eq!(g.architecture(), "qwen35");
        let q = g.tensor("blk.64.attn_q.weight").unwrap();
        assert_eq!((q.shape.clone(), q.ty.name()), (vec![2, 32], "Q8_0"));
        let n = g.tensor("blk.64.attn_norm.weight").unwrap();
        assert_eq!(g.read(n).unwrap(), [1.0f32, 2.0, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        // a block's scale and its largest value: 31.5 / 127, 127
        let raw = g.read(q).unwrap();
        assert_eq!((raw.len(), raw[2] as i8, raw[34 + 33] as i8), (68, -127, 127));
        let _ = std::fs::remove_dir_all(d);
    }
}
