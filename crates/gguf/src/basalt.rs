//! The `.basalt` model file (version 2) of the Basalt engine (github.com/jesdga95/basalt, `include/basalt/core/model_format.hpp`)
//! read as a GGUF: a 64 KiB header (magic `BASALTMF`, the version, a table of up to 511 named sections, each at a
//! multiple of 2 MiB), then the sections. Its `meta` section is JSON: `gguf_kv` is the source GGUF's metadata (the
//! tokenizer included) and `tensors` every non-expert tensor - GGUF names, ggml type codes, shapes innermost first and
//! offsets in the `gguf` section. The routed experts are the `experts` section, laid out by `experts.layout` (a line a
//! layer: `layer gu_type d_type offset blob_bytes`, offsets relative to the section; `# experts v6` is NVFP4: an expert's
//! blob is its gate rows, up rows and down rows in ggml's NVFP4 blocks, then FP32 {s_gate, s_up, s_down, 0}).
//!
//! Each layer's experts become one tensor here, `blk.N.ffn_exps.basalt` (I8, [experts, blob bytes]), with
//! `basalt.experts.gate_type` / `down_type` / `blob_bytes` in the metadata, so an engine finds them as it finds any tensor.
//! The other sections (the drafter, the vision projector, the 8-bit hyper-connection copies) are listed as
//! `basalt.section.<name>` = [offset, bytes] for an engine that wants them.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::{io, Error, GType, Gguf, Result, Tensor, Value};

pub const MAGIC: &[u8; 8] = b"BASALTMF";
const HEADER: usize = 64 << 10;
const ENTRY: usize = 128;

/// A section: (name, offset from the file's start, bytes)
pub fn sections(head: &[u8]) -> Result<Vec<(String, u64, u64)>> {
    if head.len() < 64 || &head[..8] != MAGIC {
        return Err(Error("not a .basalt file".into()));
    }
    let u32_at = |o: usize| u32::from_le_bytes(head[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(head[o..o + 8].try_into().unwrap());
    let version = u32_at(8);
    if version != 2 {
        return Err(Error(format!(".basalt version {version}; only 2 is read")));
    }
    let n = u32_at(12) as usize;
    if 64 + n * ENTRY > head.len() {
        return Err(Error(format!(".basalt: {n} sections do not fit the header")));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = 64 + i * ENTRY;
        let raw = &head[o..o + 64];
        let name = String::from_utf8_lossy(&raw[..raw.iter().position(|b| *b == 0).unwrap_or(64)]).into_owned();
        out.push((name, u64_at(o + 64), u64_at(o + 72)));
    }
    Ok(out)
}

/// A JSON value as GGUF metadata (integers keep their sign, so arrays of ids stay unsigned)
fn value(v: &serde_json::Value) -> Value {
    use serde_json::Value as J;
    match v {
        J::Bool(b) => Value::Bool(*b),
        J::Number(n) => match (n.as_u64(), n.as_i64()) {
            (Some(u), _) => Value::U(u),
            (None, Some(i)) => Value::I(i),
            _ => Value::F(n.as_f64().unwrap_or(0.0)),
        },
        J::String(s) => Value::Str(s.clone()),
        J::Array(a) => Value::Array(a.iter().map(value).collect()),
        J::Null | J::Object(_) => Value::Str(v.to_string()),
    }
}

pub fn open(path: &Path) -> Result<Gguf> {
    let f = io(File::open(path), &format!("opening {}", path.display()))?;
    let len = io(f.metadata(), "stat")?.len();
    let mut head = vec![0u8; HEADER];
    io(f.read_exact_at(&mut head, 0), "reading the .basalt header")?;
    let file_bytes = u64::from_le_bytes(head[16..24].try_into().unwrap());
    if file_bytes != len {
        return Err(Error(format!("{}: {len} bytes, the header says {file_bytes} (truncated?)", path.display())));
    }
    let secs = sections(&head)?;
    let sec = |name: &str| secs.iter().find(|s| s.0 == name).map(|s| (s.1, s.2)).ok_or_else(|| Error(format!("{}: no `{name}` section", path.display())));
    let read = |(off, n): (u64, u64)| -> Result<Vec<u8>> {
        if off + n > len {
            return Err(Error(format!("{}: a section runs past the end of the file", path.display())));
        }
        let mut b = vec![0u8; n as usize];
        io(f.read_exact_at(&mut b, off), "reading a .basalt section")?;
        Ok(b)
    };
    let meta: serde_json::Value =
        serde_json::from_slice(&read(sec("meta")?)?).map_err(|e| Error(format!("{}: meta is not JSON: {e}", path.display())))?;
    let mut metadata = BTreeMap::new();
    if let Some(kv) = meta.get("gguf_kv").and_then(|v| v.as_object()) {
        for (k, v) in kv {
            metadata.insert(k.clone(), value(v));
        }
    }
    if !metadata.contains_key("general.architecture") {
        return Err(Error(format!("{}: meta.gguf_kv has no general.architecture", path.display())));
    }
    for (name, off, n) in &secs {
        metadata.insert(format!("basalt.section.{name}"), Value::Array(vec![Value::U(*off), Value::U(*n)]));
    }
    // the tensors of the `gguf` section
    let (g_off, g_len) = sec("gguf")?;
    let mut tensors = Vec::new();
    let list = meta.get("tensors").and_then(|v| v.as_object()).ok_or_else(|| Error(format!("{}: meta has no tensors", path.display())))?;
    for (name, t) in list {
        if t.get("section").and_then(|s| s.as_str()).is_some_and(|s| s != "gguf") {
            continue;
        }
        let code = t.get("type_id").and_then(|v| v.as_u64()).ok_or_else(|| Error(format!("{name}: no type_id")))?;
        let ty = GType::from_code(code as u32).ok_or_else(|| Error(format!("{name}: ggml type {code} is not known here")))?;
        let mut shape: Vec<u64> = t.get("shape").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
        shape.reverse();
        let off = t.get("offset").and_then(|v| v.as_u64()).ok_or_else(|| Error(format!("{name}: no offset")))?;
        let bytes = ty.bytes(shape.iter().product()).ok_or_else(|| Error(format!("{name}: not whole {} blocks", ty.name())))?;
        if off + bytes > g_len {
            return Err(Error(format!("{name} runs past the gguf section")));
        }
        tensors.push(Tensor { name: name.clone(), ty, shape, shard: 0, offset: g_off + off, bytes });
    }
    // the experts, a tensor a layer
    if let (Ok(lay), Ok((e_off, e_len))) = (sec("experts.layout"), sec("experts")) {
        let text = String::from_utf8_lossy(&read(lay)?).into_owned();
        let first = text.lines().next().unwrap_or("");
        let n_expert = first
            .split("n_expert")
            .nth(1)
            .and_then(|s| s.trim_start().split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(|| Error(format!("{}: experts.layout's header names no n_expert: {first}", path.display())))?;
        let version = first.split_whitespace().nth(2).unwrap_or("").trim_end_matches(':').to_string();
        metadata.insert("basalt.experts.layout".into(), Value::Str(version));
        for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let v: Vec<u64> = line.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if v.len() < 5 {
                return Err(Error(format!("{}: an experts.layout line `{line}`", path.display())));
            }
            let (layer, gu, dn, off, blob) = (v[0], v[1], v[2], v[3], v[4]);
            if off + blob * n_expert > e_len {
                return Err(Error(format!("{}: layer {layer}'s experts run past the experts section", path.display())));
            }
            metadata.insert("basalt.experts.gate_type".into(), Value::U(gu));
            metadata.insert("basalt.experts.down_type".into(), Value::U(dn));
            metadata.insert("basalt.experts.blob_bytes".into(), Value::U(blob));
            tensors.push(Tensor { name: format!("blk.{layer}.ffn_exps.basalt"), ty: GType::I8, shape: vec![n_expert, blob], shard: 0, offset: e_off + off,
                                  bytes: blob * n_expert });
        }
    }
    Gguf::from_parts(vec![path.to_path_buf()], 2, metadata, tensors, vec![f])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny pack written here: the header, a meta with one tensor, a gguf section and two layers of experts
    #[test]
    fn reads_a_small_pack() {
        let align = 2u64 << 20;
        let meta = serde_json::json!({
            "gguf_kv": {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2, "tokenizer.ggml.tokens": ["a", "b"], "x.f": 0.5, "x.neg": -3},
            "tensors": {"t": {"type": "F32", "type_id": 0, "shape": [3, 2], "bytes": 24, "offset": 0}},
        })
        .to_string();
        let layout = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 4, total 80)\n0 40 40 0 10\n1 40 40 40 10\n";
        let secs: Vec<(&str, Vec<u8>)> = vec![
            ("meta", meta.into_bytes()),
            ("gguf", (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect()),
            ("experts", vec![7u8; 80]),
            ("experts.layout", layout.as_bytes().to_vec()),
        ];
        let mut file = vec![0u8; HEADER];
        file[..8].copy_from_slice(MAGIC);
        file[8..12].copy_from_slice(&2u32.to_le_bytes());
        file[12..16].copy_from_slice(&(secs.len() as u32).to_le_bytes());
        for (i, (name, bytes)) in secs.iter().enumerate() {
            let at = (file.len() as u64).div_ceil(align) * align;
            file.resize(at as usize, 0);
            let o = 64 + i * ENTRY;
            file[o..o + name.len()].copy_from_slice(name.as_bytes());
            file[o + 64..o + 72].copy_from_slice(&at.to_le_bytes());
            file[o + 72..o + 80].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            file.extend_from_slice(bytes);
        }
        let n = file.len() as u64;
        file[16..24].copy_from_slice(&n.to_le_bytes());
        let dir = std::env::temp_dir().join(format!("ns-basalt-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.basalt");
        std::fs::write(&p, &file).unwrap();
        let g = Gguf::open(&p).unwrap();
        assert_eq!(g.architecture(), "qwen4exp");
        assert_eq!(g.arch_meta("block_count").unwrap().as_u64(), Some(2));
        assert_eq!(g.meta("x.neg").unwrap().as_i64(), Some(-3));
        let t = g.tensor("t").unwrap();
        assert_eq!(t.shape, vec![2, 3]);
        let v: Vec<f32> = g.read(t).unwrap().chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(v, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let e = g.tensor("blk.1.ffn_exps.basalt").unwrap();
        assert_eq!((e.shape.clone(), e.bytes), (vec![4, 10], 40));
        assert_eq!(g.meta("basalt.experts.blob_bytes").unwrap().as_u64(), Some(10));
        assert_eq!(g.meta("basalt.experts.layout").unwrap().as_str(), Some("v6"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
