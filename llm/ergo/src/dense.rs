//! The dense matrices in fewer bits, made on the GPU at every load (seconds). A file keeps them in Q8_0 and Q6_K: more than
//! a 16 GB card holds beside the caches, and what does not fit is read over PCIe at every token. The error of a value
//! counts by how strong its column's activations are (the importance matrix beside the model, when there is one). The
//! routed experts are never touched.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextcuda_core::{DevBuf, Gpu, Result};
use nextcuda_gguf::{GType, Gguf, Tensor};

use crate::{bytes_of, e, ffi};

/// Which matrices become what: "q4k,attn_output=q5k,output=file": the type of all, then of those whose name has the word
#[derive(Clone, Debug, Default)]
pub struct Spec(Vec<(String, Option<GType>)>);

impl Spec {
    pub fn parse(s: &str) -> std::result::Result<Spec, String> {
        s.split(',').filter(|x| !x.is_empty()).map(|x| {
            let (name, ty) = x.split_once('=').unwrap_or(("", x));
            match ty {
                "file" => Ok((name.to_string(), None)),
                "q4k" => Ok((name.to_string(), Some(GType::Q4K))),
                "q5k" => Ok((name.to_string(), Some(GType::Q5K))),
                _ => Err(format!("NS_ERGO_DENSE: {ty:?} is none of file, q4k and q5k")),
            }
        }).collect::<std::result::Result<_, _>>().map(Spec)
    }

    /// The type `t` is made into (None: it stays as the file has it). The last word of the spec in its name counts.
    pub fn of(&self, t: &Tensor) -> Option<GType> {
        if !matches!(t.ty, GType::Q8_0 | GType::Q6K) || t.shape.len() != 2 || !t.shape[1].is_multiple_of(256) {
            return None;
        }
        // (the head's name is the start of a layer's attn_output otherwise)
        let is = |w: &str| if w == "output" { t.name == "output.weight" } else { t.name.contains(w) };
        let ty = self.0.iter().rev().find(|x| is(&x.0)).and_then(|x| x.1)?;
        (ty.bytes(t.elements())? < t.bytes).then_some(ty)
    }

    /// The bytes `t` takes on the card
    pub fn bytes(&self, t: &Tensor) -> u64 {
        self.of(t).and_then(|ty| ty.bytes(t.elements())).unwrap_or(t.bytes)
    }

    pub fn any(&self) -> bool {
        self.0.iter().any(|x| x.1.is_some())
    }
}

/// What makes them
pub struct Maker {
    pub spec: Spec,
    imatrix: Option<Gguf>,
}

impl Maker {
    /// `imatrix`: the file of the activations' strengths, else the one beside the model
    pub fn open(spec: Spec, model: &Path, imatrix: Option<PathBuf>, log: &mut dyn FnMut(String)) -> Result<Maker> {
        let named = imatrix.is_some();
        let at = imatrix.unwrap_or_else(|| model.with_file_name("ergo-imatrix.gguf"));
        let imatrix = match Gguf::open(&at) {
            Ok(f) => Some(f),
            Err(x) if named => return Err(e(format!("{}: {}", at.display(), x.0))),
            Err(_) => None,
        };
        if spec.any() {
            log(format!("ergo: dense matrices made smaller ({}), {}", spec.0.iter().map(|(n, t)| format!("{}{}", if n.is_empty() { String::new() } else { format!("{n} ") }, t.map_or("as stored", |t| t.name()))).collect::<Vec<_>>().join(", "),
                        if imatrix.is_some() { format!("errors weighted by {}", at.display()) } else { "errors unweighted (no importance matrix)".into() }));
        }
        Ok(Maker { spec, imatrix })
    }

    /// `t`'s blocks `raw` as `ty`'s, in VRAM
    pub fn make(&self, gpu: &Arc<Gpu>, k: &ffi::Api, f: &Gguf, t: &Tensor, raw: &[u8], ty: GType) -> Result<DevBuf> {
        let (rows, cols) = (t.shape[0] as i64, t.shape[1] as i64);
        let src = DevBuf::new(gpu, raw.len())?;
        src.write(0, raw)?;
        let sums = self.imatrix.as_ref().and_then(|m| Some((m, m.tensor(&format!("{}.in_sum2", t.name)).filter(|s| s.elements() == cols as u64 && s.ty == GType::F32)?)));
        let weigh = match sums {
            Some((m, s)) => Some(m.read(s).map_err(|x| e(x.0))?),
            // (the head's inputs: rows of unit size times the last norm's weight)
            None if t.name == "output.weight" => match f.tensor("output_norm.weight").filter(|n| n.ty == GType::F32) {
                Some(n) => {
                    let v: Vec<f32> = f.read(n).map_err(|x| e(x.0))?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).powi(2)).collect();
                    Some(bytes_of(&v).to_vec())
                }
                None => None,
            },
            None => None,
        };
        let weigh = match weigh {
            Some(w) => {
                let b = DevBuf::new(gpu, w.len())?;
                b.write(0, &w)?;
                Some(b)
            }
            None => None,
        };
        let dst = DevBuf::new(gpu, ty.bytes(t.elements()).ok_or_else(|| e(format!("{}: no whole blocks of {}", t.name, ty.name())))? as usize)?;
        // SAFETY: the tensor's blocks, cols floats (or none), room for the same values in ty's blocks.
        ffi::check(unsafe { (k.requant)(gpu.raw(), t.ty.code() as i32, src.ptr(), weigh.as_ref().map_or(std::ptr::null(), |w| w.fp().cast_const()), rows, cols, ty.code() as i32, dst.ptr()) }, &t.name)?;
        gpu.sync()?;
        Ok(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_word_that_names_a_matrix_decides() {
        let t = |name: &str, ty: GType| Tensor { name: name.into(), ty, shape: vec![512, 8192], offset: 0, bytes: ty.bytes(512 * 8192).unwrap(), shard: 0 };
        let s = Spec::parse("q4k,attn_output=q5k,output=file").unwrap();
        assert_eq!(s.of(&t("blk.3.attn_qkv.weight", GType::Q8_0)), Some(GType::Q4K));
        assert_eq!(s.of(&t("blk.3.attn_output.weight", GType::Q8_0)), Some(GType::Q5K));
        assert_eq!(s.of(&t("output.weight", GType::Q6K)), None);
        assert_eq!(s.of(&t("blk.3.ffn_norm.weight", GType::F32)), None);
        assert!(!Spec::parse("file").unwrap().any());
        assert!(Spec::parse("q2").is_err());
    }
}
