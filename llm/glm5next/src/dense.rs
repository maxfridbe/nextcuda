//! The dense matrices in fewer bits than the file's, when asked for: room for more experts in VRAM and less for the card to
//! read, for other numbers. Off unless the user says so (after the Ergo engine's llm/ergo/src/dense.rs).

use nextcuda_gguf::{GType, Tensor};

/// Which matrices become what: "q4k,attn_=q5k,output=file": the type of all, then of those whose name has the word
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
                _ => Err(format!("NS_GLM_DENSE: {ty:?} is none of file, q4k and q5k")),
            }
        }).collect::<std::result::Result<_, _>>().map(Spec)
    }

    /// The type `t` is made into (None: it stays as the file has it). The last word of the spec in its name counts
    pub fn of(&self, t: &Tensor) -> Option<GType> {
        // (as the gguf crate gives them: rows first)
        if t.ty != GType::Q8_0 || t.shape.len() != 2 || !t.shape[1].is_multiple_of(256) {
            return None;
        }
        // (the head's name is the start of a layer's otherwise)
        let is = |w: &str| if w == "output" { t.name == "output.weight" } else { t.name.contains(w) };
        self.0.iter().rev().find(|x| is(&x.0))?.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_word_in_a_name_counts() {
        let t = |name: &str, shape: &[u64], ty: GType| Tensor { name: name.into(), shape: shape.to_vec(), ty, shard: 0, offset: 0, bytes: 0 };
        let s = Spec::parse("q4k,attn_=q5k,output=file").unwrap();
        assert_eq!(s.of(&t("blk.3.ffn_up_shexp.weight", &[2048, 4096], GType::Q8_0)), Some(GType::Q4K));
        assert_eq!(s.of(&t("blk.3.attn_output.weight", &[4096, 16384], GType::Q8_0)), Some(GType::Q5K));
        assert_eq!(s.of(&t("output.weight", &[154880, 4096], GType::Q8_0)), None);
        assert_eq!(s.of(&t("blk.0.kda_q.weight", &[8192, 4096], GType::Q4K)), None);
        assert_eq!(s.of(&t("blk.0.kda_f_b.weight", &[8192, 128], GType::Q8_0)), None);
        assert!(Spec::parse("q3k").is_err());
        assert!(Spec::default().of(&t("output.weight", &[154880, 4096], GType::Q8_0)).is_none());
    }
}
