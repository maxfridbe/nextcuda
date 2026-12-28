//! The dense matrices in fewer bits than the file's Q8_0: as stored they are 15.4 GiB, more than a 16 GB card has beside anything else. (After
//! glm5next's `dense.rs`; there off by default, here what makes the model fit.)

use nextcuda_gguf::GType;

/// Which matrices become what: "q5k,output=file,attn_output=q4k": the type of all, then of those whose name has the word
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spec(Vec<(String, Option<GType>)>);

impl Spec {
    pub fn parse(s: &str) -> std::result::Result<Spec, String> {
        s.split(',').filter(|x| !x.is_empty()).map(|x| {
            let (name, ty) = x.split_once('=').unwrap_or(("", x));
            match ty {
                "file" => Ok((name.to_string(), None)),
                "q4k" => Ok((name.to_string(), Some(GType::Q4K))),
                "q5k" => Ok((name.to_string(), Some(GType::Q5K))),
                _ => Err(format!("NS_LING3_DENSE: {ty:?} is none of file, q4k and q5k")),
            }
        }).collect::<std::result::Result<_, _>>().map(Spec)
    }

    /// The type the matrix `name` of rows of `cols` values of `ty` is held in. The last word of the spec in its name counts
    pub fn of(&self, name: &str, ty: GType, cols: usize) -> GType {
        if ty != GType::Q8_0 || !cols.is_multiple_of(256) {
            return ty;
        }
        // (the head's name is the start of a layer's otherwise)
        let is = |w: &str| if w == "output" { name == "output.weight" } else { name.contains(w) };
        self.0.iter().rev().find(|x| is(&x.0)).and_then(|x| x.1).unwrap_or(ty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_word_in_a_name_counts() {
        let s = Spec::parse("q4k,attn_=q5k,output=file").unwrap();
        assert_eq!(s.of("blk.4.ffn_up_shexp.weight", GType::Q8_0, 4096), GType::Q4K);
        assert_eq!(s.of("blk.4.attn_output.weight", GType::Q8_0, 8192), GType::Q5K);
        assert_eq!(s.of("output.weight", GType::Q8_0, 4096), GType::Q8_0);
        assert_eq!(s.of("blk.7.attn_k_b.weight", GType::Q8_0, 128), GType::Q8_0);
        assert_eq!(s.of("blk.7.ffn_gate_inp.weight", GType::F32, 4096), GType::F32);
        assert!(Spec::parse("q3k").is_err());
        assert_eq!(Spec::default().of("output.weight", GType::Q8_0, 4096), GType::Q8_0);
    }
}
