//! The dense matrices in fewer bits. A file keeps them in Q8_0: more than a 16 GB card holds beside the caches, and what does
//! not fit is read over PCIe at every token. Made Q4_K once (a few minutes of the CPU), in a file beside the model that
//! later loads read. The routed experts are never touched.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use nextcuda_core::Result;
use nextcuda_gguf::quant::{f16_val, q4_k};
use nextcuda_gguf::{GType, Gguf, Tensor};

use crate::e;

const MAGIC: &[u8; 8] = b"NSERGD1\n";

/// The matrices that are made smaller: Q8_0 ones of whole Q4_K blocks, the experts and the host's embeddings aside
pub fn takes(t: &Tensor) -> bool {
    t.ty == GType::Q8_0 && t.shape.len() == 2 && t.shape[1].is_multiple_of(256) && t.name != "token_embd.weight"
}

/// The bytes `t` takes as Q4_K
pub fn bytes(t: &Tensor) -> u64 {
    t.elements() / 256 * 144
}

/// The made matrices: where each is in the file
pub struct Dense {
    file: std::fs::File,
    at: std::collections::HashMap<String, u64>,
}

/// The file beside the model (NS_ERGO_DENSE_FILE: another place, when the model's directory is not to be written)
pub fn path(model: &Path) -> PathBuf {
    std::env::var("NS_ERGO_DENSE_FILE").map(PathBuf::from).unwrap_or_else(|_| model.with_extension("dense-q4k"))
}

fn row_of_q8_0(src: &[u8], out: &mut Vec<f32>) {
    out.clear();
    for b in src.chunks_exact(34) {
        let d = f16_val(u16::from_le_bytes([b[0], b[1]]));
        out.extend(b[2..].iter().map(|v| *v as i8 as f32 * d));
    }
}

/// A Q8_0 matrix's rows as Q4_K, on `threads` threads
fn convert(src: &[u8], rows: usize, threads: usize) -> Vec<u8> {
    let (from, n) = (src.len() / rows, src.len() / rows / 34 * 32);
    let to = n / 256 * 144;
    let mut out = vec![0u8; to * rows];
    let next = std::sync::Mutex::new(src.chunks(from * 16).zip(out.chunks_mut(to * 16)));
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let (mut x, mut q) = (Vec::with_capacity(n), Vec::with_capacity(to));
                loop {
                    let Some((a, b)) = next.lock().unwrap().next() else { return };
                    for (a, b) in a.chunks_exact(from).zip(b.chunks_exact_mut(to)) {
                        row_of_q8_0(a, &mut x);
                        q.clear();
                        q4_k(&x, &mut q);
                        b.copy_from_slice(&q);
                    }
                }
            });
        }
    });
    out
}

impl Dense {
    /// The file's matrices, made first when it is not there (or is of another model)
    pub fn open(f: &Gguf, at: &Path, log: &mut dyn FnMut(String)) -> Result<Dense> {
        let want: Vec<&Tensor> = f.tensors.iter().filter(|t| takes(t)).collect();
        if let Ok(d) = Self::read_index(at, &want) {
            return Ok(d);
        }
        log(format!("ergo: making {} dense matrices Q4_K ({:.1} GiB) in {}: once", want.len(), crate::gib(want.iter().map(|t| bytes(t)).sum()), at.display()));
        let t0 = std::time::Instant::now();
        let tmp = at.with_extension("part");
        let mut w = std::fs::File::create(&tmp).map_err(|x| e(format!("{}: {x}", tmp.display())))?;
        w.write_all(MAGIC).map_err(e)?;
        w.write_all(&Self::mark(&want).to_le_bytes()).map_err(e)?;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        for (i, t) in want.iter().enumerate() {
            w.write_all(&convert(&f.read(t).map_err(|x| e(x.0))?, t.shape[0] as usize, threads)).map_err(e)?;
            if i % 32 == 31 {
                log(format!("ergo: {} of {} matrices, {:.0} s", i + 1, want.len(), t0.elapsed().as_secs_f64()));
            }
        }
        w.sync_all().map_err(e)?;
        std::fs::rename(&tmp, at).map_err(e)?;
        Self::read_index(at, &want).map_err(e)
    }

    /// What tells one model's file from another's: its matrices' names, sizes and places
    fn mark(want: &[&Tensor]) -> u64 {
        want.iter().flat_map(|t| format!("{} {} {}\n", t.name, t.elements(), t.offset).into_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }

    fn read_index(at: &Path, want: &[&Tensor]) -> std::io::Result<Dense> {
        let mut file = std::fs::File::open(at)?;
        let mut head = [0u8; 16];
        file.read_exact(&mut head)?;
        let mut off = 16u64;
        let mut index = std::collections::HashMap::new();
        for t in want {
            index.insert(t.name.clone(), off);
            off += bytes(t);
        }
        if &head[..8] != MAGIC || head[8..] != Self::mark(want).to_le_bytes() || file.metadata()?.len() != off {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "of another model"));
        }
        Ok(Dense { file, at: index })
    }

    /// `t` as Q4_K, if it was made
    pub fn read(&mut self, t: &Tensor) -> Result<Option<Vec<u8>>> {
        let Some(off) = self.at.get(&t.name) else { return Ok(None) };
        let mut v = vec![0u8; bytes(t) as usize];
        self.file.seek(SeekFrom::Start(*off)).map_err(e)?;
        self.file.read_exact(&mut v).map_err(e)?;
        Ok(Some(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextcuda_gguf::quant::{dq4_k, q8_0};

    #[test]
    fn rows_keep_their_place_and_nearly_their_values() {
        let x: Vec<f32> = (0..40 * 512).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0 + (i / 512) as f32).collect();
        let mut q8 = Vec::new();
        q8_0(&x, &mut q8);
        let y = dq4_k(&convert(&q8, 40, 3));
        assert_eq!(y.len(), x.len());
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 0.12));
    }
}
