//! The checkpoint's safetensors (one file, or shards with their `*.safetensors.index.json`), read by name: bfloat16
//! matrices to the card as they are, small vectors to float32.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_gguf::safetensors::{SafeTensors, StTensor};

pub struct Weights {
    pub dir: PathBuf,
    files: Vec<SafeTensors>,
}

fn ge(e: nextcuda_gguf::Error) -> Error {
    Error(e.0)
}

impl Weights {
    /// Every `*.safetensors` in `dir` (a component's folder: transformer/, vae/, vision_encoder/)
    pub fn open(dir: &Path) -> Result<Weights> {
        let mut names: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| Error(format!("{}: {e}", dir.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        names.sort();
        if names.is_empty() {
            return Err(Error(format!("{}: no .safetensors files", dir.display())));
        }
        let files = names.iter().map(|p| SafeTensors::open(p).map_err(ge)).collect::<Result<Vec<_>>>()?;
        Ok(Weights { dir: dir.to_path_buf(), files })
    }

    fn find(&self, name: &str) -> Result<(&SafeTensors, &StTensor)> {
        self.files
            .iter()
            .find_map(|f| f.tensor(name).map(|t| (f, t)))
            .ok_or_else(|| Error(format!("{}: no tensor {name}", self.dir.display())))
    }

    pub fn has(&self, name: &str) -> bool {
        self.files.iter().any(|f| f.tensor(name).is_some())
    }

    pub fn shape(&self, name: &str) -> Result<Vec<u64>> {
        Ok(self.find(name)?.1.shape.clone())
    }

    /// Its raw bytes and dtype
    pub fn raw(&self, name: &str) -> Result<(Vec<u8>, String)> {
        let (f, t) = self.find(name)?;
        Ok((f.read(t).map_err(ge)?, t.dtype.clone()))
    }

    /// Rows [r0, r0 + n) of a 2-D tensor, raw (an embedding table's rows without reading it whole)
    pub fn rows(&self, name: &str, r0: usize, n: usize) -> Result<Vec<u8>> {
        let (f, t) = self.find(name)?;
        let row = (t.bytes / t.shape[0]) as usize;
        let mut v = vec![0u8; row * n];
        f.read_into(t, (r0 * row) as u64, &mut v).map_err(ge)?;
        Ok(v)
    }

    /// A bfloat16 tensor to the card as it is stored
    pub fn bf16(&self, gpu: &Arc<Gpu>, name: &str) -> Result<DevBuf> {
        let (b, dt) = self.raw(name)?;
        if dt != "BF16" {
            return Err(Error(format!("{name}: {dt}, not BF16")));
        }
        let d = DevBuf::new(gpu, b.len())?;
        d.write(0, &b)?;
        Ok(d)
    }

    /// Any float tensor as float32 on the host
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (f, _) = self.find(name)?;
        f.f32(name).map_err(ge)
    }

    /// Any float tensor as float32 on the card
    pub fn f32_dev(&self, gpu: &Arc<Gpu>, name: &str) -> Result<DevBuf> {
        DevBuf::from_f32(gpu, &self.f32(name)?)
    }
}

/// bfloat16 bits of a float (round to nearest even)
pub fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7fc0;
    }
    let r = 0x7fff + ((b >> 16) & 1);
    ((b + r) >> 16) as u16
}

pub fn bf16_round(x: f32) -> f32 {
    f32::from_bits((bf16_bits(x) as u32) << 16)
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// floats to bfloat16 bytes
pub fn to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| bf16_bits(*x).to_le_bytes()).collect()
}

/// bfloat16 bytes to floats
pub fn from_bf16_bytes(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

/// A device buffer of bfloat16 values read back as floats
pub fn read_bf16(d: &DevBuf, n: usize) -> Result<Vec<f32>> {
    let mut b = vec![0u8; n * 2];
    d.read(0, &mut b)?;
    Ok(from_bf16_bytes(&b))
}

/// floats to a new bfloat16 device buffer
pub fn upload_bf16(gpu: &Arc<Gpu>, v: &[f32]) -> Result<DevBuf> {
    let d = DevBuf::new(gpu, v.len() * 2)?;
    d.write(0, &to_bf16_bytes(v))?;
    Ok(d)
}
