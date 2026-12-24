//! What every part of the engine is made of, on the shared kernels (nsd) and this engine's own (ffi): the GGUF's
//! tensors read onto the card (its bfloat16 matrices as they are, float32 vectors), scratch buffers, bfloat16 bits and
//! the products. The residual streams are float32; the products read and write bfloat16 (cuBLAS accumulates in
//! float32), as the reference's CUDA run does in its bfloat16 autocast.
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::Arc;

use nextcuda_audio::{Error, Result};
use nextcuda_core::{DevBuf, Gpu};
use nextcuda_diffusion::kernels::{none, Dt, Nsd};
use nextcuda_gguf::{GType, Gguf};

use crate::ffi;

pub type P = *const c_void;
pub type M = *mut c_void;

/// bfloat16 bits to float
pub fn bf(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// float to bfloat16 bits (round to nearest even)
pub fn to_bf(f: f32) -> u16 {
    let u = f.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// a float rounded through bfloat16
pub fn round_bf(f: f32) -> f32 {
    bf(to_bf(f))
}

pub fn bf_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| to_bf(*x).to_le_bytes()).collect()
}

pub fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: plain floats as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}

/// A device buffer's floats
pub fn read_f32(b: &DevBuf, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    // SAFETY: plain floats as bytes.
    b.read(0, unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 4) })?;
    Ok(v)
}

/// A device buffer's bfloat16 values as floats
pub fn read_bf(b: &DevBuf, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 2];
    b.read(0, &mut raw)?;
    Ok(raw.chunks_exact(2).map(|c| bf(u16::from_le_bytes([c[0], c[1]]))).collect())
}

/// A matrix [n, k] (bfloat16 on the card) and its float32 bias
pub struct Lin {
    pub w: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
}

/// Reads a GGUF's tensors onto one GPU
pub struct Loader<'a> {
    pub g: &'a Gguf,
    pub gpu: &'a Arc<Gpu>,
    pub bytes: std::cell::Cell<u64>,
}

impl<'a> Loader<'a> {
    pub fn new(g: &'a Gguf, gpu: &'a Arc<Gpu>) -> Loader<'a> {
        Loader { g, gpu, bytes: std::cell::Cell::new(0) }
    }

    fn need(&self, name: &str) -> Result<&nextcuda_gguf::Tensor> {
        self.g.tensor(name).ok_or_else(|| Error(format!("{}: no tensor {name}", self.g.paths[0].display())))
    }

    pub fn has(&self, name: &str) -> bool {
        self.g.tensor(name).is_some()
    }

    /// a tensor's shape, row-major (outermost first)
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.need(name)?.shape.iter().map(|d| *d as usize).collect())
    }

    /// a tensor's values as bfloat16 bits (its own when it is bfloat16; float32 rounded)
    pub fn bf_raw(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.need(name)?;
        let raw = self.g.read(t).map_err(|e| Error(e.0))?;
        match t.ty {
            GType::BF16 => Ok(raw),
            GType::F32 => Ok(bf_bytes(&raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>())),
            ty => Err(Error(format!("{name}: {} (bfloat16 or float32 expected)", ty.name()))),
        }
    }

    /// a tensor's values as floats on the host
    pub fn host(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.need(name)?;
        let raw = self.g.read(t).map_err(|e| Error(e.0))?;
        match t.ty {
            GType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            GType::BF16 => Ok(raw.chunks_exact(2).map(|c| bf(u16::from_le_bytes([c[0], c[1]]))).collect()),
            ty => Err(Error(format!("{name}: {} (bfloat16 or float32 expected)", ty.name()))),
        }
    }

    pub fn upload(&self, bytes: &[u8]) -> Result<DevBuf> {
        let b = DevBuf::new(self.gpu, bytes.len().max(2))?;
        b.write(0, bytes)?;
        self.bytes.set(self.bytes.get() + bytes.len() as u64);
        Ok(b)
    }

    /// float32 values onto the card
    pub fn floats(&self, v: &[f32]) -> Result<DevBuf> {
        self.upload(f32_bytes(v))
    }

    /// a float32 vector on the card
    pub fn float(&self, name: &str) -> Result<DevBuf> {
        let v = self.host(name)?;
        self.floats(&v)
    }

    /// `{p}.weight` [n, k] (and `{p}.bias` when `bias`)
    pub fn lin(&self, p: &str, bias: bool) -> Result<Lin> {
        let shape = self.shape(&format!("{p}.weight"))?;
        let w = self.bf_raw(&format!("{p}.weight"))?;
        let b = if bias { Some(self.float(&format!("{p}.bias"))?) } else { None };
        Ok(Lin { w: self.upload(&w)?, b, n: shape[0], k: shape[1..].iter().product() })
    }

    /// a matrix whose rows are put in the order `perm` gives (row i of the result: row perm[i] of the tensor), its bias
    /// the same
    pub fn lin_rows(&self, p: &str, perm: &[usize]) -> Result<Lin> {
        let shape = self.shape(&format!("{p}.weight"))?;
        let (n, k) = (shape[0], shape[1..].iter().product::<usize>());
        if perm.len() != n {
            return Err(Error(format!("{p}: {n} rows, a permutation of {}", perm.len())));
        }
        let w = self.bf_raw(&format!("{p}.weight"))?;
        let mut out = Vec::with_capacity(w.len());
        for &r in perm {
            out.extend_from_slice(&w[r * k * 2..(r + 1) * k * 2]);
        }
        let b = self.host(&format!("{p}.bias"))?;
        let b: Vec<f32> = perm.iter().map(|&r| b[r]).collect();
        Ok(Lin { w: self.upload(&out)?, b: Some(self.floats(&b)?), n, k })
    }
}

/// Scratch buffers that grow to the largest request seen (one engine runs one request at a time)
#[derive(Default)]
pub struct Scratch {
    bufs: std::collections::BTreeMap<&'static str, DevBuf>,
}

impl Scratch {
    pub fn get(&mut self, gpu: &Arc<Gpu>, name: &'static str, bytes: usize) -> Result<M> {
        if self.bufs.get(name).is_none_or(|b| b.len < bytes) {
            self.bufs.remove(name);
            self.bufs.insert(name, DevBuf::new(gpu, bytes.max(16))?);
        }
        Ok(self.bufs[name].ptr())
    }

    pub fn buf(&self, name: &'static str) -> &DevBuf {
        &self.bufs[name]
    }

    pub fn clear(&mut self) {
        self.bufs.clear();
    }

    /// the bytes held
    pub fn bytes(&self) -> usize {
        self.bufs.values().map(|b| b.len).sum()
    }
}

/// The kernels a model runs on
pub struct Ops {
    pub nsd: Nsd,
    pub gpu: Arc<Gpu>,
    pub k: &'static ffi::Api,
}

impl Ops {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Ops> {
        Ok(Ops { nsd: Nsd::new(gpu)?, gpu: gpu.clone(), k: ffi::api()? })
    }

    /// out [m, n] = x [m, k] (bfloat16) . W^T + bias, out in `odt`
    pub fn linear(&self, x: P, m: usize, w: &Lin, out: M, odt: Dt) -> Result<()> {
        self.nsd.linear(x, Dt::BF16, m, w.k, w.w.ptr(), w.n, w.b.as_ref().map_or(none(), |b| b.ptr() as P), out, odt)
    }

    /// x (float32 [m, c]) += y (bfloat16 [m, c]) * gate (float32 [c], or none)
    pub fn add(&self, x: M, y: P, m: usize, c: usize, gate: P) -> Result<()> {
        self.nsd.gate_add(x, Dt::F32, m, c, y, Dt::BF16, none(), gate)
    }

    /// LN(x) (1 + scale) + shift: float32 rows [m, c] into bfloat16 (scale, shift float32 [c] on the card)
    pub fn ln_mod(&self, x: P, m: usize, c: usize, eps: f32, scale: P, shift: P, out: M) -> Result<()> {
        // SAFETY: x holds m x c floats, scale / shift c, out m x c bfloat16.
        ffi::check(unsafe { (self.k.ln_mod)(self.gpu.raw(), x.cast(), m as i64, c as i64, eps, scale.cast(), shift.cast(), out) }, "ln_mod")
    }

    /// float32 values onto the card into a scratch slot
    pub fn put_f32(&self, s: &mut Scratch, name: &'static str, v: &[f32]) -> Result<M> {
        let p = s.get(&self.gpu, name, v.len() * 4)?;
        s.buf(name).write(0, f32_bytes(v))?;
        Ok(p)
    }

    /// floats onto the card as bfloat16 into a scratch slot
    pub fn put_bf(&self, s: &mut Scratch, name: &'static str, v: &[f32]) -> Result<M> {
        let p = s.get(&self.gpu, name, v.len() * 2)?;
        s.buf(name).write(0, &bf_bytes(v))?;
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfloat16_rounds_to_nearest_even() {
        assert_eq!(to_bf(1.0), 0x3f80);
        assert_eq!(to_bf(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(to_bf(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert!(bf(to_bf(f32::NAN)).is_nan());
        assert_eq!(round_bf(-2.5), -2.5);
    }
}
