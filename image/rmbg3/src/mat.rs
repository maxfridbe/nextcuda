//! The int8 files' matrices: ComfyUI's `int8_convrot` (Bria's own repack of RMBG-3.0 and its Qwen3-VL-4B). A matrix
//! [n, k] is int8 rows with a float32 scale each (`weight`, `weight_scale`), its inputs rotated before they were
//! quantized: every group of 256 inputs by the normalized regular Hadamard matrix H (H is symmetric and its own
//! inverse), so x . W^T = (x H) . (W H)^T. `comfy_quant` beside each says so in JSON. The product quantizes x H to int8
//! a row at a time and multiplies on the int8 tensor cores (`Nsd::int8_linear`).

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::{none, Dt, Nsd};
use nextcuda_gguf::safetensors::SafeTensors;

/// The rotation's group: 256 inputs
pub const GROUP: usize = 256;

pub(crate) fn ge(e: nextcuda_gguf::Error) -> Error {
    Error(e.0)
}

/// A matrix on the card: int8 [n, k], a scale a row
pub struct Mat {
    w: DevBuf,
    scale: DevBuf,
    pub n: usize,
    pub k: usize,
}

impl Mat {
    /// out [m, n] (half or float32, rows side by side) = x [m, k] half . W^T
    pub fn apply(&self, nsd: &Nsd, x: *const c_void, m: usize, out: *mut c_void, out_dt: Dt) -> Result<()> {
        nsd.int8_linear(x, Dt::F16, m, self.k, self.w.ptr(), self.n, self.scale.ptr(), none(), out, out_dt, GROUP, 0)
    }
}

/// A file of them, read onto one card
pub struct Weights<'a> {
    pub st: &'a SafeTensors,
    pub gpu: Arc<Gpu>,
    pub bytes: std::cell::Cell<u64>,
}

impl<'a> Weights<'a> {
    pub fn new(st: &'a SafeTensors, gpu: &Arc<Gpu>) -> Weights<'a> {
        Weights { st, gpu: gpu.clone(), bytes: std::cell::Cell::new(0) }
    }

    fn count(&self, b: DevBuf, n: usize) -> DevBuf {
        self.bytes.set(self.bytes.get() + n as u64);
        b
    }

    /// The matrix `name` (without `.weight`); `row`: which of the file's rows each row is (the RoPE kernel's order)
    pub fn mat(&self, name: &str, row: Option<&dyn Fn(usize) -> usize>) -> Result<Mat> {
        check_record(self.st, name)?;
        let t = self.st.need(&format!("{name}.weight")).map_err(ge)?;
        if t.dtype != "I8" || t.shape.len() != 2 {
            return Err(Error(format!("{name}: {} {:?}, not an int8 matrix", t.dtype, t.shape)));
        }
        let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
        if k % GROUP != 0 {
            return Err(Error(format!("{name}: {k} inputs are not whole groups of {GROUP}")));
        }
        let scale = self.st.f32(&format!("{name}.weight_scale")).map_err(ge)?;
        if scale.len() != n {
            return Err(Error(format!("{name}: {} scales for {n} rows", scale.len())));
        }
        let bytes = self.st.read(t).map_err(ge)?;
        let (bytes, scale) = match row {
            None => (bytes, scale),
            Some(f) => ((0..n).flat_map(|r| bytes[f(r) * k..(f(r) + 1) * k].iter().copied()).collect(), (0..n).map(|r| scale[f(r)]).collect()),
        };
        let w = DevBuf::new(&self.gpu, n * k)?;
        w.write(0, &bytes)?;
        Ok(Mat { w: self.count(w, n * k), scale: self.count(DevBuf::from_f32(&self.gpu, &scale)?, n * 4), n, k })
    }

    /// A vector (a norm's weight, a bias) as float32 on the card
    pub fn vec(&self, name: &str) -> Result<DevBuf> {
        let v = self.host(name)?;
        Ok(self.count(DevBuf::from_f32(&self.gpu, &v)?, v.len() * 4))
    }

    pub fn host(&self, name: &str) -> Result<Vec<f32>> {
        self.st.f32(name).map_err(ge)
    }
}

/// The layer's `comfy_quant`: int8_tensorwise, rotated in groups of 256 - the one form the engine runs
fn check_record(st: &SafeTensors, name: &str) -> Result<()> {
    let key = format!("{name}.comfy_quant");
    let t = st.tensor(&key).ok_or_else(|| Error(format!("{}: no {key}: not Bria's int8 (int8_convrot) file", st.path.display())))?;
    let v: serde_json::Value = serde_json::from_slice(&st.read(t).map_err(ge)?).map_err(|e| Error(format!("{key}: {e}")))?;
    if v["format"] != "int8_tensorwise" || v["convrot"] != true || v["convrot_groupsize"].as_u64().unwrap_or(GROUP as u64) != GROUP as u64 {
        return Err(Error(format!("{key}: {v}; the engine runs int8_tensorwise rotated in groups of {GROUP}")));
    }
    Ok(())
}

pub fn open(path: &Path) -> Result<SafeTensors> {
    SafeTensors::open(path).map_err(ge)
}

/// The normalized regular Hadamard matrix's entry for a group of 256: the Kronecker power of the 4 x 4 one
pub fn h256(i: usize, j: usize) -> f32 {
    const H4: [[i32; 4]; 4] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]];
    let (mut a, mut b, mut s) = (i, j, 1);
    for _ in 0..4 {
        s *= H4[a % 4][b % 4];
        a /= 4;
        b /= 4;
    }
    s as f32 / 16.0
}

/// Rows `ids` of an int8 matrix on the host as they were before the rotation (the token embedding's)
pub fn rows(st: &SafeTensors, name: &str, ids: &[u32]) -> Result<Vec<f32>> {
    check_record(st, name)?;
    let t = st.need(&format!("{name}.weight")).map_err(ge)?;
    let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
    let scale = st.f32(&format!("{name}.weight_scale")).map_err(ge)?;
    let mut out = Vec::with_capacity(ids.len() * k);
    let mut row = vec![0u8; k];
    for id in ids {
        let r = *id as usize;
        if r >= n {
            return Err(Error(format!("{name}: row {r} of {n}")));
        }
        st.read_into(t, (r * k) as u64, &mut row).map_err(ge)?;
        for g in row.chunks_exact(GROUP) {
            out.extend((0..GROUP).map(|j| g.iter().enumerate().map(|(i, q)| (*q as i8) as f32 * h256(i, j)).sum::<f32>() * scale[r]));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rotation_is_its_own_inverse() {
        for (i, j) in [(0, 0), (3, 3), (17, 201), (255, 255), (5, 6)] {
            assert_eq!(h256(i, j), h256(j, i));
            let d: f32 = (0..GROUP).map(|m| h256(i, m) * h256(m, j)).sum();
            assert!((d - if i == j { 1.0 } else { 0.0 }).abs() < 1e-5, "{i} {j}: {d}");
        }
    }
}
