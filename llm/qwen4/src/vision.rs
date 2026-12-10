//! Qwen4's vision tower: pictures to the trunk's rows, from unsloth's projector beside the model (`mmproj-F16.gguf`:
//! `clip.projector_type qwen3vl_merger`, Qwen3-VL's tower - 27 blocks of 1,152, no deepstack mergers - out to 2,048).
//! This engine's own copy of crates/qwen35/src/vision.rs (the same tower), changed for a card the experts fill: the
//! weights are not kept on the card. They are read from the file on the first picture and held in host memory
//! (half matrices, float32 vectors: 0.84 GiB) while pictures keep coming (`NS_QW4_VISION_IDLE_S`, default 300 s, then
//! dropped); each picture uploads them a block at a time into the engine's arena beside the picture's activations.
//!
//! ```text
//!   picture -> resized as llama.cpp's mtmd does (sides to multiples of 32, 8 ..= 4,096 tokens of 32 x 32 pixels,
//!     bicubic) -> 16 x 16 patches, (x / 255 - 0.5) / 0.5, in 2 x 2 merge-block order (the two temporal slices of the
//!     patch kernel summed: a picture is its own frame pair)
//!   -> linear 768 -> 1,152 + the learned 48 x 48 position grid resampled (bilinear, align_corners) to the picture's
//!   -> 27 blocks: x += proj(attention(rope2d(qkv(layernorm(x)))));  x += fc2(gelu_tanh(fc1(layernorm(x))))
//!   -> merger: layernorm, each 2 x 2 block's four tokens as one row of 4,608 -> fc1, gelu, fc2 -> 2,048
//! ```
//! The merged tokens come out in raster order of the merged grid (block row, block column).

use std::path::Path;

use nextcuda_core::{Arena, DevBuf, Error, Result};
use nextcuda_diffusion::kernels::{none, Dt, Nsd};
use nextcuda_gguf::{GType, Gguf};

pub const PATCH: usize = 16;
pub const MERGE: usize = 2;
const PATCH_IN: usize = 3 * PATCH * PATCH;
const EPS: f32 = 1e-6;
const THETA: f64 = 10000.0;
/// a merged token's side in pixels
pub const ALIGN: usize = PATCH * MERGE;
/// llama.cpp's limits for Qwen-VL pictures (set_limit_image_tokens(8, 4096)): merged tokens
pub const MIN_TOKENS: usize = 8;
pub const MAX_TOKENS: usize = 4096;

/// A block's weights as the card takes them (half matrices, float32 vectors), in host memory
struct Block {
    n1w: Vec<u8>,
    n1b: Vec<u8>,
    qkv: Vec<u8>,
    qkv_b: Vec<u8>,
    proj: Vec<u8>,
    proj_b: Vec<u8>,
    n2w: Vec<u8>,
    n2b: Vec<u8>,
    fc1: Vec<u8>,
    fc1_b: Vec<u8>,
    fc2: Vec<u8>,
    fc2_b: Vec<u8>,
}

impl Block {
    fn bytes(&self) -> usize {
        [&self.n1w, &self.n1b, &self.qkv, &self.qkv_b, &self.proj, &self.proj_b, &self.n2w, &self.n2b, &self.fc1, &self.fc1_b, &self.fc2, &self.fc2_b]
            .iter().map(|v| v.len().next_multiple_of(256)).sum()
    }
}

pub struct Tower {
    patch: Vec<u8>,
    patch_b: Vec<u8>,
    /// the learned position grid [side * side, hidden]
    pos: Vec<f32>,
    side: usize,
    blocks: Vec<Block>,
    nw: Vec<u8>,
    nb: Vec<u8>,
    fc1: Vec<u8>,
    fc1_b: Vec<u8>,
    fc2: Vec<u8>,
    fc2_b: Vec<u8>,
    pub hidden: usize,
    heads: usize,
    ffn: usize,
    pub out: usize,
    /// the weights' bytes (host memory; a picture uploads them a block at a time)
    pub bytes: u64,
}

fn ge(e: nextcuda_gguf::Error) -> Error {
    Error(e.0)
}

fn f16_to_f32(h: u16) -> f32 {
    nextcuda_gguf::safetensors::f16_to_f32(h)
}

fn f32_to_f16(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7bff;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - exp);
        return sign | ((m + 0xfff + ((m >> 13) & 1)) >> 13) as u16;
    }
    let r = ((exp as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    sign | (r + (rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1)) as u32) as u16
}

/// The size llama.cpp's mtmd resizes a w x h picture to (img_tool::calc_size_preserved_ratio with Qwen-VL's limits):
/// each side rounded to a multiple of 32, then scaled down to at most 4,096 or up to at least 8 merged tokens
pub fn target_size(w: usize, h: usize) -> (usize, usize) {
    let a = ALIGN as f32;
    let (wf, hf) = (w as f32, h as f32);
    let round = |x: f32| ((x / a).round() as usize) * ALIGN;
    let ceil = |x: f32| ((x / a).ceil() as usize) * ALIGN;
    let floor = |x: f32| ((x / a).floor() as usize) * ALIGN;
    let (minp, maxp) = (MIN_TOKENS * ALIGN * ALIGN, MAX_TOKENS * ALIGN * ALIGN);
    let mut wb = ALIGN.max(round(wf));
    let mut hb = ALIGN.max(round(hf));
    if hb * wb > maxp {
        let beta = (hf * wf / maxp as f32).sqrt();
        hb = ALIGN.max(floor(hf / beta));
        wb = ALIGN.max(floor(wf / beta));
    } else if hb * wb < minp {
        let beta = (minp as f32 / (hf * wf)).sqrt();
        hb = ceil(hf * beta);
        wb = ceil(wf * beta);
    }
    (wb, hb)
}

/// The processor's patches of a picture: RGB float32 [H, W, 3] in 0..255 (sides multiples of 32) -> [n, 768] in
/// merge-block order (block row, block column, row in block, column in block), each patch (channel, y, x)
pub fn patches(rgb: &[f32], h: usize, w: usize) -> Result<(Vec<f32>, (usize, usize))> {
    if !h.is_multiple_of(ALIGN) || !w.is_multiple_of(ALIGN) || rgb.len() != h * w * 3 {
        return Err(Error(format!("a {w}x{h} picture: the vision tower takes sides that are multiples of {ALIGN}")));
    }
    let (gh, gw) = (h / PATCH, w / PATCH);
    let mut out = Vec::with_capacity(gh * gw * PATCH_IN);
    for br in 0..gh / MERGE {
        for bc in 0..gw / MERGE {
            for ir in 0..MERGE {
                for ic in 0..MERGE {
                    let (py, px) = ((br * MERGE + ir) * PATCH, (bc * MERGE + ic) * PATCH);
                    for c in 0..3 {
                        for y in 0..PATCH {
                            for x in 0..PATCH {
                                out.push((rgb[((py + y) * w + px + x) * 3 + c] / 255.0 - 0.5) / 0.5);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((out, (gh, gw)))
}

/// Each patch's (row, column), in merge-block order
fn positions(gh: usize, gw: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(gh * gw);
    for br in 0..gh / MERGE {
        for bc in 0..gw / MERGE {
            for ir in 0..MERGE {
                for ic in 0..MERGE {
                    v.push((br * MERGE + ir, bc * MERGE + ic));
                }
            }
        }
    }
    v
}

/// Bilinear taps (align_corners) of `n` output positions over `side` grid points: (low, high, weight of high)
fn taps(i: usize, n: usize, side: usize) -> (usize, usize, f32) {
    let src = if n > 1 { i as f64 * (side - 1) as f64 / (n - 1) as f64 } else { 0.0 };
    let lo = (src.floor() as usize).min(side - 1);
    let hi = (lo + 1).min(side - 1);
    (lo, hi, (src - lo as f64) as f32)
}

/// A tensor's values as half bytes (F16 as stored; BF16 and F32 converted)
fn halves(f: &Gguf, t: &nextcuda_gguf::Tensor) -> Result<Vec<u8>> {
    let b = f.read(t).map_err(ge)?;
    Ok(match t.ty {
        GType::F16 => b,
        GType::BF16 => b.chunks_exact(2).flat_map(|c| f32_to_f16(f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).to_le_bytes()).collect(),
        GType::F32 => b.chunks_exact(4).flat_map(|c| f32_to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes()).collect(),
        other => return Err(Error(format!("{}: {} - the vision tower takes F16, BF16 or F32", t.name, other.name()))),
    })
}

/// A float tensor of the file as float32, whatever its stored type
fn host_f32(f: &Gguf, t: &nextcuda_gguf::Tensor) -> Result<Vec<f32>> {
    let b = f.read(t).map_err(ge)?;
    Ok(match t.ty {
        GType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        GType::F16 => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        GType::BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        other => return Err(Error(format!("{}: a {} vector", t.name, other.name()))),
    })
}

fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Tower {
    /// The tower's weights from the projector file, into host memory
    pub fn load(path: &Path) -> Result<Tower> {
        let f = Gguf::open(path).map_err(ge)?;
        if f.meta("clip.projector_type").and_then(|v| v.as_str()) != Some("qwen3vl_merger") {
            return Err(Error(format!("{}: not a Qwen3-VL projector (clip.projector_type qwen3vl_merger)", path.display())));
        }
        if f.tensors.iter().any(|t| t.name.starts_with("v.deepstack")) {
            return Err(Error(format!("{}: deepstack mergers (this tower has none)", path.display())));
        }
        let tensor = |n: &str| f.tensor(n).ok_or_else(|| Error(format!("{}: no tensor {n}", path.display())));
        let mat = |n: &str| -> Result<Vec<u8>> { halves(&f, tensor(n)?) };
        let vec = |n: &str| -> Result<Vec<u8>> { Ok(bytes_f32(&host_f32(&f, tensor(n)?)?)) };
        let hidden = tensor("v.patch_embd.bias")?.elements() as usize;
        let ffn = tensor("v.blk.0.ffn_up.bias")?.elements() as usize;
        let out = tensor("mm.2.bias")?.elements() as usize;
        let heads = f.meta("clip.vision.attention.head_count").and_then(|v| v.as_u64()).map_or(hidden / 72, |v| v as usize);
        let n_blocks = (0..).take_while(|i| f.tensor(&format!("v.blk.{i}.ln1.weight")).is_some()).count();
        let mut blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let p = |s: &str| format!("v.blk.{i}.{s}");
            blocks.push(Block {
                n1w: vec(&p("ln1.weight"))?, n1b: vec(&p("ln1.bias"))?,
                qkv: mat(&p("attn_qkv.weight"))?, qkv_b: vec(&p("attn_qkv.bias"))?,
                proj: mat(&p("attn_out.weight"))?, proj_b: vec(&p("attn_out.bias"))?,
                n2w: vec(&p("ln2.weight"))?, n2b: vec(&p("ln2.bias"))?,
                fc1: mat(&p("ffn_up.weight"))?, fc1_b: vec(&p("ffn_up.bias"))?,
                fc2: mat(&p("ffn_down.weight"))?, fc2_b: vec(&p("ffn_down.bias"))?,
            });
        }
        let pos = host_f32(&f, tensor("v.position_embd.weight")?)?;
        let side = ((pos.len() / hidden) as f64).sqrt() as usize;
        let (w0, w1) = (host_f32(&f, tensor("v.patch_embd.weight")?)?, host_f32(&f, tensor("v.patch_embd.weight.1")?)?);
        if w0.len() != hidden * PATCH_IN || w1.len() != w0.len() {
            return Err(Error(format!("the vision tower's patch kernel holds {} values, not {hidden} x {PATCH_IN}", w0.len())));
        }
        let patch: Vec<u8> = w0.iter().zip(&w1).flat_map(|(a, b)| f32_to_f16(a + b).to_le_bytes()).collect();
        let mut t = Tower {
            patch,
            patch_b: vec("v.patch_embd.bias")?,
            pos,
            side,
            blocks,
            nw: vec("v.post_ln.weight")?,
            nb: vec("v.post_ln.bias")?,
            fc1: mat("mm.0.weight")?,
            fc1_b: vec("mm.0.bias")?,
            fc2: mat("mm.2.weight")?,
            fc2_b: vec("mm.2.bias")?,
            hidden,
            heads,
            ffn,
            out,
            bytes: 0,
        };
        t.bytes = (t.blocks.iter().map(Block::bytes).sum::<usize>() + t.fixed_bytes()) as u64;
        Ok(t)
    }

    /// The weights outside the blocks (the patch embedding, the merger): on the card through the whole picture
    fn fixed_bytes(&self) -> usize {
        [&self.patch, &self.patch_b, &self.nw, &self.nb, &self.fc1, &self.fc1_b, &self.fc2, &self.fc2_b].iter().map(|v| v.len().next_multiple_of(256)).sum()
    }

    /// The tower's blocks
    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Arena bytes `see` takes for a picture of n patches: its activations, the fixed weights and one block's
    pub fn work_bytes(&self, n: usize) -> usize {
        let d = self.hidden;
        let k = d * MERGE * MERGE;
        let acts = n * (4 * d + 2 * d + 2 * 3 * d + 2 * d + 4 * d + 2 * self.ffn + 2 * PATCH_IN) + n * 4 * d + n * 72 * 4
            + (n / 4) * (2 * k + 4 * self.out) + n * d * 2 + (16 << 20);
        acts + self.fixed_bytes() + self.blocks.iter().map(Block::bytes).max().unwrap_or(0) + (1 << 20)
    }

    /// A picture's merged tokens [n / 4, out] as float32 on the host and its grid (columns, rows), from RGB float32
    /// [H, W, 3] in 0..255 (sides multiples of 32). Everything on the card comes from `arena` (reset by the caller):
    /// the activations, then each block's weights uploaded over the last block's once its work is done
    pub fn see(&self, nsd: &Nsd, arena: &Arena, rgb: &[f32], hh: usize, ww: usize) -> Result<(Vec<f32>, (usize, usize))> {
        let (px, (gh, gw)) = patches(rgb, hh, ww)?;
        let n = gh * gw;
        let d = self.hidden;
        let pos = positions(gh, gw);
        let mut pe = vec![0f32; n * d];
        for (i, (r, c)) in pos.iter().enumerate() {
            let (r0, r1, fr) = taps(*r, gh, self.side);
            let (c0, c1, fc) = taps(*c, gw, self.side);
            for (row, wgt) in [(r0 * self.side + c0, (1.0 - fr) * (1.0 - fc)), (r0 * self.side + c1, (1.0 - fr) * fc), (r1 * self.side + c0, fr * (1.0 - fc)),
                               (r1 * self.side + c1, fr * fc)] {
                for j in 0..d {
                    pe[i * d + j] += wgt * self.pos[row * d + j];
                }
            }
        }
        let hd = d / self.heads;
        let q = hd / 4;
        let inv: Vec<f32> = (0..q).map(|i| (1.0 / THETA.powf((2 * i) as f64 / (hd / 2) as f64)) as f32).collect();
        let mut cs = vec![0f32; n * hd];
        for (t, (r, c)) in pos.iter().enumerate() {
            for i in 0..hd / 2 {
                let a = if i < q { *r as f32 * inv[i] } else { *c as f32 * inv[i - q] };
                cs[t * hd + 2 * i] = a.cos();
                cs[t * hd + 2 * i + 1] = a.sin();
            }
        }
        let up = |v: &[u8]| -> Result<DevBuf> {
            let b = arena.bytes(v.len())?;
            b.write(0, v)?;
            Ok(b)
        };
        let cs = up(&bytes_f32(&cs))?;
        let input = up(&px.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        let (patch, patch_b) = (up(&self.patch)?, up(&self.patch_b)?);
        let x = arena.bytes(n * d * 4)?;
        nsd.linear(input.ptr(), Dt::F16, n, PATCH_IN, patch.ptr(), d, patch_b.ptr(), x.ptr(), Dt::F32)?;
        let peb = up(&bytes_f32(&pe))?;
        nsd.gate_add(x.ptr(), Dt::F32, n, d, peb.ptr(), Dt::F32, none(), none())?;
        let (hb, qkv, att) = (arena.bytes(n * d * 2)?, arena.bytes(n * 3 * d * 2)?, arena.bytes(n * d * 2)?);
        let o = arena.bytes(n * d * 4)?;
        let mlp = arena.bytes(n * self.ffn * 2)?;
        let at = |b: &DevBuf, i: usize| -> *mut std::ffi::c_void { b.ptr().cast::<u16>().wrapping_add(i).cast() };
        for b in &self.blocks {
            // the last block's kernels read the room these weights go into: done first
            nsd.wait()?;
            let mark = arena.mark();
            let (n1w, n1b, qkvw, qkvb) = (up(&b.n1w)?, up(&b.n1b)?, up(&b.qkv)?, up(&b.qkv_b)?);
            let (projw, projb, n2w, n2b) = (up(&b.proj)?, up(&b.proj_b)?, up(&b.n2w)?, up(&b.n2b)?);
            let (fc1w, fc1b, fc2w, fc2b) = (up(&b.fc1)?, up(&b.fc1_b)?, up(&b.fc2)?, up(&b.fc2_b)?);
            nsd.layer_norm(x.ptr(), Dt::F32, n, d, n1w.ptr(), n1b.ptr(), EPS, hb.ptr(), Dt::F16)?;
            nsd.linear(hb.ptr(), Dt::F16, n, d, qkvw.ptr(), 3 * d, qkvb.ptr(), qkv.ptr(), Dt::F16)?;
            nsd.rope(qkv.ptr(), Dt::F16, n, self.heads, hd, 3 * d, cs.ptr(), hd)?;
            nsd.rope(at(&qkv, d), Dt::F16, n, self.heads, hd, 3 * d, cs.ptr(), hd)?;
            nsd.attention_qk(qkv.ptr(), n, 3 * d, at(&qkv, d), at(&qkv, 2 * d), n, 3 * d, Dt::F16, self.heads, hd, att.ptr(), Dt::F16)?;
            nsd.linear(att.ptr(), Dt::F16, n, d, projw.ptr(), d, projb.ptr(), o.ptr(), Dt::F32)?;
            nsd.gate_add(x.ptr(), Dt::F32, n, d, o.ptr(), Dt::F32, none(), none())?;
            nsd.layer_norm(x.ptr(), Dt::F32, n, d, n2w.ptr(), n2b.ptr(), EPS, hb.ptr(), Dt::F16)?;
            nsd.linear(hb.ptr(), Dt::F16, n, d, fc1w.ptr(), self.ffn, fc1b.ptr(), mlp.ptr(), Dt::F16)?;
            nsd.gelu(mlp.ptr(), Dt::F16, n * self.ffn, true)?;
            nsd.linear(mlp.ptr(), Dt::F16, n, self.ffn, fc2w.ptr(), d, fc2b.ptr(), o.ptr(), Dt::F32)?;
            nsd.gate_add(x.ptr(), Dt::F32, n, d, o.ptr(), Dt::F32, none(), none())?;
            arena.rewind(mark);
        }
        nsd.wait()?;
        let (k, rows) = (d * MERGE * MERGE, n / (MERGE * MERGE));
        let (nw, nb, fc1, fc1_b, fc2, fc2_b) = (up(&self.nw)?, up(&self.nb)?, up(&self.fc1)?, up(&self.fc1_b)?, up(&self.fc2)?, up(&self.fc2_b)?);
        let normed = arena.bytes(n * d * 2)?;
        nsd.layer_norm(x.ptr(), Dt::F32, n, d, nw.ptr(), nb.ptr(), EPS, normed.ptr(), Dt::F16)?;
        let h = arena.bytes(rows * k * 2)?;
        nsd.linear(normed.ptr(), Dt::F16, rows, k, fc1.ptr(), k, fc1_b.ptr(), h.ptr(), Dt::F16)?;
        nsd.gelu(h.ptr(), Dt::F16, rows * k, false)?;
        let tok = arena.bytes(rows * self.out * 4)?;
        nsd.linear(h.ptr(), Dt::F16, rows, k, fc2.ptr(), self.out, fc2_b.ptr(), tok.ptr(), Dt::F32)?;
        nsd.wait()?;
        Ok((tok.to_f32()?, (gw / MERGE, gh / MERGE)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_as_mtmd_makes_them() {
        assert_eq!(target_size(640, 480), (640, 480));
        assert_eq!(target_size(1000, 750), (992, 736));
        let (w, h) = target_size(4000, 3000);
        assert!(w * h <= MAX_TOKENS * ALIGN * ALIGN && w % ALIGN == 0 && h % ALIGN == 0);
        assert_eq!(positions(2, 4)[4], (0, 2));
        assert_eq!(taps(0, 32, 48), (0, 1, 0.0));
    }
}
