//! H3's MoE experts: the "Agnes" variant of the FL2VA denoiser (a shared expert and eight routed ones in place of the dense
//! FFN of blocks 15..34), run from a prebuilt experts file (Winnougan/MiniMax-H3-MoE-Experts; the ComfyUI node pack's
//! "H3 MoE Apply" is the reference).
//!
//! Per token, in a MoE block: `mlp(h) = shared(h) + experts[argmax(h . router^T)](h)`, no probability weighting, `h` the
//! block's normalized and modulated input of the MLP half (what the dense `fc1` took). Each expert is the dense FFN's
//! SwiGLU over a slice of its neurons (shared: 3,072, private: 6,144 each, of 14,336), the trained LoRA merged in, in the
//! same int8 ConvRot form as the dense weights (Hadamard group 256, one scale a row), so the same int8 product runs them.
//!
//! This file holds, in order: the experts file (`ExpertsFile`: its header read and checked against the base), the
//! arithmetic on the host (the quantizer, the router, the grouped forward - what the tests check the device against and
//! what a builder starts from), the placement of a block's bytes (`BlockLayout`), and the device side (`Moe`): the
//! experts resident on their card or streamed to it block by block, and the forward.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::device::{Buf, Device, Pinned, Tensor};
use crate::dtype::DType;
use crate::dit::{Config, Scratch};
use crate::ops::{int8_silo, Int8Call};
use crate::reference;
use crate::safetensors::Checkpoint;
use crate::{Ctx, Error, Result};

/// The ConvRot group the experts (and the dense weights) are rotated in.
pub const GROUP: usize = 256;
/// The `h3_moe` metadata value of the Agnes shared-expert + top-1 of N layout.
pub const KIND: &str = "shared_e8t1";

// ---- the file --------------------------------------------------------------------------------------------------

/// What an experts file holds: blocks `first..=last`, each a shared expert and `experts` private ones.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeSpec {
    pub first: usize,
    pub last: usize,
    pub hidden: usize,
    pub shared_w: usize,
    pub private_w: usize,
    pub experts: usize,
    /// the dense file the experts were cut from (the file's own `base_file` metadata), when it says
    pub base_file: Option<String>,
}

impl MoeSpec {
    pub fn layers(&self) -> std::ops::RangeInclusive<usize> {
        self.first..=self.last
    }
    pub fn layout(&self) -> BlockLayout {
        BlockLayout::new(self.hidden, self.shared_w, self.private_w, self.experts)
    }
    /// Neurons a token goes through: the shared expert's and one private expert's.
    pub fn active(&self) -> usize {
        self.shared_w + self.private_w
    }
}

/// The name of part `p` of a block's experts: 0 the shared expert, `1 + e` private expert `e`.
fn part_name(layer: usize, p: usize) -> String {
    match p {
        0 => format!("blocks.{layer}.mlp.shared"),
        e => format!("blocks.{layer}.mlp.experts.{}", e - 1),
    }
}

/// An experts file opened and checked: every tensor of every block there, the shapes agreeing, the weights int8 ConvRot
/// with group 256. Nothing is read beyond the header and the small quantization records.
pub struct ExpertsFile {
    pub ck: Checkpoint,
    pub spec: MoeSpec,
    pub layout: BlockLayout,
}

impl ExpertsFile {
    pub fn open(path: &Path) -> Result<ExpertsFile> {
        let ck = Checkpoint::open(path)?;
        let name = path.display();
        if let Some(kind) = ck.metadata.get("h3_moe") {
            if kind != KIND {
                return Err(Error(format!("{name}: an H3 MoE file of kind {kind:?}; this engine runs {KIND:?} (a shared expert and top-1 of eight)")));
            }
        }
        // the layers: every `blocks.N.mlp.router.weight`
        let mut layers: Vec<usize> = ck
            .entries
            .keys()
            .filter_map(|k| k.strip_prefix("blocks")?.strip_prefix('.')?.strip_suffix(".mlp.router.weight")?.parse().ok())
            .collect();
        layers.sort_unstable();
        let (first, last) = match (layers.first(), layers.last()) {
            (Some(a), Some(b)) => (*a, *b),
            _ => return Err(Error(format!("{name}: not an experts file (no blocks.N.mlp.router.weight)"))),
        };
        if layers.len() != last - first + 1 {
            return Err(Error(format!("{name}: the MoE blocks are not a run: {layers:?}")));
        }
        let router = ck.get(&format!("blocks.{first}.mlp.router.weight"))?;
        if router.shape.len() != 2 {
            return Err(Error(format!("{name}: the router of block {first} is {:?}, not [experts, hidden]", router.shape)));
        }
        let (experts, hidden) = (router.shape[0], router.shape[1]);
        let width = |tensor: String| -> Result<usize> {
            let e = ck.get(&tensor)?;
            match e.shape.as_slice() {
                [h, w] if *h == hidden => Ok(*w),
                s => Err(Error(format!("{name}: {tensor} is {s:?}, not [{hidden}, width]"))),
            }
        };
        let shared_w = width(format!("blocks.{first}.mlp.shared.fc2.weight"))?;
        let private_w = width(format!("blocks.{first}.mlp.experts.0.fc2.weight"))?;
        if ck.entries.contains_key(&format!("blocks.{first}.mlp.experts.{experts}.fc2.weight")) || experts == 0 {
            return Err(Error(format!("{name}: the router has {experts} rows but the file has a different number of experts")));
        }
        let spec = MoeSpec { first, last, hidden, shared_w, private_w, experts, base_file: ck.metadata.get("base_file").cloned() };
        for (key, got) in [("hidden", hidden), ("shared_width", shared_w), ("private_width", private_w), ("num_experts", experts), ("convrot_groupsize", GROUP)] {
            if let Some(v) = ck.metadata.get(key).and_then(|v| v.parse::<usize>().ok()) {
                if v != got {
                    return Err(Error(format!("{name}: its metadata says {key} {v}, its tensors {got}")));
                }
            }
        }
        if hidden % GROUP != 0 || shared_w % GROUP != 0 || private_w % GROUP != 0 {
            return Err(Error(format!("{name}: widths {hidden}, {shared_w}, {private_w} are not multiples of the rotation group {GROUP}")));
        }
        let layout = spec.layout();
        let f = ExpertsFile { ck, spec, layout };
        f.check_tensors()?;
        Ok(f)
    }

    /// Every tensor of every block there, shaped and typed as the layout needs, the weights int8 ConvRot.
    fn check_tensors(&self) -> Result<()> {
        let s = &self.spec;
        let path = self.ck.path.display();
        let widths: Vec<usize> = std::iter::once(s.shared_w).chain(std::iter::repeat_n(s.private_w, s.experts)).collect();
        for layer in s.layers() {
            for (p, w) in widths.iter().enumerate() {
                let base = part_name(layer, p);
                let want = [
                    (format!("{base}.fc1.weight"), DType::I8, vec![2 * w, s.hidden]),
                    (format!("{base}.fc2.weight"), DType::I8, vec![s.hidden, *w]),
                ];
                for (n, dt, shape) in want {
                    let e = self.ck.get(&n)?;
                    if e.dtype != dt || e.shape != shape {
                        return Err(Error(format!("{path}: {n} is {:?} {:?}, expected {dt:?} {shape:?}", e.dtype, e.shape)));
                    }
                }
                for (n, rows) in [(format!("{base}.fc1.weight_scale"), 2 * w), (format!("{base}.fc2.weight_scale"), s.hidden)] {
                    let e = self.ck.get(&n)?;
                    if e.dtype != DType::F32 || e.shape.iter().product::<usize>() != rows {
                        return Err(Error(format!("{path}: {n} is {:?} {:?}, expected {rows} float32 scales", e.dtype, e.shape)));
                    }
                }
                for l in ["fc1", "fc2"] {
                    let q = self.ck.quant(&format!("{base}.{l}"))?.ok_or_else(|| Error(format!("{path}: {base}.{l} has no quantization record")))?;
                    if !(q.format.contains("int8") && !q.format.contains("a8") && q.convrot && q.group == GROUP) {
                        return Err(Error(format!("{path}: {base}.{l} is {:?} (convrot {}, group {}); the engine runs int8 ConvRot with group {GROUP}", q.format, q.convrot, q.group)));
                    }
                }
            }
            let r = self.ck.get(&format!("blocks.{layer}.mlp.router.weight"))?;
            if r.dtype != DType::F32 || r.shape != [s.experts, s.hidden] {
                return Err(Error(format!("{path}: block {layer}'s router is {:?} {:?}, expected float32 [{}, {}]", r.dtype, r.shape, s.experts, s.hidden)));
            }
        }
        Ok(())
    }

    /// Whether the experts suit the dense model `cfg` loaded from `base`: errors for a different shape (the hidden width,
    /// the blocks), and for a base the experts were not cut from - the file names its own, and only that one's attention
    /// matches the experts (`force`: the name's mismatch is a note, not an error; a GGUF of the same finetune, a renamed
    /// file). Returns the notes.
    pub fn check_base(&self, cfg: &Config, base: &Path, force: bool) -> Result<Vec<String>> {
        let s = &self.spec;
        let mut notes = Vec::new();
        if s.hidden != cfg.hidden {
            return Err(Error(format!("the experts' hidden width is {}, the denoiser's {}: another model", s.hidden, cfg.hidden)));
        }
        if s.last >= cfg.blocks {
            return Err(Error(format!("the experts cover blocks {}..{}, the denoiser has {}", s.first, s.last, cfg.blocks)));
        }
        if s.shared_w + s.private_w > cfg.ffn || s.shared_w > cfg.ffn || s.private_w > cfg.ffn {
            return Err(Error(format!("the experts' widths {} + {} do not fit the dense FFN's {}", s.shared_w, s.private_w, cfg.ffn)));
        }
        let have = base.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match &s.base_file {
            Some(want) if !want.eq_ignore_ascii_case(&have) => {
                let msg = format!("the experts were built from {want:?} and only fit it; the denoiser is {have:?}");
                if force {
                    notes.push(format!("{msg} (forced)"));
                } else {
                    return Err(Error(format!("{msg}. Load that base, or set moe-force to run them anyway (a different finetune's attention against these experts is untested)")));
                }
            }
            Some(_) => {}
            None => notes.push("the experts file names no base (no base_file): cannot check that it fits this denoiser".into()),
        }
        Ok(notes)
    }

    /// Hands the sink each tensor of block `layer` that the engine uses, with where it goes in a `BlockLayout` buffer: the
    /// eight-plus-one experts' weights and scales, then the router. The reads are one tensor each (the largest 66 MB).
    pub fn read_block(&self, layer: usize, sink: &mut dyn FnMut(usize, &[u8]) -> Result<()>) -> Result<()> {
        if !self.spec.layers().contains(&layer) {
            return Err(Error(format!("block {layer} is not one of the experts' {}..{}", self.spec.first, self.spec.last)));
        }
        for (p, pl) in self.layout.parts.iter().enumerate() {
            let base = part_name(layer, p);
            for (suffix, off) in [("fc1.weight", pl.fc1_w), ("fc1.weight_scale", pl.fc1_s), ("fc2.weight", pl.fc2_w), ("fc2.weight_scale", pl.fc2_s)] {
                sink(off, &self.ck.read(&format!("{base}.{suffix}"))?)?;
            }
        }
        sink(self.layout.router, &self.ck.read(&format!("blocks.{layer}.mlp.router.weight"))?)
    }
}

// ---- where a block's bytes go ----------------------------------------------------------------------------------

/// Offsets are padded to this, so every matrix starts where the int8 product wants it (the file packs them 8 apart).
const ALIGN: usize = 256;

fn up(n: usize) -> usize {
    n.div_ceil(ALIGN) * ALIGN
}

/// One expert's four tensors in a block's buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartLayout {
    pub width: usize,
    /// int8 [2 * width, hidden]: the gate rows, then the up rows
    pub fc1_w: usize,
    /// float32 [2 * width]
    pub fc1_s: usize,
    /// int8 [hidden, width]
    pub fc2_w: usize,
    /// float32 [hidden]
    pub fc2_s: usize,
}

/// A block's experts as one buffer: part 0 the shared expert, parts `1..=experts` the private ones, then the router
/// (float32 [experts, hidden]). The same bytes on the card (resident) or in pinned host memory (streamed).
#[derive(Clone, Debug, PartialEq)]
pub struct BlockLayout {
    pub hidden: usize,
    pub experts: usize,
    pub parts: Vec<PartLayout>,
    pub router: usize,
    pub bytes: usize,
}

impl BlockLayout {
    pub fn new(hidden: usize, shared_w: usize, private_w: usize, experts: usize) -> BlockLayout {
        let mut at = 0usize;
        let mut take = |n: usize| {
            let o = at;
            at = up(at + n);
            o
        };
        let parts = std::iter::once(shared_w)
            .chain(std::iter::repeat_n(private_w, experts))
            .map(|width| PartLayout {
                width,
                fc1_w: take(2 * width * hidden),
                fc1_s: take(2 * width * 4),
                fc2_w: take(hidden * width),
                fc2_s: take(hidden * 4),
            })
            .collect();
        let router = take(experts * hidden * 4);
        BlockLayout { hidden, experts, parts, router, bytes: at }
    }
}

// ---- the arithmetic on the host --------------------------------------------------------------------------------

/// ConvRot rotation of every row's groups of `GROUP` features: `x @ H` per group (H is its own inverse and symmetric).
fn rotate_rows(w: &[f32], cols: usize) -> Vec<f32> {
    assert!(cols % GROUP == 0 && w.len() % cols == 0, "rotation needs rows of whole groups");
    let h = reference::hadamard(GROUP);
    let mut out = vec![0f32; w.len()];
    for (src, dst) in w.chunks_exact(GROUP).zip(out.chunks_exact_mut(GROUP)) {
        for (j, d) in dst.iter_mut().enumerate() {
            *d = src.iter().enumerate().map(|(i, v)| v * h[i * GROUP + j]).sum();
        }
    }
    out
}

/// A weight matrix [rows, cols] as the checkpoints store it: rotated, then int8 with one scale a row (max / 127).
pub fn quantize_rows(w: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(w.len(), rows * cols);
    let r = rotate_rows(w, cols);
    let mut scales = Vec::with_capacity(rows);
    let mut q = Vec::with_capacity(w.len());
    for row in r.chunks_exact(cols) {
        let s = (row.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0).max(1e-30);
        scales.push(s);
        q.extend(row.iter().map(|v| (v / s).round_ties_even().clamp(-127.0, 127.0) as i8));
    }
    (q, scales)
}

/// The matrix back in the original basis, float32.
pub fn dequantize_rows(q: &[i8], scales: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!((q.len(), scales.len()), (rows * cols, rows));
    let r: Vec<f32> = q.chunks_exact(cols).zip(scales).flat_map(|(row, s)| row.iter().map(move |v| *v as f32 * s)).collect();
    rotate_rows(&r, cols)
}

/// An expert cut from the dense FFN: `fc1` [2 * ffn, hidden] (gate rows, then up rows), `fc2` [hidden, ffn]; the neurons
/// `ids` gather rows `ids` and `ffn + ids` of fc1 and columns `ids` of fc2 (init.json's partition; `shared_moe.py`).
pub fn gather_expert(fc1: &[f32], fc2: &[f32], hidden: usize, ffn: usize, ids: &[usize]) -> (Vec<f32>, Vec<f32>) {
    assert_eq!((fc1.len(), fc2.len()), (2 * ffn * hidden, hidden * ffn));
    let rows = |base: usize| ids.iter().flat_map(move |i| fc1[(base + i) * hidden..(base + i + 1) * hidden].iter().copied());
    let g1: Vec<f32> = rows(0).chain(rows(ffn)).collect();
    let g2: Vec<f32> = (0..hidden).flat_map(|r| ids.iter().map(move |i| fc2[r * ffn + i])).collect();
    (g1, g2)
}

/// Which expert each row of `x` [m, hidden] goes to: the first largest `x . router[e]`. The reference normalizes `x`
/// first (`F.normalize`); a positive scale leaves the argmax where it is, so the kernel and this skip it.
pub fn route_host(x: &[f32], hidden: usize, router: &[f32]) -> Vec<i32> {
    let experts = router.len() / hidden;
    x.chunks_exact(hidden)
        .map(|row| {
            let mut best = (0usize, f32::NEG_INFINITY);
            for e in 0..experts {
                let v: f32 = row.iter().zip(&router[e * hidden..(e + 1) * hidden]).map(|(a, b)| a * b).sum();
                if v > best.1 {
                    best = (e, v);
                }
            }
            best.0 as i32
        })
        .collect()
}

/// The tokens grouped by expert: `perm` lists the tokens expert 0 takes (in order), then expert 1's, ...;
/// `offsets[e]..offsets[e + 1]` is expert e's stretch of `perm`.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutePlan {
    pub perm: Vec<i32>,
    pub offsets: Vec<usize>,
}

impl RoutePlan {
    /// A stable counting sort of the tokens by their expert; an expert number outside `0..experts` is an error.
    pub fn new(chosen: &[i32], experts: usize) -> Result<RoutePlan> {
        let mut offsets = vec![0usize; experts + 1];
        for c in chosen {
            let e = usize::try_from(*c).ok().filter(|e| *e < experts).ok_or_else(|| Error(format!("the router chose expert {c} of {experts}")))?;
            offsets[e + 1] += 1;
        }
        for e in 0..experts {
            offsets[e + 1] += offsets[e];
        }
        let mut next = offsets.clone();
        let mut perm = vec![0i32; chosen.len()];
        for (t, c) in chosen.iter().enumerate() {
            perm[next[*c as usize]] = t as i32;
            next[*c as usize] += 1;
        }
        Ok(RoutePlan { perm, offsets })
    }

    /// (first, count) of expert `e` in `perm`.
    pub fn range(&self, e: usize) -> (usize, usize) {
        (self.offsets[e], self.offsets[e + 1] - self.offsets[e])
    }
}

/// One expert's weights on the host, float32 in the original basis.
pub struct HostExpert {
    pub width: usize,
    /// [2 * width, hidden]
    pub fc1: Vec<f32>,
    /// [hidden, width]
    pub fc2: Vec<f32>,
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

impl HostExpert {
    /// `swiglu(x . fc1^T) . fc2^T` for each of the `m` rows of x [m, hidden]; `quant`: with the arithmetic of the int8
    /// product (the matrices quantized as the files hold them, the activations rotated and quantized per row), else exact.
    pub fn forward(&self, x: &[f32], hidden: usize, quant: bool) -> Vec<f32> {
        let (w, m) = (self.width, x.len() / hidden);
        let fc1 = if quant { quant_linear(x, m, &self.fc1, 2 * w, hidden) } else { matmul_nt(x, m, &self.fc1, 2 * w, hidden) };
        let act: Vec<f32> = (0..m).flat_map(|r| (0..w).map(move |i| (r, i))).map(|(r, i)| silu(fc1[r * 2 * w + i]) * fc1[r * 2 * w + w + i]).collect();
        if quant {
            quant_linear(&act, m, &self.fc2, hidden, w)
        } else {
            matmul_nt(&act, m, &self.fc2, hidden, w)
        }
    }
}

/// `x [m, k] . w [n, k]^T`, float32.
fn matmul_nt(x: &[f32], m: usize, w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for r in 0..m {
        for o in 0..n {
            out[r * n + o] = x[r * k..(r + 1) * k].iter().zip(&w[o * k..(o + 1) * k]).map(|(a, b)| a * b).sum();
        }
    }
    out
}

/// The same through the int8 product: the weight quantized as a file holds it, the activations as the kernel takes them.
fn quant_linear(x: &[f32], m: usize, w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let (q, s) = quantize_rows(w, n, k);
    reference::int8_linear(x, m, &reference::Layer { w: &q, n, k, wscale: &s, bias: None, group: Some(GROUP) })
}

/// The MoE forward on the host, the algorithm the device runs: shared expert on every row, each row's chosen expert on
/// the rows grouped by `RoutePlan`, the two added. `x` [m, hidden]; `quant`: see `HostExpert::forward`.
pub fn host_forward(x: &[f32], hidden: usize, router: &[f32], shared: &HostExpert, experts: &[HostExpert], quant: bool) -> Result<Vec<f32>> {
    let plan = RoutePlan::new(&route_host(x, hidden, router), experts.len())?;
    let mut out = shared.forward(x, hidden, quant);
    for (e, expert) in experts.iter().enumerate() {
        let (first, n) = plan.range(e);
        if n == 0 {
            continue;
        }
        let rows = &plan.perm[first..first + n];
        let xs: Vec<f32> = rows.iter().flat_map(|t| x[*t as usize * hidden..(*t as usize + 1) * hidden].iter().copied()).collect();
        let ys = expert.forward(&xs, hidden, quant);
        for (i, t) in rows.iter().enumerate() {
            for c in 0..hidden {
                out[*t as usize * hidden + c] += ys[i * hidden + c];
            }
        }
    }
    Ok(out)
}

// ---- writing a file (tests, and a builder's output) --------------------------------------------------------------

/// One tensor to write: name, type, shape, bytes.
#[derive(Clone)]
pub struct OutTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// Writes a `.safetensors` file of mixed types (tensors in the order given, which is the file's order).
pub fn write_safetensors(path: &Path, tensors: &[OutTensor], metadata: &BTreeMap<String, String>) -> Result<()> {
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        header.insert("__metadata__".into(), serde_json::json!(metadata));
    }
    let mut at = 0usize;
    for t in tensors {
        if t.shape.iter().product::<usize>() * t.dtype.size() != t.bytes.len() {
            return Err(Error(format!("{}: {} bytes for {:?} {:?}", t.name, t.bytes.len(), t.dtype, t.shape)));
        }
        let name = match t.dtype {
            DType::I8 => "I8",
            DType::U8 => "U8",
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            other => return Err(Error(format!("{}: cannot write {other:?}", t.name))),
        };
        header.insert(t.name.clone(), serde_json::json!({"dtype": name, "shape": t.shape, "data_offsets": [at, at + t.bytes.len()]}));
        at += t.bytes.len();
    }
    let mut h = serde_json::to_vec(&header).ctx("writing the header")?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + at);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for t in tensors {
        out.extend_from_slice(&t.bytes);
    }
    std::fs::write(path, out).ctx(format!("writing {}", path.display()))
}

// ---- placing the experts on the cards ----------------------------------------------------------------------------

/// What one card does with its MoE blocks' experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Residency {
    /// blocks whose experts stay on the card
    pub resident: usize,
    /// staging buffers for the rest (2: one is being used while the next lands; 1: no overlap; 0: nothing is streamed)
    pub slots: usize,
}

/// The split of `layers` MoE blocks of `block` bytes each over `room` bytes of one card: all resident when they fit,
/// else the staging buffers first (two when they fit, which hides the copy behind the previous block's work) and as many
/// resident blocks as the rest holds. `cap`: at most this many resident (0 streams every block). Errors when not even a
/// staging buffer fits.
pub fn plan_residency(layers: usize, block: u64, room: u64, cap: Option<usize>) -> Result<Residency> {
    if layers == 0 {
        return Ok(Residency { resident: 0, slots: 0 });
    }
    let want = cap.map_or(layers, |c| c.min(layers));
    let fit = (room / block.max(1)) as usize;
    if want == layers && fit >= layers {
        return Ok(Residency { resident: layers, slots: 0 });
    }
    let slots = match fit {
        0 => {
            return Err(Error(format!("the experts of one block are {:.2} GiB and the card has {:.2} GiB left beside the denoiser: not even a staging buffer fits (a smaller quantization, or the experts off)",
                                     block as f64 / 1073741824.0, room as f64 / 1073741824.0)))
        }
        1 => 1,
        _ => 2,
    };
    Ok(Residency { resident: (fit - slots).min(want).min(layers - 1), slots })
}

/// Host memory that must stay free beside the experts' pinned copies (nextsycl's rule: the rest of the box needs it).
pub const HOST_FLOOR: u64 = 8 << 30;

/// What the host can still give a process: MemAvailable, less under a cgroup memory limit (that limit less what the group
/// holds). `None` when neither can be read.
pub fn host_room() -> Option<u64> {
    let kib = |text: &str, key: &str| -> Option<u64> {
        text.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|k| k * 1024)
    };
    let avail = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| kib(&t, "MemAvailable:"));
    let group = || -> Option<u64> {
        let read = |f: &str| std::fs::read_to_string(f).ok()?.trim().parse::<u64>().ok();
        let (max, cur) = (read("/sys/fs/cgroup/memory.max")?, read("/sys/fs/cgroup/memory.current")?);
        Some(max.saturating_sub(cur))
    };
    match (avail, group()) {
        (Some(a), Some(g)) => Some(a.min(g)),
        (a, g) => a.or(g),
    }
}

/// Whether `need` bytes of pinned copies fit in `room` (`host_room`) with `HOST_FLOOR` left; the refusal says what to do.
pub fn check_host(need: u64, room: Option<u64>) -> Result<()> {
    let g = |b: u64| b as f64 / 1073741824.0;
    match room {
        Some(r) if need > 0 && r < need + HOST_FLOOR => Err(Error(format!(
            "the experts of the streamed blocks need {:.1} GiB of pinned host memory and {:.1} GiB must stay free, but the host has {:.1} GiB available now \
             (MemAvailable, or this process's memory limit): free host memory first (another worker's pinned text encoder, a chat model with host tiers), keep \
             more blocks' experts on the cards (moe-resident), or run the dense model",
            g(need), g(HOST_FLOOR), g(r)))),
        _ => Ok(()),
    }
}

/// Where the denoiser's blocks go when the cards' links to host memory differ (`rates`: GB/s each, `Device::upload_rate`):
/// the experts of a block live with its attention, and a streamed block's copy runs at its card's rate, so the blocks that
/// run the experts go to the fast card (streamed through its staging buffers), the slow card takes the dense blocks, and
/// what it has left holds a few MoE blocks whole (their experts resident - never streamed over the slow link).
/// `rooms`: bytes each card can give the blocks (its free memory less the run's reserve), `bytes[j]`: block j's matrices
/// without the experts, `routed[j]`: whether it runs them, `block`: one block's experts. `None` when no card is much
/// slower than the best (`load_split` places as before). Errors when the blocks do not fit.
pub fn place(rates: &[f64], rooms: &[u64], bytes: &[u64], routed: &[bool], block: u64) -> Result<Option<Vec<usize>>> {
    let best = rates.iter().cloned().fold(0.0, f64::max);
    if rates.len() < 2 || best <= 0.0 || rates.iter().any(|r| *r <= 0.0) {
        return Ok(None);
    }
    let fast = rates.iter().position(|r| *r == best).unwrap_or(0);
    let slow: Vec<usize> = (0..rates.len()).filter(|d| rates[*d] < 0.5 * best).collect();
    if slow.is_empty() {
        return Ok(None);
    }
    let gib = |b: u64| b as f64 / 1073741824.0;
    let n = bytes.len();
    let mut room = rooms.to_vec();
    let mut dev_of = vec![usize::MAX; n];
    let take = |room: &mut Vec<u64>, d: usize, b: u64| -> bool {
        if room[d] >= b {
            room[d] -= b;
            true
        } else {
            false
        }
    };
    // the fast card's staging buffers (two when it has the room for them and for the blocks, else one)
    let slots = if room[fast] >= 2 * block { 2 } else { 1 };
    if !take(&mut room, fast, slots * block) {
        return Err(Error(format!("the fast card has {:.2} GiB, not enough for even one staging buffer ({:.2} GiB)", gib(room[fast]), gib(block))));
    }
    for j in (0..n).filter(|j| routed[*j]) {
        if !take(&mut room, fast, bytes[j]) {
            return Err(Error(format!("block {j} (attention only: {:.2} GiB) does not fit on the fast card", gib(bytes[j]))));
        }
        dev_of[j] = fast;
    }
    // the dense blocks beside the MoE range first (fewer hops between cards), while the fast card has room
    let mut dense: Vec<usize> = (0..n).filter(|j| !routed[*j]).collect();
    let near = |j: usize| (0..n).filter(|k| routed[*k]).map(|k| k.abs_diff(j)).min().unwrap_or(0);
    dense.sort_by_key(|j| (near(*j), *j));
    for j in dense {
        if dev_of[j] == usize::MAX && room[fast] >= bytes[j] {
            room[fast] -= bytes[j];
            dev_of[j] = fast;
        }
    }
    // the rest on the slow cards, the one with most room first
    for j in 0..n {
        if dev_of[j] != usize::MAX {
            continue;
        }
        let d = *slow.iter().max_by_key(|d| room[**d]).unwrap_or(&slow[0]);
        if !take(&mut room, d, bytes[j]) {
            return Err(Error(format!("the blocks do not fit on the cards: block {j} ({:.2} GiB) has no room left on the slow card ({:.2} GiB)", gib(bytes[j]), gib(room[d]))));
        }
        dev_of[j] = d;
    }
    // what the slow cards have left: MoE blocks whole (the first ones), their experts resident
    for j in (0..n).filter(|j| routed[*j]) {
        let d = *slow.iter().max_by_key(|d| room[**d]).unwrap_or(&slow[0]);
        if room[d] >= bytes[j] + block {
            room[d] -= bytes[j] + block;
            room[fast] += bytes[j];
            dev_of[j] = d;
        }
    }
    Ok(Some(dev_of))
}

/// A card's host-side copies of its streamed blocks' experts, kept across the engine's releases of the blocks.
#[derive(Default)]
pub struct HostCache {
    blocks: BTreeMap<usize, (usize, Arc<Pinned>)>,
}

/// One card's experts.
struct MoeCard {
    dev: Arc<Device>,
    /// this card's MoE blocks, ascending
    layers: Vec<usize>,
    resident: BTreeMap<usize, Buf>,
    host: BTreeMap<usize, Arc<Pinned>>,
    slots: Vec<Buf>,
    state: Mutex<CardState>,
}

#[derive(Default)]
struct CardState {
    /// the block each staging buffer holds (or is receiving)
    held: Vec<Option<usize>>,
    /// int32 [tokens] each: the router's choices, and the tokens grouped by expert
    idx: Option<Tensor>,
    perm: Option<Tensor>,
    /// the last `mlp`'s block and its tokens' experts
    chosen: (usize, Vec<i32>),
}

/// The experts on the cards, and the forward through them.
pub struct Moe {
    pub spec: MoeSpec,
    layout: BlockLayout,
    /// per card of the denoiser (an index into `Blocks::devs`), `None` for a card without MoE blocks
    cards: Vec<Option<MoeCard>>,
    card_of: BTreeMap<usize, usize>,
    pub resident_blocks: usize,
    pub streamed_blocks: usize,
}

fn gib(b: u64) -> f64 {
    b as f64 / 1073741824.0
}

impl Moe {
    /// Places the experts of `file` over `devs`, block `L` on the card `card_of(L)` (where the dense block's attention is):
    /// each card keeps as many blocks' experts as `room[d]` bytes hold after two staging buffers, the rest waits in pinned
    /// host memory (`cache` keeps those across calls) and is copied over as the blocks run. `cap`: see `plan_residency`.
    /// The file is read with `threads` readers.
    pub fn load(devs: &[Arc<Device>], card_of: &dyn Fn(usize) -> usize, file: &ExpertsFile, room: &[u64], cap: Option<usize>, threads: usize,
                cache: &mut HostCache, log: &mut dyn FnMut(String)) -> Result<Moe> {
        let t0 = std::time::Instant::now();
        let spec = file.spec.clone();
        let layout = file.layout.clone();
        if devs.iter().any(|d| d.api.moe.is_none()) {
            return Err(Error("the kernel library has no MoE kernels (nsd_moe_route ...): rebuild it (./build.sh kernels)".into()));
        }
        let block = layout.bytes as u64;
        let mut cards: Vec<Option<MoeCard>> = (0..devs.len()).map(|_| None).collect();
        let mut by_card: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for l in spec.layers() {
            by_card.entry(card_of(l).min(devs.len() - 1)).or_default().push(l);
        }
        // what is read where: (layer, card, resident?)
        let mut jobs: Vec<(usize, usize, bool)> = Vec::new();
        let (mut resident_blocks, mut streamed_blocks) = (0, 0);
        let mut plans = BTreeMap::new();
        for (d, layers) in &by_card {
            let p = plan_residency(layers.len(), block, room.get(*d).copied().unwrap_or(0), cap).ctx(format!("experts on {}", devs[*d].name()))?;
            log(format!("moe    : {}: {} blocks' experts ({:.2} GiB each) - {} resident, {} streamed through {} staging buffer(s); {:.1} GiB of {:.1} free",
                        devs[*d].name(), layers.len(), gib(block), p.resident, layers.len() - p.resident, p.slots,
                        gib((p.resident + p.slots) as u64 * block), gib(room.get(*d).copied().unwrap_or(0))));
            resident_blocks += p.resident;
            streamed_blocks += layers.len() - p.resident;
            for (i, l) in layers.iter().enumerate() {
                jobs.push((*l, *d, i < p.resident));
            }
            plans.insert(*d, p);
        }
        // the device buffers first (their failure is cheap), then the reads
        let mut resident: BTreeMap<usize, Buf> = BTreeMap::new();
        let mut slots: BTreeMap<usize, Vec<Buf>> = BTreeMap::new();
        for (l, d, res) in &jobs {
            if *res {
                resident.insert(*l, devs[*d].alloc(layout.bytes).ctx(format!("the experts of block {l}"))?);
            }
        }
        for (d, p) in &plans {
            let v = (0..p.slots).map(|_| devs[*d].alloc(layout.bytes)).collect::<Result<Vec<_>>>().ctx("a staging buffer for the experts")?;
            slots.insert(*d, v);
        }
        // the host's room before any pinned memory is taken (blocks already held from an earlier load cost nothing more)
        let fresh = jobs.iter().filter(|(l, d, res)| !*res && !cache.blocks.get(l).is_some_and(|(cd, _)| cd == d)).count() as u64;
        check_host(fresh * block, host_room())?;
        let mut pinned: BTreeMap<usize, Arc<Pinned>> = BTreeMap::new();
        for (l, d, res) in &jobs {
            if !*res {
                match cache.blocks.get(l) {
                    Some((cd, p)) if cd == d && p.len() == layout.bytes => {
                        pinned.insert(*l, p.clone());
                    }
                    _ => {
                        pinned.insert(*l, Arc::new(devs[*d].alloc_pinned(layout.bytes).ctx(format!("pinned memory for block {l}'s experts"))?));
                    }
                }
            }
        }
        // reads: the blocks not already in the cache
        let todo: Vec<(usize, bool)> = jobs.iter().filter(|(l, d, res)| *res || !cache.blocks.get(l).is_some_and(|(cd, _)| cd == d)).map(|(l, _, r)| (*l, *r)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed: Mutex<Option<Error>> = Mutex::new(None);
        std::thread::scope(|s| {
            for _ in 0..threads.clamp(1, 8) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= todo.len() || failed.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                        return;
                    }
                    let (l, res) = todo[i];
                    let run = || -> Result<()> {
                        if res {
                            let buf = &resident[&l];
                            file.read_block(l, &mut |off, bytes| buf.write(off, bytes))
                        } else {
                            let pin = &pinned[&l];
                            // SAFETY: one thread reads each block, into its own buffer; nothing else views it yet.
                            file.read_block(l, &mut |off, bytes| {
                                unsafe { pin.region(off, bytes.len()) }.copy_from_slice(bytes);
                                Ok(())
                            })
                        }
                    };
                    if let Err(e) = run() {
                        failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
                    }
                });
            }
        });
        if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
        for (l, d, res) in &jobs {
            if !*res {
                cache.blocks.insert(*l, (*d, pinned[l].clone()));
            }
        }
        for (d, layers) in by_card {
            let p = plans[&d];
            cards[d] = Some(MoeCard {
                dev: devs[d].clone(),
                resident: layers.iter().filter_map(|l| resident.remove(l).map(|b| (*l, b))).collect(),
                host: layers.iter().filter_map(|l| pinned.get(l).map(|p| (*l, p.clone()))).collect(),
                slots: slots.remove(&d).unwrap_or_default(),
                state: Mutex::new(CardState { held: vec![None; p.slots], ..CardState::default() }),
                layers,
            });
        }
        let card_of: BTreeMap<usize, usize> = jobs.iter().map(|(l, d, _)| (*l, *d)).collect();
        log(format!("moe    : {} blocks ({}..{}), shared {} + 1 of {} x {} neurons a token, read in {:.1} s", spec.layers().count(), spec.first, spec.last,
                    spec.shared_w, spec.experts, spec.private_w, t0.elapsed().as_secs_f64()));
        Ok(Moe { spec, layout, cards, card_of, resident_blocks, streamed_blocks })
    }

    /// Whether block `layer` runs the experts instead of the dense FFN.
    pub fn covers(&self, layer: usize) -> bool {
        self.card_of.contains_key(&layer)
    }

    /// The experts the tokens of block `layer`'s last pass took, when it was this card's last MoE block (a long
    /// sequence's: the last chunk's)
    pub fn chosen(&self, layer: usize) -> Option<Vec<i32>> {
        let c = self.cards.get(*self.card_of.get(&layer)?)?.as_ref()?;
        let st = c.state.lock().unwrap_or_else(|e| e.into_inner());
        (st.chosen.0 == layer).then(|| st.chosen.1.clone())
    }

    /// Called as block `layer` starts (any block, MoE or not): queues the copies of the next streamed blocks' experts
    /// into the staging buffers that hold nothing wanted, so they land while the blocks before them run - what starts a
    /// step (the buffers still hold the last step's final blocks), and what a one-buffer card relies on. The device is
    /// waited for before a buffer is overwritten (the kernels of the block that used it may still be running).
    pub fn begin(&self, layer: usize, card: usize) -> Result<()> {
        let Some(Some(c)) = self.cards.get(card) else { return Ok(()) };
        if c.slots.is_empty() {
            return Ok(());
        }
        let want: Vec<usize> = c.layers.iter().copied().filter(|l| *l >= layer && c.host.contains_key(l)).take(c.slots.len()).collect();
        let mut st = c.state.lock().unwrap_or_else(|e| e.into_inner());
        self.stage(c, &mut st, &want, true)
    }

    /// Makes sure every block of `want` is in (or on its way to) a staging buffer, replacing buffers whose block is not
    /// wanted. `wait`: the device may still be reading the buffers (else the caller has just waited for it).
    fn stage(&self, c: &MoeCard, st: &mut CardState, want: &[usize], wait: bool) -> Result<()> {
        let mut waited = !wait;
        for l in want {
            if st.held.contains(&Some(*l)) {
                continue;
            }
            let Some(i) = (0..st.held.len()).find(|i| st.held[*i].is_none_or(|h| !want.contains(&h))) else { continue };
            if st.held[i].is_some() && !waited {
                c.dev.wait().ctx("waiting for the last block before its staging buffer is reused")?;
                waited = true;
            }
            c.slots[i].upload(0, &c.host[l], 0, self.layout.bytes).ctx(format!("copying block {l}'s experts"))?;
            st.held[i] = Some(*l);
        }
        Ok(())
    }

    /// The device pointer of block `layer`'s experts, once they are on the card (waits for the copy).
    fn bytes_of(&self, c: &MoeCard, layer: usize) -> Result<*const u8> {
        if let Some(b) = c.resident.get(&layer) {
            return Ok(b.ptr().cast_const().cast());
        }
        let host = c.host.get(&layer).ok_or_else(|| Error(format!("block {layer} has no experts on this card")))?;
        let mut st = c.state.lock().unwrap_or_else(|e| e.into_inner());
        let i = match st.held.iter().position(|h| *h == Some(layer)) {
            Some(i) => i,
            None => {
                // not begun (a first call, or a block run out of order): copy it now, after the device has finished with the buffers
                c.dev.wait()?;
                let i = (0..st.held.len()).find(|i| st.held[*i] != Some(layer)).ok_or("no staging buffer for the experts")?;
                c.slots[i].upload(0, host, 0, self.layout.bytes).ctx(format!("copying block {layer}'s experts"))?;
                st.held[i] = Some(layer);
                i
            }
        };
        c.dev.upload_wait().ctx(format!("waiting for block {layer}'s experts"))?;
        Ok(c.slots[i].ptr().cast_const().cast())
    }

    /// `out = shared(h) + experts[route(h)](h)` for `h` [tokens, hidden] on block `layer`'s card. Uses the block scratch's
    /// buffers that are idle in the MLP half: `att` holds the tokens grouped by expert, `fc1` and `act` the experts' middle,
    /// `fc1`'s unused end their results. (A long sequence comes a chunk at a time: the choice is each token's own.)
    pub fn mlp(&self, layer: usize, card: usize, h: &Tensor, out: &Tensor, s: &Scratch) -> Result<()> {
        let c = self.cards.get(card).and_then(Option::as_ref).filter(|c| c.layers.contains(&layer)).ok_or_else(|| Error(format!("block {layer}'s experts are not on card {card}")))?;
        let (hidden, e_n) = (self.spec.hidden, self.spec.experts);
        let dev = &c.dev;
        let api = dev.api.moe.ok_or("the kernel library has no MoE kernels")?;
        let m = h.elements() / hidden;
        let dt = h.dtype;
        let code = dt.kernel_code()?;
        let es = dt.size();
        if h.elements() != m * hidden || out.elements() != m * hidden || out.dtype != dt || s.att.elements() < m * hidden
            || s.att.dtype != dt || s.fc1.dtype != dt || s.act.dtype != dt
            || s.fc1.elements() < m * (2 * self.spec.shared_w.max(self.spec.private_w) + hidden) || s.act.elements() < m * self.spec.shared_w.max(self.spec.private_w)
        {
            return Err(Error(format!("moe: h {:?}, out {:?} and the scratch (att {:?}, fc1 {:?}, act {:?}) do not fit {m} tokens of {hidden}", h.shape, out.shape, s.att.shape, s.fc1.shape, s.act.shape)));
        }
        // 1. the router, and what it chose (read back: the grouping is made on the host - which also waits for everything
        //    queued, the previous block's experts included, so the staging buffers are free for the next copies)
        let (idx, perm) = {
            let mut st = c.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.idx.as_ref().is_none_or(|t| t.elements() < m) {
                st.idx = Some(Tensor::new(dev, DType::I32, &[m])?);
                st.perm = Some(Tensor::new(dev, DType::I32, &[m])?);
            }
            (st.idx.as_ref().map(|t| t.buf.ptr()).ok_or("no router buffer")?, st.perm.as_ref().map(|t| t.buf.ptr()).ok_or("no permutation buffer")?)
        };
        // the router is in the block's bytes: they must be on the card before the choice
        let base = self.bytes_of(c, layer)?;
        let at = |off: usize| -> *const u8 { unsafe { base.add(off) } };
        // SAFETY (all the pointer arithmetic and calls below): `base` is this block's bytes on this card, laid out as
        // `BlockLayout` says and as long as `bytes`; the activations are device tensors of this card with the sizes
        // checked above; the offsets stay inside them.
        let rc = unsafe { (api.route)(dev.ctx, h.buf.ptr(), code, m as i64, hidden as i64, at(self.layout.router).cast(), e_n as i64, idx.cast()) };
        dev.check(rc)?;
        let mut chosen = vec![0u8; m * 4];
        let rd = unsafe { (dev.api.read)(dev.ctx, chosen.as_mut_ptr().cast(), idx.cast_const(), chosen.len() as u64) };
        dev.check(rd)?;
        let chosen: Vec<i32> = chosen.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let plan = RoutePlan::new(&chosen, e_n)?;
        c.state.lock().unwrap_or_else(|e| e.into_inner()).chosen = (layer, chosen);
        let pb: Vec<u8> = plan.perm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wr = unsafe { (dev.api.write)(dev.ctx, perm, pb.as_ptr().cast(), pb.len() as u64) };
        dev.check(wr)?;
        // the device is idle behind us (the read waited for everything queued): the next streamed blocks' experts can go
        // into the buffers this block is not in, and land while this block's experts run and the next block's attention
        if !c.slots.is_empty() && c.host.contains_key(&layer) {
            let mut want = vec![layer];
            want.extend(c.layers.iter().copied().filter(|l| *l > layer && c.host.contains_key(l)).take(c.slots.len() - 1));
            let mut st = c.state.lock().unwrap_or_else(|e| e.into_inner());
            self.stage(c, &mut st, &want, false)?;
        }
        // 2. the shared expert on every token, into `out`
        self.expert(dev, code, hidden, &self.layout.parts[0], at, (h.buf.ptr().cast_const(), m), s, out.buf.ptr())?;
        // 3. the tokens grouped by expert, each expert on its group, the results added back where the tokens were
        let grouped = s.att.buf.ptr();
        // (behind the experts' middle in `fc1`, which is wider than it needs: a long sequence's `fc1` and `act` are the qkv
        // buffer again)
        let results = s.fc1.view(m * 2 * self.spec.shared_w.max(self.spec.private_w), &[m, hidden])?.buf.ptr();
        let rc = unsafe { (api.gather_rows)(dev.ctx, h.buf.ptr().cast_const(), code, perm.cast_const().cast(), m as i64, hidden as i64, grouped) };
        dev.check(rc)?;
        for e in 0..e_n {
            let (first, n) = plan.range(e);
            if n == 0 {
                continue;
            }
            let row = |p: *mut std::ffi::c_void| unsafe { p.cast::<u8>().add(first * hidden * es).cast::<std::ffi::c_void>() };
            self.expert(dev, code, hidden, &self.layout.parts[1 + e], at, (row(grouped).cast_const(), n), s, row(results))?;
        }
        let rc = unsafe { (api.scatter_add_rows)(dev.ctx, out.buf.ptr(), code, results.cast_const(), code, perm.cast_const().cast(), m as i64, hidden as i64) };
        dev.check(rc)
    }

    /// One expert on `rows` rows at `x`: `y = fc2(swiglu(fc1(x)))` into `y`, the middle in the scratch's `fc1` and `act`.
    #[allow(clippy::too_many_arguments)]
    fn expert(&self, dev: &Arc<Device>, code: i32, hidden: usize, p: &PartLayout, at: impl Fn(usize) -> *const u8, x: (*const std::ffi::c_void, usize),
              s: &Scratch, y: *mut std::ffi::c_void) -> Result<()> {
        let (x, n) = x;
        let w = p.width;
        // SAFETY: as in `mlp`: this expert's weights and scales are inside the block's bytes, the activations inside the
        // scratch, with the sizes `mlp` checked (n rows of at most the widest expert).
        unsafe {
            let product = |x, out, k: usize, outs: usize, weight: usize, scale: usize| -> Result<()> {
                let c = Int8Call { x, out, code, m: n, k, n: outs, weight: at(weight).cast(), scale: at(scale).cast(), group: GROUP };
                if code != DType::F32.kernel_code()? && int8_silo(dev, &c)? {
                    return Ok(());
                }
                dev.check((dev.api.int8_linear)(dev.ctx, c.x, code, n as i64, k as i64, c.weight, outs as i64, c.scale, std::ptr::null(), c.out, code, GROUP as i32, 0))
            };
            product(x, s.fc1.buf.ptr(), hidden, 2 * w, p.fc1_w, p.fc1_s)?;
            dev.check((dev.api.swiglu)(dev.ctx, s.fc1.buf.ptr().cast_const(), code, n as i64, w as i64, s.act.buf.ptr(), code))?;
            product(s.act.buf.ptr().cast_const(), y, w, hidden, p.fc2_w, p.fc2_s)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    const HIDDEN: usize = 256;
    const FFN: usize = 1024;
    const SHARED: usize = 256;
    const PRIVATE: usize = 512;
    const EXPERTS: usize = 4;

    fn normal(rng: &mut Rng, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| rng.normal() * s).collect()
    }

    /// `k` distinct neurons of `0..n`, ascending
    fn subset(rng: &mut Rng, n: usize, k: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + (rng.next_u64() as usize) % (n - i);
            all.swap(i, j);
        }
        let mut v = all[..k].to_vec();
        v.sort_unstable();
        v
    }

    struct Fixture {
        fc1: Vec<f32>,
        fc2: Vec<f32>,
        shared_ids: Vec<usize>,
        private_ids: Vec<Vec<usize>>,
        router: Vec<f32>,
    }

    fn fixture(seed: u64) -> Fixture {
        let mut rng = Rng::new(seed);
        Fixture {
            fc1: normal(&mut rng, 2 * FFN * HIDDEN, 0.06),
            fc2: normal(&mut rng, HIDDEN * FFN, 0.06),
            shared_ids: subset(&mut rng, FFN, SHARED),
            private_ids: (0..EXPERTS).map(|_| subset(&mut rng, FFN, PRIVATE)).collect(),
            router: normal(&mut rng, EXPERTS * HIDDEN, 0.3),
        }
    }

    impl Fixture {
        fn expert(&self, ids: &[usize]) -> HostExpert {
            let (fc1, fc2) = gather_expert(&self.fc1, &self.fc2, HIDDEN, FFN, ids);
            HostExpert { width: ids.len(), fc1, fc2 }
        }
        fn experts(&self) -> (HostExpert, Vec<HostExpert>) {
            (self.expert(&self.shared_ids), self.private_ids.iter().map(|i| self.expert(i)).collect())
        }
    }

    /// The definition, with no experts in it: token t goes through the dense FFN restricted to the neurons of the shared
    /// set and of the set its router picks (`shared_moe.py`: the shared output plus the chosen expert's).
    fn masked_dense(f: &Fixture, x: &[f32]) -> Vec<f32> {
        let m = x.len() / HIDDEN;
        let mut out = vec![0f32; m * HIDDEN];
        for t in 0..m {
            let row = &x[t * HIDDEN..(t + 1) * HIDDEN];
            // normalize(x) @ router.T, argmax - the reference's own router step
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            let logits: Vec<f32> = (0..EXPERTS).map(|e| row.iter().zip(&f.router[e * HIDDEN..(e + 1) * HIDDEN]).map(|(a, b)| a / norm * b).sum()).collect();
            let chosen = (0..EXPERTS).fold(0, |b, e| if logits[e] > logits[b] { e } else { b });
            for ids in [&f.shared_ids, &f.private_ids[chosen]] {
                for &i in ids.iter() {
                    let g: f32 = row.iter().zip(&f.fc1[i * HIDDEN..(i + 1) * HIDDEN]).map(|(a, b)| a * b).sum();
                    let u: f32 = row.iter().zip(&f.fc1[(FFN + i) * HIDDEN..(FFN + i + 1) * HIDDEN]).map(|(a, b)| a * b).sum();
                    let a = silu(g) * u;
                    for (c, o) in out[t * HIDDEN..(t + 1) * HIDDEN].iter_mut().enumerate() {
                        *o += a * f.fc2[c * FFN + i];
                    }
                }
            }
        }
        out
    }

    fn tokens(seed: u64, m: usize) -> Vec<f32> {
        normal(&mut Rng::new(seed), m * HIDDEN, 1.0)
    }

    #[test]
    fn the_grouped_forward_is_the_dense_ffn_restricted_to_the_chosen_neurons() {
        let f = fixture(1);
        let (shared, experts) = f.experts();
        let x = tokens(2, 37);
        let want = masked_dense(&f, &x);
        let got = host_forward(&x, HIDDEN, &f.router, &shared, &experts, false).unwrap();
        let (rel, cos) = reference::compare(&got, &want);
        assert!(rel < 1e-4 && cos > 0.99999, "rel {rel} cos {cos}");
        // every expert was used by some token (else the grouping went untested)
        let plan = RoutePlan::new(&route_host(&x, HIDDEN, &f.router), EXPERTS).unwrap();
        assert!((0..EXPERTS).all(|e| plan.range(e).1 > 0), "{:?}", plan.offsets);
    }

    #[test]
    fn the_int8_forward_stays_within_quantization_of_the_dense_restriction() {
        let f = fixture(3);
        let (shared, experts) = f.experts();
        let x = tokens(4, 24);
        let want = masked_dense(&f, &x);
        let got = host_forward(&x, HIDDEN, &f.router, &shared, &experts, true).unwrap();
        let (rel, cos) = reference::compare(&got, &want);
        assert!(rel < 0.06 && cos > 0.998, "rel {rel} cos {cos}");
    }

    #[test]
    fn quantizing_and_back_is_close_and_the_int8_product_reads_the_same_matrix() {
        let mut rng = Rng::new(5);
        let (n, k) = (8usize, 512usize);
        let w = normal(&mut rng, n * k, 0.05);
        let (q, s) = quantize_rows(&w, n, k);
        assert!(q.iter().any(|v| v.unsigned_abs() >= 100));
        let back = dequantize_rows(&q, &s, n, k);
        let (rel, _) = reference::compare(&back, &w);
        assert!(rel < 0.01, "round trip rel {rel}");
        // the product through the stored form (activations rotated by the kernel) against the exact one
        let x = normal(&mut rng, 3 * k, 1.0);
        let got = reference::int8_linear(&x, 3, &reference::Layer { w: &q, n, k, wscale: &s, bias: None, group: Some(GROUP) });
        let (rel, cos) = reference::compare(&got, &matmul_nt(&x, 3, &w, n, k));
        assert!(rel < 0.03 && cos > 0.999, "rel {rel} cos {cos}");
    }

    #[test]
    fn gathering_takes_gate_rows_up_rows_and_fc2_columns_of_the_neurons() {
        // fc1 rows are numbered by their own index, fc2 columns likewise
        let (hidden, ffn) = (2usize, 5usize);
        let fc1: Vec<f32> = (0..2 * ffn).flat_map(|r| [r as f32, r as f32 + 0.5]).collect();
        let fc2: Vec<f32> = (0..hidden).flat_map(|r| (0..ffn).map(move |c| (r * 10 + c) as f32)).collect();
        let (g1, g2) = gather_expert(&fc1, &fc2, hidden, ffn, &[1, 3]);
        assert_eq!(g1, vec![1.0, 1.5, 3.0, 3.5, 6.0, 6.5, 8.0, 8.5]);
        assert_eq!(g2, vec![1.0, 3.0, 11.0, 13.0]);
    }

    #[test]
    fn the_route_plan_groups_tokens_by_expert_keeping_their_order() {
        let p = RoutePlan::new(&[2, 0, 2, 1, 0, 2], 3).unwrap();
        assert_eq!(p.perm, vec![1, 4, 3, 0, 2, 5]);
        assert_eq!(p.offsets, vec![0, 2, 3, 6]);
        assert_eq!(p.range(2), (3, 3));
        assert!(RoutePlan::new(&[0, 3], 3).is_err());
        assert!(RoutePlan::new(&[-1], 3).is_err());
        assert_eq!(RoutePlan::new(&[], 3).unwrap().perm, Vec::<i32>::new());
    }

    #[test]
    fn the_router_picks_the_same_expert_with_or_without_normalizing_and_the_first_of_a_tie() {
        let f = fixture(6);
        let x = tokens(7, 200);
        let chosen = route_host(&x, HIDDEN, &f.router);
        for (t, c) in chosen.iter().enumerate() {
            let row = &x[t * HIDDEN..(t + 1) * HIDDEN];
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            let l: Vec<f32> = (0..EXPERTS).map(|e| row.iter().zip(&f.router[e * HIDDEN..(e + 1) * HIDDEN]).map(|(a, b)| a / norm * b).sum()).collect();
            let best = (0..EXPERTS).fold(0, |b, e| if l[e] > l[b] { e } else { b });
            assert_eq!(*c as usize, best, "token {t}");
        }
        // equal logits: the lowest number
        assert_eq!(route_host(&[1.0, 1.0], 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0]), vec![0]);
    }

    #[test]
    fn a_block_layout_is_aligned_disjoint_and_the_size_of_the_real_files() {
        let l = BlockLayout::new(5376, 3072, 6144, 8);
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for p in &l.parts {
            spans.extend([(p.fc1_w, 2 * p.width * 5376), (p.fc1_s, 2 * p.width * 4), (p.fc2_w, 5376 * p.width), (p.fc2_s, 5376 * 4)]);
        }
        spans.push((l.router, 8 * 5376 * 4));
        for (a, n) in &spans {
            assert_eq!(a % ALIGN, 0);
            assert!(a + n <= l.bytes);
        }
        spans.sort();
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0));
        // a block of the published files: 16,861,190,240 bytes over 20 blocks, less a header and a quantization record
        // on each of 18 matrices: the data is 843,0xx,xxx bytes a block
        let file_block = 16_861_190_240u64 / 20;
        assert!((l.bytes as u64).abs_diff(file_block) < 1 << 20, "{} against {file_block}", l.bytes);
        assert_eq!(l.parts.len(), 9);
    }

    #[test]
    fn residency_fills_the_card_after_the_staging_buffers() {
        let b = 100u64;
        // everything fits: nothing streamed, no buffers
        assert_eq!(plan_residency(20, b, 2000, None).unwrap(), Residency { resident: 20, slots: 0 });
        assert_eq!(plan_residency(20, b, 5000, None).unwrap(), Residency { resident: 20, slots: 0 });
        // 7 blocks of room, 20 layers: two buffers and five resident
        assert_eq!(plan_residency(20, b, 750, None).unwrap(), Residency { resident: 5, slots: 2 });
        // room for two: both buffers, nothing resident
        assert_eq!(plan_residency(20, b, 250, None).unwrap(), Residency { resident: 0, slots: 2 });
        // room for one: a single buffer (no overlap)
        assert_eq!(plan_residency(20, b, 150, None).unwrap(), Residency { resident: 0, slots: 1 });
        assert!(plan_residency(20, b, 99, None).is_err());
        // a cap streams more than it must; zero streams every block
        assert_eq!(plan_residency(20, b, 5000, Some(3)).unwrap(), Residency { resident: 3, slots: 2 });
        assert_eq!(plan_residency(20, b, 5000, Some(0)).unwrap(), Residency { resident: 0, slots: 2 });
        assert_eq!(plan_residency(0, b, 0, None).unwrap(), Residency { resident: 0, slots: 0 });
        // at least one block is streamed when the rest do not fit, however the room divides
        let r = plan_residency(3, b, 300, Some(3)).unwrap();
        assert_eq!(r, Residency { resident: 3, slots: 0 });
        let r = plan_residency(3, b, 250, None).unwrap();
        assert_eq!(r, Residency { resident: 0, slots: 2 });
    }

    // ---- an experts file, as the published ones are laid out ----

    fn blob() -> Vec<u8> {
        br#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#.to_vec()
    }

    /// The tensors of `layers` blocks of experts in the published files' order and names.
    fn file_tensors(f: &Fixture, layers: std::ops::RangeInclusive<usize>, tweak: &dyn Fn(&mut Vec<OutTensor>)) -> Vec<OutTensor> {
        let mut v = Vec::new();
        let f32b = |x: &[f32]| x.iter().flat_map(|a| a.to_le_bytes()).collect::<Vec<u8>>();
        for layer in layers {
            let sets = std::iter::once(&f.shared_ids).chain(f.private_ids.iter());
            for (p, ids) in sets.enumerate() {
                let e = f.expert(ids);
                let w = e.width;
                let base = part_name(layer, p);
                let (q1, s1) = quantize_rows(&e.fc1, 2 * w, HIDDEN);
                let (q2, s2) = quantize_rows(&e.fc2, HIDDEN, w);
                for (l, q, s, rows, cols) in [("fc1", q1, s1, 2 * w, HIDDEN), ("fc2", q2, s2, HIDDEN, w)] {
                    v.push(OutTensor { name: format!("{base}.{l}.weight"), dtype: DType::I8, shape: vec![rows, cols], bytes: q.iter().map(|b| *b as u8).collect() });
                    v.push(OutTensor { name: format!("{base}.{l}.weight_scale"), dtype: DType::F32, shape: vec![rows, 1], bytes: f32b(&s) });
                    v.push(OutTensor { name: format!("{base}.{l}.comfy_quant"), dtype: DType::U8, shape: vec![blob().len()], bytes: blob() });
                }
            }
            v.push(OutTensor { name: format!("blocks.{layer}.mlp.router.weight"), dtype: DType::F32, shape: vec![EXPERTS, HIDDEN], bytes: f32b(&f.router) });
        }
        tweak(&mut v);
        v
    }

    /// blocks 3..=4 of `fixture(8)`'s experts as a file's tensors: made once (the rotation is slow unoptimized)
    fn cached() -> Vec<OutTensor> {
        static BASE: std::sync::OnceLock<Vec<OutTensor>> = std::sync::OnceLock::new();
        BASE.get_or_init(|| file_tensors(&fixture(8), 3..=4, &|_| {})).clone()
    }

    fn meta(base: Option<&str>) -> BTreeMap<String, String> {
        let mut m: BTreeMap<String, String> = [("h3_moe", KIND), ("layers", "3-4"), ("hidden", "256"), ("shared_width", "256"), ("private_width", "512"), ("num_experts", "4"),
                                                ("convrot_groupsize", "256")].iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        if let Some(b) = base {
            m.insert("base_file".into(), b.into());
        }
        m
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("h3moe-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&d);
        d
    }

    #[test]
    fn an_experts_file_opens_and_its_blocks_read_into_the_layout() {
        let f = fixture(8);
        let path = tmp("ok.safetensors");
        write_safetensors(&path, &cached(), &meta(Some("base.safetensors"))).unwrap();
        let ef = ExpertsFile::open(&path).unwrap();
        assert_eq!(ef.spec, MoeSpec { first: 3, last: 4, hidden: HIDDEN, shared_w: SHARED, private_w: PRIVATE, experts: EXPERTS, base_file: Some("base.safetensors".into()) });
        assert_eq!(ef.spec.active(), SHARED + PRIVATE);
        // block 4, read as the device would get it, then used from the layout's offsets
        let mut buf = vec![0u8; ef.layout.bytes];
        ef.read_block(4, &mut |off, b| {
            buf[off..off + b.len()].copy_from_slice(b);
            Ok(())
        })
        .unwrap();
        let (shared, experts) = f.experts();
        let part = |p: usize, w: usize, hidden: usize| {
            let pl = ef.layout.parts[p];
            let q: Vec<i8> = buf[pl.fc1_w..pl.fc1_w + 2 * w * hidden].iter().map(|b| *b as i8).collect();
            let s: Vec<f32> = buf[pl.fc1_s..pl.fc1_s + 2 * w * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            dequantize_rows(&q, &s, 2 * w, hidden)
        };
        let (rel, _) = reference::compare(&part(0, SHARED, HIDDEN), &shared.fc1);
        assert!(rel < 0.01, "shared fc1 {rel}");
        let (rel, _) = reference::compare(&part(3, PRIVATE, HIDDEN), &experts[2].fc1);
        assert!(rel < 0.01, "expert 2 fc1 {rel}");
        let router: Vec<f32> = buf[ef.layout.router..ef.layout.router + EXPERTS * HIDDEN * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        assert_eq!(router, f.router);
        assert!(ef.read_block(5, &mut |_, _| Ok(())).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn an_experts_file_that_is_not_what_it_should_be_is_refused() {
        let open = |name: &str, tweak: &dyn Fn(&mut Vec<OutTensor>), m: BTreeMap<String, String>| {
            let path = tmp(name);
            let mut v = cached();
            tweak(&mut v);
            write_safetensors(&path, &v, &m).unwrap();
            let r = ExpertsFile::open(&path);
            let _ = std::fs::remove_file(&path);
            r.err().map(|e| e.0)
        };
        assert!(open("a", &|_| {}, meta(None)).is_none());
        // another kind of MoE
        let mut m = meta(None);
        m.insert("h3_moe".into(), "other".into());
        assert!(open("b", &|_| {}, m).unwrap().contains("kind"));
        // metadata that disagrees with the tensors
        let mut m = meta(None);
        m.insert("private_width".into(), "1024".into());
        assert!(open("c", &|_| {}, m).unwrap().contains("private_width"));
        // a tensor missing
        let e = open("d", &|v| v.retain(|t| t.name != "blocks.4.mlp.experts.1.fc2.weight_scale"), meta(None)).unwrap();
        assert!(e.contains("experts.1.fc2.weight_scale"), "{e}");
        // not ConvRot
        let e = open("e", &|v| {
            for t in v.iter_mut().filter(|t| t.name == "blocks.3.mlp.shared.fc1.comfy_quant") {
                t.bytes = br#"{"format": "int8_tensorwise", "convrot": false, "convrot_groupsize": 256}"#.to_vec();
                t.shape = vec![t.bytes.len()];
            }
        }, meta(None))
        .unwrap();
        assert!(e.contains("ConvRot") || e.contains("convrot"), "{e}");
        // a weight of the wrong shape
        let e = open("f", &|v| {
            for t in v.iter_mut().filter(|t| t.name == "blocks.3.mlp.experts.0.fc1.weight") {
                t.shape = vec![PRIVATE * 2 - 1, HIDDEN];
                t.bytes.truncate((PRIVATE * 2 - 1) * HIDDEN);
            }
        }, meta(None))
        .unwrap();
        assert!(e.contains("experts.0.fc1.weight"), "{e}");
        // a hole in the run of blocks
        let e = open("g", &|v| v.retain(|t| !t.name.starts_with("blocks.4.") && t.name != "blocks.3.mlp.router.weight"), meta(None)).unwrap();
        assert!(e.contains("router") || e.contains("run"), "{e}");
        // a dense model's file
        let path = tmp("h");
        write_safetensors(&path, &[OutTensor { name: "blocks.3.mlp.fc1.weight".into(), dtype: DType::I8, shape: vec![2, 2], bytes: vec![0; 4] }], &BTreeMap::new()).unwrap();
        assert!(ExpertsFile::open(&path).err().unwrap().0.contains("not an experts file"));
        let _ = std::fs::remove_file(&path);
    }

    fn cfg(hidden: usize, ffn: usize, blocks: usize) -> Config {
        Config { hidden, heads: 2, head_dim: hidden / 2, ffn, rot_dim: 8, modalities: 3, t_dim: 4, norm_eps: 1e-5, qk_eps: 1e-5, blocks, moe: None }
    }

    #[test]
    fn the_experts_are_checked_against_the_base_they_were_cut_from() {
        let path = tmp("base.safetensors");
        write_safetensors(&path, &cached(), &meta(Some("Finetune_int8.safetensors"))).unwrap();
        let ef = ExpertsFile::open(&path).unwrap();
        let ok = Path::new("/models/diffusion_models/finetune_int8.safetensors");
        assert!(ef.check_base(&cfg(HIDDEN, FFN, 6), ok, false).unwrap().is_empty());
        // another file name: refused, or noted when forced
        let other = Path::new("/models/other_int8.safetensors");
        let e = ef.check_base(&cfg(HIDDEN, FFN, 6), other, false).unwrap_err().0;
        assert!(e.contains("Finetune_int8") && e.contains("moe-force"), "{e}");
        assert!(ef.check_base(&cfg(HIDDEN, FFN, 6), other, true).unwrap()[0].contains("forced"));
        // another model: the width, too few blocks, a narrower FFN than the experts take from
        assert!(ef.check_base(&cfg(HIDDEN * 2, FFN, 6), ok, false).is_err());
        assert!(ef.check_base(&cfg(HIDDEN, FFN, 4), ok, false).is_err());
        assert!(ef.check_base(&cfg(HIDDEN, 256, 6), ok, false).is_err());
        // a file that names no base can not be checked: a note
        write_safetensors(&path, &cached(), &meta(None)).unwrap();
        let ef = ExpertsFile::open(&path).unwrap();
        assert!(ef.check_base(&cfg(HIDDEN, FFN, 6), other, false).unwrap()[0].contains("no base"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_host_check_leaves_the_floor_and_says_what_to_do() {
        const G: u64 = 1 << 30;
        assert!(check_host(16 * G, Some(25 * G)).is_ok());
        let e = check_host(16 * G, Some(23 * G)).unwrap_err().0;
        assert!(e.contains("16.0 GiB") && e.contains("23.0 GiB") && e.contains("moe-resident"), "{e}");
        assert!(check_host(0, Some(0)).is_ok(), "nothing streamed needs no host memory");
        assert!(check_host(16 * G, None).is_ok(), "an unreadable host is not a refusal");
        // this machine's own figure reads
        assert!(host_room().is_some_and(|r| r > 0));
    }

    #[test]
    fn blocks_that_run_experts_go_to_the_card_with_the_fast_link() {
        const G: u64 = 1 << 30;
        let g = |x: f64| (x * G as f64) as u64;
        // 50 blocks: attention 0.14 GiB, dense FFN 0.215 more; 20 of them (15..34) run experts of 0.785 GiB
        let routed: Vec<bool> = (0..50).map(|j| (15..=34).contains(&j)).collect();
        let bytes: Vec<u64> = routed.iter().map(|r| g(if *r { 0.144 } else { 0.359 })).collect();
        let block = g(0.785);
        // the box: a 5070 on x16 and a 3060 on x1; rooms after the reserve
        let dev_of = place(&[28.9, 1.6], &[g(8.7), g(8.9)], &bytes, &routed, block).unwrap().unwrap();
        let on = |d: usize| (0..50).filter(|j| dev_of[*j] == d).collect::<Vec<_>>();
        let slow_moe = on(1).iter().filter(|j| routed[**j]).count();
        let fast_moe = on(0).iter().filter(|j| routed[**j]).count();
        assert_eq!(slow_moe + fast_moe, 20);
        assert!(fast_moe >= 17 && slow_moe >= 1, "fast {fast_moe} slow {slow_moe}");
        // every card's blocks fit its room (the slow card's MoE blocks with their experts, the fast card's with two buffers)
        let used = |d: usize| on(d).iter().map(|j| bytes[*j] + if routed[*j] && d == 1 { block } else { 0 }).sum::<u64>() + if d == 0 { 2 * block } else { 0 };
        assert!(used(0) <= g(8.7) && used(1) <= g(8.9), "{} {}", used(0) as f64 / G as f64, used(1) as f64 / G as f64);
        // links alike: the usual split
        assert!(place(&[28.9, 25.0], &[g(8.7), g(8.9)], &bytes, &routed, block).unwrap().is_none());
        assert!(place(&[28.9], &[g(8.7)], &bytes, &routed, block).unwrap().is_none());
        // nothing fits
        assert!(place(&[28.9, 1.6], &[g(2.0), g(2.0)], &bytes, &routed, block).is_err());
    }

    // ---- on the GPU (skipped where there is none or no kernel library) ----

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| crate::dtype::f32_to_bf16(*x).to_le_bytes()).collect()
    }
    fn bf16_round(v: &[f32]) -> Vec<f32> {
        v.iter().map(|x| crate::dtype::bf16_to_f32(crate::dtype::f32_to_bf16(*x))).collect()
    }

    #[test]
    fn the_kernels_and_the_device_forward_match_the_host() {
        use crate::device::Device;
        if Device::list().map_or(true, |g| g.is_empty()) {
            eprintln!("no GPU (or no kernel library): skipped");
            return;
        }
        let dev = Device::open_index(0).unwrap();
        let api = dev.api.moe.expect("the kernel library has no nsd_moe_* kernels: rebuild it");
        let f = fixture(8);
        let m = 50usize;
        let x = bf16_round(&tokens(11, m));
        let h = Tensor::from_bytes(&dev, DType::BF16, &[m, HIDDEN], &bf16_bytes(&x)).unwrap();

        // route: the first largest logit, as the host says (one near-tie may fall the other way: float sums in another order)
        let router = Tensor::from_bytes(&dev, DType::F32, &[EXPERTS, HIDDEN], &f.router.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let idx = Tensor::new(&dev, DType::I32, &[m]).unwrap();
        let rc = unsafe { (api.route)(dev.ctx, h.buf.ptr(), crate::sys::BF16, m as i64, HIDDEN as i64, router.buf.ptr().cast_const().cast(), EXPERTS as i64, idx.buf.ptr().cast()) };
        dev.check(rc).unwrap();
        let got: Vec<i32> = idx.to_bytes().unwrap().chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let want = route_host(&x, HIDDEN, &f.router);
        assert!(got.iter().zip(&want).filter(|(a, b)| a != b).count() <= 1, "route: {got:?} against {want:?}");

        // gather and scatter-add through a permutation
        let mut rng = Rng::new(12);
        let mut perm: Vec<i32> = (0..m as i32).collect();
        for i in (1..m).rev() {
            perm.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let pt = Tensor::from_bytes(&dev, DType::I32, &[m], &perm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let g = Tensor::new(&dev, DType::BF16, &[m, HIDDEN]).unwrap();
        let rc = unsafe { (api.gather_rows)(dev.ctx, h.buf.ptr().cast_const(), crate::sys::BF16, pt.buf.ptr().cast_const().cast(), m as i64, HIDDEN as i64, g.buf.ptr()) };
        dev.check(rc).unwrap();
        let want: Vec<f32> = perm.iter().flat_map(|p| x[*p as usize * HIDDEN..(*p as usize + 1) * HIDDEN].iter().copied()).collect();
        assert_eq!(g.to_f32().unwrap(), want, "gather");
        let base = bf16_round(&tokens(13, m));
        let dst = Tensor::from_bytes(&dev, DType::BF16, &[m, HIDDEN], &bf16_bytes(&base)).unwrap();
        let rc = unsafe { (api.scatter_add_rows)(dev.ctx, dst.buf.ptr(), crate::sys::BF16, g.buf.ptr().cast_const(), crate::sys::BF16, pt.buf.ptr().cast_const().cast(), m as i64, HIDDEN as i64) };
        dev.check(rc).unwrap();
        let mut want = base.clone();
        for (i, p) in perm.iter().enumerate() {
            for c in 0..HIDDEN {
                let o = *p as usize * HIDDEN + c;
                want[o] = crate::dtype::bf16_to_f32(crate::dtype::f32_to_bf16(base[o] + want_src(&x, &perm, i, c)));
            }
        }
        assert_eq!(dst.to_f32().unwrap(), want, "scatter_add");

        // the whole forward of blocks 3 and 4 from a file, resident and then streamed, against the host's int8 forward
        let path = tmp("gpu.safetensors");
        write_safetensors(&path, &cached(), &meta(None)).unwrap();
        let file = ExpertsFile::open(&path).unwrap();
        let (shared, experts) = f.experts();
        let want = host_forward(&x, HIDDEN, &f.router, &shared, &experts, true).unwrap();
        let block = file.layout.bytes as u64;
        let c = cfg(HIDDEN, FFN, 6);
        let scratch = Scratch::new(&dev, &c, m, DType::BF16).unwrap();
        for (what, room, cap) in [("resident", 10 * block, None), ("streamed", 3 * block, Some(0))] {
            let mut cache = HostCache::default();
            let moe = Moe::load(&[dev.clone()], &|_| 0, &file, &[room], cap, 2, &mut cache, &mut |l| eprintln!("{l}")).unwrap();
            assert_eq!(moe.streamed_blocks, if cap.is_some() { 2 } else { 0 }, "{what}");
            for layer in [3usize, 4, 3, 4] {
                moe.begin(layer, 0).unwrap();
                let out = Tensor::new(&dev, DType::BF16, &[m, HIDDEN]).unwrap();
                moe.mlp(layer, 0, &h, &out, &scratch).unwrap();
                dev.wait().unwrap();
                let (rel, cos) = reference::compare(&out.to_f32().unwrap(), &want);
                assert!(rel < 0.08 && cos > 0.997, "{what}, block {layer}: rel {rel} cos {cos}");
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    /// the value `scatter_add` adds at row `perm[i]`, column `c`: row `perm[i]` of x, grouped to position i (what gather made)
    fn want_src(x: &[f32], perm: &[i32], i: usize, c: usize) -> f32 {
        x[perm[i] as usize * HIDDEN + c]
    }

    /// With the real files, on a GPU box: `H3_BASE=denoiser.safetensors H3_EXPERTS=experts.safetensors H3_TOKENS=2048 cargo test ... real_files -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_files() {
        use crate::device::Device;
        use std::sync::atomic::AtomicBool;
        let (base, ex) = (std::env::var("H3_BASE").unwrap(), std::env::var("H3_EXPERTS").unwrap());
        let tokens: usize = std::env::var("H3_TOKENS").ok().and_then(|t| t.parse().ok()).unwrap_or(2048);
        let devs = Device::list().unwrap().iter().map(|g| Device::open_index(g.index).unwrap()).collect::<Vec<_>>();
        let mut log = |l: String| eprintln!("{l}");
        let moe = crate::jobs::MoeOptions { file: ex.into(), force: false, resident: std::env::var("H3_RESIDENT").ok().and_then(|v| v.parse().ok()) };
        let e = crate::jobs::Engine::load_cards_with(devs, Path::new(&base), None, 8, crate::jobs::Extras { moe: Some(moe), adapter: None }, &mut log).unwrap();
        let model = e.blocks().unwrap();
        // bench_blocks keeps its stream on the first card: only the blocks that sit there
        let on_first = model.dev_of.iter().take_while(|d| **d == 0).count().min(std::env::var("H3_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX));
        let cancel = AtomicBool::new(false);
        let mut log2 = |l: String| eprintln!("{l}");
        let mut ctl = crate::jobs::Ctl { log: &mut log2, cancel: &cancel, progress: None };
        let r = crate::jobs::bench_blocks(&e, tokens, Some(on_first), &mut ctl);
        for d in &e.devs {
            eprintln!("memory : after the run: {} {:.2} of {:.2} GiB", d.name(), d.mem_used() as f64 / 1073741824.0, d.mem_cap() as f64 / 1073741824.0);
        }
        r.unwrap();
    }

    /// A short clip with the real files (H3_BASE, H3_EXPERTS, H3_OUT, and the model's te / tokenizer / vae / audio_vae / te_visual
    /// as H3_TE ...): `generate` as the job runs it. `H3_NO_EXPERTS=1`: the same without them (when the base fits).
    #[test]
    #[ignore]
    fn real_clip() {
        use crate::device::Device;
        use std::sync::atomic::AtomicBool;
        let var = |k: &str| std::env::var(k).unwrap();
        let devs = Device::list().unwrap().iter().map(|g| Device::open_index(g.index).unwrap()).collect::<Vec<_>>();
        let mut log = |l: String| eprintln!("{l}");
        let moe = (std::env::var("H3_NO_EXPERTS").is_err()).then(|| crate::jobs::MoeOptions { file: var("H3_EXPERTS").into(), force: false, resident: None });
        let e = crate::jobs::Engine::load_cards_with(devs, Path::new(&var("H3_BASE")), None, 8, crate::jobs::Extras { moe, adapter: None }, &mut log).unwrap();
        let spec = serde_json::json!({"kind": "generate", "prompt": var("H3_PROMPT"), "out": var("H3_OUT"), "width": 384, "height": 288, "seconds": 1.0,
            "steps": var("H3_STEPS").parse::<u64>().unwrap(), "seed": 7, "te": var("H3_TE"), "tokenizer": var("H3_TOKENIZER"), "vae": var("H3_VAE"),
            "audio_vae": var("H3_AUDIO_VAE")});
        let cancel = AtomicBool::new(false);
        let mut log2 = |l: String| eprintln!("{l}");
        let mut last = std::time::Instant::now();
        let mut prog = |d: usize, t: usize| {
            eprintln!("step   : {d}/{t} (+{:.1} s)", last.elapsed().as_secs_f64());
            last = std::time::Instant::now();
        };
        let mut ctl = crate::jobs::Ctl { log: &mut log2, cancel: &cancel, progress: Some(&mut prog) };
        let r = crate::jobs::run(&e, &spec, &mut ctl).unwrap();
        eprintln!("{r}");
        for d in &e.devs {
            eprintln!("memory : end: {} {:.2} of {:.2} GiB", d.name(), d.mem_used() as f64 / 1073741824.0, d.mem_cap() as f64 / 1073741824.0);
        }
    }

    /// Host -> card copy rate of each GPU through pinned memory (what the experts' streaming runs at).
    #[test]
    #[ignore]
    fn pcie_speed() {
        use crate::device::Device;
        for g in Device::list().unwrap() {
            let dev = Device::open_index(g.index).unwrap();
            let n = 800usize << 20;
            let pin = dev.alloc_pinned(n).unwrap();
            let buf = dev.alloc(n).unwrap();
            buf.upload(0, &pin, 0, n).unwrap();
            dev.upload_wait().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..5 {
                buf.upload(0, &pin, 0, n).unwrap();
                dev.upload_wait().unwrap();
            }
            eprintln!("pcie   : {} {:.1} GB/s host to card", g.name, 5.0 * n as f64 / 1e9 / t.elapsed().as_secs_f64());
        }
    }
}
