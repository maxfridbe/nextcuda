//! The denoiser's block stack: 50 identical blocks over one sequence of tokens (text, conditioning, audio and video
//! tokens together), each block = attention over all tokens, then a two-layer MLP, both added back into the stream.
//!
//! One block, on a stream `x` [S, hidden]:
//!
//! ```text
//!   h   = norm(x) * (1 + scale_a[row]) + shift_a[row]           rows: which timestep/modality table row a token uses
//!   qkv = linear(h)                                             int8
//!   q,k = per-head norm + position rotation (in place in qkv)
//!   a   = attention(q, k, v)
//!   x  += linear(a) * gate_a[row]                               int8
//!   h   = norm(x) * (1 + scale_m[row]) + shift_m[row]
//!   x  += linear(silu(u) * w) * gate_m[row]   with [u | w] = linear(h)      int8, int8
//! ```
//!
//! The six tables come from a small linear on the timestep embedding, computed on the host once per step.
//!
//! The four block matrices come in two forms: int8 (ComfyUI's `int8_convrot` safetensors, int8 GEMMs) or a
//! llama.cpp k-quant (the GGUF denoisers, Q4_K / Q6_K: expanded to bfloat16 one matrix at a time, then a 16-bit
//! GEMM). The k-quants hold less of the card (Q4_K 10.6 GiB, Q6_K 15.4, int8 19.5), which leaves the room for
//! longer sequences; the int8 form computes faster.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::device::{Device, Tensor};
use crate::dtype::{bytes_to_f32, DType};
use crate::gguf::GType;
use crate::ops::{self, Int8Linear, KLinear, Mod, Rows};
use crate::safetensors::Checkpoint;
use crate::stream::{self, HostCache, Parts, Stream};
use crate::{load, Ctx, Error, Result};

/// The sizes of the denoiser, read from a checkpoint's shapes.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// The MLP's inner width (its first linear writes twice this).
    pub ffn: usize,
    /// Features of q and k that carry position (rotated); the rest are only normalized.
    pub rot_dim: usize,
    /// Table rows per distinct timestep: one per modality (video, text, audio).
    pub modalities: usize,
    /// Width of the timestep embedding the tables are made from.
    pub t_dim: usize,
    pub norm_eps: f32,
    pub qk_eps: f32,
    pub blocks: usize,
    /// The blocks (first, last) whose FFN is H3's MoE experts (`moe.rs`): their dense `mlp.fc1` / `mlp.fc2` are not
    /// loaded, and the experts' forward runs in their place. Set from the experts file at engine load; `None` in a
    /// checkpoint's own reading.
    pub moe: Option<(usize, usize)>,
}

impl Config {
    /// Whether block `i` of `prefix` ("blocks"; not a ControlNet's) runs the MoE experts.
    pub fn routed(&self, prefix: &str, i: usize) -> bool {
        prefix == "blocks" && self.moe.is_some_and(|(a, b)| (a..=b).contains(&i))
    }
}

impl Config {
    pub fn from_checkpoint(ck: &Checkpoint) -> Result<Config> {
        let hidden = ck.get("blocks.0.norm1.weight")?.shape[0];
        let head_dim = ck.get("blocks.0.attn.q_norm.weight")?.shape[0];
        let heads = ck.get("blocks.0.attn.out_proj.weight")?.shape[1] / head_dim;
        let ffn = ck.get("blocks.0.mlp.fc2.weight")?.shape[1];
        let adaln = &ck.get("blocks.0.adaln_proj.linear.weight")?.shape;
        let inv_freq = ck.get("rope.inv_freq")?.shape[0];
        let blocks = ck
            .entries
            .keys()
            .filter_map(|k| k.strip_prefix("blocks.")?.split('.').next()?.parse::<usize>().ok())
            .max()
            .map_or(0, |m| m + 1);
        Ok(Config {
            hidden,
            heads,
            head_dim,
            ffn,
            rot_dim: inv_freq * 3 * 2, // three axes (time, height, width), a pair of features per frequency
            modalities: adaln[0] / (6 * hidden),
            t_dim: adaln[1],
            norm_eps: 1e-5,
            qk_eps: 1e-5,
            blocks,
            moe: None,
        })
    }
}

/// A block matrix in either of the checkpoint forms.
pub enum Weight {
    I8(Int8Linear),
    K(KLinear),
}

impl Weight {
    fn size(&self) -> (usize, usize) {
        match self {
            Weight::I8(l) => (l.outputs(), l.inputs()),
            Weight::K(l) => (l.n, l.k),
        }
    }
}

/// One block's weights, on the device (the big ones) and on the host (the small table projection).
pub struct Block {
    norm1: Tensor,
    norm2: Tensor,
    q_norm: Tensor,
    pub(crate) k_norm: Tensor,
    qkv: Weight,
    out_proj: Weight,
    /// the dense FFN; `None` in a block that runs the MoE experts (`Config::moe`)
    fc1: Option<Weight>,
    fc2: Option<Weight>,
    /// [6 * hidden * modalities, t_dim] and its bias
    adaln_w: Vec<f32>,
    adaln_b: Vec<f32>,
}

const LINEARS: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];

/// The linears a block loads: all four, or the attention's two when its FFN is the MoE experts.
fn linears_of(routed: bool) -> &'static [&'static str] {
    if routed {
        &LINEARS[..2]
    } else {
        &LINEARS
    }
}

pub(crate) fn small(dev: &Arc<Device>, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let e = ck.get(name)?;
    let v = bytes_to_f32(&ck.read(name)?, e.dtype)?;
    let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
    Tensor::from_bytes(dev, DType::F32, &[v.len()], &bytes)
}

pub(crate) fn host(ck: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    bytes_to_f32(&ck.read(name)?, ck.get(name)?.dtype)
}

impl Block {
    /// `big`: the int8 weights and their scales, already on the device (see `Blocks::load`).
    fn assemble(dev: &Arc<Device>, ck: &Checkpoint, prefix: &str, index: usize, routed: bool, big: &mut BTreeMap<String, Tensor>) -> Result<Block> {
        let p = format!("{prefix}.{index}");
        let mut linear = |l: &str| -> Result<Weight> {
            let name = format!("{p}.{l}");
            let mut take = |k: String| big.remove(&k).ok_or_else(|| Error(format!("{k} was not loaded")));
            let wn = format!("{name}.weight");
            if let Some(kind) = ck.kquant_of(&wn) {
                let shape = ck.get(&wn)?.shape.clone();
                return Ok(Weight::K(KLinear { blocks: take(wn)?, kind, n: shape[0], k: shape[1] }));
            }
            let q = ck.quant(&name)?.ok_or_else(|| Error(format!("{name} has no quantization record: neither an int8 nor a k-quant checkpoint")))?;
            Ok(Weight::I8(Int8Linear::new(take(wn)?, take(format!("{name}.weight_scale"))?, None, q.convrot.then_some(q.group))?))
        };
        Ok(Block {
            qkv: linear(LINEARS[0])?,
            out_proj: linear(LINEARS[1])?,
            fc1: if routed { None } else { Some(linear(LINEARS[2])?) },
            fc2: if routed { None } else { Some(linear(LINEARS[3])?) },
            norm1: small(dev, ck, &format!("{p}.norm1.weight"))?,
            norm2: small(dev, ck, &format!("{p}.norm2.weight"))?,
            q_norm: small(dev, ck, &format!("{p}.attn.q_norm.weight"))?,
            k_norm: small(dev, ck, &format!("{p}.attn.k_norm.weight"))?,
            adaln_w: host(ck, &format!("{p}.adaln_proj.linear.weight"))?,
            adaln_b: host(ck, &format!("{p}.adaln_proj.linear.bias"))?,
        })
    }

    /// The block's six tables for the timestep embeddings `t_emb` [R, t_dim]: shift, scale, gate for the attention
    /// half, then for the MLP half; each [R * modalities, hidden], row = timestep index * modalities + modality.
    /// The block's matrices on the device (the FFN's two only when it has them).
    fn weights(&self) -> impl Iterator<Item = &Weight> {
        [Some(&self.qkv), Some(&self.out_proj), self.fc1.as_ref(), self.fc2.as_ref()].into_iter().flatten()
    }

    pub fn tables(&self, cfg: &Config, t_emb: &[f32]) -> [Vec<f32>; 6] {
        let (c, m, td) = (cfg.hidden, cfg.modalities, cfg.t_dim);
        let r = t_emb.len() / td;
        let mut out: [Vec<f32>; 6] = std::array::from_fn(|_| vec![0f32; r * m * c]);
        for ri in 0..r {
            let t = &t_emb[ri * td..(ri + 1) * td];
            for mi in 0..m {
                for (ci, table) in out.iter_mut().enumerate() {
                    let o0 = mi * 6 * c + ci * c;
                    let row = &mut table[(ri * m + mi) * c..(ri * m + mi + 1) * c];
                    for (i, v) in row.iter_mut().enumerate() {
                        let o = o0 + i;
                        let w = &self.adaln_w[o * td..(o + 1) * td];
                        *v = self.adaln_b[o] + w.iter().zip(t).map(|(a, b)| a * b).sum::<f32>();
                    }
                }
            }
        }
        out
    }
}

/// What a step fixes for every block: each token's table row, the position rotations, and every block's tables.
pub struct Step {
    pub tokens: usize,
    /// int32 [S], on each of the model's cards
    rows: Vec<Tensor>,
    /// float32 [S, rot_dim / 2, 2]: (cos, sin), on each card
    cs: Vec<Tensor>,
    /// per block: shift_a, scale_a, gate_a, shift_m, scale_m, gate_m
    tables: Vec<[Tensor; 6]>,
}

/// (cos, sin) of every token's rotation angles: positions [S, 3] (time, height, width) times the model's frequencies,
/// the three axes one after the other.
pub fn rotations(positions: &[f64], inv_freq: &[f32]) -> Vec<f32> {
    let s = positions.len() / 3;
    let mut cs = Vec::with_capacity(s * 3 * inv_freq.len() * 2);
    for p in positions.chunks_exact(3) {
        for axis in p {
            for f in inv_freq {
                let a = *axis as f32 * f;
                cs.push(a.cos());
                cs.push(a.sin());
            }
        }
    }
    cs
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

impl Step {
    pub fn new(dev: &Arc<Device>, model: &Blocks, rows: &[i32], positions: &[f64], inv_freq: &[f32], t_emb: &[f32]) -> Result<Step> {
        let cfg = &model.cfg;
        let tokens = rows.len();
        if positions.len() != tokens * 3 || inv_freq.len() * 6 != cfg.rot_dim || !t_emb.len().is_multiple_of(cfg.t_dim) {
            return Err(Error("step: positions, frequencies or timestep embedding do not fit the model".into()));
        }
        let r = t_emb.len() / cfg.t_dim * cfg.modalities;
        if let Some(bad) = rows.iter().find(|x| **x < 0 || **x as usize >= r) {
            return Err(Error(format!("step: table row {bad} of {r}")));
        }
        let cs = rotations(positions, inv_freq);
        let row_bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
        // a model on one card is on `dev`; split, each block's tables go to its own card
        let devs: Vec<Arc<Device>> = if model.devs.len() > 1 { model.devs.clone() } else { vec![dev.clone()] };
        // a block's six tables in one piece, the blocks over a few threads: one after the other on one thread they were a
        // quarter of a second of every step
        let one = r * cfg.hidden * 4;
        let n = model.blocks.len();
        let each = n.div_ceil(8).max(1);
        let bytes: Vec<Vec<u8>> = std::thread::scope(|s| {
            let parts: Vec<_> = model.blocks.chunks(each).map(|bs| s.spawn(|| bs.iter().map(|b| b.tables(cfg, t_emb).iter().flat_map(|v| f32_bytes(v)).collect()).collect::<Vec<Vec<u8>>>())).collect();
            parts.into_iter().flat_map(|p| p.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
        });
        let mut tables = Vec::with_capacity(n);
        for (i, t) in bytes.iter().enumerate() {
            let on = &devs[model.dev_of.get(i).copied().unwrap_or(0).min(devs.len() - 1)];
            let all = Arc::new(on.alloc(t.len())?);
            all.write(0, t)?;
            let six = (0..6).map(|k| Ok(Tensor { buf: all.part(k * one, one)?, dtype: DType::F32, shape: vec![r, cfg.hidden] })).collect::<Result<Vec<_>>>()?;
            tables.push(six.try_into().map_err(|_| Error("six tables per block".into()))?);
        }
        let cs_bytes = f32_bytes(&cs);
        Ok(Step {
            tokens,
            rows: devs.iter().map(|d| Tensor::from_bytes(d, DType::I32, &[tokens], &row_bytes)).collect::<Result<_>>()?,
            cs: devs.iter().map(|d| Tensor::from_bytes(d, DType::F32, &[tokens, cfg.rot_dim / 2, 2], &cs_bytes)).collect::<Result<_>>()?,
            tables,
        })
    }
}

/// An attention that is not one over every row of the sequence (MPEG-Diffusion's two tracks, mpeg.rs): told the qkv
/// rows before and after their norms and rotations
pub trait SplitAttention {
    /// qkv [S, 3 H D] as the qkv linear wrote it (k_norm: this block's per-head key norm)
    fn before_rope(&self, index: usize, qkv: &Tensor, k_norm: &Tensor) -> Result<()>;
    /// q and k rotated in qkv; write every row's attention output into att [S, H D]
    fn attend(&self, index: usize, qkv: &Tensor, att: &Tensor) -> Result<()>;
}

/// The buffers a block writes between its kernels; one set serves every block.
///
/// Up to `WHOLE` tokens every buffer holds all of them. A longer sequence goes through the linears `chunk` rows at a time
/// - only the attention needs every token at once - and the MLP's two wide buffers are the qkv buffer again, which is free
/// by then: 57 KB a token instead of 166 (a 1344x768 clip of 10 s, 73,494 tokens: 4.0 GiB, not 11.3).
pub struct Scratch {
    pub(crate) h: Tensor,
    pub(crate) qkv: Tensor,
    pub(crate) att: Tensor,
    pub(crate) proj: Tensor,
    pub(crate) fc1: Tensor,
    pub(crate) act: Tensor,
    /// a LoRA's middle product [chunk, rank]
    pub(crate) lora: Tensor,
    /// the rows the linears take at a time: the tokens, or fewer (h, proj, fc1, act, lora are this long)
    pub(crate) chunk: usize,
}

/// The widest LoRA the scratch has room for.
pub const MAX_LORA_RANK: usize = 384;
/// The longest sequence whose linears run in one piece, and the most rows of a piece in a longer one
const WHOLE: usize = 4096;
const CHUNK: usize = 8192;

impl Scratch {
    /// The rows the linears take at a time over `tokens`. The MLP's buffers (3 ffn a row) must fit in the qkv's.
    fn chunk_of(cfg: &Config, tokens: usize) -> usize {
        if tokens <= WHOLE {
            return tokens;
        }
        (tokens * 3 * cfg.heads * cfg.head_dim / (3 * cfg.ffn)).min(CHUNK)
    }

    /// The bytes `new` allocates for `tokens` (16-bit values)
    pub fn bytes(cfg: &Config, tokens: usize) -> u64 {
        let (w, c) = (cfg.heads * cfg.head_dim, Self::chunk_of(cfg, tokens));
        let wide = if c == tokens { 3 * cfg.ffn * c } else { 0 };
        2 * (tokens * 4 * w + c * (2 * cfg.hidden + MAX_LORA_RANK) + wide) as u64
    }

    pub fn new(dev: &Arc<Device>, cfg: &Config, tokens: usize, dtype: DType) -> Result<Scratch> {
        Self::with_chunk(dev, cfg, tokens, Self::chunk_of(cfg, tokens), dtype)
    }

    /// Every buffer for every token, however many (a comparison of whole tensors)
    pub fn whole(dev: &Arc<Device>, cfg: &Config, tokens: usize, dtype: DType) -> Result<Scratch> {
        Self::with_chunk(dev, cfg, tokens, tokens, dtype)
    }

    fn with_chunk(dev: &Arc<Device>, cfg: &Config, tokens: usize, c: usize, dtype: DType) -> Result<Scratch> {
        let w = cfg.heads * cfg.head_dim;
        let (wide, narrow) = ([c, 2 * cfg.ffn], [c, cfg.ffn]);
        let (qkv, fc1, act) = if c == tokens {
            (Tensor::new(dev, dtype, &[tokens, 3 * w])?, Tensor::new(dev, dtype, &wide)?, Tensor::new(dev, dtype, &narrow)?)
        } else {
            let es = dtype.size();
            let all = Arc::new(dev.alloc(tokens * 3 * w * es)?);
            let part = |at: usize, shape: &[usize]| -> Result<Tensor> {
                Ok(Tensor { buf: all.part(at * es, shape.iter().product::<usize>() * es)?, dtype, shape: shape.to_vec() })
            };
            (part(0, &[tokens, 3 * w])?, part(0, &wide)?, part(c * 2 * cfg.ffn, &narrow)?)
        };
        Ok(Scratch {
            h: Tensor::new(dev, dtype, &[c, cfg.hidden])?,
            qkv,
            att: Tensor::new(dev, dtype, &[tokens, w])?,
            proj: Tensor::new(dev, dtype, &[c, cfg.hidden])?,
            fc1,
            act,
            lora: Tensor::new(dev, dtype, &[c, MAX_LORA_RANK])?,
            chunk: c,
        })
    }

    /// A buffer of the stream's size that is free between blocks (a ControlNet's additions)
    pub(crate) fn between(&self, hidden: usize) -> Result<crate::device::View<'_>> {
        self.qkv.view(0, &[self.qkv.shape[0], hidden])
    }
}

/// A LoRA's addition to linear `j`'s output, when the block has one there.
pub(crate) fn side(lora: Option<&crate::lora::BlockLora>, j: usize, x: &Tensor, out: &Tensor, tmp: &Tensor) -> Result<()> {
    for l in lora.map(|l| l[j].as_slice()).unwrap_or(&[]) {
        l.apply(x, tmp, out)?;
    }
    Ok(())
}

/// Called after each stage of a block with the stage's name and its result: how a run is checked against a reference.
pub type Tap<'a> = &'a mut dyn FnMut(&str, &Tensor) -> Result<()>;

/// The block stack.
pub struct Blocks {
    pub cfg: Config,
    pub blocks: Vec<Block>,
    pub load_seconds: f64,
    pub load_bytes: u64,
    /// the k-quant form's (`None` for int8): which, and the bfloat16 buffer each matrix is expanded into (one a card)
    pub kquant: Option<GType>,
    wbuf: Vec<Option<Tensor>>,
    /// the cards the blocks are on (one, unless `load_split`), and each block's card (an index into `devs`)
    pub devs: Vec<Arc<Device>>,
    pub dev_of: Vec<usize>,
    /// bytes each card (in `devs` order; the one card when not split) still held after this load's first clip had
    /// freed its own buffers: the kernels CUDA loaded on their first launch, cuBLAS's workspaces - room the first
    /// clip took out of its margin once and that stays taken (`Denoiser::new`'s room check). None until a clip ran
    pub warm: std::sync::Mutex<Option<Vec<u64>>>,
    /// the MoE experts of the blocks `cfg.moe` names, once attached (`Blocks::with_moe`)
    pub moe: Option<crate::moe::Moe>,
    /// the blocks whose matrices do not stay on the card (`stream.rs`; one card only)
    pub stream: Option<Stream>,
}

impl Blocks {
    /// Loads the first `count` blocks (all of them when `None`): the int8 weights with `threads` parallel readers.
    pub fn load(dev: &Arc<Device>, ck: &Checkpoint, count: Option<usize>, threads: usize) -> Result<Blocks> {
        let mut cfg = Config::from_checkpoint(ck)?;
        cfg.blocks = count.unwrap_or(cfg.blocks).min(cfg.blocks);
        Self::load_from(dev, ck, "blocks", cfg, threads)
    }

    /// Block `i`'s matrices as they stream: where each is in the file and in a slot, and the bytes of a slot
    fn parts(&self, ck: &Checkpoint, i: usize) -> Result<(Parts, usize)> {
        let mut p: Parts = linears_of(self.cfg.routed("blocks", i)).iter().map(|l| {
            let e = ck.get(&format!("blocks.{i}.{l}.weight"))?;
            Ok((e.name.clone(), e.bytes, 0))
        }).collect::<Result<_>>()?;
        let n = stream::lay_out(&mut p);
        Ok((p, n))
    }

    /// The denoiser's blocks on one card with `room` bytes for their matrices: all of them when they fit, else the rest
    /// streamed from pinned host memory (`stream.rs`; `cache` keeps the copies between loads)
    pub fn load_room(dev: &Arc<Device>, ck: &Checkpoint, cfg: Config, room: u64, threads: usize, cache: &mut HostCache) -> Result<Blocks> {
        let mut none = cfg;
        none.blocks = 0;
        let mut b = Self::load_from(dev, ck, "blocks", none, threads)?;
        b.cfg = cfg;
        b.dev_of = vec![0; cfg.blocks];
        b.kquant = ck.kquant_of("blocks.0.mlp.fc1.weight");
        if b.kquant.is_some() {
            let most = LINEARS.iter().map(|l| ck.get(&format!("blocks.0.{l}.weight")).map(|e| e.shape.iter().product::<usize>())).collect::<Result<Vec<_>>>()?.into_iter().max().unwrap_or(0);
            b.wbuf = vec![Some(Tensor::new(dev, DType::BF16, &[most]).ctx("the buffer the k-quant matrices expand into")?)];
        }
        let room = room.saturating_sub(b.wbuf[0].as_ref().map_or(0, |w| w.buf.len() as u64));
        b.place(ck, (0..cfg.blocks).map(|_| None).collect(), room, threads, cache)?;
        Ok(b)
    }

    /// Where the blocks are, for a log
    pub fn placed(&self) -> String {
        match &self.stream {
            None => format!("{} loaded", self.blocks.len()),
            Some(s) => format!("{} on the card, {} streamed from host memory ({:.2} GiB a step)", self.blocks.len() - s.blocks.len(), s.blocks.len(), s.bytes() as f64 / 1073741824.0),
        }
    }

    /// The bytes of the matrices (and the streamed ones' slots) on the card
    pub fn on_card(&self, ck: &Checkpoint) -> Result<u64> {
        let mut n = 0;
        for i in 0..self.blocks.len() {
            if self.stream.as_ref().and_then(|s| s.slot_of(i)).is_none() {
                n += self.parts(ck, i)?.1 as u64;
            }
        }
        Ok(n + self.stream.as_ref().map_or(0, |s| s.slot_bytes()))
    }

    /// The same blocks within `room` bytes for their matrices, what is on the card already counted in: when they take
    /// more, some move to host memory. Whether any did.
    pub fn refit(&mut self, ck: &Checkpoint, room: u64, threads: usize, cache: &mut HostCache) -> Result<bool> {
        if self.on_card(ck)? <= room {
            return Ok(false);
        }
        let blocks = std::mem::take(&mut self.blocks).into_iter().map(Some).collect();
        self.place(ck, blocks, room, threads, cache)?;
        Ok(true)
    }

    /// Puts the blocks where `room` has them: `have` are the ones already assembled
    fn place(&mut self, ck: &Checkpoint, mut have: Vec<Option<Block>>, room: u64, threads: usize, cache: &mut HostCache) -> Result<()> {
        let n = self.cfg.blocks;
        let dev = self.devs[0].clone();
        let t0 = std::time::Instant::now();
        let mut parts = (0..n).map(|i| self.parts(ck, i)).collect::<Result<Vec<_>>>()?;
        let bytes: Vec<u64> = parts.iter().map(|p| p.1 as u64).collect();
        let g = |b: u64| b as f64 / 1073741824.0;
        let out = stream::plan(&bytes, room).map_err(|least| {
            Error(format!("{} has {:.1} GiB for the denoiser's blocks ({:.1} GiB), and streaming them needs {:.1}: a shorter clip or a smaller canvas", dev.name(), g(room),
                          g(bytes.iter().sum()), g(least)))
        })?;
        let want: Vec<(usize, Parts, usize)> = out.iter().map(|i| { let p = std::mem::take(&mut parts[*i]); (*i, p.0, p.1) }).collect();
        let mut read = cache.fill(&dev, ck, &want, threads)?;
        // whatever was or will be in a slot is assembled again, and leaves the card before anything new comes
        let was = self.stream.take().map(|s| s.blocks.clone()).unwrap_or_default();
        for i in was.iter().chain(&out) {
            have[*i] = None;
        }
        self.stream = if want.is_empty() { None } else { Some(Stream::new(&dev, &want, cache)?) };
        let new: Vec<usize> = (0..n).filter(|i| have[*i].is_none()).collect();
        let cfg = self.cfg;
        let wanted = |name: &str| -> bool {
            let Some((idx, tail)) = name.strip_prefix("blocks.").and_then(|r| r.split_once('.')) else { return false };
            idx.parse::<usize>().is_ok_and(|i| new.binary_search(&i).is_ok()
                && linears_of(cfg.routed("blocks", i)).iter().any(|l| (tail == format!("{l}.weight") && out.binary_search(&i).is_err()) || tail == format!("{l}.weight_scale")))
        };
        let mut loaded = load::load(&dev, ck, threads, wanted).ctx("loading the denoiser's weights")?;
        read += loaded.bytes;
        for (i, p, _) in &want {
            let slot = self.stream.as_ref().and_then(|s| s.slot_of(*i)).ok_or("a streamed block without a slot")?;
            for (name, n, at) in p {
                let e = ck.get(name)?;
                loaded.tensors.insert(name.clone(), Tensor { buf: slot.part(*at, *n)?, dtype: e.dtype, shape: e.stored_shape() });
            }
        }
        for i in new {
            have[i] = Some(Block::assemble(&dev, ck, "blocks", i, cfg.routed("blocks", i), &mut loaded.tensors).ctx(format!("block {i}"))?);
        }
        self.blocks = have.into_iter().map(|b| b.ok_or("a block was not placed")).collect::<std::result::Result<_, _>>()?;
        (self.load_seconds, self.load_bytes) = (t0.elapsed().as_secs_f64(), read);
        Ok(())
    }

    /// `cfg.blocks` blocks under `prefix` (`blocks`; a ControlNet's `control_blocks`), shaped as `cfg` says
    pub fn load_from(dev: &Arc<Device>, ck: &Checkpoint, prefix: &str, cfg: Config, threads: usize) -> Result<Blocks> {
        let n = cfg.blocks;
        let lead = format!("{prefix}.");
        let wanted = |name: &str| -> bool {
            let Some(rest) = name.strip_prefix(lead.as_str()) else { return false };
            let Some((idx, tail)) = rest.split_once('.') else { return false };
            idx.parse::<usize>().is_ok_and(|i| i < n && linears_of(cfg.routed(prefix, i)).iter().any(|l| tail == format!("{l}.weight") || tail == format!("{l}.weight_scale")))
        };
        let mut loaded = load::load(dev, ck, threads, wanted).ctx("loading the denoiser's weights")?;
        let mut blocks = Vec::with_capacity(n);
        for i in 0..n {
            blocks.push(Block::assemble(dev, ck, prefix, i, cfg.routed(prefix, i), &mut loaded.tensors).ctx(format!("block {i}"))?);
        }
        let kquant = ck.kquant_of(&format!("{prefix}.0.mlp.fc1.weight"));
        let wbuf = match kquant {
            Some(_) => {
                let most = blocks.iter().flat_map(|b| b.weights()).map(|w| { let (n, k) = w.size(); n * k }).max().unwrap_or(0);
                Some(Tensor::new(dev, DType::BF16, &[most]).ctx("the buffer the k-quant matrices expand into")?)
            }
            None => None,
        };
        Ok(Blocks { cfg, blocks, load_seconds: loaded.seconds, load_bytes: loaded.bytes, kquant, wbuf: vec![wbuf], devs: vec![dev.clone()], dev_of: vec![0; n], warm: Default::default(), moe: None, stream: None })
    }

    /// The bytes of block `i`'s matrices in the checkpoint
    pub fn block_bytes(ck: &Checkpoint, prefix: &str, i: usize) -> u64 {
        Self::block_bytes_of(ck, prefix, i, false)
    }

    /// The same for a block whose FFN is the MoE experts (`routed`: the attention's two matrices only)
    pub fn block_bytes_of(ck: &Checkpoint, prefix: &str, i: usize, routed: bool) -> u64 {
        linears_of(routed).iter().flat_map(|l| [format!("{prefix}.{i}.{l}.weight"), format!("{prefix}.{i}.{l}.weight_scale")])
            .filter_map(|n| ck.get(&n).ok().map(|e| e.bytes as u64)).sum()
    }

    /// All the blocks over several cards (nextcuda: a 12 GB pair holds what one 32 GB card did): the first card takes
    /// blocks while it has the room beyond `reserve[d]` bytes kept for the run's buffers, then the next. Fails when
    /// they do not fit - nothing is streamed. `side[i]`: bytes that ride beside block `i` on its card once it is placed
    /// (a LoRA's matrices; empty: none)
    pub fn load_split(devs: &[Arc<Device>], ck: &Checkpoint, reserve: &[u64], side: &[u64], threads: usize) -> Result<Blocks> {
        Self::load_split_cfg(devs, ck, Config::from_checkpoint(ck)?, reserve, side, threads)
    }

    /// `load_split` for a `cfg` that is the checkpoint's own with `cfg.moe` set: the MoE blocks' FFN is left out (their
    /// experts are placed after, `Blocks::with_moe`), which is what takes the denoiser's int8 form from 19.5 GiB to 15.
    pub fn load_split_cfg(devs: &[Arc<Device>], ck: &Checkpoint, cfg: Config, reserve: &[u64], side: &[u64], threads: usize) -> Result<Blocks> {
        let n = cfg.blocks;
        if devs.len() < 2 {
            return Self::load_from(devs.first().ok_or("no card for the denoiser")?, ck, "blocks", cfg, threads);
        }
        let kquant = ck.kquant_of("blocks.0.mlp.fc1.weight");
        // the expansion buffer each card needs beside its blocks (the widest matrix, bfloat16)
        let widest: u64 = linears_of(cfg.routed("blocks", 0)).iter().filter_map(|l| ck.get(&format!("blocks.0.{l}.weight")).ok()).map(|e| e.shape.iter().product::<usize>() as u64 * 2).max().unwrap_or(0);
        let mut room: Vec<u64> = devs.iter().enumerate()
            .map(|(d, dev)| dev.free_or_guess().saturating_sub(reserve.get(d).copied().unwrap_or(0)).saturating_sub(if kquant.is_some() { widest } else { 0 }))
            .collect();
        // the cards left the same room beside the blocks (each at least its reserve): filling the first card to its
        // reserve left the 5070 2 GiB for a clip's buffers (a 10 s pass at 384x288, 8,600 tokens, did not get them)
        // while the 3060 kept 6
        let bytes = |j: usize| Self::block_bytes_of(ck, "blocks", j, cfg.routed("blocks", j)) + side.get(j).copied().unwrap_or(0);
        let total: u64 = (0..n).map(bytes).sum();
        let extra = room.iter().sum::<u64>().saturating_sub(total) / devs.len() as u64;
        let last = devs.len() - 1;
        for (di, r) in room.iter_mut().enumerate() {
            if di < last {
                *r = r.saturating_sub(extra);
            }
        }
        let mut dev_of = Vec::with_capacity(n);
        let mut d = 0;
        for i in 0..n {
            let b = bytes(i);
            while d < devs.len() && b > room[d] {
                d += 1;
            }
            if d == devs.len() {
                return Err(Error(format!("the denoiser's blocks ({:.1} GiB) do not fit on {}: block {i} has no card (a smaller quantization, or fewer seconds)",
                                         total as f64 / 1073741824.0, devs.iter().map(|d| d.name()).collect::<Vec<_>>().join(" + "))));
            }
            room[d] -= b;
            dev_of.push(d);
        }
        Self::load_placed(devs, ck, "blocks", cfg, dev_of, threads)
    }

    /// `cfg.blocks` blocks under `prefix` over several cards, block `i` on `devs[dev_of[i]]` (the split denoiser's
    /// placement; a ControlNet's blocks beside the denoiser blocks they follow)
    pub fn load_placed(devs: &[Arc<Device>], ck: &Checkpoint, prefix: &str, cfg: Config, dev_of: Vec<usize>, threads: usize) -> Result<Blocks> {
        let n = cfg.blocks;
        if dev_of.len() != n || dev_of.iter().any(|d| *d >= devs.len()) {
            return Err(Error(format!("{prefix}: a card for each of the {n} blocks among {}", devs.len())));
        }
        let kquant = ck.kquant_of(&format!("{prefix}.0.mlp.fc1.weight"));
        let lead = format!("{prefix}.");
        let mut blocks: Vec<Option<Block>> = (0..n).map(|_| None).collect();
        let (mut seconds, mut bytes) = (0f64, 0u64);
        for (di, dev) in devs.iter().enumerate() {
            let mine: Vec<usize> = (0..n).filter(|i| dev_of[*i] == di).collect();
            if mine.is_empty() {
                continue;
            }
            let wanted = |name: &str| -> bool {
                let Some(rest) = name.strip_prefix(lead.as_str()) else { return false };
                let Some((idx, tail)) = rest.split_once('.') else { return false };
                idx.parse::<usize>().is_ok_and(|i| mine.contains(&i) && linears_of(cfg.routed(prefix, i)).iter().any(|l| tail == format!("{l}.weight") || tail == format!("{l}.weight_scale")))
            };
            let mut loaded = load::load(dev, ck, threads, wanted).ctx(format!("loading the {prefix} onto {}", dev.name()))?;
            seconds += loaded.seconds;
            bytes += loaded.bytes;
            for i in &mine {
                blocks[*i] = Some(Block::assemble(dev, ck, prefix, *i, cfg.routed(prefix, *i), &mut loaded.tensors).ctx(format!("block {i}"))?);
            }
        }
        let blocks: Vec<Block> = blocks.into_iter().map(|b| b.ok_or("a block was not placed")).collect::<std::result::Result<_, _>>()?;
        let wbuf = devs.iter().enumerate().map(|(di, dev)| -> Result<Option<Tensor>> {
            match kquant {
                Some(_) if dev_of.contains(&di) => {
                    let most = blocks.iter().zip(&dev_of).filter(|(_, d)| **d == di).flat_map(|(b, _)| b.weights())
                        .map(|w| { let (n, k) = w.size(); n * k }).max().unwrap_or(0);
                    Ok(Some(Tensor::new(dev, DType::BF16, &[most]).ctx("the buffer the k-quant matrices expand into")?))
                }
                _ => Ok(None),
            }
        }).collect::<Result<Vec<_>>>()?;
        Ok(Blocks { cfg, blocks, load_seconds: seconds, load_bytes: bytes, kquant, wbuf, devs: devs.to_vec(), dev_of, warm: Default::default(), moe: None, stream: None })
    }

    /// Places the experts of `file` beside the blocks (`cfg.moe` must be what `file` covers): see `moe::Moe::load`. `room[d]`:
    /// the bytes card `d` may spend on them. `cap`: at most this many blocks' experts resident (a trial of the streaming).
    #[allow(clippy::too_many_arguments)]
    pub fn with_moe(mut self, file: &crate::moe::ExpertsFile, room: &[u64], cap: Option<usize>, threads: usize, cache: &mut crate::moe::HostCache,
                    log: &mut dyn FnMut(String)) -> Result<Blocks> {
        if self.cfg.moe != Some((file.spec.first, file.spec.last)) {
            return Err(Error(format!("the blocks were loaded for MoE blocks {:?}, the experts cover {}..{}", self.cfg.moe, file.spec.first, file.spec.last)));
        }
        let dev_of = self.dev_of.clone();
        let moe = crate::moe::Moe::load(&self.devs, &|l| dev_of.get(l).copied().unwrap_or(0), file, room, cap, threads, cache, log)?;
        self.moe = Some(moe);
        Ok(self)
    }

    /// The first block's card
    pub fn device(&self) -> Option<Arc<Device>> {
        self.devs.first().cloned()
    }

    /// Block `i`'s card (an index into `devs`)
    pub fn card_of(&self, i: usize) -> usize {
        self.dev_of.get(i).copied().unwrap_or(0)
    }

    /// One of the blocks' matrices made ready for `mul` (a k-quant expanded into its card's buffer)
    fn ready(&self, w: &Weight, card: usize) -> Result<()> {
        match w {
            Weight::I8(_) => Ok(()),
            Weight::K(l) => l.expand(self.wbuf(card)?),
        }
    }

    fn wbuf(&self, card: usize) -> Result<&Tensor> {
        self.wbuf.get(card).and_then(Option::as_ref).ok_or_else(|| Error("a k-quant matrix without its expansion buffer".into()))
    }

    /// `out = linear(x)` with the matrix last made `ready`
    fn mul(&self, w: &Weight, x: &Tensor, out: &Tensor, card: usize) -> Result<()> {
        match w {
            Weight::I8(l) => l.forward(x, out),
            Weight::K(l) => l.multiply(x, out, self.wbuf(card)?),
        }
    }

    /// `out = linear(x)` with one of the blocks' matrices.
    fn mm(&self, w: &Weight, x: &Tensor, out: &Tensor, card: usize) -> Result<()> {
        self.ready(w, card)?;
        self.mul(w, x, out, card)
    }

    /// Runs block `index` on the stream `x` [S, hidden], in place.
    /// `lora`: this block's LoRAs, if any. `tap` sees each stage's result: the whole sequence's up to 4,096 tokens, a
    /// longer one's a chunk at a time.
    pub fn block(&self, index: usize, x: &Tensor, step: &Step, s: &Scratch, lora: Option<&crate::lora::BlockLora>, tap: Option<Tap>) -> Result<()> {
        self.block_split(index, x, step, s, lora, tap, None)
    }

    /// `block`, with an attention of its own (`SplitAttention`) in place of the one over every row
    #[allow(clippy::too_many_arguments)]
    pub fn block_split(&self, index: usize, x: &Tensor, step: &Step, s: &Scratch, lora: Option<&crate::lora::BlockLora>, tap: Option<Tap>,
                       split: Option<&dyn SplitAttention>) -> Result<()> {
        if let Some(st) = &self.stream {
            st.begin(index)?;
        }
        self.run(index, x, step, s, lora, tap, split)?;
        match &self.stream {
            Some(st) => st.end(index),
            None => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(&self, index: usize, x: &Tensor, step: &Step, s: &Scratch, lora: Option<&crate::lora::BlockLora>, mut tap: Option<Tap>, split: Option<&dyn SplitAttention>) -> Result<()> {
        let cfg = &self.cfg;
        let b = &self.blocks[index];
        let card = self.card_of(index);
        let (rows, cs) = (&step.rows[card.min(step.rows.len() - 1)], &step.cs[card.min(step.cs.len() - 1)]);
        let [shift_a, scale_a, gate_a, shift_m, scale_m, gate_m] = &step.tables[index];
        if let Some(moe) = &self.moe {
            moe.begin(index, card)?;
        }
        let mut tap = |name: &str, t: &Tensor| -> Result<()> {
            match tap.as_mut() {
                Some(f) => f(name, t),
                None => Ok(()),
            }
        };
        // the rows (first, how many) the linears take at a time
        let chunks = || (0..step.tokens).step_by(s.chunk.max(1)).map(|r| (r, s.chunk.min(step.tokens - r)));
        // attention half
        self.ready(&b.qkv, card)?;
        for (r, n) in chunks() {
            let (h, qkv) = (s.h.rows(0, n)?, s.qkv.rows(r, n)?);
            ops::rms_norm_mod(&*x.rows(r, n)?, &b.norm1, cfg.norm_eps, Some(&Mod { rows: &*rows.rows(r, n)?, scale: scale_a, shift: shift_a }), &h)?;
            tap("h1", &h)?;
            self.mul(&b.qkv, &h, &qkv, card)?;
            side(lora, 0, &h, &qkv, &s.lora)?;
        }
        tap("qkv", &s.qkv)?;
        let w = cfg.heads * cfg.head_dim;
        let part = |i: usize| Rows { t: &s.qkv, offset: i * w, stride: 3 * w, tokens: step.tokens, heads: cfg.heads, dim: cfg.head_dim };
        if let Some(sp) = split {
            sp.before_rope(index, &s.qkv, &b.k_norm)?;
        }
        ops::rms_rope(part(0), &b.q_norm, cfg.qk_eps, cs, cfg.rot_dim)?;
        ops::rms_rope(part(1), &b.k_norm, cfg.qk_eps, cs, cfg.rot_dim)?;
        tap("qkv_rotated", &s.qkv)?;
        match split {
            Some(sp) => sp.attend(index, &s.qkv, &s.att)?,
            None => ops::attention(part(0), part(1), part(2), &s.att)?,
        }
        tap("att", &s.att)?;
        self.ready(&b.out_proj, card)?;
        for (r, n) in chunks() {
            let (att, proj) = (s.att.rows(r, n)?, s.proj.rows(0, n)?);
            self.mul(&b.out_proj, &att, &proj, card)?;
            side(lora, 1, &att, &proj, &s.lora)?;
            tap("attn_out", &proj)?;
            ops::gate_add(&*x.rows(r, n)?, &proj, &*rows.rows(r, n)?, gate_a)?;
        }
        tap("x1", x)?;
        // MLP half
        for (r, n) in chunks() {
            let (xr, rr) = (x.rows(r, n)?, rows.rows(r, n)?);
            let (h, proj) = (s.h.rows(0, n)?, s.proj.rows(0, n)?);
            ops::rms_norm_mod(&xr, &b.norm2, cfg.norm_eps, Some(&Mod { rows: &rr, scale: scale_m, shift: shift_m }), &h)?;
            tap("h2", &h)?;
            match (&b.fc1, &b.fc2) {
                (Some(fc1), Some(fc2)) => {
                    let (f, act) = (s.fc1.rows(0, n)?, s.act.rows(0, n)?);
                    self.mm(fc1, &h, &f, card)?;
                    side(lora, 2, &h, &f, &s.lora)?;
                    tap("fc1", &f)?;
                    ops::swiglu(&f, &act)?;
                    tap("act", &act)?;
                    self.mm(fc2, &act, &proj, card)?;
                    side(lora, 3, &act, &proj, &s.lora)?;
                }
                // the MoE experts in the FFN's place (a LoRA's FFN layers have nothing to patch here)
                _ => self.moe.as_ref().ok_or_else(|| Error(format!("block {index} runs the MoE experts, and none are loaded")))?.mlp(index, card, &h, &proj, s)?,
            }
            tap("mlp", &proj)?;
            ops::gate_add(&xr, &proj, &rr, gate_m)?;
        }
        tap("x2", x)
    }

    /// The silo's kernels against the shared ones, each on the same inputs (block `index` on the stream `x`, the shared
    /// result going on to the next): per kernel the RMS of the difference over the result's RMS, its largest value over
    /// the same, and whether every bit is equal.
    pub fn silo_apart(&self, index: usize, x: &Tensor, step: &Step, s: &Scratch) -> Result<Vec<(String, f64, f64, bool)>> {
        let cfg = &self.cfg;
        let b = &self.blocks[index];
        let dev = x.buf.device().clone();
        let card = self.card_of(index);
        let (rows, cs) = (&step.rows[card.min(step.rows.len() - 1)], &step.cs[card.min(step.cs.len() - 1)]);
        let [shift_a, scale_a, gate_a, shift_m, scale_m, gate_m] = &step.tables[index];
        let mut out = Vec::new();
        let mut both = |name: &str, t: &Tensor, f: &dyn Fn() -> Result<()>| -> Result<()> {
            let before = t.to_bytes()?;
            dev.use_silo(true);
            let r = f().and_then(|()| t.to_bytes());
            dev.use_silo(false);
            let silo = r?;
            t.buf.write(0, &before)?;
            f()?;
            let shared = t.to_bytes()?;
            let (a, w) = (bytes_to_f32(&silo, t.dtype)?, bytes_to_f32(&shared, t.dtype)?);
            let (mut dd, mut ww, mut most) = (0f64, 0f64, 0f64);
            for (a, w) in a.iter().zip(&w) {
                let d = (*a as f64 - *w as f64).abs();
                dd += d * d;
                ww += (*w as f64).powi(2);
                most = most.max(d);
            }
            let rms = (ww / w.len() as f64).sqrt().max(1e-30);
            out.push((name.to_string(), (dd / w.len() as f64).sqrt() / rms, most / rms, silo == shared));
            Ok(())
        };
        if let Some(st) = &self.stream {
            st.begin(index)?;
        }
        let r = (|| -> Result<()> {
            let w = cfg.heads * cfg.head_dim;
            let part = |i: usize| Rows { t: &s.qkv, offset: i * w, stride: 3 * w, tokens: step.tokens, heads: cfg.heads, dim: cfg.head_dim };
            if let (Weight::K(l), Some(Some(buf))) = (&b.qkv, self.wbuf.get(card)) {
                both("expand (qkv)", buf, &|| ops::expand_into(&l.blocks, l.kind, l.n * l.k, buf))?;
            }
            dev.use_silo(false);
            ops::rms_norm_mod(x, &b.norm1, cfg.norm_eps, Some(&Mod { rows, scale: scale_a, shift: shift_a }), &s.h)?;
            both("linear qkv", &s.qkv, &|| self.mm(&b.qkv, &s.h, &s.qkv, card))?;
            ops::rms_rope(part(0), &b.q_norm, cfg.qk_eps, cs, cfg.rot_dim)?;
            ops::rms_rope(part(1), &b.k_norm, cfg.qk_eps, cs, cfg.rot_dim)?;
            both("attention", &s.att, &|| ops::attention(part(0), part(1), part(2), &s.att))?;
            both("linear out", &s.proj, &|| self.mm(&b.out_proj, &s.att, &s.proj, card))?;
            ops::gate_add(x, &s.proj, rows, gate_a)?;
            ops::rms_norm_mod(x, &b.norm2, cfg.norm_eps, Some(&Mod { rows, scale: scale_m, shift: shift_m }), &s.h)?;
            if let (Some(fc1), Some(fc2)) = (&b.fc1, &b.fc2) {
                both("linear fc1", &s.fc1, &|| self.mm(fc1, &s.h, &s.fc1, card))?;
                ops::swiglu(&s.fc1, &s.act)?;
                both("linear fc2", &s.proj, &|| self.mm(fc2, &s.act, &s.proj, card))?;
                ops::gate_add(x, &s.proj, rows, gate_m)?;
            }
            Ok(())
        })();
        dev.use_silo(true);
        r.map(|()| out)
    }

    /// Seconds to expand block `index`'s k-quant matrices `times` times over (0 without any): the part of the linears
    /// that does not grow with the tokens
    pub fn expand_seconds(&self, index: usize, times: usize) -> Result<f64> {
        let Some(Some(buf)) = self.wbuf.get(self.card_of(index)) else { return Ok(0.0) };
        if let Some(st) = &self.stream {
            st.begin(index)?;
        }
        let dev = buf.buf.device();
        dev.wait()?;
        let t = std::time::Instant::now();
        for _ in 0..times {
            for w in self.blocks[index].weights() {
                if let Weight::K(l) = w {
                    ops::expand_into(&l.blocks, l.kind, l.n * l.k, buf)?;
                }
            }
        }
        dev.wait()?;
        Ok(t.elapsed().as_secs_f64())
    }
}
