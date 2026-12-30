//! The card as the passes use it: the arena of a pass's buffers, small uploads, a layer's weights in one piece (on the card, or in
//! page-locked RAM and brought for each pass), and the products of a matrix in whatever form it is held.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use nextcuda_core::{Arena, DevBuf, Gpu, HostBuf, Result};
use nextcuda_gguf::{GType, Gguf};

use crate::dense::Spec;
use crate::ffi::{self, check, Api};
use crate::model::Hp;
use crate::e;

/// Rows up to which a product reads the stored blocks a row at a time, each to the same bits whatever its neighbours (a decode step, a
/// draft's check); more rows (a prompt's) go through half matrices on the tensor cores
pub const SMALL: usize = 8;

/// A matrix [rows][cols] on the card, in the GGUF type `ty` (its code)
pub struct Mat {
    pub w: DevBuf,
    pub ty: i32,
    pub rows: usize,
    pub cols: usize,
}

/// A layer's weights
pub struct Layer {
    /// their bytes when they stay in RAM (page-locked): brought to the staging buffer `mats` and `vecs` lie in
    pub host: Option<HostBuf>,
    pub bytes: usize,
    pub mats: HashMap<&'static str, Mat>,
    pub vecs: HashMap<&'static str, DevBuf>,
    /// CSA: the addresses of each (row, head)'s k_b and v_b, for up to SMALL rows
    pub heads: Option<(DevBuf, DevBuf)>,
}

impl Layer {
    pub fn mat(&self, n: &str) -> Result<&Mat> {
        self.mats.get(n).ok_or_else(|| e(format!("{n} is not loaded")))
    }
    pub fn vec(&self, n: &str) -> Result<&DevBuf> {
        self.vecs.get(n).ok_or_else(|| e(format!("{n} is not loaded")))
    }
}

/// A tensor's place in its layer's piece
#[derive(Clone, Debug)]
struct Slot {
    name: &'static str,
    ty: GType,
    rows: usize,
    cols: usize,
    matrix: bool,
    at: usize,
    len: usize,
}

/// Which float32 tensors are products' matrices: held as BF16 where that loses nothing (Ling's are BF16 to begin with)
fn matrix(n: &str) -> bool {
    n.ends_with("exps.weight") || matches!(n, "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "ssm_f_a.weight" | "ssm_g_a.weight" | "ssm_beta.weight" | "attn_output.weight"
        | "attn_q_a.weight" | "attn_q_b.weight" | "attn_kv_a_mqa.weight" | "attn_k_b.weight" | "attn_v_b.weight" | "attn_gate.weight" | "indexer.attn_q_b.weight" | "indexer.attn_k.weight"
        | "indexer.proj.weight" | "indexer_compressor_gate.weight" | "ffn_gate_inp.weight" | "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" | "ffn_gate.weight"
        | "ffn_up.weight" | "ffn_down.weight" | "output.weight")
}

/// The type a matrix is held in on the card
pub fn held(spec: &Spec, name: &str, ty: GType, cols: usize) -> GType {
    if ty == GType::F32 && cols.is_multiple_of(256) { GType::BF16 } else { spec.of(name, ty, cols) }
}

/// The table of a head's addresses behind a CSA layer's weights
const HEADS: usize = SMALL * 64 * 8;

/// Layer `il`'s piece: its tensors' places, its bytes
fn slots(hp: &Hp, f: &Gguf, il: usize, spec: &Spec) -> Result<(Vec<Slot>, usize)> {
    let (mut v, mut at) = (Vec::new(), 0usize);
    for (n, shape) in hp.dense_tensors(il) {
        let full = format!("blk.{il}.{n}");
        let t = f.tensor(&full).ok_or_else(|| e(format!("{full} is missing")))?;
        let cols = *shape.last().unwrap_or(&1);
        let rows = shape.iter().product::<usize>() / cols;
        let m = matrix(n);
        let ty = if m { held(spec, &full, t.ty, cols) } else { GType::F32 };
        let len = ty.bytes((rows * cols) as u64).ok_or_else(|| e(format!("{full}: not whole blocks")))? as usize;
        v.push(Slot { name: n, ty, rows, cols, matrix: m, at, len });
        at = (at + len).next_multiple_of(256);
    }
    Ok((v, at + if hp.csa[il] { 2 * HEADS } else { 0 }))
}

/// The bytes of layer `il`'s weights as they are held
pub fn layer_bytes(hp: &Hp, f: &Gguf, il: usize, spec: &Spec) -> Result<usize> {
    slots(hp, f, il, spec).map(|s| s.1)
}

/// Page-locked memory small arrays cross through, used round and round
struct Post {
    buf: HostBuf,
    at: usize,
}

pub struct Card {
    pub gpu: Arc<Gpu>,
    pub k: &'static Api,
    pub arena: Arena,
    post: Mutex<Post>,
}

/// The bytes of plain values
pub fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers (the callers': i32, u64, i64, f32, u8), viewed as their bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Launches a kernel of the bound library: a nonzero status as an error
macro_rules! run {
    ($c:expr, $f:ident ( $($a:expr),* $(,)? )) => {
        // SAFETY: the buffers are the sizes the kernel's declaration names (the caller's shapes), alive until the stream is done.
        crate::ffi::check(unsafe { ($c.k.$f)($c.gpu.raw(), $($a),*) }, stringify!($f))
    };
}
pub(crate) use run;

impl Card {
    pub fn new(gpu: &Arc<Gpu>, arena: DevBuf) -> Result<Card> {
        Ok(Card { gpu: gpu.clone(), k: ffi::api()?, arena: Arena::on(arena), post: Mutex::new(Post { buf: HostBuf::new(gpu, 32 << 20)?, at: 0 }) })
    }

    /// `v` in the arena, without waiting for the card (its bytes through the page-locked ring, on the stream)
    pub fn up<T: Copy>(&self, v: &[T]) -> Result<DevBuf> {
        let b = bytes(v);
        let d = self.arena.bytes(b.len().max(4))?;
        self.send(&d, b)?;
        Ok(d)
    }

    /// As `up`, but read from RAM by a kernel: the link's copy queue may have whole experts in front
    pub fn pull<T: Copy>(&self, v: &[T]) -> Result<DevBuf> {
        let b = bytes(v);
        if b.is_empty() || !b.len().is_multiple_of(4) {
            return self.up(v);
        }
        let d = self.arena.bytes(b.len())?;
        let Some(p) = self.ring(b)? else {
            self.send(&d, b)?;
            return Ok(d);
        };
        // (page-locked memory has the same address on the card; type 0 is float: the bits as they are)
        run!(self, dequant_f32(0, p.cast(), (b.len() / 4) as i64, d.fp()))?;
        Ok(d)
    }

    /// `b` in the page-locked ring: its address there (None: too large)
    fn ring(&self, b: &[u8]) -> Result<Option<*const u8>> {
        let mut p = self.post.lock().unwrap_or_else(|x| x.into_inner());
        if b.len() > p.buf.len / 4 {
            return Ok(None);
        }
        if p.at + b.len() > p.buf.len {
            // what is queued may still read from it
            self.gpu.sync()?;
            p.at = 0;
        }
        let at = p.at;
        p.at = (at + b.len()).next_multiple_of(64);
        p.buf.as_mut_slice()[at..at + b.len()].copy_from_slice(b);
        Ok(Some(p.buf.as_slice()[at..].as_ptr()))
    }

    pub fn send(&self, d: &DevBuf, b: &[u8]) -> Result<()> {
        d.bounds(0, b.len())?;
        match self.ring(b)? {
            // SAFETY: in bounds (checked); the page-locked bytes are not written again before a sync.
            Some(p) => check(unsafe { (nextcuda_core::api()?.copy_to)(self.gpu.raw(), d.ptr(), p.cast(), b.len()) }, "copying to the card"),
            None => d.write(0, b),
        }
    }

    /// Queues the copy of `src` to page-locked `dst`: there once a later ticket has passed
    pub fn fetch(&self, src: &DevBuf, dst: &mut [u8]) -> Result<()> {
        src.bounds(0, dst.len())?;
        // SAFETY: in bounds (checked); the caller waits for the ticket before it reads, and keeps `dst`.
        check(unsafe { (nextcuda_core::api()?.copy_from)(self.gpu.raw(), dst.as_mut_ptr().cast(), src.ptr(), dst.len()) }, "copying from the card")
    }

    /// Rows x [t][cols] as the products of stored blocks take them: 8-bit blocks for few rows, half for many
    pub fn act(&self, x: &DevBuf, t: usize, cols: usize) -> Result<DevBuf> {
        x.bounds(0, t * cols * 4)?;
        if t > SMALL {
            let h = self.arena.bytes(t * cols * 2)?;
            run!(self, to_half(x.fp(), h.ptr(), (t * cols) as i64))?;
            return Ok(h);
        }
        // SAFETY: a size, from two numbers.
        let q = self.arena.bytes(unsafe { (self.k.q8_1_bytes)(cols as i64, t as i64) })?;
        run!(self, quantize(x.fp(), t as i64, cols as i64, q.ptr()))?;
        Ok(q)
    }

    /// y [t][rows] = x [t][cols] . W^T; `a`: x through `act` (blocks' products; BF16 and float32 matrices take the floats)
    pub fn mul(&self, m: &Mat, x: &DevBuf, a: Option<&DevBuf>, y: &DevBuf, t: usize) -> Result<()> {
        y.bounds(0, t * m.rows * 4)?;
        x.bounds(0, t * m.cols * 4)?;
        let (r, c, n) = (m.rows as i64, m.cols as i64, t as i64);
        if m.ty == 0 || m.ty == 30 {
            return run!(self, fmv(m.ty, m.w.ptr(), x.fp(), c, y.fp(), r, r, c, n));
        }
        let own;
        let a = match a {
            Some(a) => a,
            None => {
                own = self.act(x, t, m.cols)?;
                &own
            }
        };
        if t <= SMALL {
            return run!(self, mv(m.ty, m.w.ptr(), a.ptr(), y.fp(), c, r, n, 1));
        }
        let mark = self.arena.mark();
        let w = self.arena.bytes(m.rows * m.cols * 2)?;
        run!(self, dequant_f16(m.ty, m.w.ptr(), r * c, w.ptr()))?;
        run!(self, gemm_f16(w.ptr(), a.ptr(), y.fp(), n, r, c))?;
        // (the queue is in order: what takes this place next runs after the product)
        self.arena.rewind(mark);
        Ok(())
    }

    /// As `mul`, y in the arena
    pub fn mm(&self, m: &Mat, x: &DevBuf, a: Option<&DevBuf>, t: usize) -> Result<DevBuf> {
        let y = self.arena.f32(t * m.rows)?;
        self.mul(m, x, a, &y, t)?;
        Ok(y)
    }

    pub fn rms_to(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, t: usize, c: usize, eps: f32) -> Result<()> {
        x.bounds(0, t * c * 4)?;
        w.bounds(0, c * 4)?;
        y.bounds(0, t * c * 4)?;
        run!(self, rms_norm(x.fp(), w.fp(), y.fp(), t as i64, c as i64, eps))
    }

    pub fn rms(&self, x: &DevBuf, w: &DevBuf, t: usize, c: usize, eps: f32) -> Result<DevBuf> {
        let y = self.arena.f32(t * c)?;
        self.rms_to(x, w, &y, t, c, eps)?;
        Ok(y)
    }

    /// A tensor of the file into `to` as type `ty`: as it is, float32 to BF16 where nothing is lost (else an error), Q8_0 in fewer bits
    fn put(&self, f: &Gguf, name: &str, ty: GType, cols: usize, negate: bool, to: &DevBuf, raw: &mut Vec<u8>) -> Result<()> {
        let t = f.tensor(name).ok_or_else(|| e(format!("{name} is missing")))?;
        raw.resize(t.bytes as usize, 0);
        f.read_into(t, 0, raw).map_err(|x| e(x.0))?;
        if negate {
            raw.chunks_exact_mut(4).for_each(|b| b[3] ^= 0x80);
        }
        if t.ty == ty {
            return to.write(0, raw);
        }
        match (t.ty, ty) {
            (GType::F32, GType::BF16) => {
                if raw.chunks_exact(4).any(|b| b[0] != 0 || b[1] != 0) {
                    return Err(e(format!("{name}: float32 values that BF16 does not hold exactly")));
                }
                let b: Vec<u8> = raw.chunks_exact(4).flat_map(|b| [b[2], b[3]]).collect();
                to.write(0, &b)
            }
            (GType::Q8_0, GType::Q4K | GType::Q5K) => {
                let src = DevBuf::new(&self.gpu, raw.len())?;
                src.write(0, raw)?;
                let rows = t.shape.iter().product::<u64>() as usize / cols;
                run!(self, requant(8, src.ptr(), std::ptr::null(), rows as i64, cols as i64, ty.code() as i32, to.ptr()))?;
                self.gpu.sync()
            }
            _ => Err(e(format!("{name}: {} is not made into {}", t.ty.name(), ty.name()))),
        }
    }

    /// Layer `il`'s weights: on the card, or with `stage` in RAM, to be brought there for each pass
    pub fn layer(&self, hp: &Hp, f: &Gguf, il: usize, spec: &Spec, stage: Option<&DevBuf>, raw: &mut Vec<u8>) -> Result<Layer> {
        let (v, len) = slots(hp, f, il, spec)?;
        let buf = match stage {
            Some(s) => s.view(0, len)?,
            None => DevBuf::new(&self.gpu, len)?,
        };
        let (mut mats, mut vecs) = (HashMap::new(), HashMap::new());
        for s in &v {
            let to = buf.view(s.at, s.len)?;
            // (the gate's kernel takes minus the file's rate: its sigmoid is of -(g + bias) A)
            self.put(f, &format!("blk.{il}.{}", s.name), s.ty, s.cols, s.name == "ssm_a", &to, raw)?;
            if s.matrix {
                mats.insert(s.name, Mat { w: to, ty: s.ty.code() as i32, rows: s.rows, cols: s.cols });
            } else {
                vecs.insert(s.name, to);
            }
        }
        let mut heads = None;
        if hp.csa[il] {
            let mut t = Vec::new();
            for (i, n) in ["attn_k_b.weight", "attn_v_b.weight"].iter().enumerate() {
                let m = &mats[n];
                let one = m.w.len / hp.n_head;
                let a: Vec<u64> = (0..SMALL * hp.n_head).map(|j| m.w.ptr() as u64 + (j % hp.n_head * one) as u64).collect();
                let d = buf.view(len - 2 * HEADS + i * HEADS, a.len() * 8)?;
                d.write(0, bytes(&a))?;
                t.push(d);
            }
            let b = t.pop().ok_or_else(|| e("no heads"))?;
            heads = t.pop().map(|a| (a, b));
        }
        let host = match stage {
            Some(_) => {
                let mut h = HostBuf::new(&self.gpu, len)?;
                buf.read(0, h.as_mut_slice())?;
                Some(h)
            }
            None => None,
        };
        // (the buffer itself outlives its views: a resident layer keeps it)
        if stage.is_none() {
            vecs.insert("", buf);
        }
        Ok(Layer { host, bytes: len, mats, vecs, heads })
    }

    /// A tensor of its own (the head, the last norm)
    pub fn single(&self, f: &Gguf, name: &str, spec: &Spec, raw: &mut Vec<u8>) -> Result<Mat> {
        let t = f.tensor(name).ok_or_else(|| e(format!("{name} is missing")))?;
        let cols = t.shape.last().copied().unwrap_or(1) as usize;
        let rows = t.shape.iter().product::<u64>() as usize / cols;
        let ty = if rows > 1 { held(spec, name, t.ty, cols) } else { t.ty };
        let w = DevBuf::new(&self.gpu, ty.bytes((rows * cols) as u64).ok_or_else(|| e(format!("{name}: not whole blocks")))? as usize)?;
        self.put(f, name, ty, cols, false, &w, raw)?;
        Ok(Mat { w, ty: ty.code() as i32, rows, cols })
    }
}
