//! The card as the passes use it: the arena of a pass's buffers, small uploads, and the products of a matrix in whatever
//! form it is held.

use std::sync::{Arc, Mutex};

use nextcuda_core::{Arena, DevBuf, Error, Gpu, HostBuf, Result};

use crate::ffi::{self, check, Api};

/// Rows up to which a product reads the stored blocks row by row, every row to the same bits whatever its neighbours; more
/// rows (a prompt's) go through half matrices
pub const SMALL: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Form {
    /// the file's blocks of this GGUF type
    Blocks(i32),
    Half,
    Float,
}

/// A matrix [rows][cols] on the card
pub struct Mat {
    pub w: DevBuf,
    pub form: Form,
    pub rows: usize,
    pub cols: usize,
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
    /// for checks: small products a row at a time, as the shared ones split their work (so round) by the number of rows
    pub by_row: std::sync::atomic::AtomicBool,
    /// the decode products of Q8_0 and Q4_K blocks through glm's own kernels (fewer, wider loads; NS_GLM_MV), the same bits;
    /// with `by_row` a launch for all the rows, each with the bits of a product of its own
    pub mv: std::sync::atomic::AtomicBool,
    /// for measuring: the card's time by section (it is waited for at every boundary)
    pub sections: Mutex<Option<Vec<(&'static str, f64)>>>,
    last: Mutex<std::time::Instant>,
    /// what the matrices are made into at the load
    pub dense: crate::dense::Spec,
    post: Mutex<Post>,
}

/// The bytes of plain values
pub fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers (the callers': i32, u64, f32, u8), viewed as their bytes.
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
    pub fn new(gpu: &Arc<Gpu>, arena: usize) -> Result<Card> {
        Ok(Card { gpu: gpu.clone(), k: ffi::api()?, arena: Arena::new(gpu, arena)?, by_row: false.into(), mv: false.into(), sections: Mutex::new(None), last: Mutex::new(std::time::Instant::now()), dense: Default::default(), post: Mutex::new(Post { buf: HostBuf::new(gpu, 16 << 20)?, at: 0 }) })
    }

    /// The time since the last boundary belongs to `name`, when sections are measured
    pub fn section(&self, name: &'static str) -> Result<()> {
        let mut s = self.sections.lock().unwrap_or_else(|x| x.into_inner());
        let Some(v) = s.as_mut() else { return Ok(()) };
        self.gpu.sync()?;
        let mut last = self.last.lock().unwrap_or_else(|x| x.into_inner());
        let d = last.elapsed().as_secs_f64();
        *last = std::time::Instant::now();
        match v.iter_mut().find(|x| x.0 == name) {
            Some(x) => x.1 += d,
            None => v.push((name, d)),
        }
        Ok(())
    }

    /// `v` in the arena, without waiting for the card
    pub fn up<T: Copy>(&self, v: &[T]) -> Result<DevBuf> {
        let b = bytes(v);
        let d = self.arena.bytes(b.len().max(4))?;
        self.send(&d, b)?;
        Ok(d)
    }

    /// As `up`, but read from RAM by a kernel: the link's copy queue may have whole experts in front
    pub fn pull<T: Copy>(&self, v: &[T]) -> Result<DevBuf> {
        let b = bytes(v);
        let d = self.arena.bytes(b.len().max(4))?;
        let mut p = self.post.lock().unwrap_or_else(|x| x.into_inner());
        if b.len() > p.buf.len / 4 || !b.len().is_multiple_of(4) {
            drop(p);
            self.send(&d, b)?;
            return Ok(d);
        }
        if p.at + b.len() > p.buf.len {
            // what is queued may still read from it
            self.gpu.sync()?;
            p.at = 0;
        }
        let at = p.at;
        p.at = (at + b.len()).next_multiple_of(64);
        p.buf.as_mut_slice()[at..at + b.len()].copy_from_slice(b);
        // (page-locked memory has the same address on the card; type 0 is float: the bits as they are)
        run!(self, dequant_f32(0, p.buf.as_slice()[at..].as_ptr().cast(), (b.len() / 4) as i64, d.fp()))?;
        Ok(d)
    }

    pub fn send(&self, d: &DevBuf, b: &[u8]) -> Result<()> {
        d.bounds(0, b.len())?;
        let mut p = self.post.lock().unwrap_or_else(|x| x.into_inner());
        if b.len() > p.buf.len / 4 {
            drop(p);
            return d.write(0, b);
        }
        if p.at + b.len() > p.buf.len {
            // what is queued may still read from it
            self.gpu.sync()?;
            p.at = 0;
        }
        let at = p.at;
        p.at = (at + b.len()).next_multiple_of(64);
        p.buf.as_mut_slice()[at..at + b.len()].copy_from_slice(b);
        // SAFETY: in bounds (checked); the page-locked bytes are not written again before a sync.
        check(unsafe { (nextcuda_core::api()?.copy_to)(self.gpu.raw(), d.ptr(), p.buf.as_slice()[at..].as_ptr().cast(), b.len()) }, "copying to the card")
    }

    /// Queues the copy of `src` to page-locked `dst`: there once a later ticket has passed
    pub fn fetch(&self, src: &DevBuf, dst: &mut [u8]) -> Result<()> {
        src.bounds(0, dst.len())?;
        // SAFETY: in bounds (checked); the caller waits for the ticket before it reads, and keeps `dst`.
        check(unsafe { (nextcuda_core::api()?.copy_from)(self.gpu.raw(), dst.as_mut_ptr().cast(), src.ptr(), dst.len()) }, "copying from the card")
    }

    /// Rows x [t][cols] as the products of `form` want them (8-bit blocks, or half), None: the floats as they are
    pub fn act(&self, form: Form, x: &DevBuf, t: usize, cols: usize) -> Result<Option<DevBuf>> {
        x.bounds(0, t * cols * 4)?;
        if t > SMALL && form != Form::Float {
            let h = self.arena.bytes(t * cols * 2)?;
            run!(self, to_half(x.fp(), h.ptr(), (t * cols) as i64))?;
            return Ok(Some(h));
        }
        if let Form::Blocks(_) = form {
            return self.quantized(x, t, cols).map(Some);
        }
        Ok(None)
    }

    pub fn quantized(&self, x: &DevBuf, t: usize, cols: usize) -> Result<DevBuf> {
        // SAFETY: a size, from two numbers.
        let q = self.arena.bytes(unsafe { (self.k.q8_1_bytes)(cols as i64, t as i64) })?;
        run!(self, quantize(x.fp(), t as i64, cols as i64, q.ptr()))?;
        Ok(q)
    }

    /// y [t][rows] = x [t][cols] . W^T; `a`: x through `act` for a matrix of the same form
    pub fn mul(&self, m: &Mat, x: &DevBuf, a: &Option<DevBuf>, y: &DevBuf, t: usize) -> Result<()> {
        y.bounds(0, t * m.rows * 4)?;
        x.bounds(0, t * m.cols * 4)?;
        let (r, c, n) = (m.rows as i64, m.cols as i64, t as i64);
        let act = || a.as_ref().map(|a| a.ptr().cast_const()).ok_or_else(|| Error("a product without its activations".into()));
        match m.form {
            Form::Float if t > SMALL => run!(self, gemm_f32(m.w.fp(), x.fp(), y.fp(), n, r, c)),
            Form::Float => run!(self, gemv_f32(m.w.fp(), x.fp(), y.fp(), n, r, c)),
            Form::Blocks(ty) if t <= SMALL && self.mv.load(std::sync::atomic::Ordering::Relaxed) => {
                let one = self.by_row.load(std::sync::atomic::Ordering::Relaxed) as i32;
                run!(self, mv(ty, m.w.ptr(), act()?, y.fp(), c, r, n, one))
            }
            Form::Blocks(ty) if t <= SMALL && self.by_row.load(std::sync::atomic::Ordering::Relaxed) => (0..t).try_for_each(|i| {
                // SAFETY: a size, from two numbers.
                let a = act()?.cast::<u8>().wrapping_add(i * unsafe { (self.k.q8_1_bytes)(c, 1) });
                run!(self, mmvq(ty, m.w.ptr(), a.cast(), y.fp().wrapping_add(i * m.rows), c, r, 1))
            }),
            Form::Blocks(ty) if t <= SMALL => run!(self, mmvq(ty, m.w.ptr(), act()?, y.fp(), c, r, n)),
            Form::Half if t <= SMALL => run!(self, gemv_half(m.w.ptr(), x.fp(), y.fp(), n, r, c)),
            Form::Half => run!(self, gemm_f16(m.w.ptr(), act()?, y.fp(), n, r, c)),
            Form::Blocks(ty) => {
                let mark = self.arena.mark();
                let w = self.arena.bytes(m.rows * m.cols * 2)?;
                run!(self, dequant_f16(ty, m.w.ptr(), r * c, w.ptr()))?;
                run!(self, gemm_f16(w.ptr(), act()?, y.fp(), n, r, c))?;
                // (the queue is in order: what takes this place next runs after the product)
                self.arena.rewind(mark);
                Ok(())
            }
        }
    }

    /// As `mul`, the activations made here and y in the arena
    pub fn mm(&self, m: &Mat, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let y = self.arena.f32(t * m.rows)?;
        self.mul(m, x, &self.act(m.form, x, t, m.cols)?, &y, t)?;
        Ok(y)
    }

    pub fn rms(&self, x: &DevBuf, w: &DevBuf, t: usize, c: usize, eps: f32) -> Result<DevBuf> {
        let y = self.arena.f32(t * c)?;
        self.rms_to(x, w, &y, t, c, eps)?;
        Ok(y)
    }

    pub fn rms_to(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, t: usize, c: usize, eps: f32) -> Result<()> {
        x.bounds(0, t * c * 4)?;
        w.bounds(0, c * 4)?;
        y.bounds(0, t * c * 4)?;
        run!(self, rms_norm(x.fp(), w.fp(), y.fp(), t as i64, c as i64, eps))
    }
}
