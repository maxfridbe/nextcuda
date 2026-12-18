//! The CPU's share of a layer's routed experts: the ones resident in host memory are multiplied where they are, by the
//! host's cores, instead of crossing PCIe. An expert is down . relu(up . x)^2 (8192 -> 4096 -> 8192), its output divided by
//! its own RMS and multiplied by its norm's row, then by its routing weight. The matrices stay in the file's layout and
//! exactly the file's values (IQ1_M, IQ2_XXS, IQ1_S); the activation is taken as 8-bit integers a block of 256, like
//! every CPU reader of these types does, and where that loses too much - the last layers' inputs have single values 50 to 80
//! times their RMS, beside which a block's other 255 nearly vanish - as a second 8-bit part that holds what the first missed.

pub mod blocks;
pub mod grids;
pub mod split;
mod pool;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use pool::Pool;

/// Rows of a matrix a part of the work takes
const ROWS: usize = 256;
/// Activation rows one read of a matrix serves at most
pub const MAX_ROWS: usize = 8;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Block([u8; 256]);

/// What the 8-bit activations of a row may lose, over the row's own size: a block that loses more than its share (the square of
/// this, spread evenly over the blocks) gets its second part. The up product's input; the middle vector's loss hardly shows in
/// the result (E100, 8 rows of 8 layers, off the exact sum of the routed experts, worst row: 12.0 % with one part, 1.8 % with
/// these, 1.8 % with 0.01 for both; 15 to 38 % of the input's blocks have a second part, 0 to 2 % of the middle's)
pub const LOSS: f32 = 0.01;
pub const LOSS_MIDDLE: f32 = 0.02;

/// An activation row in unsigned bytes: per 256 values a float scale; with `bias` the values are 128 above what they
/// stand for. Where a block's `fd` is not 0 its values are d q + fd f, f the block of `fine`
pub struct Act {
    qs: Vec<Block>,
    d: Vec<f32>,
    /// empty when no block has a second part
    fine: Vec<Block>,
    fd: Vec<f32>,
    bias: bool,
}

/// The largest magnitude, and the sum of the squares
fn size(x: &[f32]) -> (f32, f32) {
    // (in lanes, so that it vectorizes)
    let (mut m, mut s) = ([0f32; 16], [0f32; 16]);
    for c in x.chunks_exact(16) {
        for ((m, s), v) in m.iter_mut().zip(&mut s).zip(c) {
            *m = if v.abs() > *m { v.abs() } else { *m };
            *s += v * v;
        }
    }
    (m.iter().fold(0f32, |a, &b| a.max(b)), s.iter().sum())
}

/// x as bytes, the largest magnitude m at `top`; `down`: rounded towards zero, what is left over has x's sign. The scale
fn bytes(x: &[f32], m: f32, top: f32, bias: bool, down: bool, q: &mut Block) -> f32 {
    let zero = if bias { 128.0f32 } else { 0.0 };
    // a subnormal largest value would make the factor infinite: the block is zero then
    let (k, d) = if m > 1e-30 { (top / m, m / top) } else { (0.0, 0.0) };
    for (q, v) in q.0.iter_mut().zip(x) {
        let v = if down { (v * k).trunc() } else { v * k };
        // adding 1.5 x 2^23 rounds to the nearest integer, ties to even
        *q = (((v + zero) + 12_582_912.0f32).to_bits() & 0xff) as u8;
    }
    d
}

impl Act {
    /// x of any sign: the largest magnitude of each 256 maps to 127
    pub fn signed(x: &[f32]) -> Act {
        Act::new(x, true, LOSS)
    }

    /// x >= 0 (a relu^2): the largest of each 256 maps to 190, the most IQ2_XXS's products take without leaving 16 bits
    pub fn positive(x: &[f32]) -> Act {
        Act::new(x, false, LOSS_MIDDLE)
    }

    /// `loss`: as LOSS; infinite: one part a block, whatever it loses
    pub fn new(x: &[f32], bias: bool, loss: f32) -> Act {
        assert!(x.len().is_multiple_of(512), "activations come in pairs of 256");
        let (n, top) = (x.len() / 256, if bias { 127.0 } else { 190.0 });
        let mut a = Act { qs: vec![Block([0; 256]); n], d: vec![0.0; n], fine: Vec::new(), fd: vec![0.0; n], bias };
        let zero = if bias { 128.0f32 } else { 0.0 };
        let mut left = [0f32; 256];
        let mut sizes = Vec::with_capacity(n);
        let mut all = 0f32;
        for x in x.chunks_exact(256) {
            let s = size(x);
            all += s.1;
            sizes.push(s.0);
        }
        let share = loss * loss * all / n as f32;
        for (b, x) in x.chunks_exact(256).enumerate() {
            let m = sizes[b];
            let d = bytes(x, m, top, bias, false, &mut a.qs[b]);
            a.d[b] = d;
            let rest = |q: &Block, left: &mut [f32; 256]| {
                for ((l, v), q) in left.iter_mut().zip(x).zip(&q.0) {
                    *l = v - d * (*q as f32 - zero);
                }
            };
            rest(&a.qs[b], &mut left);
            if size(&left).1 > share {
                if !bias {
                    // the first part from below, so that the second is not negative either
                    bytes(x, m, top, bias, true, &mut a.qs[b]);
                    rest(&a.qs[b], &mut left);
                    left.iter_mut().for_each(|v| *v = v.max(0.0));
                }
                a.fine.resize(n, Block([0; 256]));
                a.fd[b] = bytes(&left, size(&left).0, top, bias, false, &mut a.fine[b]);
            }
        }
        a
    }

    /// Blocks of 256, and how many of them have a second part
    pub fn parts(&self) -> (usize, usize) {
        (self.d.len(), self.fd.iter().filter(|d| **d != 0.0).count())
    }

    /// The values it stands for
    pub fn value(&self, i: usize) -> f64 {
        let (b, i, zero) = (i / 256, i % 256, if self.bias { 128.0 } else { 0.0 });
        let part = |q: &[Block], d: f32| if d == 0.0 { 0.0 } else { d as f64 * (q[b].0[i] as f64 - zero) };
        part(&self.qs, self.d[b]) + part(&self.fine, self.fd[b])
    }
}

/// Whether this CPU and this type have a product here
pub fn supports(ty: i32) -> bool {
    matches!(ty, blocks::IQ1_M | blocks::IQ1_S | blocks::IQ2_XXS)
}

/// The vector path this CPU runs, for the log
pub fn path() -> &'static str {
    if vector() { "AVX-512 VNNI/VBMI" } else { "plain" }
}

fn vector() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| x86::available() && std::env::var("NS_ERGO_CPU").as_deref() != Ok("plain"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// out[r][i] = row i of the `n` rows at w (`cols` values of `ty` each) . x[r], for any number of activation rows
///
/// # Safety
/// w points at n rows of whole blocks; each out[r] at n floats nobody else writes.
pub unsafe fn rows(ty: i32, w: *const u8, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    assert!(supports(ty) && cols.is_multiple_of(512) && x.len() == out.len());
    assert!(x.iter().all(|a| a.qs.len() * 256 == cols && a.bias == x[0].bias));
    let rb = blocks::row_bytes(ty, cols);
    for (x, out) in x.chunks(MAX_ROWS).zip(out.chunks(MAX_ROWS)) {
        #[cfg(target_arch = "x86_64")]
        if vector() {
            // SAFETY: vector() found the features; the rows and outputs are the caller's.
            x86::kernel(ty, x.len(), x[0].bias).expect("1 to 8 rows of a type above")(w, rb, n, cols, x, out);
            continue;
        }
        let mut v = vec![0f32; cols];
        for i in 0..n {
            // SAFETY: row i of the caller's matrix
            blocks::dequant(ty, std::slice::from_raw_parts(w.add(i * rb), rb), &mut v);
            for (a, o) in x.iter().zip(out) {
                let s = v.iter().enumerate().map(|(i, w)| a.value(i) * *w as f64).sum::<f64>() as f32;
                // SAFETY: the caller's output
                *o.add(i) = s;
            }
        }
    }
}

/// One use of an expert: its matrices [n_ff][d] and [d][n_ff] and its norm's row [d] in host memory, its routing weight and
/// the activation row it takes. Uses of one expert next to each other read it once.
#[derive(Clone, Copy)]
pub struct Job {
    pub up: *const u8,
    pub down: *const u8,
    pub norm: *const f32,
    pub w: f32,
    pub row: usize,
}
// SAFETY: the pointers are read only, and valid for the call they are given to (`experts`).
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

#[derive(Clone, Copy)]
struct Out<T>(*mut T);
// SAFETY: each part of a pool's run writes a range of its own; the buffers outlive the run.
unsafe impl<T> Send for Out<T> {}
unsafe impl<T> Sync for Out<T> {}
impl<T> Out<T> {
    fn at(&self, i: usize) -> *mut T {
        self.0.wrapping_add(i)
    }
}

/// out[row] += w * norm * rms_norm(down . relu(up . x[row])^2) over the jobs; x and out [rows][d]. Calls add up: a layer's
/// experts may come in several, as they arrive from the disk.
///
/// # Safety
/// Every job's pointers hold whole matrices of these types and a norm row for the length of the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn experts(pool: &Pool, jobs: &[Job], up_ty: i32, down_ty: i32, n_ff: usize, d: usize, x: &[f32], eps: f32, out: &mut [f32]) {
    assert!(x.len() == out.len() && x.len().is_multiple_of(d) && jobs.iter().all(|j| (j.row + 1) * d <= x.len()));
    assert!(n_ff.is_multiple_of(ROWS) && d.is_multiple_of(ROWS));
    if jobs.is_empty() {
        return;
    }
    // the rows some job takes, as bytes
    let mut used = vec![false; x.len() / d];
    jobs.iter().for_each(|j| used[j.row] = true);
    let mut xq: Vec<Option<Act>> = used.iter().map(|_| None).collect();
    let xo = Out(xq.as_mut_ptr());
    // SAFETY: entry r is part r's alone
    pool.run(used.len(), &|r| if used[r] { unsafe { *xo.at(r) = Some(Act::signed(&x[r * d..(r + 1) * d])) } });
    // the uses of one expert that share a read of it
    let mut groups: Vec<&[Job]> = Vec::new();
    for g in jobs.chunk_by(|a, b| a.up == b.up) {
        groups.extend(g.chunks(MAX_ROWS));
    }
    let first: Vec<usize> = groups.iter().scan(0, |n, g| { let f = *n; *n += g.len(); Some(f) }).collect();
    let product = |ty: i32, down: bool, cols: usize, g: usize, c: usize, acts: &dyn Fn(usize) -> *const Act, y: Out<f32>, n: usize| {
        let (js, rb) = (groups[g], blocks::row_bytes(ty, cols));
        let mut a: [&Act; MAX_ROWS] = [unsafe { &*acts(first[g]) }; MAX_ROWS];
        let mut o = [std::ptr::null_mut(); MAX_ROWS];
        for i in 0..js.len() {
            // SAFETY: an activation the run before this one has made
            a[i] = unsafe { &*acts(first[g] + i) };
            o[i] = y.at((first[g] + i) * n + c * ROWS);
        }
        let w = if down { js[0].down } else { js[0].up };
        // SAFETY: chunk c of the group's matrix; the outputs [job][chunk] are this part's
        unsafe { rows(ty, w.add(c * ROWS * rb), ROWS, cols, &a[..js.len()], &o[..js.len()]) };
    };
    let mut u = vec![0f32; jobs.len() * n_ff];
    let (uo, uc) = (Out(u.as_mut_ptr()), n_ff / ROWS);
    let xr = &xq;
    let of_x = |j: usize| xr[jobs[j].row].as_ref().expect("a row some job takes") as *const Act;
    pool.run(groups.len() * uc, &|i| product(up_ty, false, d, i / uc, i % uc, &of_x, uo, n_ff));
    let mut h: Vec<Option<Act>> = jobs.iter().map(|_| None).collect();
    let ho = Out(h.as_mut_ptr());
    pool.run(jobs.len(), &|j| {
        // SAFETY: job j's middle row and entry
        let r = unsafe { std::slice::from_raw_parts_mut(uo.at(j * n_ff), n_ff) };
        r.iter_mut().for_each(|v| *v = if *v > 0.0 { *v * *v } else { 0.0 });
        unsafe { *ho.at(j) = Some(Act::positive(r)) };
    });
    let mut y = vec![0f32; jobs.len() * d];
    let dc = d / ROWS;
    let mut sq = vec![0f32; jobs.len() * dc];
    let (yo, so) = (Out(y.as_mut_ptr()), Out(sq.as_mut_ptr()));
    let hr = &h;
    let of_h = |j: usize| hr[j].as_ref().expect("made above") as *const Act;
    pool.run(groups.len() * dc, &|i| {
        let (g, c) = (i / dc, i % dc);
        product(down_ty, true, n_ff, g, c, &of_h, yo, d);
        for j in first[g]..first[g] + groups[g].len() {
            // SAFETY: the chunk just written, and its sum's entry
            let v = unsafe { std::slice::from_raw_parts(yo.at(j * d + c * ROWS), ROWS) };
            let mut s = [0f32; 16];
            for v in v.chunks_exact(16) {
                s.iter_mut().zip(v).for_each(|(s, v)| *s += v * v);
            }
            unsafe { *so.at(j * dc + c) = s.iter().sum() };
        }
    });
    let scale: Vec<f32> = jobs.iter().zip(sq.chunks_exact(dc)).map(|(j, s)| j.w / (s.iter().sum::<f32>() / d as f32 + eps).sqrt()).collect();
    let (oo, y) = (Out(out.as_mut_ptr()), &y);
    // by columns, a part 1024 of them: no two parts write the same value
    const COLS: usize = 1024;
    pool.run(d.div_ceil(COLS), &|p| {
        let c = p * COLS..((p + 1) * COLS).min(d);
        for (j, job) in jobs.iter().enumerate() {
            // SAFETY: the job's norm row; columns c of its output row are this part's
            let (n, o) = unsafe { (std::slice::from_raw_parts(job.norm.add(c.start), c.len()), std::slice::from_raw_parts_mut(oo.at(job.row * d + c.start), c.len())) };
            for ((o, y), n) in o.iter_mut().zip(&y[j * d + c.start..]).zip(n) {
                *o += scale[j] * y * n;
            }
        }
    });
}

#[cfg(test)]
mod tests;
