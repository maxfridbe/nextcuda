//! The CPU's share of a layer's routed experts: the ones resident in host memory are multiplied where they are, by the
//! host's cores, instead of crossing PCIe. An expert is down . relu(up . x)^2 (8192 -> 4096 -> 8192), its output divided by
//! its own RMS and multiplied by its norm's row, then by its routing weight. The matrices stay in the file's layout and
//! exactly the file's values (IQ1_M, IQ2_XXS, IQ1_S); the activation is taken as 8-bit integers a block of 256, like
//! every CPU reader of these types does.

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

/// An activation row in unsigned bytes: per 256 values a float scale; with `bias` the values are 128 above what they
/// stand for
pub struct Act {
    qs: Vec<Block>,
    d: Vec<f32>,
    bias: bool,
}

impl Act {
    /// x of any sign: the largest magnitude of each 256 maps to 127
    pub fn signed(x: &[f32]) -> Act {
        Act::new(x, 127.0, true)
    }

    /// x >= 0 (a relu^2): the largest of each 256 maps to 190, the most IQ2_XXS's products take without leaving 16 bits
    pub fn positive(x: &[f32]) -> Act {
        Act::new(x, 190.0, false)
    }

    fn new(x: &[f32], top: f32, bias: bool) -> Act {
        assert!(x.len().is_multiple_of(512), "activations come in pairs of 256");
        let mut a = Act { qs: vec![Block([0; 256]); x.len() / 256], d: vec![0.0; x.len() / 256], bias };
        let zero = if bias { 128.0f32 } else { 0.0 };
        for ((x, q), d) in x.chunks_exact(256).zip(&mut a.qs).zip(&mut a.d) {
            // (in lanes, so that it vectorizes)
            let mut m = [0f32; 16];
            for c in x.chunks_exact(16) {
                for (m, v) in m.iter_mut().zip(c) {
                    *m = if v.abs() > *m { v.abs() } else { *m };
                }
            }
            let m = m.iter().fold(0f32, |a, &b| a.max(b));
            // a subnormal largest value would make the factor infinite: the block is zero then
            let k = if m > 1e-30 { top / m } else { 0.0 };
            *d = if m > 1e-30 { m / top } else { 0.0 };
            for (q, v) in q.0.iter_mut().zip(x) {
                // adding 1.5 x 2^23 rounds to the nearest integer, ties to even
                *q = (((v * k + zero) + 12_582_912.0f32).to_bits() & 0xff) as u8;
            }
        }
        a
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
                let zero = if a.bias { 128 } else { 0 };
                let mut s = 0f32;
                for (b, (q, d)) in a.qs.iter().zip(&a.d).enumerate() {
                    s += d * q.0.iter().zip(&v[b * 256..]).map(|(&q, w)| (q as i32 - zero) as f32 * w).sum::<f32>();
                }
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
