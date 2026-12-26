//! The CPU's share of a layer's routed experts: multiplied where they lie, in page-locked host memory, by the host's
//! cores, instead of crossing PCIe. An expert is down . (silu(min(gate . x, c)) * clamp(up . x, -c, c)), 5120 -> 2304 ->
//! 5120, times its routing weight. The matrices stay in the file's layout and exactly the file's values (IQ1_M, IQ2_XXS
//! and IQ2_XS; the drafter's MXFP4); the activation is taken as 8-bit integers a block of 256, as every CPU reader of these types does, and
//! where that loses too much (a block with one value far above the others) a second 8-bit part holds what the first missed.
//!
//! glm5next's module (llm/glm5next/src/cpu, commit 19af72c: the pool, the two-part activations, the IQ2_XXS product from
//! ergo's, the gated middle), copied because engines do not link each other. This engine's: the IQ2_XS product, IQ1_M's
//! (ergo's decoding, the activation in order and the weights the unsigned side), each expert's three matrices where the store
//! put them, MXFP4's product, rows of an odd number of blocks (2304 = 4.5 pairs: the last pair's second block zero on both
//! sides). Q2_K stays: glm5next's tests use it as the second type.

// (the lints the newer clippy finds in glm5next's code: kept as it is there, so that the two stay one diff apart)
#![allow(clippy::chunks_exact_to_as_chunks, clippy::type_complexity, clippy::excessive_precision, clippy::needless_range_loop)]

pub mod blocks;
pub mod grids;
mod pool;
#[cfg(target_arch = "x86_64")]
mod silo;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use pool::{Lead, Pool};

/// NS_DS41_HOST_TIMES=1: one-row calls' host experts in pieces (ns): the activations' int8, gate and up, the middle,
/// down; and (the caller's) their outputs put back in entry order
pub static PIECES: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub fn piece_times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_HOST_TIMES").as_deref() == Ok("1"))
}

/// NS_DS41_HOST_MID on one-row calls: `1` a job's middle (and its int8 activation for down) made by the worker that
/// finishes the job's last gate/up part (a countdown a group); `caller` made by the caller after gate/up, not as a pool
/// run. The same values either way
#[derive(Clone, Copy, PartialEq)]
pub enum Mid {
    Run,
    Last,
    Caller,
}
pub fn host_mid() -> Mid {
    static ON: std::sync::OnceLock<Mid> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("NS_DS41_HOST_MID").as_deref() {
        Ok("1") => Mid::Last,
        Ok("caller") => Mid::Caller,
        _ => Mid::Run,
    })
}

/// NS_DS41_HOST_INLINE=1: a one-row call's int8 activations made by the caller while the workers wake (no run of one part), and its
/// jobs left in the caller's order (no sort, no reorder: each expert once in a row); the same products
pub fn host_inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_HOST_INLINE").as_deref() == Ok("1"))
}

/// NS_DS41_DOWN_SPIN=US: how long the workers spin after an expert call's last products (the down matrices) before they
/// sleep, in place of NS_DS41_POOL_SPIN (that stays between the call's own runs): the next call is a layer away
fn down_spin() -> Option<u64> {
    static N: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_DS41_DOWN_SPIN").ok().and_then(|v| v.parse().ok()).map(|v: u64| v.min(5000)))
}

/// NS_DS41_EARLY_WAKE=1: a one-row pass wakes the host's workers as soon as the router readback is back (before the
/// routing, the placement, the prefetch and the card's launches), so that they are up when the host call comes
pub fn early_wake() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_EARLY_WAKE").as_deref() == Ok("1"))
}

static WOKE_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn since_start() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + 1
}

/// The early wake: the workers woken now (they spin for NS_DS41_POOL_SPIN after it)
pub fn wake_early(pool: &Pool) {
    pool.wake();
    WOKE_AT.store(since_start(), std::sync::atomic::Ordering::Relaxed);
}

/// Whether an early wake was recent enough that the workers still spin (within 3/4 of their spin)
fn woken_recently() -> bool {
    let at = WOKE_AT.swap(0, std::sync::atomic::Ordering::Relaxed);
    at != 0 && since_start().saturating_sub(at) < pool::spin_us() * 750
}

/// adds the time since `t` to piece k, and returns now
pub fn piece(k: usize, t: std::time::Instant) -> std::time::Instant {
    let n = std::time::Instant::now();
    PIECES[k].fetch_add(n.duration_since(t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    n
}

/// Rows of a matrix a part of the work takes
const ROWS: usize = 256;

/// NS_DS41_CPU_TILE=R: rows of a matrix a part of a one-row call's work takes (default ROWS; a divisor of both widths,
/// else ROWS): more, smaller parts for the workers when a call has only one or two experts. The same products
pub fn cpu_tile() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_DS41_CPU_TILE").ok().and_then(|v| v.parse().ok()).filter(|r: &usize| *r >= 16 && r.is_multiple_of(16)).unwrap_or(ROWS))
}
/// Activation rows one read of a matrix serves at most
pub const MAX_ROWS: usize = 8;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Block([i8; 256]);
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Sums([i32; 64]);

/// What the 8-bit activations of a row may lose, over the row's own size: a block that loses more than its share (the
/// square of this, spread evenly over the blocks) gets its second part. For the experts' input, and their middle vector
pub const LOSS: f32 = 0.01;
pub const LOSS_MIDDLE: f32 = 0.02;

/// An activation row as signed bytes: a float scale a block of 256. Where a block's `fd` is not 0 its values are d q + fd f,
/// f the block of `fine`. The bytes lie in the order the product of `ty` reads them (`x86.rs`), with the sums it needs
pub struct Act {
    ty: i32,
    q: [Vec<Block>; 2],
    s: [Vec<Sums>; 2],
    d: [Vec<f32>; 2],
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

/// x as bytes, the largest magnitude m at 127. The scale
fn bytes(x: &[f32], m: f32, q: &mut [i8]) -> f32 {
    // a subnormal largest value would make the factor infinite: the block is zero then
    let (k, d) = if m > 1e-30 { (127.0 / m, m / 127.0) } else { (0.0, 0.0) };
    for (q, v) in q.iter_mut().zip(x) {
        // adding 1.5 x 2^23 rounds to the nearest integer, ties to even
        *q = (v * k + 12_582_912.0f32).to_bits() as i8;
    }
    d
}

/// Where the product of `ty` reads value j of a pair of blocks. Q2_K: a block's vector k (of 4) takes the two-bit plane k of
/// both halves. IQ2_XXS and IQ2_XS (and the plain types): vector k (of 8) takes value k of each of the pair's 64 groups of 8
fn place(ty: i32, j: usize) -> usize {
    if ty == blocks::IQ1_M {
        // (IQ1_M: in order, a lane of 4 values the 4 a 16-value scale shares)
        return j;
    }
    if ty == blocks::Q2_K { (j & 256) + (j % 128 / 32) * 64 + (j % 256 / 128) * 32 + j % 32 } else { (j % 8) * 64 + j / 8 }
}

/// A pair's bytes in the order of `ty`'s product, and their sums: of each 32 times what that product adds to the weights
/// (IQ2_XXS; the first 16 entries), of each 16 so (IQ2_XS, whose scales go a 16: the first halves of the 32s, then the
/// second halves), or of each block's 16 (Q2_K's mins; its first 16 entries)
fn lay(ty: i32, v: &[i8; 512], q: &mut [Block], s: &mut [Sums]) {
    if ty == blocks::Q2_K {
        for b in 0..2 {
            for h in 0..2 {
                for k in 0..4 {
                    q[b].0[64 * k + 32 * h..][..32].copy_from_slice(&v[256 * b + 128 * h + 32 * k..][..32]);
                }
            }
            for (s, v) in s[b].0.iter_mut().zip(v[256 * b..][..256].chunks_exact(16)) {
                *s = v.iter().map(|v| *v as i32).sum();
            }
        }
    } else if ty == blocks::IQ1_M {
        // in order, and minus UP1 times each 4's sum
        for (j, v) in v.iter().enumerate() {
            q[j / 256].0[j % 256] = *v;
        }
        for (i, v) in v.chunks_exact(4).enumerate() {
            s[i / 64].0[i % 64] = -UP1 * v.iter().map(|v| *v as i32).sum::<i32>();
        }
    } else {
        for (g, v) in v.chunks_exact(8).enumerate() {
            for (j, v) in v.iter().enumerate() {
                q[j / 4].0[64 * (j % 4) + g] = *v;
            }
        }
        if ty == blocks::IQ2_XS {
            for (i, v) in v.chunks_exact(16).enumerate() {
                s[0].0[16 * (i % 2) + i / 2] = -UP * v.iter().map(|v| *v as i32).sum::<i32>();
            }
        } else {
            for (s, v) in s[0].0.iter_mut().zip(v.chunks_exact(32)) {
                *s = -up(ty) * v.iter().map(|v| *v as i32).sum::<i32>();
            }
        }
    }
}

/// What the IQ2_XXS product adds to a weight to have it unsigned (its largest magnitude)
pub(crate) const UP: i32 = 43;
/// The same for MXFP4
pub(crate) const UP4: i32 = 12;
/// The same for IQ1_M, whose weights are taken as 8 times the codebook's -1 / 0 / 1 plus or minus 1
pub(crate) const UP1: i32 = 9;

fn up(ty: i32) -> i32 {
    match ty {
        blocks::MXFP4 => UP4,
        blocks::IQ1_M => UP1,
        _ => UP,
    }
}

impl Act {
    /// x for a product with `ty`. `loss`: as LOSS; infinite: one part a block, whatever it loses. An odd number of blocks
    /// gets a zero one
    pub fn new(ty: i32, x: &[f32], loss: f32) -> Act {
        assert!(x.len().is_multiple_of(256), "activations come in blocks of 256");
        if !x.len().is_multiple_of(512) {
            let mut p = x.to_vec();
            p.resize(x.len() + 256, 0.0);
            return Act::new(ty, &p, loss);
        }
        let n = x.len() / 256;
        let (zero, none) = (Block([0; 256]), Sums([0; 64]));
        let mut a = Act { ty, q: [vec![zero; n], Vec::new()], s: [vec![none; n], Vec::new()], d: [vec![0.0; n], vec![0.0; n]] };
        let sizes: Vec<(f32, f32)> = x.chunks_exact(256).map(size).collect();
        let share = loss * loss * sizes.iter().map(|s| s.1).sum::<f32>() / n as f32;
        for (p, x) in x.chunks_exact(512).enumerate() {
            let b = 2 * p..2 * p + 2;
            let (mut v, mut f) = ([0i8; 512], [0i8; 512]);
            let mut left = [0f32; 256];
            let mut more = false;
            for h in 0..2 {
                let (x, v) = (&x[256 * h..][..256], &mut v[256 * h..][..256]);
                let d = bytes(x, sizes[b.start + h].0, v);
                a.d[0][b.start + h] = d;
                for ((l, x), q) in left.iter_mut().zip(x).zip(&*v) {
                    *l = x - d * *q as f32;
                }
                let (m, s) = size(&left);
                if s > share {
                    a.d[1][b.start + h] = bytes(&left, m, &mut f[256 * h..][..256]);
                    more = true;
                }
            }
            lay(ty, &v, &mut a.q[0][b.clone()], &mut a.s[0][b.clone()]);
            if more {
                a.q[1].resize(n, zero);
                a.s[1].resize(n, none);
                lay(ty, &f, &mut a.q[1][b.clone()], &mut a.s[1][b]);
            }
        }
        a
    }

    /// Blocks of 256, and how many of them have a second part
    pub fn parts(&self) -> (usize, usize) {
        (self.d[0].len(), self.d[1].iter().filter(|d| **d != 0.0).count())
    }

    /// The values it stands for
    pub fn value(&self, i: usize) -> f64 {
        let (b, j) = (i / 256, i / 512 * 512 + place(self.ty, i % 512));
        (0..2).map(|p| if self.d[p][b] == 0.0 { 0.0 } else { self.d[p][b] as f64 * self.q[p][j / 256].0[j % 256] as f64 }).sum()
    }
}

/// Whether there is a product for this type here
pub fn supports(ty: i32) -> bool {
    blocks::block(ty).is_some()
}

/// The vector path this CPU runs, for the log
pub fn path() -> &'static str {
    if vector() { "AVX-512 VNNI/VBMI" } else { "plain" }
}

fn vector() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| x86::available() && std::env::var("NS_DS41_CPU").as_deref() != Ok("plain"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// out[r][i] = row i of the `n` rows at w (`cols` values of `ty` each) . x[r], for any number of activation rows. A row's
/// result does not depend on the rows beside it
///
/// # Safety
/// w points at n rows of whole blocks; each out[r] at n floats nobody else writes.
pub unsafe fn rows(ty: i32, w: *const u8, n: usize, cols: usize, x: &[&Act], out: &[*mut f32]) {
    assert!(supports(ty) && cols.is_multiple_of(256) && x.len() == out.len());
    assert!(x.iter().all(|a| a.q[0].len() == cols.div_ceil(512) * 2 && a.ty == ty));
    let rb = blocks::row_bytes(ty, cols);
    for (x, out) in x.chunks(MAX_ROWS).zip(out.chunks(MAX_ROWS)) {
        #[cfg(target_arch = "x86_64")]
        if vector() {
            if let Some(k) = silo::kernel(ty, x.len()).filter(|_| silo::on()).or_else(|| x86::kernel(ty, x.len())) {
                // SAFETY: vector() found the features; the rows and outputs are the caller's.
                k(w, rb, n, cols, x, out);
                continue;
            }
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

/// e^x for x in -87 .. 87 (written out so that a loop of it vectorizes; off by at most 2 units in the last place)
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 87.0);
    let r = x * std::f32::consts::LOG2_E + 12_582_912.0;
    let n = r - 12_582_912.0;
    let x = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.987_569_1e-4f32;
    let p = p * x + 1.398_199_9e-3;
    let p = p * x + 8.333_452e-3;
    let p = p * x + 4.166_579_6e-2;
    let p = p * x + 1.666_666_5e-1;
    let p = p * x + 5.000_000_1e-1;
    let y = p * x * x + x + 1.0;
    y * f32::from_bits((r.to_bits() << 23).wrapping_add(0x3f80_0000))
}

/// The sum of e^(x - m)
pub fn sum_exp(x: &[f32], m: f32) -> f32 {
    let mut s = [0f32; 16];
    for c in x.chunks(16) {
        for (s, x) in s.iter_mut().zip(c) {
            *s += exp(x - m);
        }
    }
    s.iter().sum()
}

/// gate = silu(min(gate, c)) * clamp(up, -c, c)
fn middle(gate: &mut [f32], up: &[f32], c: f32) {
    for (g, u) in gate.iter_mut().zip(up) {
        let a = if *g < c { *g } else { c };
        *g = a / (1.0 + exp(-a)) * u.clamp(-c, c);
    }
}

/// What an expert is: its types and sizes
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub d: usize,
    pub n_ff: usize,
    /// the type of gate and up, of down
    pub gu: i32,
    pub down: i32,
    /// the clamp of the gated middle
    pub clamp: f32,
}

/// One use of an expert: its three matrices, its routing weight and the activation row it takes. Uses of one expert next to
/// each other read it once
#[derive(Clone, Copy)]
pub struct Job {
    pub gate: *const u8,
    pub up: *const u8,
    pub down: *const u8,
    pub weight: f32,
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

/// Has the idle cores read these experts into their caches, the first ones first, until the next product. (More than two
/// do not stay there: measured.)
///
/// # Safety
/// Each pointer holds `bytes` bytes as long as the pool lives.
pub unsafe fn warm(pool: &Pool, of: &[*const u8], bytes: usize) {
    const PART: usize = 32 << 10;
    let (at, n): (Vec<usize>, usize) = (of.iter().map(|p| *p as usize).collect(), bytes.div_ceil(PART));
    pool.start(at.len() * n, Box::new(move |i| {
        let (from, to) = (i % n * PART, ((i % n + 1) * PART).min(bytes));
        let mut v = 0u8;
        for o in (from..to).step_by(64) {
            // SAFETY: within the expert (the caller's word)
            v ^= unsafe { ((at[i / n] + o) as *const u8).read_volatile() };
        }
        std::hint::black_box(v);
    }));
}

/// out[row] += weight * expert(x[row]) over the jobs; x and out [rows][d]
///
/// # Safety
/// Every job's pointers hold whole matrices of this layout for the length of the call.
pub unsafe fn experts(pool: &Pool, jobs: &[Job], l: &Layout, x: &[f32], out: &mut [f32]) {
    let d = l.d;
    assert!(x.len() == out.len());
    if jobs.is_empty() {
        return;
    }
    let mut y = vec![0f32; jobs.len() * d];
    // SAFETY: the caller's word
    unsafe { expert_rows(pool, jobs, l, x, &mut y) };
    let (oo, y) = (Out(out.as_mut_ptr()), &y);
    // by columns, a part 1024 of them: no two parts write the same value
    const COLS: usize = 1024;
    pool.run(d.div_ceil(COLS), &|p| {
        let c = p * COLS..((p + 1) * COLS).min(d);
        for (j, job) in jobs.iter().enumerate() {
            // SAFETY: columns c of the job's output row are this part's
            let o = unsafe { std::slice::from_raw_parts_mut(oo.at(job.row * d + c.start), c.len()) };
            for (o, y) in o.iter_mut().zip(&y[j * d + c.start..]) {
                *o += job.weight * y;
            }
        }
    });
}

/// y[j] = expert j(x[row j]), unweighted, a row of d a job, in the jobs' order; x [rows][d]
///
/// # Safety
/// Every job's pointers hold whole matrices of this layout for the length of the call.
pub unsafe fn expert_rows(pool: &Pool, jobs: &[Job], l: &Layout, x: &[f32], y: &mut [f32]) {
    let few = rows_host() && x.len() <= MAX_ROWS * l.d;
    let tile = if x.len() == l.d || few { cpu_tile() } else { ROWS };
    // SAFETY: the caller's word
    unsafe { expert_rows_tiled(pool, jobs, l, x, y, host_mid(), tile) }
}

/// NS_DS41_ROWS_HOST=1: a draft's check (a call of 2 to MAX_ROWS rows) made on the host as a one-row call is: its
/// parts NS_DS41_CPU_TILE rows, its middles as NS_DS41_HOST_MID says (by a group's last gate/up part with `last`), in
/// place of ROWS-row parts and a run of their own. The same products
pub fn rows_host() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_ROWS_HOST").as_deref() == Ok("1"))
}

/// expert_rows_tiled with ROWS-row parts
///
/// # Safety
/// As expert_rows.
pub(crate) unsafe fn expert_rows_with(pool: &Pool, jobs: &[Job], l: &Layout, x: &[f32], y: &mut [f32], how: Mid) {
    // SAFETY: the caller's word
    unsafe { expert_rows_tiled(pool, jobs, l, x, y, how, ROWS) }
}

/// expert_rows with the one-row calls' middle made as `how` says (others' always as Mid::Run)
///
/// # Safety
/// As expert_rows.
pub(crate) unsafe fn expert_rows_tiled(pool: &Pool, jobs: &[Job], l: &Layout, x: &[f32], y: &mut [f32], how: Mid, tile: usize) {
    let (d, n_ff) = (l.d, l.n_ff);
    assert!(x.len().is_multiple_of(d) && jobs.iter().all(|j| (j.row + 1) * d <= x.len()) && y.len() == jobs.len() * d);
    assert!(n_ff.is_multiple_of(ROWS) && d.is_multiple_of(ROWS));
    let tr = if n_ff.is_multiple_of(tile) && d.is_multiple_of(tile) { tile } else { ROWS };
    if jobs.is_empty() {
        return;
    }
    let timed = piece_times() && x.len() == d;
    let mut tp = std::time::Instant::now();
    let mut used = vec![false; x.len() / d];
    jobs.iter().for_each(|j| used[j.row] = true);
    let mut xq: Vec<Option<Act>> = used.iter().map(|_| None).collect();
    let xo = Out(xq.as_mut_ptr());
    // SAFETY: entry r is part r's alone
    if used.len() == 1 && host_inline() {
        // (one row: made here, the workers woken first so that they are up for the products - unless an early wake
        // (NS_DS41_EARLY_WAKE) has them spinning still)
        if !woken_recently() {
            pool.wake();
        }
        xq[0] = Some(Act::new(l.gu, &x[..d], LOSS));
    } else {
        pool.run(used.len(), &|r| if used[r] { unsafe { *xo.at(r) = Some(Act::new(l.gu, &x[r * d..(r + 1) * d], LOSS)) } });
    }
    if timed {
        tp = piece(0, tp);
    }
    // the uses of one expert that share a read of it
    let mut groups: Vec<&[Job]> = Vec::new();
    for g in jobs.chunk_by(|a, b| a.gate == b.gate) {
        groups.extend(g.chunks(MAX_ROWS));
    }
    let first: Vec<usize> = groups.iter().scan(0, |n, g| { let f = *n; *n += g.len(); Some(f) }).collect();
    // chunk c of matrix m (gate, up, down) of group g, into y [job][n]
    let product = |ty: i32, m: usize, cols: usize, g: usize, c: usize, acts: &dyn Fn(usize) -> *const Act, y: Out<f32>, n: usize| {
        let (js, rb) = (groups[g], blocks::row_bytes(ty, cols));
        // SAFETY: activations the run before this one has made
        let mut a: [&Act; MAX_ROWS] = [unsafe { &*acts(first[g]) }; MAX_ROWS];
        let mut o = [std::ptr::null_mut(); MAX_ROWS];
        for i in 0..js.len() {
            // SAFETY: as above
            a[i] = unsafe { &*acts(first[g] + i) };
            o[i] = y.at((first[g] + i) * n + c * tr);
        }
        // SAFETY: chunk c of the group's matrix; the outputs [job][chunk] are this part's
        let w = [js[0].gate, js[0].up, js[0].down][m];
        // SAFETY: as above
        unsafe { rows(ty, w.add(c * tr * rb), tr, cols, &a[..js.len()], &o[..js.len()]) };
    };
    let (mut gate, mut up) = (vec![0f32; jobs.len() * n_ff], vec![0f32; jobs.len() * n_ff]);
    let (go, uo, uc) = (Out(gate.as_mut_ptr()), Out(up.as_mut_ptr()), n_ff / tr);
    let xr = &xq;
    let of_x = |j: usize| xr[jobs[j].row].as_ref().expect("a row some job takes") as *const Act;
    let mut h: Vec<Option<Act>> = jobs.iter().map(|_| None).collect();
    let ho = Out(h.as_mut_ptr());
    let mid = |j: usize| {
        // SAFETY: job j's rows and entry, whose gate and up parts are all done
        let (g, u) = unsafe { (std::slice::from_raw_parts_mut(go.at(j * n_ff), n_ff), std::slice::from_raw_parts(uo.at(j * n_ff), n_ff)) };
        middle(g, u, l.clamp);
        // SAFETY: as above
        unsafe { *ho.at(j) = Some(Act::new(l.down, g, LOSS_MIDDLE)) };
    };
    let how = if x.len() == d || (rows_host() && x.len() <= MAX_ROWS * d) { how } else { Mid::Run };
    // (Mid::Last: a group's gate/up parts left; the one that takes it to 0 sees every other part's writes)
    let left: Vec<std::sync::atomic::AtomicUsize> =
        if how == Mid::Last { groups.iter().map(|_| std::sync::atomic::AtomicUsize::new(2 * uc)).collect() } else { Vec::new() };
    pool.run(groups.len() * uc * 2, &|i| {
        let (g, c) = (i / (2 * uc), i % (2 * uc));
        if c < uc { product(l.gu, 0, d, g, c, &of_x, go, n_ff) } else { product(l.gu, 1, d, g, c - uc, &of_x, uo, n_ff) }
        if how == Mid::Last && left[g].fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
            (first[g]..first[g] + groups[g].len()).for_each(mid);
        }
    });
    if timed {
        tp = piece(1, tp);
    }
    match how {
        Mid::Run => pool.run(jobs.len(), &mid),
        Mid::Caller => (0..jobs.len()).for_each(mid),
        Mid::Last => {}
    }
    if timed {
        tp = piece(2, tp);
    }
    let (yo, dc, hr) = (Out(y.as_mut_ptr()), d / tr, &h);
    let of_h = |j: usize| hr[j].as_ref().expect("made above") as *const Act;
    let down = |i: usize| product(l.down, 2, n_ff, i / dc, i % dc, &of_h, yo, d);
    match down_spin() {
        Some(us) => pool.run_spin(groups.len() * dc, &down, us),
        None => pool.run(groups.len() * dc, &down),
    }
    if timed {
        piece(3, tp);
    }
}

#[cfg(test)]
mod tests;
