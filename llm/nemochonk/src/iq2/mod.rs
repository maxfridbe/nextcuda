//! (NS_NC_IQ2) The host's expert products from a second copy of the experts in IQ2_XXS (and Q2_K) - not the Q3_K / Q4_K
//! numbers: output-changing, opt-in. The DSv41 engine's module (llm/deepseek41/src/cpu: blocks.rs, grids.rs, x86.rs as
//! they are; this file its activations and `rows`), copied because engines do not link each other: the activation as 8-bit
//! integers a block of 256 in the order the product reads it, with a second part where a block loses too much.

#![allow(clippy::chunks_exact_to_as_chunks, clippy::type_complexity, clippy::excessive_precision, clippy::needless_range_loop, dead_code)]

pub mod blocks;
pub mod grids;
#[cfg(target_arch = "x86_64")]
mod x86;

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
        *V.get_or_init(|| x86::available() && std::env::var("NS_NC_IQ2_CPU").as_deref() != Ok("plain"))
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
            if let Some(k) = x86::kernel(ty, x.len()) {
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

