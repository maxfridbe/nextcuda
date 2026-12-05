//! Experts on the CPU: for a card whose link to host memory is slow (the 3060 on a PCIe x1 slot reads mapped host memory at
//! ~1 GB/s, 5 tok/s), the experts not in a VRAM slot are computed here from their host copy and only each token's weighted
//! sum (8 KB) crosses the link. The products are int8 dots: the input quantized once per 32 values (a scale and the
//! block's sum, which Q4_K's minima need), the weights' nibbles widened in registers - AVX2 where the CPU has it, the
//! same arithmetic in scalar code otherwise. Formats: ggml's IQ4_XS and Q4_K (unsloth's UD-IQ4_XS experts), Q4_0's
//! sibling layouts are not needed. A persistent pool of threads takes an expert's rows in slices.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use nextcuda_gguf::GType;

const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn f16(h: u16) -> f32 {
    crate::ple::f16(h)
}

/// A row of values quantized for the dots: int8 in blocks of 32, each block's scale and its values' sum
pub struct Q8 {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    pub sum: Vec<i32>,
}

impl Q8 {
    pub fn new(x: &[f32]) -> Q8 {
        let nb = x.len() / 32;
        let (mut q, mut d, mut sum) = (vec![0i8; x.len()], vec![0f32; nb], vec![0i32; nb]);
        for b in 0..nb {
            let s = &x[b * 32..b * 32 + 32];
            let amax = s.iter().fold(0f32, |m, v| m.max(v.abs()));
            let sc = amax / 127.0;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            let mut tot = 0i32;
            for (i, v) in s.iter().enumerate() {
                let r = (v * inv).round().clamp(-127.0, 127.0) as i8;
                q[b * 32 + i] = r;
                tot += r as i32;
            }
            d[b] = sc;
            sum[b] = tot;
        }
        Q8 { q, d, sum }
    }
}

/// Whether this module computes a type's rows
pub fn supported(t: GType) -> bool {
    matches!(t, GType::IQ4XS | GType::Q4K)
}

/// Q4_K's six-bit scale and minimum of sub-block j (ggml's get_scale_min_k4)
#[inline]
fn scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// row . x (the row's n values in `t`'s blocks), scalar
pub fn dot_scalar(t: GType, row: &[u8], x: &Q8) -> f32 {
    let mut acc = 0f32;
    match t {
        GType::IQ4XS => {
            for (bi, b) in row.as_chunks::<136>().0.iter().enumerate() {
                let d = f16(u16::from_le_bytes([b[0], b[1]]));
                let sh = u16::from_le_bytes([b[2], b[3]]);
                for ib in 0..8 {
                    let ls = (((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
                    let xb = bi * 8 + ib;
                    let xq = &x.q[xb * 32..xb * 32 + 32];
                    let mut s = 0i32;
                    for j in 0..16 {
                        s += KV[(qs[j] & 15) as usize] as i32 * xq[j] as i32 + KV[(qs[j] >> 4) as usize] as i32 * xq[j + 16] as i32;
                    }
                    acc += d * (ls - 32) as f32 * x.d[xb] * s as f32;
                }
            }
        }
        GType::Q4K => {
            for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
                let d = f16(u16::from_le_bytes([b[0], b[1]]));
                let dmin = f16(u16::from_le_bytes([b[2], b[3]]));
                let sc = &b[4..16];
                let qs = &b[16..144];
                for j in 0..4 {
                    for half in 0..2 {
                        let sub = 2 * j + half;
                        let (s6, m6) = scale_min(sub, sc);
                        let xb = bi * 8 + sub;
                        let xq = &x.q[xb * 32..xb * 32 + 32];
                        let mut s = 0i32;
                        for l in 0..32 {
                            let q = if half == 0 { qs[32 * j + l] & 15 } else { qs[32 * j + l] >> 4 };
                            s += q as i32 * xq[l] as i32;
                        }
                        acc += x.d[xb] * (d * s6 as f32 * s as f32 - dmin * m6 as f32 * x.sum[xb] as f32);
                    }
                }
            }
        }
        _ => {}
    }
    acc
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        let c = _mm_add_ss(b, _mm_shuffle_ps(b, b, 1));
        _mm_cvtss_f32(c)
    }

    /// int8 w (signed) . int8 x as 8 int32 lanes: maddubs(|w|, x with w's sign)
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_ss(w: __m256i, x: __m256i) -> __m256i {
        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
        _mm256_madd_epi16(p, _mm256_set1_epi16(1))
    }

    /// SAFETY: the CPU has AVX2 and FMA; row and x hold whole blocks of the same values.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(t: GType, row: &[u8], x: &Q8) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let m4 = _mm256_set1_epi8(15);
        match t {
            GType::IQ4XS => {
                let tbl = _mm_loadu_si128(KV.as_ptr() as *const __m128i);
                let m4x = _mm_set1_epi8(15);
                for (bi, b) in row.as_chunks::<136>().0.iter().enumerate() {
                    let d = f16(u16::from_le_bytes([b[0], b[1]]));
                    let sh = u16::from_le_bytes([b[2], b[3]]);
                    for ib in 0..8 {
                        let ls = (((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                        let q = _mm_loadu_si128(b.as_ptr().add(8 + 16 * ib) as *const __m128i);
                        let lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4x));
                        let hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4x));
                        let w = _mm256_set_m128i(hi, lo);
                        let xb = bi * 8 + ib;
                        let xv = _mm256_loadu_si256(x.q.as_ptr().add(xb * 32) as *const __m256i);
                        let s = _mm256_cvtepi32_ps(dot_ss(w, xv));
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (ls - 32) as f32 * x.d[xb]), s, acc);
                    }
                }
                hsum(acc)
            }
            GType::Q4K => {
                let mut mins = 0f32;
                for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
                    let d = f16(u16::from_le_bytes([b[0], b[1]]));
                    let dmin = f16(u16::from_le_bytes([b[2], b[3]]));
                    let sc = &b[4..16];
                    for j in 0..4 {
                        let q = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * j) as *const __m256i);
                        for half in 0..2 {
                            let sub = 2 * j + half;
                            let w = if half == 0 { _mm256_and_si256(q, m4) } else { _mm256_and_si256(_mm256_srli_epi16(q, 4), m4) };
                            let xb = bi * 8 + sub;
                            let xv = _mm256_loadu_si256(x.q.as_ptr().add(xb * 32) as *const __m256i);
                            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), _mm256_set1_epi16(1));
                            let (s6, m6) = scale_min(sub, sc);
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * s6 as f32 * x.d[xb]), _mm256_cvtepi32_ps(p), acc);
                            mins += dmin * m6 as f32 * x.d[xb] * x.sum[xb] as f32;
                        }
                    }
                }
                hsum(acc) - mins
            }
            _ => 0.0,
        }
    }
}

/// row . x with the fastest code the CPU has
pub fn dot(t: GType, row: &[u8], x: &Q8) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the features are there; the slices are whole blocks.
            return unsafe { avx2::dot(t, row, x) };
        }
    }
    dot_scalar(t, row, x)
}

/// A pool of threads that run a function over task indices 0..n, the caller among them
pub struct Pool {
    shared: Arc<Shared>,
    threads: usize,
}

struct Job {
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
}
// SAFETY: the function is only called while `run` waits for every worker to finish with it.
unsafe impl Send for Job {}

struct Shared {
    state: Mutex<(u64, Option<Job>, usize)>, // (epoch, job, workers done)
    go: Condvar,
    done: Condvar,
    next: AtomicUsize,
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared { state: Mutex::new((0, None, 0)), go: Condvar::new(), done: Condvar::new(), next: AtomicUsize::new(0) });
        for _ in 1..threads {
            let sh = shared.clone();
            std::thread::spawn(move || {
                let mut seen = 0u64;
                loop {
                    let (f, n) = {
                        let mut st = sh.state.lock().unwrap();
                        while st.0 == seen {
                            st = sh.go.wait(st).unwrap();
                        }
                        seen = st.0;
                        let j = st.1.as_ref().unwrap();
                        (j.f, j.n)
                    };
                    loop {
                        let i = sh.next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        // SAFETY: `run` keeps the function alive until every worker has counted itself done.
                        unsafe { (*f)(i) };
                    }
                    let mut st = sh.state.lock().unwrap();
                    st.2 += 1;
                    sh.done.notify_all();
                }
            });
        }
        Pool { shared, threads }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// f(0) .. f(n - 1), spread over the threads; returns when all are done
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if self.threads <= 1 || n == 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let sh = &self.shared;
        sh.next.store(0, Ordering::Relaxed);
        {
            let mut st = sh.state.lock().unwrap();
            // SAFETY (lifetime): the pointer is used only until the wait below sees every worker done.
            let fp: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) };
            st.1 = Some(Job { f: fp, n });
            st.2 = 0;
            st.0 += 1;
            sh.go.notify_all();
        }
        loop {
            let i = sh.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
        let mut st = sh.state.lock().unwrap();
        while st.2 < self.threads - 1 {
            st = sh.done.wait(st).unwrap();
        }
        st.1 = None;
    }
}

/// One expert's work on the CPU: its blob and its (token, weight) pairs
pub struct Work<'a> {
    pub blob: &'a [u8],
    pub pairs: Vec<(usize, f32)>,
}

/// The experts' weighted outputs added into out [tokens][h]: per expert, gate and up rows (`ff` of them, types gt / ut)
/// against each pair's token row of x [tokens][h], SwiGLU, then the down rows (dt, `h` of them over `ff`). Offsets of the
/// three matrices in a blob: 0, up_off, down_off
#[allow(clippy::too_many_arguments)]
pub fn experts(pool: &Pool, work: &[Work], x: &[f32], out: &mut [f32], h: usize, ff: usize, types: (GType, GType, GType), up_off: usize,
               down_off: usize) {
    let (gt, ut, dt) = types;
    let rb_g = gt.bytes(h as u64).unwrap() as usize;
    let rb_u = ut.bytes(h as u64).unwrap() as usize;
    let rb_d = dt.bytes(ff as u64).unwrap() as usize;
    // the distinct token rows quantized once
    let mut tokens: Vec<usize> = work.iter().flat_map(|w| w.pairs.iter().map(|p| p.0)).collect();
    tokens.sort_unstable();
    tokens.dedup();
    let xq: Vec<Q8> = tokens.iter().map(|t| Q8::new(&x[t * h..(t + 1) * h])).collect();
    let tix = |t: usize| tokens.binary_search(&t).unwrap();
    // (expert, pair) rows of the activation, filled by slices of the gate / up rows
    let mut offs = Vec::with_capacity(work.len());
    let mut n_rows = 0;
    for w in work {
        offs.push(n_rows);
        n_rows += w.pairs.len();
    }
    let act: Vec<Mutex<Vec<f32>>> = (0..n_rows).map(|_| Mutex::new(vec![0f32; ff])).collect();
    const SLICE: usize = 64;
    let gu_tasks: Vec<(usize, usize)> = (0..work.len()).flat_map(|e| (0..ff.div_ceil(SLICE)).map(move |s| (e, s))).collect();
    pool.run(gu_tasks.len(), &|i| {
        let (e, s) = gu_tasks[i];
        let w = &work[e];
        let r1 = ((s + 1) * SLICE).min(ff);
        let mut local = vec![vec![0f32; r1 - s * SLICE]; w.pairs.len()];
        for r in s * SLICE..r1 {
            let gr = &w.blob[r * rb_g..(r + 1) * rb_g];
            let ur = &w.blob[up_off + r * rb_u..up_off + (r + 1) * rb_u];
            for (p, (t, _)) in w.pairs.iter().enumerate() {
                let xq = &xq[tix(*t)];
                let (g, u) = (dot(gt, gr, xq), dot(ut, ur, xq));
                local[p][r - s * SLICE] = g / (1.0 + (-g).exp()) * u;
            }
        }
        for (p, l) in local.into_iter().enumerate() {
            act[offs[e] + p].lock().unwrap()[s * SLICE..r1].copy_from_slice(&l);
        }
    });
    let aq: Vec<Q8> = act.iter().map(|a| Q8::new(&a.lock().unwrap())).collect();
    // the down rows: slices of h, each writing its rows of every pair's token (weighted), summed per slice
    let n_slices = h.div_ceil(SLICE);
    let outs: Vec<Mutex<Vec<f32>>> = (0..n_slices).map(|_| Mutex::new(Vec::new())).collect();
    pool.run(n_slices, &|s| {
        let r1 = ((s + 1) * SLICE).min(h);
        let mut part = vec![0f32; tokens.len() * (r1 - s * SLICE)];
        let width = r1 - s * SLICE;
        for (e, w) in work.iter().enumerate() {
            for r in s * SLICE..r1 {
                let dr = &w.blob[down_off + r * rb_d..down_off + (r + 1) * rb_d];
                for (p, (t, wt)) in w.pairs.iter().enumerate() {
                    part[tix(*t) * width + r - s * SLICE] += wt * dot(dt, dr, &aq[offs[e] + p]);
                }
            }
        }
        *outs[s].lock().unwrap() = part;
    });
    for (s, o) in outs.iter().enumerate() {
        let part = o.lock().unwrap();
        let r0 = s * SLICE;
        let width = (r0 + SLICE).min(h) - r0;
        for (ti, t) in tokens.iter().enumerate() {
            for c in 0..width {
                out[t * h + r0 + c] += part[ti * width + c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 16) as u32
    }

    /// random blocks (scales kept small and finite) against the values written out and summed in float64
    #[test]
    fn dots_match_the_values() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let n = 512;
        let x: Vec<f32> = (0..n).map(|_| (rng(&mut s) % 2000) as f32 / 1000.0 - 1.0).collect();
        let xq = Q8::new(&x);
        let xd: Vec<f64> = (0..n).map(|i| xq.q[i] as f64 * xq.d[i / 32] as f64).collect();
        let half = |v: f32| -> [u8; 2] {
            // a positive half near v: exponent 15 - k
            let bits: u16 = 0x3000 | ((v * 64.0) as u16 & 0x3FF);
            bits.to_le_bytes()
        };
        // IQ4_XS
        let mut row = vec![0u8; n / 256 * 136];
        for b in row.as_chunks_mut::<136>().0.iter_mut() {
            b[0..2].copy_from_slice(&half(0.3));
            for v in b[2..].iter_mut() {
                *v = rng(&mut s) as u8;
            }
        }
        let mut want = 0f64;
        for (bi, b) in row.as_chunks::<136>().0.iter().enumerate() {
            let d = f16(u16::from_le_bytes([b[0], b[1]])) as f64;
            let sh = u16::from_le_bytes([b[2], b[3]]);
            for ib in 0..8 {
                let ls = (((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) as i32) | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                for j in 0..16 {
                    let q = b[8 + 16 * ib + j];
                    let base = bi * 256 + ib * 32;
                    want += d * (ls - 32) as f64 * (KV[(q & 15) as usize] as f64 * xd[base + j] + KV[(q >> 4) as usize] as f64 * xd[base + 16 + j]);
                }
            }
        }
        for got in [dot_scalar(GType::IQ4XS, &row, &xq), dot(GType::IQ4XS, &row, &xq)] {
            assert!((got as f64 - want).abs() < 1e-3 * want.abs().max(1.0), "IQ4_XS {got} vs {want}");
        }
        // Q4_K
        let mut row = vec![0u8; n / 256 * 144];
        for b in row.as_chunks_mut::<144>().0.iter_mut() {
            b[0..2].copy_from_slice(&half(0.2));
            b[2..4].copy_from_slice(&half(0.1));
            for v in b[4..].iter_mut() {
                *v = rng(&mut s) as u8;
            }
        }
        let mut want = 0f64;
        for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
            let d = f16(u16::from_le_bytes([b[0], b[1]])) as f64;
            let dmin = f16(u16::from_le_bytes([b[2], b[3]])) as f64;
            for j in 0..4 {
                for half in 0..2 {
                    let sub = 2 * j + half;
                    let (s6, m6) = scale_min(sub, &b[4..16]);
                    for l in 0..32 {
                        let q = if half == 0 { b[16 + 32 * j + l] & 15 } else { b[16 + 32 * j + l] >> 4 };
                        want += (d * s6 as f64 * q as f64 - dmin * m6 as f64) * xd[bi * 256 + sub * 32 + l];
                    }
                }
            }
        }
        for got in [dot_scalar(GType::Q4K, &row, &xq), dot(GType::Q4K, &row, &xq)] {
            assert!((got as f64 - want).abs() < 1e-3 * want.abs().max(1.0), "Q4_K {got} vs {want}");
        }
    }

    #[test]
    fn the_pool_runs_every_task_once() {
        let p = Pool::new(4);
        for n in [0usize, 1, 3, 100] {
            let c: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            p.run(n, &|i| {
                c[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(c.iter().all(|v| v.load(Ordering::Relaxed) == 1));
        }
    }
}
