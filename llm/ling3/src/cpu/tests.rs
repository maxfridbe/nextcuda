//! The products against the plain definitions (blocks.rs) on made-up blocks: every bit pattern of a block is a valid one
//! but for its half scales.

use super::blocks::{IQ2_S, IQ2_XS, IQ2_XXS};
use super::*;

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut r = seed | 1;
    move || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r
    }
}

fn floats(n: usize, next: &mut impl FnMut() -> u64) -> Vec<f32> {
    (0..n).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect()
}

fn matrix(ty: i32, rows: usize, cols: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
    let mut w: Vec<u8> = (0..rows * blocks::row_bytes(ty, cols)).map(|_| (next() >> 32) as u8).collect();
    for b in w.chunks_exact_mut(blocks::block(ty).unwrap()) {
        // scales of 2^-8 to 2^-5
        {
            b[..2].copy_from_slice(&(0x1c00 + (next() as u16 & 0x0fff)).to_le_bytes());
        }
    }
    w
}

/// what a product of the quantized activation should be, in double
fn plain(ty: i32, row: &[u8], a: &Act, cols: usize) -> f64 {
    let mut v = vec![0f32; cols];
    blocks::dequant(ty, row, &mut v);
    assert!(v.iter().all(|v| v.is_finite()));
    v.iter().enumerate().map(|(i, w)| *w as f64 * a.value(i)).sum()
}

#[test]
fn products_match_the_plain_definition() {
    let mut next = rng(99);
    for ty in [IQ2_XXS, IQ2_XS, IQ2_S] {
        for cols in [4096, 1280, 512, 256] {
            let n = 24;
            let w = matrix(ty, n, cols, &mut next);
            let rb = blocks::row_bytes(ty, cols);
            let acts: Vec<Act> = (0..11)
                .map(|r| {
                    // the last row all at its largest value: the widest sums
                    let mut x = if r == 10 { vec![1.0; cols] } else { floats(cols, &mut next) };
                    // some rows with single values far above the others, whose blocks take a second part
                    if r % 3 == 1 {
                        (0..cols).step_by(700).for_each(|i| x[i] *= 100.0);
                    }
                    Act::new(ty, &x, LOSS)
                })
                .collect();
            let mut alone = Vec::new();
            for r in 1..=acts.len() {
                let x: Vec<&Act> = acts[acts.len() - r..].iter().collect();
                let mut y = vec![vec![0f32; n]; r];
                let out: Vec<*mut f32> = y.iter_mut().map(|v| v.as_mut_ptr()).collect();
                // SAFETY: n rows each side
                unsafe { rows(ty, w.as_ptr(), n, cols, &x, &out) };
                for (y, x) in y.iter().zip(&x) {
                    let want: Vec<f64> = (0..n).map(|i| plain(ty, &w[i * rb..(i + 1) * rb], x, cols)).collect();
                    let top = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                    for (i, (y, want)) in y.iter().zip(&want).enumerate() {
                        assert!((*y as f64 - want).abs() <= 3e-6 * top, "type {ty}, {cols} columns, {r} rows, row {i}: {y} for {want}");
                    }
                }
                // the same bits alone and beside others
                let last = y.pop().unwrap();
                if r == 1 {
                    alone = last;
                } else {
                    assert_eq!(last, alone);
                }
            }
        }
    }
}

#[test]
fn a_block_with_an_outlier_keeps_its_small_values() {
    let mut next = rng(3);
    for ty in [IQ2_XXS, IQ2_XS, IQ2_S] {
        let mut x = floats(4096, &mut next);
        x[700] = 70.0;
        x[4095] = 40.0;
        let off = |a: &Act| {
            let e: f64 = x.iter().enumerate().map(|(i, v)| (*v as f64 - a.value(i)).powi(2)).sum();
            (e / x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>()).sqrt()
        };
        let (one, two) = (Act::new(ty, &x, f32::INFINITY), Act::new(ty, &x, LOSS));
        assert_eq!((one.parts().1, two.parts()), (0, (16, 2)));
        assert!(off(&two) < 0.2 * off(&one), "{} then {}", off(&one), off(&two));
        let none = Act::new(ty, &[0.0; 512], LOSS);
        assert!((0..512).all(|i| none.value(i) == 0.0));
    }
}

#[test]
fn the_exponential_is_the_exponential() {
    for i in -86_900..86_900 {
        let x = i as f32 * 0.001;
        let (got, want) = (exp(x) as f64, (x as f64).exp());
        assert!((got / want - 1.0).abs() < 3e-7, "{x}: {got} for {want}");
    }
}

#[test]
fn experts_match_float_arithmetic() {
    // (the inputs' size such that some of the middle meets the clamp)
    for (gu, down, n_ff, amp) in [(IQ2_XXS, IQ2_S, 512, 4.0), (IQ2_XS, IQ2_XXS, 768, 4.0), (IQ2_S, IQ2_XS, 1280, 4.0)] {
        experts_of(Layout { d: 1024, n_ff, gu, down, clamp: 10.0 }, amp);
    }
}

fn experts_of(l: Layout, amp: f32) {
    let (d, n_ff, rows, ne) = (l.d, l.n_ff, 3, 5);
    let mut next = rng(5);
    let x: Vec<f32> = floats(rows * d, &mut next).iter().map(|v| v * amp).collect();
    let es: Vec<[Vec<u8>; 3]> = (0..ne).map(|_| [matrix(l.gu, n_ff, d, &mut next), matrix(l.gu, n_ff, d, &mut next), matrix(l.down, d, n_ff, &mut next)]).collect();
    let mut jobs = Vec::new();
    let mut want = vec![1f64; rows * d];
    let mul = |ty: i32, w: &[u8], n: usize, x: &[f64]| -> Vec<f64> {
        let mut v = vec![0f32; n * x.len()];
        blocks::dequant(ty, w, &mut v);
        v.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
    };
    let mut clamped = 0;
    for e in 0..ne {
        for row in 0..rows {
            if (e + row) % 3 == 0 {
                continue;
            }
            let weight = 0.1 + e as f32;
            jobs.push(Job { gate: es[e][0].as_ptr(), up: es[e][1].as_ptr(), down: es[e][2].as_ptr(), weight, row });
            let xr: Vec<f64> = x[row * d..(row + 1) * d].iter().map(|v| *v as f64).collect();
            let (g, u) = (mul(l.gu, &es[e][0], n_ff, &xr), mul(l.gu, &es[e][1], n_ff, &xr));
            clamped += u.iter().filter(|v| v.abs() > 10.0).count();
            let h: Vec<f64> = g.iter().zip(&u).map(|(g, u)| (g / (1.0 + (-g).exp())).min(10.0) * u.clamp(-10.0, 10.0)).collect();
            mul(l.down, &es[e][2], d, &h).iter().enumerate().for_each(|(c, y)| want[row * d + c] += weight as f64 * y);
        }
    }
    let all = rows * n_ff * ne;
    assert!(clamped > 0 && clamped < all, "{l:?}: {clamped} of {all} clamped");
    let mut first = Vec::new();
    for threads in [1, 7] {
        let pool = Pool::new(threads);
        let mut out = vec![FIX as i64; rows * d];
        // SAFETY: the experts above
        unsafe { experts(&pool, &jobs, &l, &x, &[0, 1, 2], &mut out) };
        let out: Vec<f64> = out.iter().map(|v| *v as f64 / FIX).collect();
        let (mut e2, mut w2) = (0f64, 0f64);
        for (o, w) in out.iter().zip(&want) {
            e2 += (*o - w).powi(2);
            w2 += w * w;
        }
        // what the 8-bit activations leave
        assert!((e2 / w2).sqrt() < 0.02, "{}", (e2 / w2).sqrt());
        if threads == 1 {
            first = out;
        } else {
            assert_eq!(first, out);
        }
    }
}

#[test]
fn a_pool_runs_every_part_once() {
    let pool = Pool::new(7);
    for n in [1, 3, 1000] {
        for _ in 0..200 {
            let c: Vec<std::sync::atomic::AtomicUsize> = (0..n).map(|_| 0.into()).collect();
            pool.run(n, &|i| {
                c[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            });
            assert!(c.iter().all(|c| c.load(std::sync::atomic::Ordering::Relaxed) == 1));
        }
    }
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.run(9, &|i| assert!(i != 4)))).is_err());
}

#[test]
fn work_aside_ends_at_the_next_run() {
    use std::sync::atomic::{AtomicUsize, Ordering::*};
    let pool = Pool::new(3);
    let begun = std::sync::Arc::new(AtomicUsize::new(0));
    for k in 0..200 {
        let b = begun.clone();
        pool.start(1000, Box::new(move |_| {
            b.fetch_add(1, SeqCst);
        }));
        if k % 3 == 0 {
            std::thread::yield_now();
        }
        let n = AtomicUsize::new(0);
        pool.run(17, &|_| {
            n.fetch_add(1, SeqCst);
        });
        assert_eq!(n.load(SeqCst), 17);
        let now = begun.load(SeqCst);
        std::thread::yield_now();
        assert_eq!(begun.load(SeqCst), now, "a part aside after the run that ended it");
    }
    assert!(begun.load(SeqCst) <= 200_000);
}


#[test]
fn no_bound_is_the_plain_silu() {
    let (mut g, u) = (vec![50.0f32, -3.0, 0.5, 200.0], vec![-40.0f32, 2.0, 1.0, 30.0]);
    let want: Vec<f64> = g.iter().zip(&u).map(|(g, u)| *g as f64 / (1.0 + (-*g as f64).exp()) * *u as f64).collect();
    middle(&mut g, &u, f32::INFINITY);
    for (g, w) in g.iter().zip(want) {
        assert!((*g as f64 - w).abs() <= 1e-6 * w.abs(), "{g} for {w}");
    }
}

/// The host's rate on the model's expert shapes, out of cache: `cargo test --release -p nextcuda-llm-ling3 -- --ignored --nocapture
/// host_rate` (NS_LING3_CPU_THREADS threads, default 7)
#[test]
#[ignore]
fn host_rate() {
    let threads = std::env::var("NS_LING3_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let pool = Pool::new(threads);
    let mut next = rng(11);
    let (d, ff) = (4096, 1280);
    for (gu, down) in [(IQ2_XXS, IQ2_XXS), (IQ2_XS, IQ2_XXS), (IQ2_S, IQ2_XXS), (IQ2_S, IQ2_S)] {
        let l = Layout { d, n_ff: ff, gu, down, clamp: 10.0 };
        // 192 experts (about 900 MB): every token's 8 new to the caches
        let es: Vec<[Vec<u8>; 3]> = (0..192).map(|_| [matrix(gu, ff, d, &mut next), matrix(gu, ff, d, &mut next), matrix(down, d, ff, &mut next)]).collect();
        let bytes: usize = es[0].iter().map(Vec::len).sum();
        for (rows, each) in [(1usize, 8usize), (1, 6), (1, 2), (8, 8)] {
            let x = floats(rows * d, &mut next);
            let mut y = vec![0f32; rows * each * d];
            let t0 = std::time::Instant::now();
            let n = 96;
            for k in 0..n {
                let jobs: Vec<Job> = (0..each * rows).map(|j| {
                    let e = &es[(k * each + j / rows) % es.len()];
                    Job { gate: e[0].as_ptr(), up: e[1].as_ptr(), down: e[2].as_ptr(), weight: 1.0, row: j % rows }
                }).collect();
                // SAFETY: the experts above
                unsafe { expert_rows(&pool, &jobs, &l, &x, &mut y) };
            }
            let s = t0.elapsed().as_secs_f64() / n as f64;
            println!("{gu}/{down}, {rows} rows, {threads} threads: {each} experts ({:.1} MB) in {:.3} ms, {:.1} GB/s", each as f64 * bytes as f64 / 1e6, s * 1e3, each as f64 * bytes as f64 / s / 1e9);
        }
    }
}

/// What the RAM gives to plain reads, and to the products of experts one after the other over the same memory: with small pages and huge ones
/// (`-- --ignored --nocapture ram_rate`)
#[test]
#[ignore]
#[cfg(target_arch = "x86_64")]
fn ram_rate() {
    use std::arch::x86_64::*;
    extern "C" {
        fn madvise(p: *mut core::ffi::c_void, n: usize, advice: i32) -> i32;
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn read(p: *const u8, n: usize) -> i64 {
        let mut s = _mm512_setzero_si512();
        for i in (0..n).step_by(64) {
            s = _mm512_xor_si512(s, _mm512_load_si512(p.add(i).cast()));
        }
        _mm512_reduce_add_epi64(s)
    }
    let threads = std::env::var("NS_LING3_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let pool = Pool::new(threads);
    let bytes = 3usize << 30;
    for huge in [false, true] {
        let l = std::alloc::Layout::from_size_align(bytes, 2 << 20).unwrap();
        // SAFETY: a plain allocation, written before it is read, freed at the end.
        unsafe {
            let p = std::alloc::alloc(l);
            // MADV_HUGEPAGE, MADV_NOHUGEPAGE
            madvise(p.cast(), bytes, if huge { 14 } else { 15 });
            // (whole IQ2_XXS blocks with small scales)
            let mut next = rng(5);
            let m = matrix(IQ2_XXS, 1280, 4096, &mut next);
            for i in 0..bytes / m.len() {
                std::ptr::copy_nonoverlapping(m.as_ptr(), p.add(i * m.len()), m.len());
            }
            let base = p as usize;
            for part in [64 << 10, 1 << 20] {
                let n = bytes / part;
                let t = std::time::Instant::now();
                let sum = std::sync::atomic::AtomicI64::new(0);
                pool.run(n, &|i| { sum.fetch_add(read((base + i * part) as *const u8, part), std::sync::atomic::Ordering::Relaxed); });
                println!("huge {huge}: reads of {} KB: {:.1} GB/s ({})", part >> 10, bytes as f64 / t.elapsed().as_secs_f64() / 1e9, sum.into_inner() & 1);
            }
            let lay = Layout { d: 4096, n_ff: 1280, gu: IQ2_XXS, down: IQ2_XXS, clamp: 10.0 };
            let x = floats(4096, &mut next);
            for each in [2usize, 4, 8] {
                let mut y = vec![0f32; each * 4096];
                let n = bytes / m.len() / 3 / each;
                let t = std::time::Instant::now();
                for k in 0..n {
                    let jobs: Vec<Job> = (0..each).map(|j| {
                        let e = (base + (k * each + j) * 3 * m.len()) as *const u8;
                        Job { gate: e, up: e.add(m.len()), down: e.add(2 * m.len()), weight: 1.0, row: 0 }
                    }).collect();
                    expert_rows(&pool, &jobs, &lay, &x, &mut y);
                }
                println!("huge {huge}: {each} experts a call: {:.1} GB/s", (n * each * 3 * m.len()) as f64 / t.elapsed().as_secs_f64() / 1e9);
            }
            std::alloc::dealloc(p, l);
        }
    }
}

#[test]
fn fixed_point_rounds_as_the_card_does() {
    let y = [1.5f32, -2.25e-11, 3.7e-12, 7.275_957_6e-12, -2.182_787_3e-11, 40000.0, 0.1];
    let mut o = [0i64; 7];
    add_fixed(&mut o, &y, 1.0);
    for (o, y) in o.iter().zip(y) {
        assert_eq!(*o, (y as f64 * FIX).round_ties_even() as i64, "{y}");
    }
}
