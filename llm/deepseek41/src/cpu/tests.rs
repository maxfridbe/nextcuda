//! The products against the plain definitions (blocks.rs) on made-up blocks: every bit pattern of a block is a valid one
//! but for its half scales.

use super::blocks::{IQ1_M, IQ2_XS, IQ2_XXS, MXFP4, Q2_K};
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
        if ty == MXFP4 {
            // scales of 2^-9 to 2^-6 (the values go to 6 times that)
            for s in b.chunks_exact_mut(17) {
                s[0] = 118 + (next() % 4) as u8;
            }
            continue;
        }
        if ty == IQ1_M {
            // its half scale in the top nibbles of four words
            let h = 0x1c00 + (next() as u16 & 0x0fff);
            for i in 0..4 {
                b[49 + 2 * i] = (b[49 + 2 * i] & 0x0f) | ((h >> (4 * i)) as u8 & 0x0f) << 4;
            }
            continue;
        }
        for at in if ty == Q2_K { vec![80, 82] } else { vec![0] } {
            b[at..at + 2].copy_from_slice(&(0x1c00 + (next() as u16 & 0x0fff)).to_le_bytes());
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
    for ty in [IQ2_XXS, IQ2_XS, IQ1_M, MXFP4, Q2_K] {
        for cols in [4096, 2304, 512, 256] {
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
    for ty in [IQ2_XXS, IQ2_XS, MXFP4, Q2_K] {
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
    for (gu, down, n_ff, amp) in [(IQ2_XXS, Q2_K, 512, 4.0), (IQ2_XS, IQ1_M, 768, 4.0), (IQ1_M, IQ2_XS, 768, 1.0), (MXFP4, MXFP4, 768, 16.0)] {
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
            let h: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g.min(10.0) / (1.0 + (-g.min(10.0)).exp()) * u.clamp(-10.0, 10.0)).collect();
            mul(l.down, &es[e][2], d, &h).iter().enumerate().for_each(|(c, y)| want[row * d + c] += weight as f64 * y);
        }
    }
    let all = rows * n_ff * ne;
    assert!(clamped > 0 && clamped < all, "{l:?}: {clamped} of {all} clamped");
    let mut first = Vec::new();
    for threads in [1, 7] {
        let pool = Pool::new(threads);
        let mut out = vec![1f32; rows * d];
        // SAFETY: the experts above
        unsafe { experts(&pool, &jobs, &l, &x, &mut out) };
        let (mut e2, mut w2) = (0f64, 0f64);
        for (o, w) in out.iter().zip(&want) {
            e2 += (*o as f64 - w).powi(2);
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
fn the_leads_jobs_run_one_after_the_other_and_a_drop_waits() {
    let lead = super::Lead::new();
    let mut v = vec![0u64; 1000];
    for i in 1..=50u64 {
        // SAFETY: waited for, or dropped, before `v` is read.
        let d = unsafe { lead.start(Box::new(|| v.iter_mut().for_each(|x| *x += i))) };
        if i % 2 == 0 {
            d.wait();
        } else {
            drop(d);
        }
    }
    assert!(v.iter().all(|x| *x == 50 * 51 / 2));
}

#[test]
fn a_leads_panic_reaches_the_one_who_waits_and_the_lead_goes_on() {
    let lead = super::Lead::new();
    // SAFETY: nothing is borrowed.
    let d = unsafe { lead.start(Box::new(|| panic!("as asked"))) };
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.wait())).is_err());
    let mut ran = false;
    // SAFETY: waited for before `ran` is read.
    unsafe { lead.start(Box::new(|| ran = true)) }.wait();
    assert!(ran);
}

#[test]
fn the_sum_of_exponentials_is_the_plain_one() {
    let x: Vec<f32> = (0..1003).map(|i| (i * 37 % 101) as f32 * -0.2).collect();
    let want: f64 = x.iter().map(|x| (*x as f64).exp()).sum();
    assert!((super::sum_exp(&x, 0.0) as f64 / want - 1.0).abs() < 1e-5);
}

/// The host's rate on the model's expert shapes, out of cache: `cargo test --release -p nextcuda-llm-deepseek41 -- --ignored
/// --nocapture host_rate` (NS_DS41_CPU_THREADS threads, default 7)
#[test]
#[ignore]
fn host_rate() {
    let threads = std::env::var("NS_DS41_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let pool = Pool::new(threads);
    let mut next = rng(11);
    for (gu, down) in [(IQ2_XXS, IQ1_M), (IQ1_M, IQ1_M), (IQ2_XS, IQ2_XS), (IQ2_XXS, IQ2_XXS)] {
        let l = Layout { d: 5120, n_ff: 2304, gu, down, clamp: 10.0 };
        // 96 experts (about 800 MB): every token's 6 new to the caches
        let es: Vec<[Vec<u8>; 3]> = (0..96).map(|_| [matrix(gu, 2304, 5120, &mut next), matrix(gu, 2304, 5120, &mut next), matrix(down, 5120, 2304, &mut next)]).collect();
        let bytes: usize = es[0].iter().map(Vec::len).sum();
        for rows in [1usize, 4] {
            let x = floats(rows * 5120, &mut next);
            let mut y = vec![0f32; rows * 6 * 5120];
            let t0 = std::time::Instant::now();
            let n = 64;
            for k in 0..n {
                let jobs: Vec<Job> = (0..6 * rows).map(|j| {
                    let e = &es[(k * 6 + j / rows) % es.len()];
                    Job { gate: e[0].as_ptr(), up: e[1].as_ptr(), down: e[2].as_ptr(), weight: 1.0, row: j % rows }
                }).collect();
                // SAFETY: the experts above
                unsafe { expert_rows(&pool, &jobs, &l, &x, &mut y) };
            }
            let s = t0.elapsed().as_secs_f64() / n as f64;
            println!("{gu}/{down}, {rows} rows, {threads} threads: 6 experts ({:.1} MB) in {:.3} ms, {:.1} GB/s", 6.0 * bytes as f64 / 1e6, s * 1e3, 6.0 * bytes as f64 / s / 1e9);
        }
    }
}

/// The host's one-row expert products against a read-only control of the same bytes: the same pool, the same parts
/// (gate and up in ROWS-row chunks, then down), the same addresses, a cold set (every token's 6 experts new to the
/// caches). `cargo test --release -p nextcuda-llm-deepseek41 -- --ignored --nocapture host_vs_stream`
/// (NS_DS41_CPU_THREADS threads, default 7)
#[test]
#[ignore]
fn host_vs_stream() {
    let threads = std::env::var("NS_DS41_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let pool = Pool::new(threads);
    let mut next = rng(12);
    // a read of every byte of a part: 8-byte words summed (the compiler's vector loads), nothing written
    fn stream(p: *const u8, n: usize) -> u64 {
        // SAFETY: n bytes at p (the caller's), read as u64 where aligned
        let w = unsafe { std::slice::from_raw_parts(p as *const u64, n / 8) };
        w.iter().fold(0u64, |a, &v| a.wrapping_add(v))
    }
    for (gu, down) in [(IQ2_XXS, IQ1_M), (IQ1_M, IQ1_M), (IQ2_XS, IQ2_XS), (IQ2_XXS, IQ2_XXS)] {
        let (d, n_ff) = (5120, 2304);
        let l = Layout { d, n_ff, gu, down, clamp: 10.0 };
        let es: Vec<[Vec<u8>; 3]> = (0..96).map(|_| [matrix(gu, n_ff, d, &mut next), matrix(gu, n_ff, d, &mut next), matrix(down, d, n_ff, &mut next)]).collect();
        let bytes: usize = es[0].iter().map(Vec::len).sum();
        let x = floats(d, &mut next);
        let mut y = vec![0f32; 6 * d];
        let n = 64;
        let jobs_of = |k: usize| -> Vec<Job> {
            (0..6).map(|j| {
                let e = &es[(k * 6 + j) % es.len()];
                Job { gate: e[0].as_ptr(), up: e[1].as_ptr(), down: e[2].as_ptr(), weight: 1.0, row: 0 }
            }).collect()
        };
        let t0 = std::time::Instant::now();
        for k in 0..n {
            // SAFETY: the experts above
            unsafe { expert_rows(&pool, &jobs_of(k), &l, &x, &mut y) };
        }
        let real = t0.elapsed().as_secs_f64() / n as f64;
        let (rbg, rbd, uc, dc) = (blocks::row_bytes(gu, d), blocks::row_bytes(down, n_ff), n_ff / ROWS, d / ROWS);
        let sink = std::sync::atomic::AtomicU64::new(0);
        let t1 = std::time::Instant::now();
        for k in 0..n {
            let js = jobs_of(k);
            let jr = &js;
            let s = &sink;
            pool.run(6 * uc * 2, &|i| {
                let (g, c) = (i / (2 * uc), i % (2 * uc));
                let (m, c) = if c < uc { (jr[g].gate, c) } else { (jr[g].up, c - uc) };
                // SAFETY: chunk c of the matrix
                s.fetch_add(stream(unsafe { m.add(c * ROWS * rbg) }, ROWS * rbg), std::sync::atomic::Ordering::Relaxed);
            });
            pool.run(6 * dc, &|i| {
                // SAFETY: as above
                s.fetch_add(stream(unsafe { jr[i / dc].down.add(i % dc * ROWS * rbd) }, ROWS * rbd), std::sync::atomic::Ordering::Relaxed);
            });
        }
        let ctl = t1.elapsed().as_secs_f64() / n as f64;
        std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
        let mb = 6.0 * bytes as f64 / 1e6;
        println!("{gu}/{down}, {threads} threads, 6 experts ({mb:.1} MB): products {:.3} ms ({:.1} GB/s), read-only control {:.3} ms ({:.1} GB/s), products / control {:.2}",
                 real * 1e3, mb / 1e3 / real, ctl * 1e3, mb / 1e3 / ctl, real / ctl);
    }
}

/// The silo's IQ1_M table: every one of its 4096 entries the plain codebook's bytes plus the delta's +-1
#[cfg(target_arch = "x86_64")]
#[test]
fn the_silos_iq1m_table_is_the_plain_one_plus_the_delta() {
    for i in 0..4096usize {
        let (e, d) = (super::x86::GRID8.0[i & 2047], if i & 2048 != 0 { -1i32 } else { 1 });
        let f = super::silo::GRID8D.0[i];
        for j in 0..8 {
            assert_eq!(((f >> (8 * j)) & 0xff) as u8, ((((e >> (8 * j)) & 0xff) as i32 + d) & 0xff) as u8, "entry {i}, byte {j}");
        }
    }
}

/// The silo's kernels give the plain ones' bits (1 to 8 rows, rows with second parts, a tail block)
#[cfg(target_arch = "x86_64")]
#[test]
fn the_silos_kernels_give_the_plain_bits() {
    if !super::x86::available() {
        return;
    }
    let mut next = rng(7);
    for ty in [IQ1_M] {
        for cols in [5120, 2304, 768, 256] {
            let n = 40;
            let w = matrix(ty, n, cols, &mut next);
            let acts: Vec<Act> = (0..8).map(|r| {
                let mut x = floats(cols, &mut next);
                if r % 3 == 1 {
                    (0..cols).step_by(700).for_each(|i| x[i] *= 100.0);
                }
                Act::new(ty, &x, LOSS)
            }).collect();
            for r in 1..=8 {
                let x: Vec<&Act> = acts[..r].iter().collect();
                let (mut a, mut b) = (vec![vec![0f32; n]; r], vec![vec![0f32; n]; r]);
                let (oa, ob): (Vec<*mut f32>, Vec<*mut f32>) = (a.iter_mut().map(|v| v.as_mut_ptr()).collect(), b.iter_mut().map(|v| v.as_mut_ptr()).collect());
                let rb = blocks::row_bytes(ty, cols);
                // SAFETY: n rows each side; the features checked above
                unsafe {
                    super::x86::kernel(ty, r).unwrap()(w.as_ptr(), rb, n, cols, &x, &oa);
                    super::silo::kernel(ty, r).unwrap()(w.as_ptr(), rb, n, cols, &x, &ob);
                }
                assert_eq!(a, b, "type {ty}, {cols} columns, {r} rows");

            }
        }
    }
}

/// One-row IQ1_M products, plain against the silo, on real call sizes (1 and 2 experts, gate+up then down, a cold set):
/// `cargo test --release -p nextcuda-llm-deepseek41 -- --ignored --nocapture iq1m_silo_rate` (NS_DS41_CPU_THREADS, 7)
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore]
fn iq1m_silo_rate() {
    let threads = std::env::var("NS_DS41_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let pool = Pool::new(threads);
    let mut next = rng(13);
    let (d, n_ff) = (5120, 2304);
    let es: Vec<[Vec<u8>; 3]> = (0..96).map(|_| [matrix(IQ1_M, n_ff, d, &mut next), matrix(IQ1_M, n_ff, d, &mut next), matrix(IQ1_M, d, n_ff, &mut next)]).collect();
    let x = floats(d, &mut next);
    let xa = Act::new(IQ1_M, &x, LOSS);
    let h = Act::new(IQ1_M, &floats(n_ff, &mut next), LOSS);
    let (rbg, rbd) = (blocks::row_bytes(IQ1_M, d), blocks::row_bytes(IQ1_M, n_ff));
    for experts in [1usize, 2, 6] {
        for (name, k) in [("plain", super::x86::kernel(IQ1_M, 1).unwrap()), ("silo", super::silo::kernel(IQ1_M, 1).unwrap()), ("plain", super::x86::kernel(IQ1_M, 1).unwrap()), ("silo", super::silo::kernel(IQ1_M, 1).unwrap())] {
            let mut y = vec![0f32; experts * n_ff.max(d) * 3];
            let yo = Out(y.as_mut_ptr());
            let n = 200;
            let t0 = std::time::Instant::now();
            for it in 0..n {
                let js: Vec<&[Vec<u8>; 3]> = (0..experts).map(|e| &es[(it * experts + e) % es.len()]).collect();
                let jr = &js;
                let (uc, dc) = (n_ff / 256, d / 256);
                let (xr, hr) = (&xa, &h);
                // as expert_rows: gate and up in 256-row chunks, then down
                pool.run(experts * uc * 2, &|i| {
                    let (g, c) = (i / (2 * uc), i % (2 * uc));
                    let (m, c, o) = if c < uc { (&jr[g][0], c, 0) } else { (&jr[g][1], c - uc, 1) };
                    // SAFETY: chunk c of the matrix, its own outputs
                    unsafe { k(m.as_ptr().add(c * 256 * rbg), rbg, 256, d, &[xr], &[yo.at((g * 3 + o) * n_ff.max(d) + c * 256)]) };
                });
                pool.run(experts * dc, &|i| {
                    let (g, c) = (i / dc, i % dc);
                    // SAFETY: as above
                    unsafe { k(jr[g][2].as_ptr().add(c * 256 * rbd), rbd, 256, n_ff, &[hr], &[yo.at((g * 3 + 2) * n_ff.max(d) + c * 256)]) };
                });
            }
            let s = t0.elapsed().as_secs_f64() / n as f64;
            let mb = experts as f64 * es[0].iter().map(Vec::len).sum::<usize>() as f64 / 1e6;
            println!("IQ1_M, {experts} expert(s), {threads} threads, {name}: {:.3} ms ({:.1} GB/s)", s * 1e3, mb / 1e3 / s);
        }
    }
}

/// A wake (a run of no parts) leaves the pool as it was: the next runs do every part once, with and without a `start`
#[test]
fn a_wake_runs_nothing_and_the_next_run_everything() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let pool = Pool::new(4);
    for k in 0..200 {
        pool.wake();
        if k % 3 == 0 {
            pool.wake();
        }
        if k % 5 == 0 {
            pool.start(7, Box::new(|_| {}));
            pool.wake();
        }
        let hits: Vec<AtomicUsize> = (0..37).map(|_| AtomicUsize::new(0)).collect();
        pool.run(hits.len(), &|i| {
            hits[i].fetch_add(1, Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Relaxed) == 1), "round {k}");
    }
}

/// One-row calls give the same bits with the middle as a pool run, on the worker ending a group's gate/up (a countdown)
/// and on the caller: 1 to 6 unique experts, an expert used twice, and a multi-row call (always as a run)
#[test]
fn the_middle_anywhere_gives_the_same_bits() {
    let pool = Pool::new(4);
    let mut next = rng(21);
    let (d, n_ff) = (1024, 512);
    let l = Layout { d, n_ff, gu: IQ2_XXS, down: IQ1_M, clamp: 10.0 };
    let es: Vec<[Vec<u8>; 3]> = (0..6).map(|_| [matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ1_M, d, n_ff, &mut next)]).collect();
    let job = |e: usize, row: usize| Job { gate: es[e][0].as_ptr(), up: es[e][1].as_ptr(), down: es[e][2].as_ptr(), weight: 1.0, row };
    let cases: Vec<(usize, Vec<Job>)> = vec![
        (1, vec![job(0, 0)]),
        (1, vec![job(0, 0), job(1, 0)]),
        (1, (0..6).map(|e| job(e, 0)).collect()),
        (1, vec![job(2, 0), job(2, 0), job(3, 0)]),
        (3, vec![job(0, 0), job(0, 1), job(0, 2), job(4, 1)]),
    ];
    for (rows, jobs) in &cases {
        let x = floats(rows * d, &mut next);
        let mut want = vec![0f32; jobs.len() * d];
        // SAFETY: the experts above
        unsafe { expert_rows_with(&pool, jobs, &l, &x, &mut want, Mid::Run) };
        for how in [Mid::Last, Mid::Caller] {
            for _ in 0..20 {
                let mut y = vec![0f32; jobs.len() * d];
                // SAFETY: as above
                unsafe { expert_rows_with(&pool, jobs, &l, &x, &mut y, how) };
                assert!(y == want, "{} jobs, {rows} rows", jobs.len());
            }
        }
    }
}

/// One-row calls' expert products with the middle in each place, 1, 2 and 6 cold experts (IQ2_XXS / IQ1_M):
/// `cargo test --release -p nextcuda-llm-deepseek41 -- --ignored --nocapture middle_rate` (NS_DS41_CPU_THREADS, 7)
#[test]
#[ignore]
fn middle_rate() {
    let threads = std::env::var("NS_DS41_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let pool = Pool::new(threads);
    let mut next = rng(22);
    let (d, n_ff) = (5120, 2304);
    let l = Layout { d, n_ff, gu: IQ2_XXS, down: IQ1_M, clamp: 10.0 };
    let es: Vec<[Vec<u8>; 3]> = (0..96).map(|_| [matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ1_M, d, n_ff, &mut next)]).collect();
    let x = floats(d, &mut next);
    for experts in [1usize, 2, 6] {
        for round in 0..2 {
            for (name, how) in [("run", Mid::Run), ("last", Mid::Last), ("caller", Mid::Caller)] {
                let mut y = vec![0f32; experts * d];
                let n = 300;
                let mut took = 0f64;
                for k in 0..n {
                    let jobs: Vec<Job> = (0..experts).map(|j| {
                        let e = &es[(k * experts + j) % es.len()];
                        Job { gate: e[0].as_ptr(), up: e[1].as_ptr(), down: e[2].as_ptr(), weight: 1.0, row: 0 }
                    }).collect();
                    let t0 = std::time::Instant::now();
                    // SAFETY: the experts above
                    unsafe { expert_rows_with(&pool, &jobs, &l, &x, &mut y, how) };
                    took += t0.elapsed().as_secs_f64();
                    // (the decode gap between calls: the workers go to sleep as they do between layers)
                    std::thread::sleep(std::time::Duration::from_micros(300));
                }
                let s = took / n as f64;
                println!("round {round}, {experts} expert(s), {threads} threads, middle {name}: {:.1} us a call", s * 1e6);
            }
        }
    }
}

/// One-row calls of 1, 2 and 6 cold experts (IQ2_XXS / IQ1_M) with parts of 32 to 256 rows (NS_DS41_CPU_TILE's
/// choices): us a call and whether the outputs are the 256-row parts' bits; then the gate/up run alone, part by part
/// (which threads took parts, the wait for the first worker, the spread of the threads' last ends):
/// `cargo test --release -p nextcuda-llm-deepseek41 -- --ignored --nocapture tile_rate` (NS_DS41_CPU_THREADS, 7)
#[test]
#[ignore]
fn tile_rate() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let threads = std::env::var("NS_DS41_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let pool = Pool::new(threads);
    let mut next = rng(23);
    let (d, n_ff) = (5120, 2304);
    let l = Layout { d, n_ff, gu: IQ2_XXS, down: IQ1_M, clamp: 10.0 };
    let es: Vec<[Vec<u8>; 3]> = (0..96).map(|_| [matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ1_M, d, n_ff, &mut next)]).collect();
    let bytes: usize = es[0].iter().map(Vec::len).sum();
    let x = floats(d, &mut next);
    let jobs_of = |k: usize, n: usize| -> Vec<Job> {
        (0..n).map(|j| {
            let e = &es[(k * n + j) % es.len()];
            Job { gate: e[0].as_ptr(), up: e[1].as_ptr(), down: e[2].as_ptr(), weight: 1.0, row: 0 }
        }).collect()
    };
    for experts in [1usize, 2, 6] {
        let mut want = vec![0f32; experts * d];
        // SAFETY: the experts above
        unsafe { expert_rows_tiled(&pool, &jobs_of(0, experts), &l, &x, &mut want, Mid::Run, 256) };
        for round in 0..2 {
            for tile in [32usize, 64, 128, 256] {
                let mut y = vec![0f32; experts * d];
                // SAFETY: as above
                unsafe { expert_rows_tiled(&pool, &jobs_of(0, experts), &l, &x, &mut y, Mid::Run, tile) };
                let same = y.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
                let n = 300;
                let mut took = 0f64;
                for k in 1..=n {
                    let js = jobs_of(k, experts);
                    std::thread::sleep(std::time::Duration::from_micros(300));
                    let t0 = std::time::Instant::now();
                    // SAFETY: as above
                    unsafe { expert_rows_tiled(&pool, &js, &l, &x, &mut y, Mid::Run, tile) };
                    took += t0.elapsed().as_secs_f64();
                }
                let s = took / n as f64;
                println!("round {round}, {experts} expert(s), {threads} threads, parts of {tile:>3} rows: {:6.1} us a call, {:5.1} GB/s, bits {}",
                         s * 1e6, experts as f64 * bytes as f64 / s / 1e9, if same { "same" } else { "DIFF" });
            }
        }
    }
    // the gate/up run alone, part by part
    let act = Act::new(IQ2_XXS, &x, LOSS);
    let rb = blocks::row_bytes(IQ2_XXS, d);
    let t_ref = std::time::Instant::now();
    let ns = || t_ref.elapsed().as_nanos() as u64;
    thread_local!(static ID: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) });
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let tid = || ID.with(|c| { if c.get() == u64::MAX { c.set(NEXT_ID.fetch_add(1, Relaxed)); } c.get() });
    let caller = tid();
    for experts in [1usize, 2] {
        for tile in [64usize, 128, 256] {
            let uc = n_ff / tile;
            let parts = experts * 2 * uc;
            let (mut disp, mut spread, mut total, mut who) = (0f64, 0f64, 0f64, 0f64);
            let n = 200;
            for k in 1..=n {
                let js = jobs_of(k, experts);
                let mut out = vec![0f32; experts * 2 * n_ff];
                let o = Out(out.as_mut_ptr());
                let rec: Vec<[AtomicU64; 3]> = (0..parts).map(|_| [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]).collect();
                std::thread::sleep(std::time::Duration::from_micros(300));
                let t0 = ns();
                pool.run(parts, &|i| {
                    let s = ns();
                    let (g, c) = (i / (2 * uc), i % (2 * uc));
                    let (m, c) = if c < uc { (js[g].gate, c) } else { (js[g].up, c - uc) };
                    // SAFETY: chunk c of the matrix; this part's outputs
                    unsafe { rows(IQ2_XXS, m.add(c * tile * rb), tile, d, &[&act], &[o.at(i * tile)]) };
                    rec[i][0].store(s, Relaxed);
                    rec[i][1].store(ns(), Relaxed);
                    rec[i][2].store(tid(), Relaxed);
                });
                let t1 = ns();
                let mut last: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
                let mut first_worker = u64::MAX;
                for r in &rec {
                    let (s, e, t) = (r[0].load(Relaxed), r[1].load(Relaxed), r[2].load(Relaxed));
                    let v = last.entry(t).or_insert(0);
                    *v = (*v).max(e);
                    if t != caller {
                        first_worker = first_worker.min(s);
                    }
                }
                let (lo, hi) = (last.values().min().copied().unwrap_or(0), last.values().max().copied().unwrap_or(0));
                disp += first_worker.saturating_sub(t0) as f64;
                spread += (hi - lo) as f64;
                total += (t1 - t0) as f64;
                who += last.len() as f64;
            }
            let f = n as f64 * 1e3;
            println!("gate/up alone, {experts} expert(s), parts of {tile:>3} rows ({parts} parts): {:.1} us; first worker after {:.1} us; {:.1} threads took parts; last ends spread {:.1} us",
                     total / f, disp / f, who / n as f64, spread / f);
        }
    }
}

/// Warming the next layer's guessed host experts into the caches while the caller waits (idea: the router readback):
/// one-row calls of 1 and 2 cold experts (IQ2_XXS / IQ1_M, each expert one contiguous slot as the store's) after a
/// 500 us gap, the gap spent on nothing, on reading the call's own expert (a right guess), another one (a wrong guess),
/// with the main pool's workers or a pool of 1 or 2 warming threads; and the cores' clocks (scaling_cur_freq, cores
/// 0-6) meanwhile: `cargo test --release -p nextcuda-llm-deepseek41 -- --ignored --nocapture warm_rate`
#[test]
#[ignore]
fn warm_rate() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    let threads = std::env::var("NS_DS41_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let pool = Pool::new(threads);
    let mut next = rng(31);
    let (d, n_ff) = (5120, 2304);
    let l = Layout { d, n_ff, gu: IQ2_XXS, down: IQ1_M, clamp: 10.0 };
    let (gb, db) = (n_ff * blocks::row_bytes(IQ2_XXS, d), d * blocks::row_bytes(IQ1_M, n_ff));
    let slot = 2 * gb + db;
    // 128 experts (about 1.1 GB): far past the 24 MB L3
    let es: Vec<Vec<u8>> = (0..128).map(|_| {
        let mut v = matrix(IQ2_XXS, n_ff, d, &mut next);
        v.extend(matrix(IQ2_XXS, n_ff, d, &mut next));
        v.extend(matrix(IQ1_M, d, n_ff, &mut next));
        v
    }).collect();
    let x = floats(d, &mut next);
    let job = |e: usize| Job { gate: es[e].as_ptr(), up: es[e][gb..].as_ptr(), down: es[e][2 * gb..].as_ptr(), weight: 1.0, row: 0 };
    // the warm: 32 KB parts of the listed ranges, a line each read (cpu::warm's loop over several ranges)
    fn warm_list(p: &Pool, of: Vec<(usize, usize)>) {
        const PART: usize = 32 << 10;
        let idx: Vec<(usize, usize)> = of.iter().flat_map(|&(a, n)| (0..n.div_ceil(PART)).map(move |i| (a + i * PART, PART.min(n - i * PART)))).collect();
        p.start(idx.len(), Box::new(move |i| {
            let (a, n) = idx[i];
            let mut v = 0u8;
            for o in (0..n).step_by(64) {
                // SAFETY: inside the expert
                v ^= unsafe { ((a + o) as *const u8).read_volatile() };
            }
            std::hint::black_box(v);
        }));
    }
    // clocks: a sampler of cores 0-6
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (sum, cnt) = (std::sync::Arc::new(AtomicU64::new(0)), std::sync::Arc::new(AtomicU64::new(0)));
    let sampler = {
        let (stop, sum, cnt) = (stop.clone(), sum.clone(), cnt.clone());
        std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                for c in 0..7 {
                    if let Some(k) = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")).ok().and_then(|s| s.trim().parse::<u64>().ok()) {
                        sum.fetch_add(k, Relaxed);
                        cnt.fetch_add(1, Relaxed);
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        })
    };
    let (w1, w2) = (Pool::new(2), Pool::new(3));
    let mut want = vec![0f32; 2 * d];
    let mut e = 0usize;
    for experts in [1usize, 2] {
        // (name, pool: 0 main / 1 one thread / 2 two threads, what: 0 nothing, 1 the call's experts in full, 2 another
        // expert in full, 3 gate/up of the call's experts, 4 the first of the call's experts in full)
        let cases: Vec<(&str, usize, usize)> = if experts == 1 {
            vec![("nothing", 0, 0), ("spin only, main pool", 0, 5), ("right, main pool", 0, 1), ("right gate/up, main pool", 0, 3), ("wrong, main pool", 0, 2),
                 ("right, 1 thread", 1, 1), ("right, 2 threads", 2, 1), ("right gate/up, 2 threads", 2, 3), ("wrong, 2 threads", 2, 2)]
        } else {
            vec![("nothing", 0, 0), ("spin only, main pool", 0, 5), ("both right, main pool", 0, 1), ("first right, main pool", 0, 4), ("gate/up of both, main pool", 0, 3),
                 ("wrong, main pool", 0, 2), ("both right, 2 threads", 2, 1), ("wrong, 2 threads", 2, 2)]
        };
        for round in 0..2 {
            for &(name, wp, what) in &cases {
                let n = 200;
                let (mut took, mut gap_hz) = (0f64, 0f64);
                for _ in 0..n {
                    let js: Vec<Job> = (0..experts).map(|j| job((e + j) % es.len())).collect();
                    let other = (e + 64) % es.len();
                    e += experts;
                    let p: &Pool = [&pool, &w1, &w2][wp];
                    let all = |k: usize| (es[k].as_ptr() as usize, slot);
                    let gu = |k: usize| (es[k].as_ptr() as usize, 2 * gb);
                    let first = (e - experts) % es.len();
                    let of: Vec<(usize, usize)> = match what {
                        1 => (0..experts).map(|j| all((first + j) % es.len())).collect(),
                        2 => vec![all(other)],
                        3 => (0..experts).map(|j| gu((first + j) % es.len())).collect(),
                        4 => vec![all(first)],
                        _ => vec![],
                    };
                    let (s0, c0) = (sum.load(Relaxed), cnt.load(Relaxed));
                    if what == 5 {
                        // the workers kept busy without reading anything, until the products stop them
                        let stopped = std::sync::Arc::new(AtomicBool::new(false));
                        let st = stopped.clone();
                        p.start(64, Box::new(move |_| {
                            let t = std::time::Instant::now();
                            while t.elapsed() < std::time::Duration::from_micros(600) && !st.load(Relaxed) {
                                std::hint::spin_loop();
                            }
                        }));
                        std::thread::sleep(std::time::Duration::from_micros(500));
                        stopped.store(true, Relaxed);
                    } else if !of.is_empty() {
                        warm_list(p, of);
                    }
                    if what != 5 {
                        std::thread::sleep(std::time::Duration::from_micros(500));
                    }
                    // the warm stopped and joined before the products (Pool::wake stops a start)
                    if wp != 0 && what != 0 {
                        p.wake();
                    }
                    let (s1, c1) = (sum.load(Relaxed), cnt.load(Relaxed));
                    if c1 > c0 {
                        gap_hz += (s1 - s0) as f64 / (c1 - c0) as f64;
                    }
                    let mut y = vec![0f32; experts * d];
                    let t0 = std::time::Instant::now();
                    // SAFETY: the experts above
                    unsafe { expert_rows_tiled(&pool, &js, &l, &x, &mut y, Mid::Run, 256) };
                    took += t0.elapsed().as_secs_f64();
                    std::hint::black_box(&y);
                    want[..experts * d].copy_from_slice(&y);
                }
                let s = took / n as f64;
                println!("round {round}, {experts} expert(s): {name:<28} {:6.1} us a call ({:5.1} GB/s); clocks in the gap {:.2} GHz",
                         s * 1e6, experts as f64 * slot as f64 / s / 1e9, gap_hz / n as f64 / 1e6);
            }
        }
    }
    stop.store(true, Relaxed);
    sampler.join().unwrap();
}

/// One-row calls of 1 and 2 cold experts after gaps of 300 to 1200 us (the router readback between two layers' host
/// calls), with this process's NS_DS41_POOL_SPIN: us a call. Run once per spin value:
/// `NS_DS41_POOL_SPIN=1000 cargo test --release -p nextcuda-llm-deepseek41 -- --ignored --nocapture spin_rate`
#[test]
#[ignore]
fn spin_rate() {
    let threads = std::env::var("NS_DS41_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let spin = std::env::var("NS_DS41_POOL_SPIN").unwrap_or_else(|_| "200".into());
    let pool = Pool::new(threads);
    let mut next = rng(41);
    let (d, n_ff) = (5120, 2304);
    let l = Layout { d, n_ff, gu: IQ2_XXS, down: IQ1_M, clamp: 10.0 };
    let es: Vec<[Vec<u8>; 3]> = (0..96).map(|_| [matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ1_M, d, n_ff, &mut next)]).collect();
    let x = floats(d, &mut next);
    let mut k = 0usize;
    for experts in [1usize, 2] {
        for gap in [300u64, 500, 800, 1200] {
            let n = 300;
            let mut took = 0f64;
            let cpu0 = cpu_jiffies();
            let mut y = vec![0f32; experts * d];
            for _ in 0..n {
                let jobs: Vec<Job> = (0..experts).map(|j| {
                    let e = &es[(k + j) % es.len()];
                    Job { gate: e[0].as_ptr(), up: e[1].as_ptr(), down: e[2].as_ptr(), weight: 1.0, row: 0 }
                }).collect();
                k += experts;
                std::thread::sleep(std::time::Duration::from_micros(gap));
                let t0 = std::time::Instant::now();
                // SAFETY: the experts above
                unsafe { expert_rows(&pool, &jobs, &l, &x, &mut y) };
                took += t0.elapsed().as_secs_f64();
            }
            let cpu = (cpu_jiffies() - cpu0) as f64 * 1e4 / n as f64;
            println!("spin {spin} us, {experts} expert(s), gap {gap:>4} us: {:6.1} us a call, cpu {cpu:6.0} us a call", took / n as f64 * 1e6);
        }
    }
}

/// This process's utime + stime, in jiffies (100 a second)
fn cpu_jiffies() -> u64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let r: Vec<&str> = s.rsplit_once(") ").unwrap().1.split(' ').collect();
    r[11].parse::<u64>().unwrap() + r[12].parse::<u64>().unwrap()
}

/// Bytes `len`, 2 MiB aligned, MADV_HUGEPAGE asked for when `huge` (transparent huge pages in madvise mode), all touched
fn arena(len: usize, huge: bool) -> &'static mut [u8] {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    let lay = std::alloc::Layout::from_size_align(len.next_multiple_of(2 << 20), 2 << 20).unwrap();
    // SAFETY: a fresh allocation of that layout, leaked (a bench)
    unsafe {
        let p = std::alloc::alloc(lay);
        if huge {
            madvise(p.cast(), lay.size(), 14);
        }
        std::ptr::write_bytes(p, 1, lay.size());
        std::slice::from_raw_parts_mut(p, len)
    }
}

/// The host experts, offline: (1) streaming read bandwidth by threads, 4 KiB pages against transparent huge pages;
/// (2) one-row expert calls (the model's shape: IQ2_XXS gate/up 5120 x 2304, IQ1_M down) of 1 to 4 experts, cold (96
/// experts, 830 MB, past the L3) against hot (the same experts again, in the L3), 4 KiB against huge pages, in GB/s of
/// the experts' bytes; (3) a gate/up + down call by hand, each thread's last part's end: how unevenly they finish.
/// `NS_DS41_CPU_THREADS=14 NS_DS41_HOST_INLINE=1 NS_DS41_CPU_SILO=1 cargo test --release -p nextcuda-llm-deepseek41 -- --ignored --nocapture host_profile`
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore]
fn host_profile() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let threads = std::env::var("NS_DS41_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(14);
    // (1) streaming reads
    let len = 2usize << 30;
    for huge in [false, true] {
        let buf: &[u8] = arena(len, huge);
        for t in [1usize, 4, 8, threads] {
            let pool = Pool::new(t);
            let chunk = 1 << 20;
            let sink = AtomicU64::new(0);
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                pool.run(len / chunk, &|i| {
                    let s = &buf[i * chunk..(i + 1) * chunk];
                    let (pre, mid, _) = unsafe { s.align_to::<[u64; 8]>() };
                    assert!(pre.is_empty());
                    let mut acc = [0u64; 8];
                    for v in mid {
                        for k in 0..8 {
                            acc[k] ^= v[k];
                        }
                    }
                    sink.fetch_xor(acc.iter().fold(0, |a, b| a ^ b), Relaxed);
                });
                best = best.min(t0.elapsed().as_secs_f64());
            }
            println!("stream read, {} pages, {t:>2} threads: {:5.1} GB/s ({})", if huge { "huge" } else { "4K" }, len as f64 / best / 1e9, sink.load(Relaxed) & 1);
        }
    }
    let ahp = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    println!("{}", ahp.lines().filter(|l| l.starts_with("AnonHugePages")).collect::<Vec<_>>().join(" "));
    // (2) expert calls
    let pool = Pool::new(threads);
    let mut next = rng(77);
    let (d, n_ff) = (5120, 2304);
    let l = Layout { d, n_ff, gu: IQ2_XXS, down: IQ1_M, clamp: 10.0 };
    let proto: Vec<[Vec<u8>; 3]> = (0..96).map(|_| [matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ2_XXS, n_ff, d, &mut next), matrix(IQ1_M, d, n_ff, &mut next)]).collect();
    let eb: usize = proto[0].iter().map(Vec::len).sum();
    println!("an expert: {:.2} MB (gate {} + up {} + down {})", eb as f64 / 1e6, proto[0][0].len(), proto[0][1].len(), proto[0][2].len());
    let x = floats(d, &mut next);
    for huge in [false, true] {
        let ar = arena(96 * eb.next_multiple_of(4096), huge);
        let mut at = Vec::new();
        for (i, e) in proto.iter().enumerate() {
            let base = i * eb.next_multiple_of(4096);
            let mut o = base;
            let mut ps = [std::ptr::null::<u8>(); 3];
            for k in 0..3 {
                ar[o..o + e[k].len()].copy_from_slice(&e[k]);
                ps[k] = ar[o..].as_ptr();
                o += e[k].len();
            }
            at.push(ps);
        }
        for experts in [1usize, 2, 3, 4] {
            for (name, cold) in [("cold", true), ("hot", false)] {
                PIECES.iter().for_each(|p| p.store(0, Relaxed));
                let n = 300;
                let mut y = vec![0f32; experts * d];
                let mut k = 0usize;
                let mut took = 0f64;
                for _ in 0..n {
                    let jobs: Vec<Job> = (0..experts).map(|j| {
                        let e = at[if cold { (k + j) % 96 } else { j }];
                        Job { gate: e[0], up: e[1], down: e[2], weight: 1.0, row: 0 }
                    }).collect();
                    k += experts;
                    std::thread::sleep(std::time::Duration::from_micros(400));
                    let t0 = std::time::Instant::now();
                    // SAFETY: the experts above
                    unsafe { expert_rows(&pool, &jobs, &l, &x, &mut y) };
                    took += t0.elapsed().as_secs_f64();
                }
                let s = took / n as f64;
                let pc: Vec<String> = PIECES[..4].iter().map(|p| format!("{:.0}", p.load(Relaxed) as f64 / n as f64 / 1e3)).collect();
                println!("{} pages, {experts} expert(s), {name}: {:6.1} us a call, {:5.1} GB/s; pieces act/gate-up/middle/down us {}", if huge { "huge" } else { "4K" }, s * 1e6, (experts * eb) as f64 / s / 1e9, pc.join("/"));
            }
        }
        // (3) the threads' finish spread, a gate/up run and a down run by hand (as expert_rows: 256-row parts)
        let ends: Vec<AtomicU64> = (0..64).map(|_| AtomicU64::new(0)).collect();
        let gk = super::silo::kernel(IQ2_XXS, 1).or_else(|| super::x86::kernel(IQ2_XXS, 1)).unwrap();
        let dk = super::silo::kernel(IQ1_M, 1).or_else(|| super::x86::kernel(IQ1_M, 1)).unwrap();
        let xa = Act::new(IQ2_XXS, &x, LOSS);
        let ha = Act::new(IQ1_M, &floats(n_ff, &mut next), LOSS);
        let (rbg, rbd) = (blocks::row_bytes(IQ2_XXS, d), blocks::row_bytes(IQ1_M, n_ff));
        let id = AtomicU64::new(0);
        thread_local!(static ME: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) });
        for experts in [1usize, 2, 3] {
            let (mut sg, mut sd, mut pg, mut pd) = (0f64, 0f64, 0f64, 0f64);
            let n = 200;
            let mut y = vec![0f32; experts * 3 * d];
            let yo = Out(y.as_mut_ptr());
            for it in 0..n {
                let js: Vec<[usize; 3]> = (0..experts).map(|e| at[(it * experts + e) % 96].map(|p| p as usize)).collect();
                let jr = &js;
                std::thread::sleep(std::time::Duration::from_micros(400));
                let (uc, dc) = (n_ff / 256, d / 256);
                for phase in 0..2 {
                    ends.iter().for_each(|e| e.store(0, Relaxed));
                    let t0 = std::time::Instant::now();
                    let f = |i: usize| {
                        // SAFETY: part i's rows of its expert's matrix, its own outputs
                        unsafe {
                            if phase == 0 {
                                let (g, c) = (i / (2 * uc), i % (2 * uc));
                                let (m, c, o) = if c < uc { (jr[g][0], c, 0) } else { (jr[g][1], c - uc, 1) };
                                gk((m as *const u8).add(c * 256 * rbg), rbg, 256, d, &[&xa], &[yo.at((g * 3 + o) * d + c * 256)]);
                            } else {
                                let (g, c) = (i / dc, i % dc);
                                dk((jr[g][2] as *const u8).add(c * 256 * rbd), rbd, 256, n_ff, &[&ha], &[yo.at((g * 3 + 2) * d + c * 256)]);
                            }
                        }
                        let me = ME.with(|m| {
                            if m.get() == u64::MAX {
                                m.set(id.fetch_add(1, Relaxed));
                            }
                            m.get()
                        });
                        ends[me as usize % 64].fetch_max(t0.elapsed().as_nanos() as u64, Relaxed);
                    };
                    pool.run(if phase == 0 { experts * uc * 2 } else { experts * dc }, &f);
                    let total = t0.elapsed().as_secs_f64();
                    let mut e: Vec<u64> = ends.iter().map(|e| e.load(Relaxed)).filter(|&v| v > 0).collect();
                    e.sort_unstable();
                    let spread = (e[e.len() - 1] - e[e.len() / 2]) as f64 * 1e-9;
                    if phase == 0 {
                        sg += spread;
                        pg += total;
                    } else {
                        sd += spread;
                        pd += total;
                    }
                }
            }
            let nf = n as f64;
            println!("{} pages, {experts} expert(s) by hand: gate/up {:.0} us ({} parts over {threads} threads), last thread {:.0} us after the median one; down {:.0} us ({} parts), last {:.0} us after the median",
                     if huge { "huge" } else { "4K" }, pg / nf * 1e6, experts * 18, sg / nf * 1e6, pd / nf * 1e6, experts * 20, sd / nf * 1e6);
        }
    }
    let ahp = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    println!("{}", ahp.lines().filter(|l| l.starts_with("AnonHugePages")).collect::<Vec<_>>().join(" "));
}
