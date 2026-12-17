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
