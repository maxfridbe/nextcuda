//! The products against the plain definitions (blocks.rs) on made-up blocks: every bit pattern of a block is a valid one
//! but for its half scales.

use super::blocks::{IQ2_XXS, Q2_K};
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
    v.iter().enumerate().map(|(i, w)| *w as f64 * a.value(i)).sum()
}

#[test]
fn products_match_the_plain_definition() {
    let mut next = rng(99);
    for ty in [IQ2_XXS, Q2_K] {
        for cols in [4096, 2048, 512] {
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
    for ty in [IQ2_XXS, Q2_K] {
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
    let l = Layout { d: 1024, n_ff: 512, gu: IQ2_XXS, down: Q2_K, clamp: 10.0 };
    let (d, n_ff, rows, ne) = (l.d, l.n_ff, 3, 5);
    let mut next = rng(5);
    let x: Vec<f32> = floats(rows * d, &mut next).iter().map(|v| v * 4.0).collect();
    let es: Vec<[Vec<u8>; 3]> = (0..ne).map(|_| [matrix(l.gu, n_ff, d, &mut next), matrix(l.gu, n_ff, d, &mut next), matrix(l.down, d, n_ff, &mut next)]).collect();
    let flat: Vec<Vec<u8>> = es.iter().map(|e| e.concat()).collect();
    assert_eq!(flat[0].len(), l.at().2);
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
            jobs.push(Job { w: flat[e].as_ptr(), weight, row });
            let xr: Vec<f64> = x[row * d..(row + 1) * d].iter().map(|v| *v as f64).collect();
            let (g, u) = (mul(l.gu, &es[e][0], n_ff, &xr), mul(l.gu, &es[e][1], n_ff, &xr));
            clamped += u.iter().filter(|v| v.abs() > 10.0).count();
            let h: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g.min(10.0) / (1.0 + (-g.min(10.0)).exp()) * u.clamp(-10.0, 10.0)).collect();
            mul(l.down, &es[e][2], d, &h).iter().enumerate().for_each(|(c, y)| want[row * d + c] += weight as f64 * y);
        }
    }
    assert!(clamped > 0, "the clamp is not tested");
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

/// What reading the next experts in the idle time before them is worth: `cargo test --release -- --ignored --nocapture ahead`
#[test]
#[ignore]
fn ahead() {
    let l = Layout { d: 4096, n_ff: 2048, gu: IQ2_XXS, down: Q2_K, clamp: 10.0 };
    let bytes = l.at().2;
    let mut next = rng(11);
    let one = [matrix(l.gu, l.n_ff, l.d, &mut next), matrix(l.gu, l.n_ff, l.d, &mut next), matrix(l.down, l.d, l.n_ff, &mut next)].concat();
    let ne = 256;
    let mut all = vec![0u8; ne * bytes];
    all.chunks_exact_mut(bytes).for_each(|c| c.copy_from_slice(&one));
    let x = floats(l.d, &mut next);
    let pool = Pool::new(7);
    let mut out = vec![0f32; l.d];
    for idle in [600u64, 1500] {
        for warm in 0..=4 {
            let mut s = 0.0;
            for layer in 0..200 {
                let w: Vec<*const u8> = (0..4).map(|i| all[(layer * 4 + i) * 37 % ne * bytes..].as_ptr()).collect();
                // SAFETY: whole experts of `all`
                unsafe { super::warm(&pool, &w[..warm], bytes) };
                let t = std::time::Instant::now();
                while t.elapsed().as_micros() < idle as u128 {
                    std::hint::spin_loop();
                }
                let jobs: Vec<Job> = w.iter().map(|w| Job { w: *w, weight: 0.1, row: 0 }).collect();
                let t = std::time::Instant::now();
                // SAFETY: as above
                unsafe { experts(&pool, &jobs, &l, &x, &mut out) };
                s += t.elapsed().as_secs_f64();
            }
            print!("idle {idle} us, {warm} of 4: {:.2} ms | ", s * 1e3 / 200.0);
        }
        println!();
    }
}

/// The rate over more experts than the caches hold, as decode reads them, in pages of 4 KiB and of 2 MiB, and over two the
/// L3 holds: `cargo test --release -- --ignored --nocapture rate`
#[test]
#[ignore]
fn rate() {
    extern "C" {
        fn madvise(p: *mut std::ffi::c_void, n: usize, advice: i32) -> i32;
    }
    let l = Layout { d: 4096, n_ff: 2048, gu: IQ2_XXS, down: Q2_K, clamp: 10.0 };
    let bytes = l.at().2;
    let mut next = rng(11);
    let one = [matrix(l.gu, l.n_ff, l.d, &mut next), matrix(l.gu, l.n_ff, l.d, &mut next), matrix(l.down, l.d, l.n_ff, &mut next)].concat();
    for (what, ne, advice) in [("4 KiB pages", 256usize, 15), ("2 MiB pages", 256, 14), ("in the caches", 2, 14)] {
        let lay = std::alloc::Layout::from_size_align(ne * bytes, 2 << 20).unwrap();
        // SAFETY: freed below; filled before it is read
        let all = unsafe {
            let p = std::alloc::alloc(lay);
            madvise(p.cast(), ne * bytes, advice);
            (0..ne).for_each(|i| p.add(i * bytes).copy_from_nonoverlapping(one.as_ptr(), bytes));
            p
        };
        for (rows, threads, per) in [(1usize, 1usize, 8usize), (1, 7, 2), (1, 7, 4), (1, 7, 8), (2, 7, 8)] {
            let x = floats(rows * l.d, &mut next);
            let pool = Pool::new(threads);
            let mut out = vec![0f32; x.len()];
            let t = std::time::Instant::now();
            let layers = if threads == 1 { 16 } else { 96 };
            for layer in 0..layers {
                // SAFETY: whole experts of `all`
                let jobs: Vec<Job> = (0..per * rows).map(|i| Job { w: unsafe { all.add((layer * 8 + i / rows) * 37 % ne * bytes) }, weight: 0.1, row: i % rows }).collect();
                // SAFETY: as above
                unsafe { experts(&pool, &jobs, &l, &x, &mut out) };
            }
            let s = t.elapsed().as_secs_f64();
            println!("{what}: {rows} row(s), {threads} thread(s), {per} experts: {:.2} ms, {:.1} GB/s of weights", s * 1e3 / layers as f64, (layers * per * bytes) as f64 / s / 1e9);
        }
        // the plain read of the same memory by as many threads
        let pool = Pool::new(7);
        let t = std::time::Instant::now();
        let p = all as usize;
        pool.run(ne * 8, &|i| {
            let part = bytes / 8;
            // SAFETY: within `all`
            let v = unsafe { std::slice::from_raw_parts((p + (i / 8 * 37 % ne) * bytes + i % 8 * part) as *const u64, part / 8) };
            std::hint::black_box(v.iter().fold(0u64, |a, b| a ^ b));
        });
        println!("{what}: plain read {:.1} GB/s", (ne * bytes) as f64 / t.elapsed().as_secs_f64() / 1e9);
        // SAFETY: allocated above
        unsafe { std::alloc::dealloc(all, lay) };
    }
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
