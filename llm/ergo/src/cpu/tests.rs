//! The products against the plain definitions (blocks.rs) on made-up blocks: every bit pattern of a block is a valid one
//! but for its scale.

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

fn matrix(ty: i32, rows: usize, cols: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
    let b = blocks::block(ty).unwrap().1;
    let mut w: Vec<u8> = (0..rows * blocks::row_bytes(ty, cols)).map(|_| (next() >> 32) as u8).collect();
    for b in w.chunks_exact_mut(b) {
        // scales of 2^-8 to 2^-5
        let e = 0x1c00 + (next() as u16 & 0x0fff);
        if ty == blocks::IQ1_M {
            for i in 0..4 {
                b[49 + 2 * i] = b[49 + 2 * i] & 0x0f | (e >> (4 * i) & 15) as u8 * 16;
            }
        } else {
            b[..2].copy_from_slice(&e.to_le_bytes());
        }
    }
    w
}

/// what a product of the quantized activation should be, in double
fn plain(ty: i32, row: &[u8], a: &Act) -> f64 {
    let mut v = vec![0f32; a.qs.len() * 256];
    blocks::dequant(ty, row, &mut v);
    v.iter().enumerate().map(|(i, w)| *w as f64 * a.value(i)).sum()
}

#[test]
fn products_match_the_plain_definition() {
    let mut next = rng(99);
    for ty in [blocks::IQ1_M, blocks::IQ1_S, blocks::IQ2_XXS] {
        for (cols, positive) in [(8192, false), (4096, true), (512, false), (512, true)] {
            let n = 24;
            let w = matrix(ty, n, cols, &mut next);
            let rb = blocks::row_bytes(ty, cols);
            let acts: Vec<Act> = (0..11)
                .map(|r| {
                    // the last row all at its largest value: the widest sums
                    let x: Vec<f32> = (0..cols).map(|_| if r == 10 { 1.0 } else { (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0 }).collect();
                    // some rows with single values far above the others, whose blocks take a second part
                    let mut x = x;
                    if r % 3 == 1 {
                        (0..cols).step_by(700).for_each(|i| x[i] *= 100.0);
                    }
                    if positive { Act::positive(&x.iter().map(|v| v.max(0.0) * v).collect::<Vec<_>>()) } else { Act::signed(&x) }
                })
                .collect();
            for r in 1..=acts.len() {
                let x: Vec<&Act> = acts[acts.len() - r..].iter().collect();
                let mut y = vec![vec![0f32; n]; r];
                let out: Vec<*mut f32> = y.iter_mut().map(|v| v.as_mut_ptr()).collect();
                // SAFETY: n rows each side
                unsafe { rows(ty, w.as_ptr(), n, cols, &x, &out) };
                for (y, x) in y.iter().zip(&x) {
                    let want: Vec<f64> = (0..n).map(|i| plain(ty, &w[i * rb..(i + 1) * rb], x)).collect();
                    let top = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                    for (i, (y, want)) in y.iter().zip(&want).enumerate() {
                        assert!((*y as f64 - want).abs() <= 2e-6 * top, "type {ty}, {cols} columns, {r} rows, row {i}: {y} for {want}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_block_with_an_outlier_keeps_its_small_values() {
    let mut next = rng(3);
    for positive in [false, true] {
        let mut x: Vec<f32> = (0..4096).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
        if positive {
            x.iter_mut().for_each(|v| *v = v.max(0.0));
        }
        x[700] = 70.0;
        x[4095] = 40.0;
        let off = |a: &Act| {
            let e: f64 = x.iter().enumerate().map(|(i, v)| (*v as f64 - a.value(i)).powi(2)).sum();
            (e / x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>()).sqrt()
        };
        let (one, two) = (Act::new(&x, !positive, f32::INFINITY), Act::new(&x, !positive, LOSS));
        assert_eq!((one.parts().1, two.parts()), (0, (16, 2)));
        assert!(off(&two) < 0.2 * off(&one), "{} then {}", off(&one), off(&two));
    }
    let none = Act::signed(&[0.0; 512]);
    assert!((0..512).all(|i| none.value(i) == 0.0));
}

#[test]
fn experts_match_float_arithmetic() {
    let (d, n_ff, rows, ne) = (1024, 512, 3, 5);
    let mut next = rng(5);
    let mut f = |n: usize| -> Vec<f32> { (0..n).map(|_| (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect() };
    let (x, norm) = (f(rows * d), f(ne * d));
    let mut next = rng(6);
    let (ut, dt) = (blocks::IQ1_M, blocks::IQ2_XXS);
    let up: Vec<_> = (0..ne).map(|_| matrix(ut, n_ff, d, &mut next)).collect();
    let down: Vec<_> = (0..ne).map(|_| matrix(dt, d, n_ff, &mut next)).collect();
    let mut jobs = Vec::new();
    for e in 0..ne {
        for row in 0..rows {
            if (e + row) % 3 != 0 {
                jobs.push(Job { up: up[e].as_ptr(), down: down[e].as_ptr(), norm: norm[e * d..].as_ptr(), w: 0.1 + e as f32, row });
            }
        }
    }
    let mut want = vec![1f64; rows * d];
    let mul = |ty: i32, w: &[u8], n: usize, x: &[f64]| -> Vec<f64> {
        let mut v = vec![0f32; n * x.len()];
        blocks::dequant(ty, w, &mut v);
        v.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
    };
    for j in &jobs {
        let e = up.iter().position(|u| u.as_ptr() == j.up).unwrap();
        let xr: Vec<f64> = x[j.row * d..(j.row + 1) * d].iter().map(|v| *v as f64).collect();
        let h: Vec<f64> = mul(ut, &up[e], n_ff, &xr).iter().map(|v| v.max(0.0).powi(2)).collect();
        let y = mul(dt, &down[e], d, &h);
        let m = (y.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt();
        for c in 0..d {
            want[j.row * d + c] += j.w as f64 * y[c] / m * norm[e * d + c] as f64;
        }
    }
    for threads in [1, 7] {
        let pool = Pool::new(threads);
        let mut out = vec![1f32; rows * d];
        // SAFETY: the matrices above; in two calls, as experts arrive
        unsafe {
            experts(&pool, &jobs[..4], ut, dt, n_ff, d, &x, 1e-12, &mut out);
            experts(&pool, &jobs[4..], ut, dt, n_ff, d, &x, 1e-12, &mut out);
        }
        let (mut e2, mut w2) = (0f64, 0f64);
        for (o, w) in out.iter().zip(&want) {
            e2 += (*o as f64 - w).powi(2);
            w2 += w * w;
        }
        // what the 8-bit activations leave
        assert!((e2 / w2).sqrt() < 0.02, "{}", (e2 / w2).sqrt());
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
