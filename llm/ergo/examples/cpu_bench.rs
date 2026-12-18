//! Times the CPU's expert products over many experts in turn, so that none is in a cache (one expert used again and again
//! reads from L3), beside the plain read speed of the same memory: `cpu_bench [GB of experts] [threads] [up type] [down type] [outliers]`, the
//! last: how many of an input's 32 blocks hold a value far above the others and so take a second 8-bit part (Act).
//! The weights are made up (the products' time does not depend on them).

#[path = "../src/cpu/mod.rs"]
#[allow(dead_code)]
mod cpu;
use cpu::{blocks, experts, Job, Pool};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

fn main() {
    let a: Vec<f64> = std::env::args().skip(1).map(|v| v.parse().expect("a number")).collect();
    let at = |i: usize, d: f64| a.get(i).copied().unwrap_or(d);
    let (gb, threads, ut, dt) = (at(0, 6.0), at(1, 7.0) as usize, at(2, 29.0) as i32, at(3, 16.0) as i32);
    let (d, n_ff) = (8192, 4096);
    let (ub, db) = (blocks::row_bytes(ut, d) * n_ff, blocks::row_bytes(dt, n_ff) * d);
    let ne = (gb * 1e9) as usize / (ub + db);
    let pool = Pool::new(threads);
    let mut mem = vec![0u64; ne * (ub + db) / 8 + 1];
    let p = mem.as_mut_ptr() as usize;
    let words = mem.len();
    pool.run(words.div_ceil(1 << 17), &|i| {
        let mut r = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for k in i << 17..((i + 1) << 17).min(words) {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            // SAFETY: part i's own words. (Scales stay finite: the bytes that could be a half's exponent lose bit 6.)
            unsafe { *(p as *mut u64).add(k) = r & 0xbfbf_bfbf_bfbf_bfbf };
        }
    });
    let norm = vec![1f32; d];
    let mut x: Vec<f32> = (0..8 * d).map(|i| ((i as f32 * 12.9898).sin() * 43758.547).fract()).collect();
    let outliers = at(4, 0.0) as usize;
    (0..8 * 32).filter(|b| b % 32 < outliers).for_each(|b| x[b * 256 + 100] = 60.0);
    println!("{outliers} of 32 blocks with a second part: {:?}", cpu::Act::signed(&x[..d]).parts());
    println!("{} of {:.2} MB, {threads} threads, {}", ne, (ub + db) as f64 / 1e6, cpu::path());
    let sum = AtomicU64::new(0);
    for _ in 0..3 {
        let t = Instant::now();
        pool.run(ne * 16, &|i| {
            let n = (ub + db) / 16 / 64 * 8;
            // SAFETY: a sixteenth of an expert
            let s = unsafe { std::slice::from_raw_parts((p + (i * (ub + db) / 16 & !7)) as *const u64, n) };
            let mut c = [0u64; 32];
            s.chunks_exact(32).for_each(|s| c.iter_mut().zip(s).for_each(|(c, v)| *c ^= v));
            sum.fetch_add(c.iter().fold(0, |a, b| a ^ b), Relaxed);
        });
        println!("plain read {:.1} GB/s", ne as f64 * (ub + db) as f64 / t.elapsed().as_secs_f64() / 1e9);
    }
    // 8 experts a layer, each used by `r` rows
    for r in [1usize, 2, 3, 4, 8] {
        let mut out = vec![0f32; r * d];
        let mut best = f64::MAX;
        let mut all = 0.0;
        for _ in 0..3 {
            let t = Instant::now();
            for l in 0..ne / 8 {
                let jobs: Vec<Job> = (0..8 * r)
                    .map(|j| {
                        let up = p + (l * 8 + j / r) * (ub + db);
                        Job { up: up as *const u8, down: (up + ub) as *const u8, norm: norm.as_ptr(), w: 0.3, row: j % r }
                    })
                    .collect();
                // SAFETY: whole experts of the buffer
                unsafe { experts(&pool, &jobs, ut, dt, n_ff, d, &x[..r * d], 1e-12, &mut out) };
            }
            let s = t.elapsed().as_secs_f64() / (ne / 8 * 8) as f64;
            best = best.min(s);
            all += s / 3.0;
        }
        println!("{r} rows: {:.3} ms an expert (mean {:.3}), {:.3} ms a row of it, {:.1} GB/s of weights", best * 1e3, all * 1e3, best * 1e3 / r as f64, (ub + db) as f64 / best / 1e9);
    }
}
