//! A layer's 8 experts (IQ1_M up, IQ2_XXS down) in pinned host memory, k of them copied to the card and multiplied there
//! while the cores multiply the others: the time of the layer for each k, beside what cpu/split.rs says from the timings of either side
//! alone. With a third argument of 1 the experts are in pageable memory (the store's default), which the driver stages: that copy
//! blocks its caller, so a thread of its own makes it. `split_bench [GB] [threads] [pageable]`, linked against libnextcuda-llm.so:
//!   rustc --edition 2021 -O split_bench.rs -L dist -l dylib=nextcuda-llm -C link-arg=-Wl,--allow-shlib-undefined

#[path = "../src/cpu/mod.rs"]
#[allow(dead_code)]
mod cpu;
use cpu::split::Cost;
use cpu::{experts, Job, Pool};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::time::Instant;

type Gpu = *mut c_void;
extern "C" {
    fn ns_last_error() -> *const c_char;
    fn ns_gpu_open(i: c_int, g: *mut Gpu) -> c_int;
    fn ns_alloc(g: Gpu, n: usize, p: *mut *mut c_void) -> c_int;
    fn ns_alloc_host(g: Gpu, n: usize, p: *mut *mut c_void) -> c_int;
    fn ns_copy_to(g: Gpu, d: *mut c_void, s: *const c_void, n: usize) -> c_int;
    fn ns_stream_copy(g: Gpu, d: *mut c_void, s: *const c_void, n: usize, after: *const i64, deps: c_int, lane: c_int, t: *mut i64) -> c_int;
    fn ns_await(g: Gpu, t: i64) -> c_int;
    fn ns_sync(g: Gpu) -> c_int;
    fn ns_nh_quantize(g: Gpu, x: *const f32, t: i64, c: i64, out: *mut c_void) -> c_int;
    fn ns_nh_relu2(g: Gpu, x: *mut f32, n: i64) -> c_int;
    fn ns_llm_ergo_experts(g: Gpu, ty: c_int, wp: *const c_void, first: *const i32, xrow: *const i32, xq: *const c_void, y: *mut f32, n_in: i64, n_out: i64, groups: i64, most: c_int) -> c_int;
}
fn ok(r: c_int) {
    // SAFETY: the library's own message
    assert!(r == 0, "{}", unsafe { CStr::from_ptr(ns_last_error()) }.to_string_lossy());
}

const D: usize = 8192;
const F: usize = 4096;

fn main() {
    let a: Vec<f64> = std::env::args().skip(1).map(|v| v.parse().expect("a number")).collect();
    let (gb, threads) = (a.first().copied().unwrap_or(3.0), a.get(1).copied().unwrap_or(7.0) as usize);
    let (ub, db) = (cpu::blocks::row_bytes(29, D) * F, cpu::blocks::row_bytes(16, F) * D);
    let eb = ub + db;
    let layers = (gb * 1e9) as usize / eb / 8;
    let pageable = a.get(2).copied().unwrap_or(0.0) != 0.0;
    let pool = Pool::new(threads);
    // SAFETY: a test of the library's calls on buffers of its own, sized below
    unsafe {
        let mut g: Gpu = std::ptr::null_mut();
        ok(ns_gpu_open(0, &mut g));
        let dev = |n: usize| { let mut p = std::ptr::null_mut(); ok(ns_alloc(g, n, &mut p)); p };
        let mut h = std::ptr::null_mut();
        let mut plain = Vec::<u64>::new();
        if pageable {
            plain.resize(layers * eb, 0);
            h = plain.as_mut_ptr().cast();
        } else {
            ok(ns_alloc_host(g, layers * 8 * eb, &mut h));
        }
        let w = std::slice::from_raw_parts_mut(h.cast::<u64>(), layers * 8 * eb / 8);
        let mut r = 88172645463325252u64;
        for v in w.iter_mut() { r ^= r << 13; r ^= r >> 7; r ^= r << 17; *v = r & 0xbfbf_bfbf_bfbf_bfbf; }
        let x: Vec<f32> = (0..8 * D).map(|i| ((i as f32 * 12.9898).sin() * 43758.547).fract()).collect();
        let (dx, xq, uq, u, y, st, arr) = (dev(8 * D * 4), dev(1 << 20), dev(1 << 20), dev(64 * F * 4).cast::<f32>(), dev(64 * D * 4).cast::<f32>(), dev(8 * eb), dev(4096));
        ok(ns_copy_to(g, dx, x.as_ptr().cast(), x.len() * 4));
        let norm = vec![1f32; D];
        // a card's side: experts e0.. of layer l, `rows` rows each, one at a time so that a product overlaps the next copy
        let mut host = vec![0u64; 512];
        for e in 0..8 { host[e] = st as u64 + (e * eb) as u64; host[8 + e] = host[e] + ub as u64; }
        struct Any<T>(T);
        // SAFETY: the library's streams may be fed from any one thread at a time; the cores' side makes no call of it
        unsafe impl<T> Sync for Any<T> {}
        unsafe impl<T> Send for Any<T> {}
        let card = |l: usize, n: usize, rows: usize| {
            if n == 0 { return }
            ok(ns_nh_quantize(g, dx.cast(), rows as i64, D as i64, xq));
            for e in 0..n {
                let from = h.add((l * 8 + e) * eb);
                if pageable {
                    ok(ns_copy_to(g, st.add(e * eb), from, eb));
                } else {
                    let mut t = 0;
                    ok(ns_stream_copy(g, st.add(e * eb), from, eb, std::ptr::null(), 0, 0, &mut t));
                    ok(ns_await(g, t));
                }
                let (p, f) = (arr.cast::<u64>(), arr.add(1024).cast::<i32>());
                ok(ns_llm_ergo_experts(g, 29, p.add(e).cast(), f.add(2 * rows), std::ptr::null(), xq, u, D as i64, F as i64, 1, rows as c_int));
                ok(ns_nh_relu2(g, u, (rows * F) as i64));
                ok(ns_nh_quantize(g, u, rows as i64, F as i64, uq));
                ok(ns_llm_ergo_experts(g, 16, p.add(8 + e).cast(), f.add(2 * rows), std::ptr::null(), uq, y.add(e * rows * D), F as i64, D as i64, 1, rows as c_int));
            }
        };
        let firsts = std::slice::from_raw_parts_mut(host.as_mut_ptr().add(128).cast::<i32>(), 64);
        for r in 0..9 { firsts[2 * r] = 0; firsts[2 * r + 1] = r as i32; }
        ok(ns_copy_to(g, arr, host.as_ptr().cast(), 4096));
        ok(ns_sync(g));
        let mut out = vec![0f32; 8 * D];
        let mut layer = |k: usize, rows: usize, cores: bool| -> (f64, f64) {
            let (mut best, mut cpu) = (f64::MAX, 0.0);
            for _ in 0..3 {
                let (t0, mut c) = (Instant::now(), 0.0);
                for l in 0..layers {
                    let both = Any((&card, l, k, rows));
                    std::thread::scope(|sc| {
                    if pageable && cores && k > 0 {
                        sc.spawn(|| { let b = &both; b.0.0(b.0.1, b.0.2, b.0.3) });
                    } else {
                        card(l, k, rows);
                    }
                    if cores {
                        let jobs: Vec<Job> = (k * rows..8 * rows).map(|j| { let up = h.add((l * 8 + j / rows) * eb).cast::<u8>(); Job { up, down: up.add(ub), norm: norm.as_ptr(), w: 0.3, row: j % rows } }).collect();
                        let t = Instant::now();
                        experts(&pool, &jobs, 29, 16, F, D, &x[..rows * D], 1e-12, &mut out[..rows * D]);
                        c += t.elapsed().as_secs_f64();
                    }
                    });
                    ok(ns_sync(g));
                }
                let t = t0.elapsed().as_secs_f64() * 1e3 / layers as f64;
                if t < best { best = t; cpu = c * 1e3 / layers as f64; }
            }
            (best, cpu)
        };
        println!("{layers} layers of 8 experts of {:.2} MB, {threads} threads, {} memory; ms a layer", eb as f64 / 1e6, if pageable { "pageable" } else { "pinned" });
        let counts = [1usize, 2, 4, 8];
        let c: Vec<_> = counts.iter().map(|&r| (r, layer(0, r, true).0 / 8.0)).collect();
        let v: Vec<_> = counts.iter().map(|&r| (r, layer(8, r, false).0 / 8.0)).collect();
        println!("an expert alone, cores {c:.3?}, card with its copy {v:.3?}");
        let mut cost = Cost { cpu_base: 0.0, gpu_base: 0.1, ..Cost::new(&c, 0.0, &v) };
        // the contention: what 2 copies add to the cores' time for 6 experts
        cost.contend = ((layer(2, 1, true).1 - 6.0 * c[0].1) / 2.0).max(0.0);
        println!("a copy costs the cores {:.3} ms", cost.contend);
        for rows in counts {
            let s = cost.split(&vec![rows; 8], 0.0, 0.0, 8);
            print!("{rows} rows, measured:");
            for k in 0..=8 { let t = layer(k, rows, true); print!("  {k}: {:.2} (cores {:.2})", t.0, t.1); }
            println!("\n   chosen: {} on the card, {:.2} ms said", s.card.len(), s.cpu_ms.max(s.gpu_ms));
        }
    }
}
