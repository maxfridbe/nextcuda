//! The expert store's bench and simulator.
//!   ergo-store drive FILE...                      O_DIRECT random reads: GB/s by read size and reads in flight
//!   ergo-store heat FILE...                       which read pattern heats the drive least a GB (reads for 8 minutes)
//!   ergo-store run MODEL TRACE [GIB] [TOKENS]     the real store driven by recorded routing: hit rate, reads, time a token
//!   ergo-store sim MODEL|full PROFILE|IMATRIX.gguf|- TRACE...   cache policies on recorded routing, no reads
//!   ergo-store imatrix MODEL IMATRIX PROFILE      a first routing profile from an importance matrix's counts
//!   ergo-store time MODEL|full PROFILE TRACE [GUESSES]   a token on a clock: drive, CPU, GPU, early reads
//!   ergo-store verify MODEL|full PROFILE TRACE...  reads a token when passes hold several rows (speculation)
//!   ergo-store vram MODEL|full PROFILE TRACE...   VRAM as a cache of the experts that cross to the card anyway
//!   ergo-store drafts MODEL|full PROFILE DIR...   the same with recorded drafts and their confidences
//!   ergo-store prompt MODEL|full PROFILE TRACE...  a prompt layer by layer, then decoding: what its reads do to the RAM
//!   ergo-store ahead MODEL DUMPS [OUT]            how early a layer's experts are known (DUMPS: ffn_inp-L.f32, l_out-L.f32, route.u8)
//! A trace: u16 little-endian, [tokens][MoE layers][experts a token] (ids inside the layer). Options are arguments of the
//! form NAME=value, anywhere on the line: GIB (RAM; sim: sizes, comma-separated), USED (experts a token, 8), CPU (GB/s of
//! weights), DISK (GB/s), GPU_MS (a token's work outside the experts), VRAM_GIB, HALF and PRIOR (the policy), NEED and BACK
//! for the time model; PROMPT, DECODE for `prompt`; GUESS_FROM for `ahead`; SECS, ROUNDS, KIB, QD for the drive; PROFILE,
//! GPU=1, SHARE, KEEP_GIB, PINNED, READERS, PIECE_KB, FILL, WAIT_FILL, TOUCH, PAD_GIB, HOLD (seconds) for `run`.

use nextcuda_core::Gpu;
use nextcuda_gguf::Gguf;
use nextcuda_llm_ergo::store::{heat::Heat, Place, Plan, Policy, Profile, Store};
use std::path::Path;
use std::time::Instant;

type R<T> = Result<T, Box<dyn std::error::Error>>;

/// The option NAME=value of the command line
fn given(k: &str) -> Option<String> {
    std::env::args().skip(1).find_map(|a| Some(a.strip_prefix(k)?.strip_prefix('=')?.to_string()))
}

fn opt<T: std::str::FromStr>(k: &str, d: T) -> T {
    given(k).map_or(d, |v| v.parse().unwrap_or_else(|_| panic!("{k}={v}: not a value for it")))
}

/// [token][layer * used + k]
struct Trace {
    name: String,
    rows: Vec<Vec<u16>>,
}

fn trace(p: &str, layers: usize, used: usize) -> R<Trace> {
    let b = std::fs::read(p)?;
    let w = layers * used;
    if b.len() % (2 * w) != 0 {
        return Err(format!("{p}: {} bytes are not whole tokens of {layers} x {used} u16", b.len()).into());
    }
    let v: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    Ok(Trace { name: Path::new(p).file_stem().map_or(p.into(), |s| s.to_string_lossy().into_owned()), rows: v.chunks(w).map(<[u16]>::to_vec).collect() })
}

/// The MoE layers: (block, experts, bytes an expert)
fn layers(f: &Gguf) -> Vec<(usize, usize, f64)> {
    (0..f.arch_meta("block_count").and_then(|v| v.as_u64()).unwrap_or(0) as usize)
        .filter_map(|l| {
            let (u, d) = (f.tensor(&format!("blk.{l}.ffn_up_exps.weight"))?, f.tensor(&format!("blk.{l}.ffn_down_exps.weight"))?);
            Some((l, u.shape[0] as usize, (u.bytes + d.bytes) as f64 / u.shape[0] as f64))
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Kind {
    Lru,
    Pinned,
    Heat(Policy),
    /// the best possible: evicts what is used furthest ahead
    Belady,
}

struct Out {
    hit: f64,
    miss_gb: f64,
    s: f64,
}

/// One text through a cache of `cap` bytes warm with the profile's hottest, its experts by their global index.
/// `ahead`: a share of each layer's misses known (and read) during the layer before.
fn simulate(tr: &Trace, ls: &[(usize, usize, f64)], rates: &[f64], cap: f64, kind: Kind, used: usize, ahead: f64, warm: usize) -> Out {
    let first: Vec<usize> = ls.iter().scan(0, |a, l| { let f = *a; *a += l.1; Some(f) }).collect();
    let total = rates.len();
    let layer_of: Vec<u32> = ls.iter().enumerate().flat_map(|(i, l)| std::iter::repeat_n(i as u32, l.1)).collect();
    let mean = ls.iter().map(|l| l.1 as f64 * l.2).sum::<f64>() / total as f64;
    let n = ((cap / mean) as usize).min(total);
    let policy = if let Kind::Heat(p) = kind { p } else { Policy::default() };
    let mut heat = Heat::new(policy, layer_of, rates);
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|a, b| rates[*b].total_cmp(&rates[*a]).then(a.cmp(b)));
    let mut here = vec![false; total];
    let mut list: Vec<usize> = order[..n].to_vec();
    list.iter().for_each(|x| here[*x] = true);
    let mut last = vec![0u64; total];
    let mut clock = 0u64;
    let mut uses: Vec<std::collections::VecDeque<u32>> = vec![Default::default(); if matches!(kind, Kind::Belady) { total } else { 0 }];
    if matches!(kind, Kind::Belady) {
        for (t, r) in tr.rows.iter().enumerate() {
            for (i, f) in first.iter().enumerate() {
                r[i * used..(i + 1) * used].iter().for_each(|x| uses[f + *x as usize].push_back(t as u32));
            }
        }
    }
    let (cpu, disk, gpu) = (opt("CPU", 20.0) * 1e9, opt("DISK", 6.0) * 1e9, opt("GPU_MS", 60.0) / 1e3 / ls.len() as f64);
    let (mut hits, mut all, mut bytes, mut secs) = (0u64, 0u64, 0f64, 0f64);
    for (t, r) in tr.rows.iter().enumerate() {
        for (i, f) in first.iter().enumerate() {
            let ids: Vec<usize> = r[i * used..(i + 1) * used].iter().map(|x| f + *x as usize).collect();
            clock += 1;
            if matches!(kind, Kind::Belady) {
                ids.iter().for_each(|x| { uses[*x].pop_front(); });
            }
            let miss: Vec<usize> = ids.iter().copied().filter(|x| !here[*x]).collect();
            ids.iter().for_each(|x| last[*x] = clock);
            for &x in &miss {
                if matches!(kind, Kind::Pinned) {
                    continue;
                }
                let score = |y: usize| match kind {
                    Kind::Lru => last[y] as f64,
                    Kind::Heat(_) => heat.of(y),
                    _ => -(uses[y].front().map_or(1e12, |u| *u as f64)),
                };
                let k = (0..list.len()).filter(|k| !ids.contains(&list[*k])).min_by(|a, b| score(list[*a]).total_cmp(&score(list[*b]))).ok_or("no victim").unwrap();
                here[list[k]] = false;
                here[x] = true;
                list[k] = x;
            }
            heat.token(i, *f, ls[i].1, ids.iter().copied());
            if t >= warm {
                let (m, h) = (miss.len() as f64, (used - miss.len()) as f64);
                hits += h as u64;
                all += used as u64;
                bytes += m * ls[i].2;
                // reads start when the layer's router is known, but `ahead` of them during the layer before; the CPU
                // computes what is here and then what comes: it ends after the last read plus one expert, or when its work does
                let early = (m * ahead * ls[i].2 / disk).min(gpu + used as f64 * ls[i].2 / cpu);
                let read = (m * ls[i].2 / disk - early).max(0.0);
                let work = used as f64 * ls[i].2 / cpu;
                secs += gpu + if m > 0.0 { work.max(read + ls[i].2 / cpu) } else { work };
            }
        }
    }
    let toks = (tr.rows.len() - warm) as f64;
    Out { hit: hits as f64 / all as f64, miss_gb: bytes / toks / 1e9, s: secs / toks }
}

/// The drive's hottest sensor, in C
fn drive_temp() -> f64 {
    let all = std::fs::read_dir("/sys/class/nvme/nvme0").into_iter().flatten().flatten().filter(|d| d.file_name().to_string_lossy().starts_with("hwmon"));
    all.flat_map(|d| std::fs::read_dir(d.path()).into_iter().flatten().flatten())
        .filter(|f| f.file_name().to_string_lossy().ends_with("_input"))
        .filter_map(|f| std::fs::read_to_string(f.path()).ok()?.trim().parse::<f64>().ok())
        .fold(0.0, f64::max) / 1000.0
}

/// Heat a GB by read pattern: the drive is read until it throttles, then the patterns take turns. At the throttle's
/// temperature the drive gives what its cooling allows, so the pattern with more GB/s makes less heat a GB.
fn heat(a: &[String]) -> R<()> {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    let files = a.iter().map(|p| Ok((std::fs::OpenOptions::new().read(true).custom_flags(0o40000).open(p)?, std::fs::metadata(p)?.len()))).collect::<R<Vec<_>>>()?;
    // one spell of reads: (KiB a read, in flight, contiguous bytes before a jump); GB/s over its second half
    let spell = |kib: usize, qd: usize, run: u64, secs: f64| -> f64 {
        let (bytes, half, stop, n) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false), kib << 10);
        std::thread::scope(|s| {
            for t in 0..qd as u64 {
                let (files, bytes, stop) = (&files, &bytes, &stop);
                s.spawn(move || {
                    let mut v = vec![1u8; n + 4096];
                    let k = v.as_ptr().align_offset(4096);
                    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
                    let mut r = (t + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed;
                    let (mut f, mut at, mut left) = (0usize, 0u64, 0u64);
                    while !stop.load(Relaxed) {
                        if left < n as u64 {
                            r ^= r << 13;
                            r ^= r >> 7;
                            r ^= r << 17;
                            f = (r % files.len() as u64) as usize;
                            left = run.max(n as u64);
                            at = (r >> 8) % ((files[f].1 - left) >> 12) << 12;
                        }
                        bytes.fetch_add(files[f].0.read_at(&mut v[k..k + n], at).expect("a direct read") as u64, Relaxed);
                        at += n as u64;
                        left -= n as u64;
                    }
                });
            }
            std::thread::sleep(std::time::Duration::from_secs_f64(secs / 2.0));
            half.store(bytes.load(Relaxed), Relaxed);
            std::thread::sleep(std::time::Duration::from_secs_f64(secs / 2.0));
            let end = bytes.load(Relaxed) - half.load(Relaxed);
            stop.store(true, Relaxed);
            end as f64 / (secs / 2.0) / 1e9
        })
    };
    println!("heating from {:.0} C", drive_temp());
    let (mut spent, mut low) = (0.0, 0);
    while low < 3 && spent < 240.0 {
        let g = spell(2048, 8, 0, 10.0);
        spent += 10.0;
        low = if g < 4.5 { low + 1 } else { 0 };
        println!("  {spent:>4.0} s: {g:.2} GB/s, {:.0} C", drive_temp());
    }
    let ways: [(&str, usize, usize, u64); 6] = [("512 KiB random", 512, 32, 0), ("2 MiB random", 2048, 8, 0), ("2 MiB random, 4 at once", 2048, 4, 0), ("8 MiB random", 8192, 4, 0), ("2 MiB in runs of 16 MiB", 2048, 8, 16 << 20), ("2 MiB in runs of 1 GiB", 2048, 8, 1 << 30)];
    let mut sum = [0.0; 6];
    let rounds = opt("ROUNDS", 3usize);
    for r in 0..rounds {
        for k in 0..ways.len() {
            let k = (k + r) % ways.len();
            let g = spell(ways[k].1, ways[k].2, ways[k].3, opt("SECS", 16.0));
            sum[k] += g;
            println!("  {:<26} {g:.2} GB/s, {:.0} C", ways[k].0, drive_temp());
        }
    }
    for (w, s) in ways.iter().zip(sum) {
        println!("{:<26} {:.2} GB/s at the throttle", w.0, s / rounds as f64);
    }
    Ok(())
}

/// Each expert's uses in an importance matrix, and its tokens
fn counts(m: &Gguf, ls: &[(usize, usize, f64)], used: f64) -> R<(f64, Vec<f64>)> {
    let mut counts = Vec::new();
    let mut tokens = 0.0f64;
    for (l, n, _) in ls {
        let name = format!("blk.{l}.ffn_up_exps.weight.counts");
        let t = m.tensor(&name).ok_or(format!("no {name}"))?;
        let v: Vec<f64> = m.read(t)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect();
        if v.len() != *n {
            return Err(format!("{name}: {} counts for {n} experts", v.len()).into());
        }
        tokens = tokens.max(v.iter().sum::<f64>() / used);
        counts.extend(v);
    }
    Ok((tokens, counts))
}

fn sim(a: &[String]) -> R<()> {
    let (ls, used) = (shape(&a[0])?, opt("USED", 8usize));
    let rates = rates(&a[0], &a[1], &ls, used)?;
    let ts: Vec<Trace> = a[2..].iter().map(|p| trace(p, ls.len(), used)).collect::<R<_>>()?;
    let h = |half_life, prior| Kind::Heat(Policy { half_life, prior });
    let mut kinds = vec![("profile pinned".to_string(), Kind::Pinned), ("LRU".into(), Kind::Lru)];
    for hl in [8.0, 16.0, 32.0, 64.0, 128.0, 256.0] {
        for pr in [0.0, 4.0, 16.0, 64.0] {
            kinds.push((format!("heat half-life {hl} prior {pr}"), h(hl, pr)));
        }
    }
    kinds.push(("best possible".into(), Kind::Belady));
    for gib in opt("GIB", "95".to_string()).split(',').map(|v| v.parse::<f64>()).collect::<Result<Vec<_>, _>>()? {
        println!("\n{gib} GiB of experts; the first quarter of each text only warms");
        println!("{:<32} {:>6} {:>8} {:>7} {:>7} | hit rate by text: {}", "policy", "hit %", "GB/token", "s/token", "ahead", ts.iter().map(|t| format!("{} ({})", t.name, t.rows.len())).collect::<Vec<_>>().join(", "));
        for (name, k) in &kinds {
            let run = |ahead| std::thread::scope(|s| ts.iter().map(|t| { let (ls, rates) = (&ls, &rates); s.spawn(move || simulate(t, ls, rates, gib * (1u64 << 30) as f64, *k, used, ahead, t.rows.len() / 4)) }).collect::<Vec<_>>().into_iter().map(|h| h.join().expect("a simulation")).collect::<Vec<Out>>());
            let o = run(0.0);
            let m = |g: &dyn Fn(&Out) -> f64, o: &[Out]| o.iter().map(g).sum::<f64>() / o.len() as f64;
            let ahead = run(0.7);
            println!("{name:<32} {:>6.1} {:>8.2} {:>7.3} {:>7.3} | {}", 100.0 * m(&|x| x.hit, &o), m(&|x| x.miss_gb, &o), m(&|x| x.s, &o), m(&|x| x.s, &ahead), o.iter().map(|x| format!("{:.1}", 100.0 * x.hit)).collect::<Vec<_>>().join(" "));
        }
    }
    Ok(())
}

/// STALL=FROM,TO: the machine said to be short of memory in those seconds of the run (on top of when it is), to see the
/// cache pause and grow back at its real size
fn stalled(keep_free: u64) -> Option<String> {
    static AT: std::sync::OnceLock<(Instant, f64, f64)> = std::sync::OnceLock::new();
    let (t0, from, to) = AT.get_or_init(|| {
        let v: Vec<f64> = given("STALL").iter().flat_map(|v| v.split(',')).filter_map(|x| x.parse().ok()).collect();
        (Instant::now(), v.first().copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(0.0))
    });
    let t = t0.elapsed().as_secs_f64();
    if t >= *from && t < *to { Some(format!("a stall made up, {t:.0} s in")) } else { nextcuda_llm_ergo::store::strain(keep_free) }
}

/// The store itself on a trace: every expert's bytes are touched as the CPU kernels would (one pass over them)
fn run(a: &[String]) -> R<()> {
    let f = Gguf::open(Path::new(&a[0]))?;
    let (ls, used) = (layers(&f), opt("USED", 8usize));
    let t = trace(&a[1], ls.len(), used)?;
    let gib: f64 = a.get(2).map_or(Ok(8.0), |v| v.parse())?;
    let n: usize = a.get(3).map_or(Ok(t.rows.len()), |v| v.parse())?;
    let profile = given("PROFILE").map(Into::into);
    let gpu = if opt("GPU", 0) != 0 { Gpu::open(0)? } else { Gpu::detached("none") };
    let d = Plan::default();
    // (a size asked for here is tried as asked: the caller runs it under a guard)
    let plan = Plan { share: opt("SHARE", d.share), keep_free: (opt("KEEP_GIB", 26.0) * (1u64 << 30) as f64) as u64, ram_bytes: (gib * (1u64 << 30) as f64) as u64, vram_bytes: (opt("VRAM_GIB", 0.0) * (1u64 << 30) as f64) as u64, profile, fill: opt("FILL", 1) != 0, pinned: opt("PINNED", 1) != 0, readers: opt("READERS", 24), piece: opt("PIECE_KB", 2048usize) << 10, strain: stalled, ..d };
    let mem = |what: &str| {
        let gb = |v: Option<u64>| v.map_or("?".into(), |v| format!("{:.2}", v as f64 / (1u64 << 30) as f64));
        println!("{what}: {} GiB of RAM available, {} GiB of VRAM free", gb(nextcuda_llm_ergo::store::available_ram()), gb(gpu.memory().ok().and_then(|m| m.1)));
    };
    mem("before");
    let t0 = Instant::now();
    let s = Store::open(&f, &gpu, plan, &mut |l| println!("{l}"))?;
    println!("opened in {:.1} s", t0.elapsed().as_secs_f64());
    // more page-locked memory beside it, to try a bigger cache than the file fills
    let t1 = Instant::now();
    let pad = (0..opt("PAD_GIB", 0usize)).map(|_| nextcuda_core::HostBuf::new(&gpu, 1 << 30)).collect::<Result<Vec<_>, _>>()?;
    if !pad.is_empty() {
        println!("{} GiB more pinned in {:.1} s", pad.len(), t1.elapsed().as_secs_f64());
    }
    mem("open");
    let t0 = Instant::now();
    while s.filling() > 0 && opt("WAIT_FILL", 1) != 0 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let filled = s.stats().read_bytes as f64;
    println!("filled {:.1} GB in {:.1} s ({:.2} GB/s)", filled / 1e9, t0.elapsed().as_secs_f64(), filled / 1e9 / t0.elapsed().as_secs_f64());
    mem("filled");
    println!("reads through the page cache: {}", s.stats().cached_reads);
    std::thread::sleep(std::time::Duration::from_secs(opt("HOLD", 0)));
    let touch = opt("TOUCH", 1) != 0;
    let (mut sum, mut lock, mut tally, mut hit_only) = (0u64, 0f64, 0f64, (0f64, 0u64));
    let mut lat = Vec::new();
    let (b0, t0) = (s.stats(), Instant::now());
    let mut had = s.slots().0;
    for (k, r) in t.rows[..n.min(t.rows.len())].iter().enumerate() {
        let (have, all) = s.slots();
        if have != had && (have == all || k % 20 == 0) {
            println!("token {k}, {:.0} s: RAM for {have} of {all} experts", t0.elapsed().as_secs_f64());
            had = have;
        }
        for (i, l) in ls.iter().enumerate() {
            let ids: Vec<usize> = r[i * used..(i + 1) * used].iter().map(|x| *x as usize).collect();
            let tl = Instant::now();
            let missed = s.stats().missed;
            let mut g = s.ensure(l.0, &ids)?;
            let d = tl.elapsed().as_secs_f64();
            lock += d;
            if s.stats().missed == missed {
                hit_only = (hit_only.0 + d, hit_only.1 + 1);
            }
            s.count(l.0, &ids)?;
            tally += tl.elapsed().as_secs_f64() - d;
            while let Some((x, p)) = g.next()? {
                if let (Place::Ram { up, down }, true) = (p, touch) {
                    let m = s.layer(l.0).ok_or("a layer")?;
                    for (p, n) in [(up, m.up.stride), (down, m.down.stride)] {
                        // SAFETY: the guard holds expert x's bytes.
                        let b = unsafe { std::slice::from_raw_parts(p, n) };
                        sum = sum.wrapping_add(b.chunks_exact(64).map(|c| c[0] as u64).sum::<u64>() + x as u64);
                    }
                }
            }
            let k = s.stats().missed - missed;
            if k > 0 {
                lat.push((k, tl.elapsed().as_secs_f64() * 1e3));
            }
        }
    }
    let (dt, b1) = (t0.elapsed().as_secs_f64(), s.stats());
    let toks = n.min(t.rows.len()) as f64;
    let gb = (b1.read_bytes - b0.read_bytes) as f64 / 1e9;
    println!("{toks} tokens: {:.3} s a token; {:.1} % hits; {:.2} GB read a token, {:.2} GB/s over the run, {:.2} while waiting; waited {:.3} s a token; ensure {:.2} ms a token ({:.1} us a layer without a miss), count {:.2} ms [{sum:x}]",
             dt / toks, 100.0 * (b1.ram + b1.vram) as f64 / (b1.ram + b1.vram + b1.missed) as f64, gb / toks, gb / dt, gb / (b1.wait_s - b0.wait_s).max(1e-9), (b1.wait_s - b0.wait_s) / toks, lock / toks * 1e3, hit_only.0 / hit_only.1.max(1) as f64 * 1e6, tally / toks * 1e3);
    for k in 1..=8u64 {
        let v: Vec<f64> = lat.iter().filter(|x| x.0 == k).map(|x| x.1).collect();
        if !v.is_empty() {
            println!("  layers missing {k}: {:>5}, {:.2} ms each", v.len(), v.iter().sum::<f64>() / v.len() as f64);
        }
    }
    Ok(())
}

fn drive(a: &[String]) -> R<()> {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let files = a.iter().map(|p| Ok((std::fs::OpenOptions::new().read(true).custom_flags(0o40000).open(p)?, std::fs::metadata(p)?.len()))).collect::<R<Vec<_>>>()?;
    let secs: f64 = opt("SECS", 3.0);
    let cpu = || -> f64 {
        let s = std::fs::read_to_string("/proc/stat").unwrap_or_default();
        let v: Vec<f64> = s.lines().next().unwrap_or("").split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
        (v.iter().take(8).sum::<f64>() - v.get(3).unwrap_or(&0.0) - v.get(4).unwrap_or(&0.0)) / 100.0
    };
    let c = cpu();
    std::thread::sleep(std::time::Duration::from_secs(2));
    println!("before: {:.2} CPUs busy", (cpu() - c) / 2.0);
    for kib in opt("KIB", "512,2048,8192,16384".to_string()).split(',').map(|v| v.parse::<usize>()).collect::<Result<Vec<_>, _>>()? {
        for qd in opt("QD", "1,2,4,8,16,24,32".to_string()).split(',').map(|v| v.parse::<usize>()).collect::<Result<Vec<_>, _>>()? {
            let (bytes, ns, count) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            let (c, t0, n) = (cpu(), Instant::now(), kib << 10);
            std::thread::scope(|s| {
                for t in 0..qd as u64 {
                    let (files, bytes, ns, count) = (&files, &bytes, &ns, &count);
                    s.spawn(move || {
                        let mut v = vec![1u8; n + 4096];
                        let k = v.as_ptr().align_offset(4096);
                        let mut r = (t + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (n as u64) << 20 ^ qd as u64;
                        while t0.elapsed().as_secs_f64() < secs {
                            r ^= r << 13;
                            r ^= r >> 7;
                            r ^= r << 17;
                            let (f, len) = &files[(r % files.len() as u64) as usize];
                            let at = (r >> 8) % ((len - n as u64) >> 12) << 12;
                            let t = Instant::now();
                            let got = f.read_at(&mut v[k..k + n], at).expect("a direct read");
                            ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                            bytes.fetch_add(got as u64, Relaxed);
                            count.fetch_add(1, Relaxed);
                        }
                    });
                }
            });
            let dt = t0.elapsed().as_secs_f64();
            println!("{kib:>6} KiB x {qd:>2}: {:>5.2} GB/s, {:>6.2} ms a read, {:>5.2} CPUs busy", bytes.load(Relaxed) as f64 / dt / 1e9, ns.load(Relaxed) as f64 / count.load(Relaxed).max(1) as f64 / 1e6, (cpu() - c) / dt);
        }
    }
    Ok(())
}

fn imatrix(a: &[String]) -> R<()> {
    let (f, m) = (Gguf::open(Path::new(&a[0]))?, Gguf::open(Path::new(&a[1]))?);
    let (tokens, counts) = counts(&m, &layers(&f), opt("USED", 8.0))?;
    Profile::write(Path::new(&a[2]), &f, tokens, counts)?;
    println!("{}: {tokens:.0} tokens", a[2]);
    Ok(())
}

/// Guesses for each (token, layer): the experts an earlier state's router names, surest first, with the share of
/// guesses at that rank that were right
struct Guess {
    k: usize,
    ids: Vec<u16>,
    right: Vec<f64>,
}

/// The whole token on a clock: one drive, one pool of CPU threads, the GPU's part before each layer's experts.
/// Guesses for a layer are known `back` layers before it, when that layer's own experts are.
struct Clock<'a> {
    ls: &'a [(usize, usize, f64)],
    rates: &'a [f64],
    policy: Policy,
    ram: f64,
    vram: f64,
    cpu: f64,
    disk: f64,
    lat: f64,
    gpu: f64,
    back: usize,
    take: usize,
    /// how much a guess's chance counts against the evicted expert's uses a token (0: any guess is read)
    need: f64,
}

#[derive(Default, Debug)]
struct Timed {
    s: f64,
    hit: f64,
    gb: f64,
    wasted: f64,
    idle: f64,
}

impl Clock<'_> {
    fn run(&self, tr: &Trace, g: Option<&Guess>, used: usize, warm: usize) -> Timed {
        let first: Vec<usize> = self.ls.iter().scan(0, |a, l| { let f = *a; *a += l.1; Some(f) }).collect();
        let total = self.rates.len();
        let layer_of: Vec<u32> = self.ls.iter().enumerate().flat_map(|(i, l)| std::iter::repeat_n(i as u32, l.1)).collect();
        let mean = self.ls.iter().map(|l| l.1 as f64 * l.2).sum::<f64>() / total as f64;
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_by(|a, b| self.rates[*b].total_cmp(&self.rates[*a]).then(a.cmp(b)));
        let (nv, nr) = ((self.vram / mean) as usize, (self.ram / mean) as usize);
        let mut hot = vec![false; total];
        order.iter().take(nv).for_each(|x| hot[*x] = true);
        // the time an expert is in RAM from; INFINITY: not there
        let mut from = vec![f64::INFINITY; total];
        let mut list: Vec<usize> = order.iter().skip(nv).take(nr).copied().collect();
        list.iter().for_each(|x| from[*x] = 0.0);
        let mut heat = Heat::new(self.policy, layer_of.clone(), self.rates);
        // the drive: free from `drive` on; early reads (expert, bytes left) in order
        let mut drive = 0f64;
        let mut early: std::collections::VecDeque<(usize, f64)> = Default::default();
        let mut guessed = vec![false; total];
        let (mut now, mut o, mut start) = (0f64, Timed::default(), 0f64);
        let (mut hits, mut n) = (0usize, 0usize);
        for (t, r) in tr.rows.iter().enumerate() {
            if t == warm {
                (start, o) = (now, Timed::default());
            }
            for (i, f) in first.iter().enumerate() {
                let size = self.ls[i].2;
                now += self.gpu;
                // the drive worked on the early reads until now
                while let Some((x, left)) = early.front_mut() {
                    if drive >= now {
                        break;
                    }
                    let d = (*left / self.disk).min(now - drive);
                    *left -= d * self.disk;
                    drive += d;
                    if *left < 1.0 {
                        from[*x] = drive + self.lat;
                        early.pop_front();
                    }
                }
                drive = drive.max(now);
                let ids: Vec<usize> = r[i * used..(i + 1) * used].iter().map(|x| f + *x as usize).collect();
                let victim = |list: &[usize], heat: &Heat, keep: &[usize], guessed: &[bool]| (0..list.len()).filter(|k| !keep.contains(&list[*k]) && !guessed[list[*k]]).map(|k| (k, heat.of(list[k]))).min_by(|a, b| a.1.total_cmp(&b.1)).expect("a slot");
                // needed now
                let mut come = Vec::new();
                for &x in ids.iter().filter(|x| !hot[**x]) {
                    n += (t >= warm) as usize;
                    if from[x].is_finite() {
                        hits += (t >= warm) as usize;
                        come.push(from[x]);
                        guessed[x] = false;
                        continue;
                    }
                    let left = match early.iter().position(|e| e.0 == x) {
                        Some(k) => early.remove(k).expect("there").1,
                        None => {
                            let (k, _) = victim(&list, &heat, &ids, &guessed);
                            let old = std::mem::replace(&mut list[k], x);
                            from[old] = f64::INFINITY;
                            early.retain(|e| e.0 != old);
                            o.gb += size / 1e9;
                            size
                        }
                    };
                    guessed[x] = false;
                    drive += left / self.disk;
                    from[x] = drive + self.lat;
                    come.push(from[x]);
                }
                heat.token(i, *f, self.ls[i].1, ids.iter().copied());
                // guesses for this layer that were wrong and have not started are dropped; those read stay, as cold ones
                early.retain(|(x, left)| {
                    let keep = layer_of[*x] as usize != i || *left < size;
                    if !keep {
                        list.retain(|y| y != x);
                        guessed[*x] = false;
                        o.gb -= size / 1e9;
                    }
                    keep
                });
                for x in *f..f + self.ls[i].1 {
                    if std::mem::take(&mut guessed[x]) {
                        o.wasted += size / 1e9;
                    }
                }
                // guesses for a later layer
                let to = i + self.back;
                if let (Some(g), true) = (g, to < first.len()) {
                    let at = (t * first.len() + to) * g.k;
                    for (j, y) in g.ids[at..at + g.k].iter().take(self.take).enumerate() {
                        let x = first[to] + *y as usize;
                        if hot[x] || from[x].is_finite() || early.iter().any(|e| e.0 == x) {
                            continue;
                        }
                        if list.len() >= nr {
                            let (k, h) = victim(&list, &heat, &ids, &guessed);
                            if h * self.need > g.right[j] {
                                break;
                            }
                            let old = list.swap_remove(k);
                            from[old] = f64::INFINITY;
                            early.retain(|e| e.0 != old);
                        }
                        list.push(x);
                        guessed[x] = true;
                        early.push_back((x, self.ls[to].2));
                        o.gb += self.ls[to].2 / 1e9;
                    }
                }
                // what is there or coming has a slot, and no more than there are
                assert!(list.len() <= nr && from.iter().filter(|f| f.is_finite()).count() + early.len() == list.len(), "the simulated cache leaks");
                // the CPU takes what is there, then what comes
                come.sort_by(f64::total_cmp);
                let each = size / self.cpu;
                for c in come {
                    if c > now {
                        o.idle += c - now;
                        now = c;
                    }
                    now += each;
                }
            }
        }
        let toks = (tr.rows.len() - warm) as f64;
        o.s = (now - start) / toks;
        o.hit = hits as f64 / n as f64;
        o.gb /= toks;
        o.wasted /= toks;
        o.idle /= toks;
        o
    }
}

fn rates(model: &str, p: &str, ls: &[(usize, usize, f64)], used: usize) -> R<Vec<f64>> {
    Ok(match p {
        "-" => vec![0.0; ls.iter().map(|l| l.1).sum()],
        p if p.ends_with(".gguf") => {
            let (t, c) = counts(&Gguf::open(Path::new(p))?, ls, used as f64)?;
            c.into_iter().map(|x| x / t).collect()
        }
        p => Profile::read(Path::new(p), &Gguf::open(Path::new(model))?)?.rates(),
    })
}

/// "full": the unpruned model's layers, without its file
fn shape(model: &str) -> R<Vec<(usize, usize, f64)>> {
    Ok(if model == "full" { (1..64).map(|l| (l, 256, if l <= 3 || l >= 62 { 17_301_504.0 } else { 15_990_784.0 })).collect() } else { layers(&Gguf::open(Path::new(model))?) })
}

fn time(a: &[String]) -> R<()> {
    let (ls, used) = (shape(&a[0])?, opt("USED", 8usize));
    let rates = rates(&a[0], &a[1], &ls, used)?;
    let t = trace(&a[2], ls.len(), used)?;
    let warm = t.rows.len() / 4;
    let g = match a.get(3) {
        Some(p) => {
            let v: Vec<u16> = std::fs::read(p)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            let k = v.len() / t.rows.len() / ls.len();
            let mut right = vec![0.0; k];
            for (c, r) in v.chunks(k).zip(t.rows.iter().flat_map(|r| r.chunks(used))) {
                c.iter().enumerate().for_each(|(j, x)| right[j] += r.contains(x) as u8 as f64);
            }
            right.iter_mut().for_each(|r| *r /= (t.rows.len() * ls.len()) as f64);
            println!("guesses right, by rank: {}", right.iter().map(|r| format!("{r:.2}")).collect::<Vec<_>>().join(" "));
            Some(Guess { k, ids: v, right })
        }
        None => None,
    };
    let gb = (1u64 << 30) as f64;
    let mut c = Clock { ls: &ls, rates: &rates, policy: Policy { half_life: opt("HALF", Policy::default().half_life), prior: opt("PRIOR", Policy::default().prior) }, ram: opt("GIB", 95.0) * gb, vram: opt("VRAM_GIB", 1.0) * gb,
                        cpu: opt("CPU", 25.0) * 1e9, disk: opt("DISK", 6.5) * 1e9, lat: 0.001, gpu: opt("GPU_MS", 60.0) / 1e3 / ls.len() as f64, back: opt("BACK", 1), take: 0, need: opt("NEED", 1.0) };
    println!("{} tokens, {:.0} GiB RAM, CPU {:.0} GB/s, drive {:.1} GB/s, GPU {:.0} ms a token", t.rows.len() - warm, c.ram / gb, c.cpu / 1e9, c.disk / 1e9, c.gpu * 1e3 * ls.len() as f64);
    let show = |n: String, o: &Timed| println!("{n:<28} {:.3} s a token: hits {:.1} %, {:.2} GB read ({:.2} for nothing), CPU waits {:.3} s", o.s, 100.0 * o.hit, o.gb, o.wasted, o.idle);
    show("no guesses".into(), &c.run(&t, None, used, warm));
    if g.is_some() {
        for take in [4, 6, 8, 10, 12, 16] {
            c.take = take;
            show(format!("first {take} of the guesses"), &c.run(&t, g.as_ref(), used, warm));
        }
    }
    Ok(())
}

/// A prompt run layer by layer (all its rows through a layer at once), then decoding: what the prompt's reads should do
/// to the RAM. PROMPT rows of the trace are the prompt; the next DECODE tokens are scored.
fn prompt(a: &[String]) -> R<()> {
    let (ls, used) = (shape(&a[0])?, opt("USED", 8usize));
    let rates = rates(&a[0], &a[1], &ls, used)?;
    let (p, d) = (opt("PROMPT", 512usize), opt("DECODE", 128usize));
    let total = rates.len();
    let layer_of: Vec<u32> = ls.iter().enumerate().flat_map(|(i, l)| std::iter::repeat_n(i as u32, l.1)).collect();
    let mean = ls.iter().map(|l| l.1 as f64 * l.2).sum::<f64>() / total as f64;
    let nr = ((opt("GIB", 95.0) * (1u64 << 30) as f64 / mean) as usize).min(total);
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|a, b| rates[*b].total_cmp(&rates[*a]).then(a.cmp(b)));
    println!("a prompt of {p} rows, {d} tokens after it, RAM for {nr} of {total} experts");
    for path in &a[2..] {
        let t = trace(path, ls.len(), used)?;
        if t.rows.len() < p + d {
            println!("{}: only {} tokens", t.name, t.rows.len());
            continue;
        }
        for (name, bypass, before, passed) in [("read past the RAM", true, true, false), ("admitted, then counted", false, false, false), ("counted, then admitted", false, true, false), ("admitted, passed layers out", false, false, true), ("counted, passed layers out", false, true, true)] {
            let mut heat = Heat::new(Policy::default(), layer_of.clone(), &rates);
            let mut here = vec![false; total];
            let mut list: Vec<usize> = order[..nr].to_vec();
            list.iter().for_each(|x| here[*x] = true);
            let (mut gb, mut miss) = ([0f64; 2], Vec::new());
            let spans = std::iter::once(0..p).chain((p..p + d).map(|r| r..r + 1));
            for (step, rows) in spans.enumerate() {
                let mut first = 0;
                for (i, l) in ls.iter().enumerate() {
                    let row = |r: usize| t.rows[r][i * used..(i + 1) * used].iter().map(|x| first + *x as usize);
                    let mut ids: Vec<usize> = rows.clone().flat_map(row).collect();
                    ids.sort_unstable();
                    ids.dedup();
                    let early = before && step == 0;
                    if early {
                        rows.clone().for_each(|r| heat.token(i, first, l.1, row(r)));
                    }
                    for &x in ids.iter().filter(|x| !here[**x]).collect::<Vec<_>>() {
                        gb[(step > 0) as usize] += l.2 / 1e9;
                        if bypass && step == 0 {
                            continue;
                        }
                        // (a layer still to come is the last to lose an expert: this very pass will want it)
                        let rank = |y: usize| (passed && step == 0 && layer_of[y] as usize > i, heat.of(y));
                        let k = (0..list.len()).filter(|k| ids.binary_search(&list[*k]).is_err()).min_by(|a, b| { let (a, b) = (rank(list[*a]), rank(list[*b])); a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)) }).ok_or("no victim")?;
                        here[std::mem::replace(&mut list[k], x)] = false;
                        miss.push(x);
                    }
                    miss.drain(..).for_each(|x| here[x] = true);
                    if !early {
                        rows.clone().for_each(|r| heat.token(i, first, l.1, row(r)));
                    }
                    first += l.1;
                }
                if step == 16 {
                    print!("{:<18} {name:<28} prompt reads {:>6.1} GB; decode reads {:.2} GB a token over the first 16", t.name, gb[0], gb[1] / 16.0);
                }
            }
            println!(", {:.2} over {d}", gb[1] / d as f64);
        }
    }
    Ok(())
}

/// Passes of several rows, as speculative decoding makes them. OK of the ROWS are accepted, so the next pass starts after
/// them; the other rows are the text's own next tokens, which flatters wrong drafts (theirs would share less).
fn verify(a: &[String]) -> R<()> {
    let (ls, used) = (shape(&a[0])?, opt("USED", 8usize));
    let rates = rates(&a[0], &a[1], &ls, used)?;
    let total = rates.len();
    let layer_of: Vec<u32> = ls.iter().enumerate().flat_map(|(i, l)| std::iter::repeat_n(i as u32, l.1)).collect();
    let mean = ls.iter().map(|l| l.1 as f64 * l.2).sum::<f64>() / total as f64;
    let nr = ((opt("GIB", 95.0) * (1u64 << 30) as f64 / mean) as usize).min(total);
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|a, b| rates[*b].total_cmp(&rates[*a]).then(a.cmp(b)));
    for path in &a[2..] {
        let t = trace(path, ls.len(), used)?;
        let warm = t.rows.len() / 4;
        for (rows, ok) in [(1usize, 1usize), (2, 2), (4, 4), (8, 8), (2, 1), (4, 2), (4, 3), (8, 4)] {
            let mut heat = Heat::new(Policy::default(), layer_of.clone(), &rates);
            let mut here = vec![false; total];
            let mut list: Vec<usize> = order[..nr].to_vec();
            list.iter().for_each(|x| here[*x] = true);
            let (mut at, mut toks, mut gb, mut uses) = (0usize, 0usize, 0f64, 0usize);
            while at + rows <= t.rows.len() {
                let mut first = 0;
                for (i, l) in ls.iter().enumerate() {
                    let row = |r: usize| t.rows[r][i * used..(i + 1) * used].iter().map(|x| first + *x as usize);
                    let mut ids: Vec<usize> = (at..at + rows).flat_map(row).collect();
                    ids.sort_unstable();
                    ids.dedup();
                    (at..at + ok).for_each(|r| heat.token(i, first, l.1, row(r)));
                    let miss: Vec<usize> = ids.iter().copied().filter(|x| !here[*x]).collect();
                    if at >= warm {
                        gb += miss.len() as f64 * l.2 / 1e9;
                        uses += ids.len();
                    }
                    for x in miss {
                        let k = (0..list.len()).filter(|k| ids.binary_search(&list[*k]).is_err()).min_by(|a, b| heat.of(list[*a]).total_cmp(&heat.of(list[*b]))).ok_or("no victim")?;
                        here[std::mem::replace(&mut list[k], x)] = false;
                        here[x] = true;
                    }
                    first += l.1;
                }
                if at >= warm {
                    toks += ok;
                }
                at += ok;
            }
            println!("{:<18} passes of {rows} rows, {ok} accepted: {:.2} GB read and {:.0} experts computed a token", t.name, gb / toks as f64, uses as f64 / toks as f64);
        }
    }
    Ok(())
}

/// VRAM as a cache of experts that cross to the card anyway (CROSS a layer and token at most), by how many slots it has.
/// Every text is scored after its first quarter; the fixed set, and what the slots start with, is the profile's hottest.
fn vram(a: &[String]) -> R<()> {
    let (ls, used) = (shape(&a[0])?, opt("USED", 8usize));
    let rates = rates(&a[0], &a[1], &ls, used)?;
    let layer_of: Vec<u32> = ls.iter().enumerate().flat_map(|(i, l)| std::iter::repeat_n(i as u32, l.1)).collect();
    let mut order: Vec<usize> = (0..rates.len()).collect();
    order.sort_by(|a, b| rates[*b].total_cmp(&rates[*a]).then(a.cmp(b)));
    #[derive(Clone, Copy, PartialEq)]
    enum Keep {
        Fixed,
        Recent,
        /// half-life; whether a layer has its own slots; whether a newcomer must be hotter than the one it replaces
        Heat(f64, bool, bool),
        Best,
    }
    let texts = a[2..].iter().map(|p| trace(p, ls.len(), used)).collect::<R<Vec<_>>>()?;
    println!("share of lookups in VRAM (and new experts kept a token); texts: {}", texts.iter().map(|t| t.name.trim_start_matches("trace-")).collect::<Vec<_>>().join(" "));
    for slots in [60usize, 141, 250] {
        for cross in [1usize, 2, 3] {
            let mut ways = vec![("the next use is known".to_string(), Keep::Best), ("least recently used".into(), Keep::Recent)];
            if cross == 1 {
                ways.insert(0, ("fixed".into(), Keep::Fixed));
            }
            for h in [2.0, 8.0, 32.0] {
                ways.push((format!("heat {h}, shared, always in"), Keep::Heat(h, false, false)));
                ways.push((format!("heat {h}, shared, if hotter"), Keep::Heat(h, false, true)));
                ways.push((format!("heat {h}, by layer, if hotter"), Keep::Heat(h, true, true)));
            }
            for (name, keep) in ways {
                let (mut line, mut sum) = (String::new(), (0f64, 0f64));
                for t in &texts {
                    let half = if let Keep::Heat(h, ..) = keep { h } else { 32.0 };
                    let mut heat = Heat::new(Policy { half_life: half, ..Policy::default() }, layer_of.clone(), &rates);
                    // the place in time of each expert's uses, from the last back
                    let mut uses: Vec<Vec<usize>> = vec![Vec::new(); rates.len()];
                    if keep == Keep::Best {
                        for (n, row) in t.rows.iter().enumerate().rev() {
                            let mut first = 0;
                            for (i, l) in ls.iter().enumerate() {
                                row[i * used..(i + 1) * used].iter().for_each(|x| uses[first + *x as usize].push(n * ls.len() + i));
                                first += l.1;
                            }
                        }
                    }
                    let mut last = vec![0usize; rates.len()];
                    let mut held: Vec<usize> = order[..slots].to_vec();
                    if let Keep::Heat(_, true, _) = keep {
                        held.clear();
                        let mut first = 0;
                        for (i, l) in ls.iter().enumerate() {
                            let n = slots / ls.len() + (i < slots % ls.len()) as usize;
                            held.extend(order.iter().copied().filter(|x| (first..first + l.1).contains(x)).take(n));
                            first += l.1;
                        }
                    }
                    let (mut hit, mut all, mut came) = (0u64, 0u64, 0u64);
                    for (n, row) in t.rows.iter().enumerate() {
                        let score = n >= t.rows.len() / 4;
                        let mut first = 0;
                        for (i, l) in ls.iter().enumerate() {
                            let ids: Vec<usize> = row[i * used..(i + 1) * used].iter().map(|x| first + *x as usize).collect();
                            heat.token(i, first, l.1, ids.iter().copied());
                            for x in &ids {
                                last[*x] = n * ls.len() + i + 1;
                                uses[*x].pop();
                            }
                            let mut miss: Vec<usize> = ids.iter().copied().filter(|x| !held.contains(x)).collect();
                            if score {
                                all += used as u64;
                                hit += (used - miss.len()) as u64;
                            }
                            // how much an expert is worth keeping
                            let worth = |x: usize| match keep {
                                Keep::Best => -(uses[x].last().copied().unwrap_or(usize::MAX) as f64),
                                Keep::Recent => last[x] as f64,
                                _ => heat.of(x),
                            };
                            miss.sort_by(|a, b| if keep == Keep::Recent { heat.of(*b).total_cmp(&heat.of(*a)) } else { worth(*b).total_cmp(&worth(*a)) });
                            let (own, must) = match keep {
                                Keep::Heat(_, own, must) => (own, must),
                                k => (false, k == Keep::Best),
                            };
                            for x in miss.into_iter().take(if keep == Keep::Fixed { 0 } else { cross }) {
                                // (an expert this layer uses now is on the card: its slot is not free yet)
                                let out = (0..held.len()).filter(|k| (!own || layer_of[held[*k]] as usize == i) && !ids.contains(&held[*k])).min_by(|a, b| worth(held[*a]).total_cmp(&worth(held[*b])));
                                if let Some(k) = out.filter(|k| !must || worth(x) > worth(held[*k])) {
                                    held[k] = x;
                                    came += score as u64;
                                }
                            }
                            first += l.1;
                        }
                    }
                    let toks = (t.rows.len() - t.rows.len() / 4) as f64;
                    line += &format!(" {:>5.1}", 100.0 * hit as f64 / all as f64);
                    sum = (sum.0 + 100.0 * hit as f64 / all as f64, sum.1 + came as f64 / toks);
                }
                println!("{slots:>4} slots, {cross} a layer, {name:<30} {:>5.1} % ({:>5.1} in) |{line}", sum.0 / texts.len() as f64, sum.1 / texts.len() as f64);
            }
        }
    }
    Ok(())
}

/// Recorded drafts replayed (DIR: route.u8, tokens.i32, draft.bin, reject.u8 of the reference's recorder): what reading
/// and computing an accepted token costs when drafting stops at the first confidence under a gate. The prompt runs as
/// one pass before. A refused row's experts are the recorded ones; where none were, the true token's stand in (counted).
fn drafts(a: &[String]) -> R<()> {
    let (ls, used) = (shape(&a[0])?, opt("USED", 8usize));
    let rates = rates(&a[0], &a[1], &ls, used)?;
    let total = rates.len();
    let layer_of: Vec<u32> = ls.iter().enumerate().flat_map(|(i, l)| std::iter::repeat_n(i as u32, l.1)).collect();
    let mean = ls.iter().map(|l| l.1 as f64 * l.2).sum::<f64>() / total as f64;
    let nr = ((opt("GIB", 88.0) * (1u64 << 30) as f64 / mean) as usize).min(total);
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|a, b| rates[*b].total_cmp(&rates[*a]).then(a.cmp(b)));
    let w = ls.len() * used;
    let int = |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    for (gate, most) in [(2f32, 0usize), (0.95, 7), (0.9, 7), (0.8, 7), (0.7, 7), (0.5, 7), (0.3, 7), (0.0, 3), (0.0, 7)] {
        let (mut all, mut by) = ([0f64; 6], String::new());
        for dir in &a[2..] {
            let file = |n: &str| std::fs::read(Path::new(dir).join(n));
            let (route, tokens, draft, reject) = (file("route.u8")?, file("tokens.i32")?, file("draft.bin")?, file("reject.u8")?);
            let (row, token): (Vec<&[u8]>, Vec<i32>) = (route.chunks_exact(w).collect(), tokens.chunks_exact(4).map(int).collect());
            let at_pos: std::collections::HashMap<i32, &[u8]> = draft.chunks_exact(68).map(|d| (int(d), &d[4..])).collect();
            let known: std::collections::HashMap<(i32, i32), &[u8]> = reject.chunks_exact(8 + w).map(|d| ((int(d), int(&d[4..])), &d[8..])).collect();
            let mut heat = Heat::new(Policy::default(), layer_of.clone(), &rates);
            let mut here = vec![false; total];
            let mut list: Vec<usize> = order[..nr].to_vec();
            list.iter().for_each(|x| here[*x] = true);
            let mut n = [0f64; 6];
            let mut at = 0;
            let prompt = *at_pos.keys().min().ok_or("no drafts")? as usize + 1;
            while at < row.len() {
                let (mut rows, mut ok) = (vec![row[at]], 1);
                if at == 0 {
                    rows = row[..prompt].to_vec();
                    ok = prompt;
                } else if let Some(d) = at_pos.get(&(at as i32)) {
                    for j in 0..most {
                        let (q, x) = (at + 1 + j, int(&d[4 * j..]));
                        if q >= row.len() || f32::from_bits(int(&d[32 + 4 * j..]) as u32) < gate {
                            break;
                        }
                        if ok == rows.len() && token[q] == x {
                            (rows.push(row[q]), ok += 1);
                            continue;
                        }
                        let k = known.get(&(q as i32, x));
                        n[4] += 1.0;
                        n[5] += k.is_none() as u8 as f64;
                        rows.push(k.copied().unwrap_or(row[q]));
                    }
                }
                let mut first = 0;
                for (i, l) in ls.iter().enumerate() {
                    let of = |r: &[u8]| r[i * used..(i + 1) * used].iter().map(|x| first + *x as usize).collect::<Vec<_>>();
                    let mut ids: Vec<usize> = rows.iter().flat_map(|r| of(r)).collect();
                    ids.sort_unstable();
                    ids.dedup();
                    rows[..ok].iter().for_each(|r| heat.token(i, first, l.1, of(r).into_iter()));
                    let miss: Vec<usize> = ids.iter().copied().filter(|x| !here[*x]).collect();
                    if at > 0 {
                        n[0] += miss.len() as f64 * l.2 / 1e9;
                        n[1] += ids.len() as f64;
                    }
                    for x in miss {
                        let rank = |y: usize| heat.of(y) + if at == 0 && layer_of[y] as usize > i { 2.0 } else { 0.0 };
                        let k = (0..list.len()).filter(|k| ids.binary_search(&list[*k]).is_err()).min_by(|a, b| rank(list[*a]).total_cmp(&rank(list[*b]))).ok_or("no victim")?;
                        here[std::mem::replace(&mut list[k], x)] = false;
                        here[x] = true;
                    }
                    first += l.1;
                }
                if at > 0 {
                    n[2] += ok as f64;
                    n[3] += 1.0;
                }
                at += ok;
            }
            all.iter_mut().zip(n).for_each(|(a, n)| *a += n);
            by += &format!("  {} {:.2} GB {:.2} tok", Path::new(dir).file_name().map_or("".into(), |x| x.to_string_lossy()), n[0] / n[2], n[2] / n[3]);
        }
        println!("gate {gate:<4} at most {most}: {:.2} GB read, {:.0} experts a token, {:.2} tokens a pass, {} refused rows ({} with unknown experts) |{by}", all[0] / all[2], all[1] / all[2], all[2] / all[3], all[4], all[5]);
    }
    Ok(())
}

/// How well layer l's experts are known before it: its router on an earlier state. `state-L.f32`: [tokens][d] dumps.
fn ahead(a: &[String]) -> R<()> {
    let f = Gguf::open(Path::new(&a[0]))?;
    let (ls, used) = (layers(&f), opt("USED", 8usize));
    let floats = |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let tensor = |n: String| -> R<Vec<f32>> { Ok(floats(f.read(f.tensor(&n).ok_or(format!("no {n}"))?)?)) };
    let state = |n: &str, l: usize| -> R<Vec<f32>> { Ok(floats(std::fs::read(Path::new(&a[1]).join(format!("{n}-{l}.f32")))?)) };
    // (the state, how many layers before)
    let from = [("ffn_inp", 0usize), ("l_out", 1), ("ffn_inp", 1), ("l_out", 2), ("ffn_inp", 2), ("ffn_inp", 3)];
    let tops = [8usize, 10, 12, 16, 24];
    let mut found = vec![vec![0u64; tops.len()]; from.len()];
    let mut all = vec![0u64; from.len()];
    // the trace and the guesses (first 16, by the state GUESS_FROM of the list above) for `time`
    let pick: usize = opt("GUESS_FROM", 2);
    let (mut seen, mut guess): (Vec<Vec<u16>>, Vec<Vec<u16>>) = (Vec::new(), Vec::new());
    for &(l, n, _) in &ls {
        let (norm, gate, bias) = (tensor(format!("blk.{l}.ffn_norm.weight"))?, tensor(format!("blk.{l}.ffn_gate_inp.weight"))?, tensor(format!("blk.{l}.exp_probs_b.bias"))?);
        let d = norm.len();
        let top = |x: &[f32], k: usize| -> Vec<usize> {
            let rms = (x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / d as f64 + 1e-12).sqrt() as f32;
            let p: Vec<f32> = (0..n).map(|e| { let s: f32 = gate[e * d..(e + 1) * d].iter().zip(x).zip(&norm).map(|((g, x), w)| g * x * w).sum(); 1.0 / (1.0 + (-s / rms).exp()) + bias[e] }).collect();
            let mut o: Vec<usize> = (0..n).collect();
            o.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
            o.truncate(k);
            o
        };
        let truth: Vec<Vec<usize>> = match std::fs::read(Path::new(&a[1]).join("route.u8")) {
            Ok(b) => b.chunks(ls.len() * used).map(|r| r[seen.len() * used..(seen.len() + 1) * used].iter().map(|x| *x as usize).collect()).collect(),
            Err(_) => state("ffn_inp", l)?.chunks(d).map(|x| top(x, used)).collect(),
        };
        seen.push(truth.iter().flatten().map(|x| *x as u16).collect());
        guess.push(vec![0; truth.len() * 16]);
        for (i, (name, back)) in from.iter().enumerate() {
            if l < *back || !Path::new(&a[1]).join(format!("{name}-{}.f32", l - back)).exists() {
                continue;
            }
            let s = state(name, l - back)?;
            // a dump may hold fewer rows of the last layer
            for (row, (x, t)) in s.chunks(d).zip(&truth).enumerate() {
                let g = top(x, 24);
                if i == pick {
                    let to = guess.last_mut().expect("this layer's");
                    to[row * 16..(row + 1) * 16].iter_mut().zip(&g).for_each(|(o, e)| *o = *e as u16);
                }
                for (j, k) in tops.iter().enumerate() {
                    found[i][j] += t.iter().filter(|e| g[..*k].contains(e)).count() as u64;
                }
                all[i] += used as u64;
            }
        }
    }
    if let Some(out) = a.get(2) {
        for (name, v, w) in [("trace", &seen, used), ("guess", &guess, 16)] {
            let rows = v[0].len() / w;
            let b: Vec<u8> = (0..rows).flat_map(|r| v.iter().flat_map(move |l| l[r * w..(r + 1) * w].iter().flat_map(|x| x.to_le_bytes()))).collect();
            std::fs::write(format!("{out}-{name}.u16"), b)?;
        }
    }
    println!("share of the {used} experts among the router's first k on an earlier state, k = {tops:?}");
    for (i, (name, back)) in from.iter().enumerate().filter(|x| all[x.0] > 0) {
        println!("{name:>8} {back} layers before: {}", found[i].iter().map(|x| format!("{:.3}", *x as f64 / all[i] as f64)).collect::<Vec<_>>().join("  "));
    }
    Ok(())
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).filter(|a| !a.split_once('=').is_some_and(|(k, _)| k.chars().all(|c| c.is_ascii_uppercase() || c == '_'))).collect();
    match (a.first().map(String::as_str), a.len()) {
        (Some("drive"), 2..) => drive(&a[1..]),
        (Some("heat"), 2..) => heat(&a[1..]),
        (Some("run"), 3..) => run(&a[1..]),
        (Some("sim"), 4..) => sim(&a[1..]),
        (Some("time"), 4..=5) => time(&a[1..]),
        (Some("verify"), 4..) => verify(&a[1..]),
        (Some("vram"), 4..) => vram(&a[1..]),
        (Some("drafts"), 4..) => drafts(&a[1..]),
        (Some("prompt"), 4..) => prompt(&a[1..]),
        (Some("ahead"), 3..=4) => ahead(&a[1..]),
        (Some("imatrix"), 4) => imatrix(&a[1..]),
        _ => Err("ergo-store drive FILE... | heat FILE... | run MODEL TRACE [GIB] [TOKENS] | sim MODEL|full PROFILE|IMATRIX.gguf|- TRACE... | time MODEL|full PROFILE TRACE [GUESSES] | prompt MODEL|full PROFILE TRACE... | verify MODEL|full PROFILE TRACE... | drafts MODEL|full PROFILE DIR... | vram MODEL|full PROFILE TRACE... | ahead MODEL DUMPS [OUT] | imatrix MODEL IMATRIX PROFILE".into()),
    }
}
