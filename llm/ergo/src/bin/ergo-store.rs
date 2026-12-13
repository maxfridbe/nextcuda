//! The expert store's bench and simulator.
//!   ergo-store drive FILE...                      O_DIRECT random reads: GB/s by read size and reads in flight
//!   ergo-store run MODEL TRACE [GIB] [TOKENS]     the real store driven by recorded routing: hit rate, reads, time a token
//!   ergo-store sim MODEL|full PROFILE|IMATRIX.gguf|- TRACE...   cache policies on recorded routing, no reads
//!   ergo-store imatrix MODEL IMATRIX PROFILE      a first routing profile from an importance matrix's counts
//! A trace: u16 little-endian, [tokens][MoE layers][experts a token] (ids inside the layer). Options by environment:
//! GIB (sim: RAM sizes, comma-separated), USED (experts a token, 8), CPU (GB/s of weights), DISK (GB/s), GPU_MS (a token's
//! work outside the experts), for the time model; READERS, PIECE_KB, FILL, VRAM_GIB for `run`.

use nextcuda_core::Gpu;
use nextcuda_gguf::Gguf;
use nextcuda_llm_ergo::store::{heat::Heat, Place, Plan, Policy, Profile, Store};
use std::path::Path;
use std::time::Instant;

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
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
    let (cpu, disk, gpu) = (env("CPU", 20.0) * 1e9, env("DISK", 6.0) * 1e9, env("GPU_MS", 60.0) / 1e3 / ls.len() as f64);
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
    // "full": the unpruned model's layers, without its file
    let ls: Vec<(usize, usize, f64)> = if a[0] == "full" { (1..64).map(|l| (l, 256, if l <= 3 || l >= 62 { 17_301_504.0 } else { 15_990_784.0 })).collect() } else { layers(&Gguf::open(Path::new(&a[0]))?) };
    let used = env("USED", 8usize);
    let total: usize = ls.iter().map(|l| l.1).sum();
    let rates = match &a[1][..] {
        "-" => vec![0.0; total],
        p if p.ends_with(".gguf") => {
            let (t, c) = counts(&Gguf::open(Path::new(p))?, &ls, used as f64)?;
            c.into_iter().map(|x| x / t).collect()
        }
        p => Profile::read(Path::new(p), &Gguf::open(Path::new(&a[0]))?)?.rates(),
    };
    let ts: Vec<Trace> = a[2..].iter().map(|p| trace(p, ls.len(), used)).collect::<R<_>>()?;
    let h = |half_life, prior| Kind::Heat(Policy { half_life, prior });
    let mut kinds = vec![("profile pinned".to_string(), Kind::Pinned), ("LRU".into(), Kind::Lru)];
    for hl in [8.0, 16.0, 32.0, 64.0, 128.0, 256.0] {
        for pr in [0.0, 4.0, 16.0, 64.0] {
            kinds.push((format!("heat half-life {hl} prior {pr}"), h(hl, pr)));
        }
    }
    kinds.push(("best possible".into(), Kind::Belady));
    for gib in env("GIB", "95".to_string()).split(',').map(|v| v.parse::<f64>()).collect::<Result<Vec<_>, _>>()? {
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

/// The store itself on a trace: every expert's bytes are touched as the CPU kernels would (one pass over them)
fn run(a: &[String]) -> R<()> {
    let f = Gguf::open(Path::new(&a[0]))?;
    let (ls, used) = (layers(&f), env("USED", 8usize));
    let t = trace(&a[1], ls.len(), used)?;
    let gib: f64 = a.get(2).map_or(Ok(8.0), |v| v.parse())?;
    let n: usize = a.get(3).map_or(Ok(t.rows.len()), |v| v.parse())?;
    let profile = std::env::var("PROFILE").ok().map(Into::into);
    let gpu = if std::env::var("GPU").is_ok() { Gpu::open(0)? } else { Gpu::detached("none") };
    let plan = Plan { ram_bytes: (gib * (1u64 << 30) as f64) as u64, vram_bytes: (env("VRAM_GIB", 0.0) * (1u64 << 30) as f64) as u64, profile, fill: env("FILL", 1) != 0, readers: env("READERS", 24), piece: env("PIECE_KB", 2048usize) << 10, ..Plan::default() };
    let s = Store::open(&f, &gpu, plan, &mut |l| println!("{l}"))?;
    let t0 = Instant::now();
    while s.filling() > 0 && env("WAIT_FILL", 1) != 0 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let filled = s.stats().read_bytes as f64;
    println!("filled {:.1} GB in {:.1} s ({:.2} GB/s)", filled / 1e9, t0.elapsed().as_secs_f64(), filled / 1e9 / t0.elapsed().as_secs_f64());
    let touch = env("TOUCH", 1) != 0;
    let (mut sum, mut lock) = (0u64, 0f64);
    let mut lat = Vec::new();
    let (b0, t0) = (s.stats(), Instant::now());
    for r in &t.rows[..n.min(t.rows.len())] {
        for (i, l) in ls.iter().enumerate() {
            let ids: Vec<usize> = r[i * used..(i + 1) * used].iter().map(|x| *x as usize).collect();
            let tl = Instant::now();
            let missed = s.stats().missed;
            let mut g = s.ensure(l.0, &ids)?;
            s.count(l.0, &ids)?;
            lock += tl.elapsed().as_secs_f64();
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
    println!("{toks} tokens: {:.3} s a token; {:.1} % hits; {:.2} GB read a token, {:.2} GB/s over the run, {:.2} while waiting; waited {:.3} s a token; store's own time {:.2} ms a token [{sum:x}]",
             dt / toks, 100.0 * (b1.ram + b1.vram) as f64 / (b1.ram + b1.vram + b1.missed) as f64, gb / toks, gb / dt, gb / (b1.wait_s - b0.wait_s).max(1e-9), (b1.wait_s - b0.wait_s) / toks, lock / toks * 1e3);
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
    let secs: f64 = env("SECS", 3.0);
    let cpu = || -> f64 {
        let s = std::fs::read_to_string("/proc/stat").unwrap_or_default();
        let v: Vec<f64> = s.lines().next().unwrap_or("").split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
        (v.iter().take(8).sum::<f64>() - v.get(3).unwrap_or(&0.0) - v.get(4).unwrap_or(&0.0)) / 100.0
    };
    let c = cpu();
    std::thread::sleep(std::time::Duration::from_secs(2));
    println!("before: {:.2} CPUs busy", (cpu() - c) / 2.0);
    for kib in env("KIB", "512,2048,8192,16384".to_string()).split(',').map(|v| v.parse::<usize>()).collect::<Result<Vec<_>, _>>()? {
        for qd in env("QD", "1,2,4,8,16,24,32".to_string()).split(',').map(|v| v.parse::<usize>()).collect::<Result<Vec<_>, _>>()? {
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
    let (tokens, counts) = counts(&m, &layers(&f), env("USED", 8.0))?;
    Profile::write(Path::new(&a[2]), &f, tokens, counts)?;
    println!("{}: {tokens:.0} tokens", a[2]);
    Ok(())
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match (a.first().map(String::as_str), a.len()) {
        (Some("drive"), 2..) => drive(&a[1..]),
        (Some("run"), 3..) => run(&a[1..]),
        (Some("sim"), 4..) => sim(&a[1..]),
        (Some("imatrix"), 4) => imatrix(&a[1..]),
        _ => Err("ergo-store drive FILE... | run MODEL TRACE [GIB] [TOKENS] | sim MODEL|full PROFILE|IMATRIX.gguf|- TRACE... | imatrix MODEL IMATRIX PROFILE".into()),
    }
}
