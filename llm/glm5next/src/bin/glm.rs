//! The engine by hand.
//!   glm MODEL run LIST OUT        each line of LIST, name<TAB>file (text, or *.i32 ids)<TAB>tokens to make<TAB>logits(0|1), as
//!                                 reference/glm5next's glm-ref: OUT/name/{tokens.i32, gen.tsv, logits.f32, <tensor>.f32 for names
//!                                 that match one of --tap PREFIX,..}
//!   glm MODEL rows FILE [--at N]  short passes against single rows from position N on: the logits' bits, and after a rollback
//!   glm MODEL turns FILE,FILE.. [--n 256] [--turn 16] [--pols 0,1:0.7:0.6,..]   the policies in turns along the files' answers,
//!                                 at most --n tokens each; a policy: DRAFTS[:FLOOR[:ALL[:CROSS[:COST[:AHEAD[:WARM[:LINE[:LCOST[:UNITS[:MV[:LDENSE]]]]]]]]]]]
//!                                 [/ECHO_MIN[:ECHO_MAX[:ECHO_SHARE[:ECHO_MODE[:ECHO_TRUST]]]]] (the context's echoes, engine::EchoPolicy)
//!                                 [--temp T --top-p P --seed N]: sampled answers instead of the likeliest tokens
//!                                 [--ids DIR]: each answer's tokens to DIR/<file's name>.ids (u32)
//!   glm MODEL drafts FILE,FILE.. [--n 128]   how sure the draft block is and how often it is right, gate or no gate
//! --sections 1 (in `run`: reading's time on the card by section, slower as it is waited for)
//! --ctx N, --chunk N (the prompt N rows a pass), --max N --floor P --all P --echo MIN:MAX:SHARE:MODE:TRUST (drafts in `run`)
use std::io::Write;
use std::time::Instant;

use nextcuda_core::{DevBuf, Gpu};
use nextcuda_gguf::Gguf;
use nextcuda_llm_glm5next::echo::Echo;
use nextcuda_llm_glm5next::engine::{EchoPolicy, Policy};
use nextcuda_llm_glm5next::{Glm, Options};

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn argmax(l: &[f32]) -> u32 {
    let mut k = 0;
    for (i, v) in l.iter().enumerate() {
        if *v > l[k] {
            k = i;
        }
    }
    k as u32
}

/// MIN[:MAX[:SHARE[:MODE[:TRUST]]]]
fn echo_policy(s: &str) -> EchoPolicy {
    let v: Vec<f32> = s.split(':').filter_map(|x| x.parse().ok()).collect();
    EchoPolicy { min: v.first().map_or(0, |x| *x as usize), max: v.get(1).map_or(5, |x| *x as usize).clamp(1, nextcuda_llm_glm5next::VERIFY - 1),
                 share: v.get(2).copied().unwrap_or(0.5), mode: v.get(3).map_or(0, |x| *x as u8), trust: v.get(4).copied().unwrap_or(0.0) }
}

fn raw<T>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

struct Text {
    tok: nextcuda_tok::Tokenizer,
}

impl Text {
    fn ids(&self, p: &str) -> R<Vec<u32>> {
        let b = std::fs::read(p).map_err(|x| format!("{p}: {x}"))?;
        Ok(if p.ends_with(".i32") { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() } else { self.tok.encode(&String::from_utf8(b)?) })
    }
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |n: &str| a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).cloned();
    let num = |n: &str, d: f64| opt(n).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (path, what) = (a.first().ok_or("a model")?, a.get(1).ok_or("what to do")?);
    let f = Gguf::open(std::path::Path::new(path))?;
    let t = Text { tok: nextcuda_tok::Tokenizer::from_gguf(&f)? };
    let gpu = Gpu::open(0)?;
    let ctx = num("--ctx", 4096.0) as usize;
    let mut o = Options::of_env();
    o.ctx = ctx;
    o.draft = num("--mtp", 1.0) > 0.0;
    if o.profile.is_none() {
        o.profile = Some(std::path::Path::new(path).with_file_name("glm-5.3-flash.routes"));
    }
    let mut m = Glm::load(&f, &gpu, &o, &mut |s| eprintln!("{s}"))?;
    let chunk = (num("--chunk", m.opt.group as f64) as usize).min(m.opt.group);
    let mut s = m.session(ctx)?;
    let quiet = &mut |_: &str, _: &DevBuf| Ok(());
    let pol = Policy { max: num("--max", 0.0) as usize, floor: num("--floor", 0.3) as f32, all: num("--all", 0.0) as f32, echo: opt("--echo").map_or_else(EchoPolicy::default, |v| echo_policy(&v)) };
    match what.as_str() {
        "run" => {
            let (list, out) = (std::fs::read_to_string(&a[2])?, &a[3]);
            let taps: Vec<String> = opt("--tap").map(|v| v.split(',').map(String::from).collect()).unwrap_or_default();
            m.listen.store(!taps.is_empty(), std::sync::atomic::Ordering::Relaxed);
            for line in list.lines() {
                let c: Vec<&str> = line.split('\t').collect();
                let (ids, n, all) = (t.ids(c[1])?, c[2].parse::<usize>()?, c.get(3) == Some(&"1"));
                let dir = format!("{out}/{}", c[0]);
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir)?;
                m.reset(&mut s)?;
                let mut lf = if all { Some(std::io::BufWriter::new(std::fs::File::create(format!("{dir}/logits.f32"))?)) } else { None };
                *m.times.lock().unwrap() = Default::default();
                m.sections(opt("--sections").is_some());
                let (t0, mut last) = (Instant::now(), Vec::new());
                for part in ids.chunks(chunk) {
                    let tap = &mut |name: &str, b: &DevBuf| {
                        if taps.iter().any(|p| name.starts_with(p.as_str())) {
                            let v = b.to_f32()?;
                            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/{name}.f32")).map_err(|x| nextcuda_core::Error(x.to_string()))?;
                            f.write_all(raw(&v)).map_err(|x| nextcuda_core::Error(x.to_string()))?;
                        }
                        Ok(())
                    };
                    let rows = m.pass(&mut s, part, if all { part.len() } else { 1 }, tap)?;
                    if let Some(f) = &mut lf {
                        for r in &rows {
                            f.write_all(raw(r))?;
                        }
                    }
                    last = rows.into_iter().last().unwrap_or_default();
                }
                let read = t0.elapsed().as_secs_f64();
                for (n, s) in m.sections(false) {
                    eprintln!("   {n}: {s:.2} s");
                }
                let rt = *m.times.lock().unwrap();
                eprintln!("   reading: {:.2} s in the passes, {:.2} s of it the routed experts' part ({} crossed; {} on the CPU in {:.2} s meanwhile)", rt.pass, rt.read_experts, rt.brought, rt.read_cpu_n, rt.read_cpu);
                let mut g = std::fs::File::create(format!("{dir}/gen.tsv"))?;
                let mut toks = ids.clone();
                let mut x = argmax(&last);
                let mut draw = |l: &[f32]| -> u32 {
                    let k = argmax(l) as usize;
                    let second = l.iter().enumerate().filter(|v| v.0 != k).map(|v| *v.1).fold(f32::NEG_INFINITY, f32::max);
                    let _ = writeln!(g, "{k}\t{:.5}\t{:.5}", l[k], l[k] - second);
                    k as u32
                };
                draw(&last);
                toks.push(x);
                *m.times.lock().unwrap() = Default::default();
                let (t1, mut drafts, mut right, mut steps) = (Instant::now(), 0, 0, 0);
                let mut echo = Echo::default();
                echo.push(&ids);
                while toks.len() - ids.len() < n && ![154820, 154827, 154829].contains(&x) {
                    let (y, d) = m.step(&mut s, x, pol, Some(&mut echo), &mut draw)?;
                    (drafts, right, steps) = (drafts + d, right + y.len() - 1, steps + 1);
                    toks.extend(&y);
                    x = *toks.last().unwrap();
                }
                let w = t1.elapsed().as_secs_f64();
                std::fs::write(format!("{dir}/tokens.i32"), raw(&toks))?;
                let made = toks.len() - ids.len() - 1;
                eprintln!("== {}: {} tokens read in {read:.2} s ({:.0}/s), {made} made in {w:.2} s ({:.2}/s); {steps} steps, {right} of {drafts} drafts right\n   {:?}", c[0], ids.len(), ids.len() as f64 / read, made as f64 / w, m.times.lock().unwrap());
                eprintln!("{}", t.tok.decode(&toks[ids.len()..]));
            }
        }
        "rows" => {
            m.by_row(true);
            let ids = t.ids(&a[2])?;
            let at = num("--at", 40.0) as usize;
            let mut s2 = m.session(ctx)?;
            let mut bad = 0;
            for n in num("--from", 2.0) as usize..=num("--to", 6.0) as usize {
                if ids.len() < at + n + 3 {
                    return Err("the text is too short".into());
                }
                let mut one = Vec::new();
                m.reset(&mut s)?;
                m.pass(&mut s, &ids[..at], 1, quiet)?;
                m.copy_session(&mut s2, &s)?;
                for k in 0..n + 3 {
                    one.extend(m.pass(&mut s, &ids[at + k..at + k + 1], 1, quiet)?);
                }
                let eq = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
                // (each try from the same saved session: reading the prompt again would move experts between the card and the CPU,
                // whose sums round differently)
                m.copy_session(&mut s, &s2)?;
                let many = m.pass(&mut s, &ids[at..at + n], n, quiet)?;
                let whole = eq(&many, &one);
                if !whole {
                    // the first tensor that is off, and by how much at most over its size
                    let off = many.iter().flatten().zip(one.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("   logits off by at most {off:.2e}");
                    type Seen = Vec<(String, Vec<f32>)>;
                    m.listen.store(true, std::sync::atomic::Ordering::Relaxed);
                    let seen = |s: &mut nextcuda_llm_glm5next::Session, by: usize| -> R<Seen> {
                        let mut v: Seen = Vec::new();
                        m.copy_session(s, &s2)?;
                        for p in ids[at..at + n].chunks(by) {
                            m.pass(s, p, p.len(), &mut |name: &str, b: &DevBuf| {
                                let x = b.to_f32()?;
                                match v.iter_mut().find(|v| v.0 == name) {
                                    Some(v) => v.1.extend(x),
                                    None => v.push((name.to_string(), x)),
                                }
                                Ok(())
                            })?;
                        }
                        Ok(v)
                    };
                    let (a, b) = (seen(&mut s, n)?, seen(&mut s, 1)?);
                    m.listen.store(false, std::sync::atomic::Ordering::Relaxed);
                    let mut shown = 0;
                    for ((name, a), (_, b)) in a.iter().zip(&b) {
                        let d = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                        if (d > 0.0 || a.len() != b.len()) && shown < 6 {
                            println!("   {name}: {} / {} values, off by at most {d:.2e} of {:.2e}", a.len(), b.len(), a.iter().fold(0f32, |m, v| m.max(v.abs())));
                            shown += 1;
                        }
                    }
                }
                // all but one row taken back, then on from there
                for keep in 1..n {
                    m.copy_session(&mut s, &s2)?;
                    m.pass(&mut s, &ids[at..at + n], n, quiet)?;
                    m.rollback(&mut s, keep)?;
                    let mut on = Vec::new();
                    for k in keep..n + 3 {
                        on.extend(m.pass(&mut s, &ids[at + k..at + k + 1], 1, quiet)?);
                    }
                    let ok = eq(&on, &one[keep..]);
                    if !ok {
                        for (k, (a, b)) in on.iter().zip(&one[keep..]).enumerate() {
                            print!(" [{keep} kept, {k} on: {:.1e}]", a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
                        }
                    }
                    bad += !ok as usize;
                    print!("{}", if ok { "." } else { "X" });
                }
                bad += !whole as usize;
                println!(" {n} rows at once: {}", if whole { "the same bits" } else { "DIFFERENT" });
            }
            if bad > 0 {
                return Err(format!("{bad} differ").into());
            }
        }
        "drafts" => {
            // greedy answers a token a pass, and at each what the draft block would have said, however unsure: FILE<TAB>(chance, right) x 3
            let n = num("--n", 128.0) as usize;
            for file in a[2].split(',') {
                m.reset(&mut s)?;
                let mut last = Vec::new();
                for part in t.ids(file)?.chunks(chunk) {
                    last = m.pass(&mut s, part, 1, quiet)?.pop().unwrap_or_default();
                }
                let (mut ids, mut said) = (vec![argmax(&last)], Vec::new());
                *m.times.lock().unwrap() = Default::default();
                let t0 = Instant::now();
                while ids.len() < n && ![154820, 154827, 154829].contains(ids.last().unwrap()) {
                    let x = *ids.last().unwrap();
                    said.push(m.draft(&mut s, x, 3, 0.0, 0.0)?);
                    ids.push(argmax(&m.pass(&mut s, &[x], 1, quiet)?[0]));
                }
                let (tm, w) = (*m.times.lock().unwrap(), t0.elapsed().as_secs_f64());
                let p = tm.passes.max(1) as f64 / 1e3;
                eprintln!("{file}: {} tokens, {:.1} ms a step: pass {:.1}, of it waiting {:.1} (launching {:.1}), experts {:.1}, products {:.1}, head {:.1}; three drafts {:.1}",
                          ids.len(), w / p, tm.pass / p, tm.wait / p, tm.launch / p, tm.cpu / p, tm.mult / p, tm.head / p, tm.draft / p);
                for (i, d) in said.iter().enumerate() {
                    let mut right = true;
                    let v: Vec<String> = d.iter().enumerate().filter(|(k, _)| i + k + 1 < ids.len()).map(|(k, (x, p))| { right &= ids[i + k + 1] == *x; format!("{p:.4}\t{}", right as u8) }).collect();
                    println!("draft\t{file}\t{}", v.join("\t"));
                }
            }
            let (a, b) = m.dense_bytes();
            let (free, all) = (gpu.memory()?, m.store.places());
            eprintln!("dense matrices: {:.2} GB a token, the draft block's {:.2}; {all} experts; VRAM {free:?}", a as f64 / 1e9, b as f64 / 1e9);
            let (x, y) = (DevBuf::new(&gpu, 64 << 20)?, DevBuf::new(&gpu, 64 << 20)?);
            gpu.sync()?;
            let t0 = Instant::now();
            for _ in 0..200 {
                y.copy_within(0, &x, 0, 64 << 20)?;
            }
            gpu.sync()?;
            eprintln!("VRAM: copies read and write {:.0} GB/s in all", 400.0 * (64 << 20) as f64 / 1e9 / t0.elapsed().as_secs_f64());
        }
        "turns" => {
            let (n, turn) = (num("--n", 256.0) as usize, num("--turn", 16.0) as usize);
            let line = (m.opt.line, m.opt.line_cost, m.opt.units);
            let (cross, cost, ahead, warm) = (m.opt.cross, m.opt.cross_cost, m.opt.ahead, m.opt.warm);
            let (mv, ldense) = (m.opt.mv, m.opt.line_dense);
            let pols: Vec<(String, Policy, usize, f32, usize, usize, (bool, f32, usize), (bool, bool))> = opt("--pols").unwrap_or_else(|| "0,1,2".into()).split(',').map(|p| {
                let (main, echo) = p.split_once('/').unwrap_or((p, ""));
                let v: Vec<f32> = main.split(':').filter_map(|x| x.parse().ok()).collect();
                (p.to_string(), Policy { max: v.first().map_or(0, |x| *x as usize), floor: v.get(1).copied().unwrap_or(0.3), all: v.get(2).copied().unwrap_or(0.0), echo: echo_policy(echo) },
                 v.get(3).map_or(cross, |x| *x as usize), v.get(4).copied().unwrap_or(cost), v.get(5).map_or(ahead, |x| *x as usize), v.get(6).map_or(warm, |x| *x as usize),
                 (v.get(7).map_or(line.0, |x| *x != 0.0), v.get(8).map_or(line.1, |x| *x as f32), v.get(9).map_or(line.2, |x| *x as usize)), (v.get(10).map_or(mv, |x| *x != 0.0), v.get(11).map_or(ldense, |x| *x != 0.0)))
            }).collect();
            let (temp, top_p, mut seed) = (num("--temp", 0.0) as f32, num("--top-p", 0.95) as f32, nextcuda_llm::sampling::Rng(num("--seed", 1.0) as u64));
            let mut pick = move |l: &[f32]| nextcuda_llm::sampling::sample(l, temp, top_p, &mut seed);
            let mut sum = vec![(0usize, 0f64, 0usize, 0usize, 0usize); pols.len()];
            let mut k = 0;
            let mut all: Vec<(Vec<f64>, [f64; 15])> = vec![Default::default(); pols.len()];
            for file in a[2].split(',') {
                let ids = t.ids(file)?;
                let mut echo = Echo::default();
                echo.push(&ids);
                m.reset(&mut s)?;
                let mut last = Vec::new();
                for part in ids.chunks(chunk) {
                    last = m.pass(&mut s, part, 1, quiet)?.pop().unwrap_or_default();
                }
                let mut x = pick(&last);
                m.sections(opt("--sections").is_some());
                let (mut answer, mut over) = (Vec::new(), false);
                while answer.len() < n && !over {
                    // forwards, then backwards
                    let i = if (k / pols.len()) % 2 == 0 { k % pols.len() } else { pols.len() - 1 - k % pols.len() };
                    (m.opt.cross, m.opt.cross_cost, m.opt.ahead, m.opt.warm) = (pols[i].2, pols[i].3, pols[i].4, pols[i].5);
                    (m.opt.line, m.opt.line_cost, m.opt.units) = pols[i].6;
                    m.mv(pols[i].7 .0);
                    m.opt.line_dense = pols[i].7 .1;
                    *m.times.lock().unwrap() = Default::default();
                    let (t0, mut made) = (Instant::now(), 0);
                    while made < turn && !over {
                        let (y, d) = m.step(&mut s, x, pols[i].1, Some(&mut echo), &mut pick)?;
                        made += y.len();
                        sum[i] = (sum[i].0, sum[i].1, sum[i].2 + d, sum[i].3 + y.len() - 1, sum[i].4 + 1);
                        x = *y.last().unwrap();
                        answer.extend(&y);
                        over = y.iter().any(|y| [154820, 154827, 154829].contains(y));
                    }
                    sum[i].0 += made;
                    let w = t0.elapsed().as_secs_f64();
                    sum[i].1 += w;
                    all[i].0.push(made as f64 / w);
                    let t = *m.times.lock().unwrap();
                    for (a, b) in all[i].1.iter_mut().zip([t.passes as f64, t.rows as f64, t.pass * 1e3, t.wait * 1e3, t.cpu * 1e3, t.mult * 1e3, t.draft * 1e3, t.hot as f64, t.crossed as f64, t.cold as f64, t.early as f64, t.early_used as f64,
                                                           t.echo_steps as f64, t.echo_drafts as f64, t.echo_right as f64]) {
                        *a += b;
                    }
                    k += 1;
                }
                for (name, x) in m.sections(false) {
                    println!("   {name}: {:.2} ms a token", x * 1e3 / answer.len() as f64);
                }
                if opt("--text").is_some() {
                    println!("== {file}: {} tokens\n{}", answer.len(), t.tok.decode(&answer));
                }
                if let Some(dir) = opt("--ids") {
                    let name = std::path::Path::new(file).file_name().map_or("answer".into(), |n| n.to_string_lossy().to_string());
                    std::fs::write(format!("{dir}/{name}.ids"), raw(&answer))?;
                }
            }
            println!("a pass: ms all / waiting / experts / their products / drafting; a layer: in VRAM / crossing / CPU / guessed / guessed right");
            for ((p, v), (r, t)) in pols.iter().zip(&sum).zip(&mut all) {
                r.sort_by(f64::total_cmp);
                let (n, l) = (t[0].max(1.0), t[0].max(1.0) * 42.0);
                println!("{:18} {:6.2} tokens/s (turns {:.1} .. {:.1} .. {:.1}); {} tokens in {} steps, {} of {} drafts right; {:.2} rows {:.1} / {:.1} / {:.1} / {:.1} / {:.1} ms; {:.2} / {:.2} / {:.2} / {:.2} / {:.2}; echoes in {} steps, {} of {} right",
                         p.0, v.0 as f64 / v.1, r[0], r[r.len() / 2], r[r.len() - 1], v.0, v.4, v.3, v.2, t[1] / n, t[2] / n, t[3] / n, t[4] / n, t[5] / n, t[6] / n, t[7] / l, t[8] / l, t[9] / l, t[10] / l, t[11] / l, t[12], t[14], t[13]);
            }
        }
        _ => return Err("run, rows or turns".into()),
    }
    let (peak, len, spills) = m.work();
    println!("work memory: at most {} MiB used ({} open now), {spills} times not enough", peak >> 20, len >> 20);
    if let Some(p) = opt("--save-profile") {
        println!("{} experts counted", m.store.save_profile(std::path::Path::new(&p))?);
    }
    Ok(())
}
