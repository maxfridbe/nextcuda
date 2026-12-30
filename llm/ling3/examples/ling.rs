//! The engine's checks and clocks on the model itself, one load a run (docs/ports/ling33.md):
//!
//! ```text
//! ling ref MODEL LIST OUT      what reference/ling33/ling-ref does, in its files' form (compare.py reads both): LIST has a line a text - name, file (text, or
//!                              ids as *.i32), tokens to generate, 1 for every row's logits (tabs between) - into OUT/<name>/: tokens.i32, gen.tsv,
//!                              logits.f32; with LING_RE its tapped tensors whose name contains one of the words (commas between)
//! ling rows MODEL [FILE]       short passes against single rows, taken back, continued, saved and restored: the same bits (NS_LING3_VERIFY=1)
//! ling kernels MODEL           `nextcuda kernels`: the kernels against host arithmetic
//! ling bench MODEL LIST        LIST as above: a session each, prompt and decode speed, the report at the end; RUNS=N times over
//! ling cost MODEL LIST         LIST as above: after half of each text the rest in passes of 1, 2 .. SMALL rows, all true tokens: what a row more costs
//! ling ab MODEL LIST           LIST as above, RUNS rounds: each text under each of ARMS' settings (drafts, units, host threads, spin) in turns (one load, so that a machine
//!                              that warms up slows all alike); prints tokens per second of each arm and round
//! ling follow MODEL LIST DIR   agreement: each text's greedy ids are written to DIR/<name>.i32 where they are not there yet; else they are fed token by
//!                              token, and the rows whose best token is another are counted, with how far ahead the ids' own was there
//! ```

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_gguf::Gguf;
use nextcuda_llm::LoadOptions;
use nextcuda_llm_ling3::engine::{options, report};
use nextcuda_llm_ling3::forward::{Model, Sess};
use nextcuda_tok::Tokenizer;

fn e(s: impl std::fmt::Display) -> Error {
    Error(s.to_string())
}

fn quiet(_: &str, _: &DevBuf) -> Result<()> {
    Ok(())
}

fn best(l: &[f32]) -> (u32, f32) {
    let mut a = 0;
    for i in 1..l.len() {
        if l[i] > l[a] {
            a = i;
        }
    }
    let second = l.iter().enumerate().filter(|x| x.0 != a).fold(f32::NEG_INFINITY, |m, x| m.max(*x.1));
    (a as u32, l[a] - second)
}

struct Text {
    name: String,
    toks: Vec<u32>,
    gen: usize,
    logits: bool,
}

fn list(p: &str, tok: &Tokenizer) -> Result<Vec<Text>> {
    std::fs::read_to_string(p).map_err(e)?.lines().filter(|l| !l.is_empty()).map(|l| {
        let c: Vec<&str> = l.split('\t').collect();
        let [name, file, gen, ..] = c[..] else { return Err(e(format!("{l:?}: name, file, tokens to generate"))) };
        let b = std::fs::read(file).map_err(|x| e(format!("{file}: {x}")))?;
        let toks = if file.ends_with(".i32") { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() } else { tok.encode(&String::from_utf8_lossy(&b)) };
        Ok(Text { name: name.into(), toks, gen: gen.parse().map_err(e)?, logits: c.get(3) == Some(&"1") })
    }).collect()
}

fn floats(p: &Path, v: &[f32], append: bool) -> Result<()> {
    let b: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::OpenOptions::new().create(true).append(append).truncate(!append).write(true).open(p).and_then(|mut f| f.write_all(&b)).map_err(|x| e(format!("{}: {x}", p.display())))
}

fn reference(m: &Model, tok: &Tokenizer, texts: &[Text], out: &Path) -> Result<()> {
    let words: Vec<String> = std::env::var("LING_RE").map(|v| v.split(',').map(String::from).collect()).unwrap_or_default();
    m.listen.store(!words.is_empty(), std::sync::atomic::Ordering::Relaxed);
    let most = texts.iter().map(|t| t.toks.len() + t.gen + 1).max().unwrap_or(1);
    let mut s = m.session(most)?;
    for t in texts {
        let d = out.join(&t.name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).map_err(e)?;
        m.reset(&mut s)?;
        let t0 = Instant::now();
        let mut tap = |n: &str, b: &DevBuf| -> Result<()> {
            if words.iter().any(|w| n.contains(w.as_str())) { floats(&d.join(format!("{n}.f32")), &b.to_f32()?, true) } else { Ok(()) }
        };
        let mut last;
        if t.logits {
            let f = d.join("logits.f32");
            let l = m.pass(&mut s, &t.toks, t.toks.len(), &mut tap)?;
            for (i, l) in l.iter().enumerate() {
                floats(&f, l, i > 0)?;
            }
            last = l.last().cloned().unwrap_or_default();
        } else {
            last = m.pass(&mut s, &t.toks, 1, &mut tap)?.pop().unwrap_or_default();
        }
        let (tt, t1) = (t0.elapsed().as_secs_f64(), Instant::now());
        let (mut all, mut tsv) = (t.toks.clone(), String::new());
        for i in 0..t.gen {
            let (a, gap) = best(&last);
            tsv += &format!("{a}\t{:.5}\t{gap:.5}\n", last[a as usize]);
            all.push(a);
            if tok.stop.contains(&a) || i + 1 == t.gen {
                break;
            }
            last = m.pass(&mut s, &[a], 1, &mut quiet)?.pop().unwrap_or_default();
        }
        std::fs::write(d.join("gen.tsv"), tsv).map_err(e)?;
        std::fs::write(d.join("tokens.i32"), all.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).map_err(e)?;
        println!("== {}: {} tokens in {tt:.1} s, {} generated in {:.1} s\n{}", t.name, t.toks.len(), all.len() - t.toks.len(), t1.elapsed().as_secs_f64(), tok.decode(&all[t.toks.len()..]));
    }
    Ok(())
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// At `at` tokens of the text: the next ones a row a pass, then in passes of 2 to 6 rows, some of them taken back and fed again; and from a state
/// saved, restored and copied
fn rows(m: &Model, toks: &[u32], at: usize) -> Result<usize> {
    let n = 24usize;
    let mut bad = 0;
    let mut say = |what: String, ok: bool| {
        println!("  at {at}: {what}: {}", if ok { "the same bits" } else { "OTHER BITS" });
        bad += usize::from(!ok);
    };
    let ctx = at + n + 8;
    let mut base: Sess = m.session(ctx)?;
    m.pass(&mut base, &toks[..at], 0, &mut quiet)?;
    let next = &toks[at..at + n];
    let mut s = m.session(ctx)?;
    m.copy_session(&mut s, &base)?;
    let one: Vec<Vec<f32>> = next.iter().map(|t| Ok(m.pass(&mut s, &[*t], 1, &mut quiet)?.pop().unwrap_or_default())).collect::<Result<_>>()?;
    if m.opt.verify {
        for w in 2..=6usize {
            m.copy_session(&mut s, &base)?;
            let (mut i, mut ok) = (0, true);
            while i + w <= n {
                let l = m.pass(&mut s, &next[i..i + w], w, &mut quiet)?;
                ok &= l.iter().zip(&one[i..]).all(|(a, b)| same(a, b));
                i += w;
            }
            say(format!("passes of {w} rows"), ok);
            // wrong drafts behind k right rows, taken back, for every k
            m.copy_session(&mut s, &base)?;
            let (mut i, mut ok, mut k) = (0, true, 1);
            while i + w <= n {
                let mut r = next[i..i + w].to_vec();
                r[k..].iter_mut().for_each(|t| *t = (*t + 77) % 50_000);
                let l = m.pass(&mut s, &r, w, &mut quiet)?;
                ok &= l[..k].iter().zip(&one[i..]).all(|(a, b)| same(a, b));
                m.rollback(&mut s, k)?;
                i += k;
                k = k % (w - 1) + 1;
            }
            say(format!("passes of {w} rows, some taken back"), ok);
        }
    }
    let k = m.save(&base)?;
    let mut b = Vec::new();
    k.write_to(&mut b).map_err(e)?;
    let k = nextcuda_llm_ling3::forward::Saved::read_from(&mut &b[..]).map_err(e)?;
    let mut s = m.session(ctx)?;
    m.pass(&mut s, &toks[5..50], 0, &mut quiet)?;
    m.restore(&mut s, &k)?;
    let l = m.pass(&mut s, &next[..1], 1, &mut quiet)?;
    say(format!("a checkpoint of {:.0} MB restored", b.len() as f64 / 1e6), same(&l[0], &one[0]));
    // the prompt read again, the experts elsewhere by now
    m.reset(&mut s)?;
    m.pass(&mut s, &toks[..at], 0, &mut quiet)?;
    let l = m.pass(&mut s, &next[..1], 1, &mut quiet)?;
    say("the prompt read again".into(), same(&l[0], &one[0]));
    Ok(bad)
}

fn bench(m: &Model, tok: &Tokenizer, texts: &[Text]) -> Result<()> {
    let runs: usize = std::env::var("RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let most = texts.iter().map(|t| t.toks.len() + t.gen + 1).max().unwrap_or(1);
    let mut s = m.session(most)?;
    println!("{:<12} {:>7} {:>9} {:>9} {:>6} {:>9} {:>9}  ids", "text", "tokens", "prompt s", "tok/s", "new", "tok/s", "2nd half");
    for r in 0..runs {
        for t in texts {
            m.reset(&mut s)?;
            let t0 = Instant::now();
            let last = m.pass(&mut s, &t.toks, 1, &mut quiet)?.pop().unwrap_or_default();
            let p = t0.elapsed().as_secs_f64();
            let (t1, mut half, mut ids) = (Instant::now(), 0.0, Vec::new());
            let mut next = best(&last).0;
            while ids.len() < t.gen {
                if half == 0.0 && ids.len() >= t.gen / 2 {
                    half = t1.elapsed().as_secs_f64();
                }
                // greedy, the drafter's tokens (when there is one) in the same pass
                let mut rows = vec![next];
                rows.extend(m.drafts(&s, next, t.gen - ids.len() - 1)?);
                let l = m.pass(&mut s, &rows, rows.len(), &mut quiet)?;
                let mut kept = 0;
                for (i, l) in l.iter().enumerate() {
                    ids.push(rows[i]);
                    kept += 1;
                    next = best(l).0;
                    if rows.get(i + 1) != Some(&next) {
                        break;
                    }
                }
                if kept < rows.len() {
                    m.rollback(&mut s, kept)?;
                }
                m.times.lock().unwrap_or_else(|x| x.into_inner()).kept += kept as u64 - 1;
            }
            let g = t1.elapsed().as_secs_f64();
            let hash = ids.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, t| (h ^ *t as u64).wrapping_mul(0x0100_0000_01b3));
            println!("{:<12} {:>7} {p:>9.2} {:>9.1} {:>6} {:>9.2} {:>9.2}  {hash:016x}", if runs > 1 { format!("{} {r}", t.name) } else { t.name.clone() }, t.toks.len(), t.toks.len() as f64 / p, t.gen,
                     t.gen as f64 / g, (t.gen - t.gen / 2) as f64 / (g - half));
            if std::env::var("SHOW").is_ok() {
                println!("{}", tok.decode(&ids));
            }
            // (each text's own share of the times)
            if std::env::var("EACH").is_ok() {
                report(m).iter().for_each(|l| println!("    {l}"));
                *m.times.lock().unwrap_or_else(|x| x.into_inner()) = Default::default();
                m.store.lock().unwrap_or_else(|x| x.into_inner()).stats = Default::default();
            }
        }
    }
    Ok(())
}

/// Greedy tokens of a fed session, drafts or not: the ids and the seconds
fn write(m: &Model, s: &mut Sess, first: u32, n: usize, draft: bool) -> Result<(Vec<u32>, f64)> {
    let (t, mut ids, mut next) = (Instant::now(), Vec::new(), first);
    while ids.len() < n {
        let mut rows = vec![next];
        if draft {
            rows.extend(m.drafts(s, next, n - ids.len() - 1)?);
        }
        let l = m.pass(s, &rows, rows.len(), &mut quiet)?;
        let mut kept = 0;
        for (i, l) in l.iter().enumerate() {
            ids.push(rows[i]);
            kept += 1;
            next = best(l).0;
            if rows.get(i + 1) != Some(&next) {
                break;
            }
        }
        if kept < rows.len() {
            m.rollback(s, kept)?;
        }
        m.times.lock().unwrap_or_else(|x| x.into_inner()).kept += kept as u64 - 1;
    }
    Ok((ids, t.elapsed().as_secs_f64()))
}

fn ab(m: &mut Model, texts: &[Text]) -> Result<()> {
    let runs: usize = std::env::var("RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let mut s = m.session(texts.iter().map(|t| t.toks.len() + t.gen + 1).max().unwrap_or(1))?;
    // ARMS: settings in turns, each d (drafts) u (units) t (host threads) s (us awake) with their numbers: "d0u0t7s1500,d1u0t7s1500,d1u1t7s1500"
    let spec = std::env::var("ARMS").unwrap_or_else(|_| "d0u0t7s1500,d1u0t7s1500,d1u1t7s1500".into());
    // (and, where given, p (experts copied ahead a layer) and f (0: VRAM does not follow))
    let arms: Vec<(&str, [usize; 6])> = spec.split(',').map(|a| {
        let at = |c: char| a.split(c).nth(1).map(|x| x.chars().take_while(char::is_ascii_digit).collect::<String>()).and_then(|x| x.parse().ok()).ok_or_else(|| e(format!("ARMS: {a:?} has no {c}")));
        Ok((a, [at('d')?, at('u')?, at('t')?, at('s')?, at('p').unwrap_or(0), at('f').unwrap_or(1)]))
    }).collect::<Result<_>>()?;
    let n = arms.len();
    println!("{:<6} {:<8}{}  same ids", "round", "text", arms.iter().map(|a| format!("{:>14}", a.0)).collect::<String>());
    let mut all = vec![0.0f64; n];
    for r in 0..runs {
        for (k, t) in texts.iter().enumerate() {
            let (mut v, mut ids) = (vec![0.0; n], Vec::new());
            for a in 0..n {
                // (another arm first each time)
                let a = (a + r + k) % n;
                let [draft, units, threads, spin, push, follow] = arms[a].1;
                (m.opt.push, m.opt.follow) = (push, follow > 0);
                m.opt.units = units > 0;
                m.workers(threads, spin as u64);
                m.reset(&mut s)?;
                let l = m.pass(&mut s, &t.toks, 1, &mut quiet)?.pop().unwrap_or_default();
                let (i, sec) = write(m, &mut s, best(&l).0, t.gen, draft > 0)?;
                v[a] = t.gen as f64 / sec;
                all[a] += sec;
                ids.push(i);
            }
            println!("{r:<6} {:<8}{}  {}", t.name, v.iter().map(|v| format!("{v:>14.2}")).collect::<String>(), ids.iter().all(|i| *i == ids[0]));
        }
    }
    let toks = (runs * texts.iter().map(|t| t.gen).sum::<usize>()) as f64;
    println!("all           {}", all.iter().map(|s| format!("{:>14.2}", toks / s)).collect::<String>());
    Ok(())
}

/// Prompts of 40 to 2,000 tokens, other text each time, under settings in turns: ARMS "128,1536" (rows from which the next layer is
/// read ahead whole)
fn prompts(m: &mut Model, toks: &[u32]) -> Result<()> {
    let runs: usize = std::env::var("RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let spec = std::env::var("ARMS").unwrap_or_else(|_| "128,1536".into());
    let arms: Vec<(&str, usize)> = spec.split(',').map(|a| a.parse().map(|n| (a, n)).map_err(|_| e(format!("ARMS: {a:?}")))).collect::<Result<_>>()?;
    let mut s = m.session(4096)?;
    println!("{:<8}{}   tok/s", "tokens", arms.iter().map(|a| format!("{:>14}", a.0)).collect::<String>());
    let mut at = 0;
    for n in [40usize, 100, 160, 300, 600, 1200, 2000] {
        let mut secs = vec![0.0f64; arms.len()];
        for r in 0..runs {
            for i in 0..arms.len() {
                let i = (i + r) % arms.len();
                m.opt.ahead_rows = arms[i].1;
                if at + n > toks.len() {
                    at = 7;
                }
                m.reset(&mut s)?;
                let t = Instant::now();
                m.pass(&mut s, &toks[at..at + n], 1, &mut quiet)?;
                secs[i] += t.elapsed().as_secs_f64();
                at += n;
            }
        }
        println!("{n:<8}{}", secs.iter().map(|x| format!("{:>14.1}", (n * runs) as f64 / x)).collect::<String>());
    }
    Ok(())
}

fn follow(m: &Model, texts: &[Text], dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(e)?;
    let mut s = m.session(texts.iter().map(|t| t.toks.len() + t.gen + 1).max().unwrap_or(1))?;
    let (mut n, mut off, mut far, mut secs) = (0, 0, 0, 0.0);
    for t in texts {
        let p = dir.join(format!("{}.i32", t.name));
        m.reset(&mut s)?;
        let mut last = m.pass(&mut s, &t.toks, 1, &mut quiet)?.pop().unwrap_or_default();
        let ids: Option<Vec<u32>> = std::fs::read(&p).ok().map(|b| b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let (mut out, mut mine) = (Vec::new(), 0);
        let t0 = Instant::now();
        for i in 0..t.gen {
            let a = best(&last).0;
            let x = ids.as_ref().map_or(a, |v| v[i]);
            if x != a {
                mine += 1;
                far += usize::from(last[a as usize] - last[x as usize] > 0.5);
            }
            out.extend_from_slice(&x.to_le_bytes());
            last = m.pass(&mut s, &[x], 1, &mut quiet)?.pop().unwrap_or_default();
        }
        secs += t0.elapsed().as_secs_f64();
        match ids {
            None => std::fs::write(&p, &out).map_err(e)?,
            Some(_) => println!("{}: {mine} of {} differ", t.name, t.gen),
        }
        (n, off) = (n + t.gen, off + mine);
    }
    println!("followed: {n} tokens, {off} differ ({far} by more than 0.5 logits): {:.2}% agree; {:.2} tok/s", 100.0 * (n - off) as f64 / n as f64, n as f64 / secs);
    Ok(())
}

/// The cost of short passes: the second half of each text, cut in stretches, one for each number of rows in turn (so that every number sees every text)
fn cost(m: &Model, texts: &[Text]) -> Result<()> {
    let most = texts.iter().map(|t| t.toks.len() + 1).max().unwrap_or(1);
    let mut s = m.session(most)?;
    let (mut secs, mut n) = ([0f64; 9], [0usize; 9]);
    for (i, t) in texts.iter().enumerate() {
        m.reset(&mut s)?;
        let half = t.toks.len() / 2;
        m.pass(&mut s, &t.toks[..half], 1, &mut quiet)?;
        let (mut at, mut k) = (half, i % 8 + 1);
        'text: loop {
            // (the first pass of a stretch finds the ones before it of another width: not timed)
            for j in 0..7 {
                if at + k > t.toks.len() {
                    break 'text;
                }
                let t0 = Instant::now();
                m.pass(&mut s, &t.toks[at..at + k], k, &mut quiet)?;
                if j > 0 {
                    secs[k] += t0.elapsed().as_secs_f64();
                    n[k] += 1;
                }
                at += k;
            }
            k = k % 8 + 1;
        }
    }
    println!("rows  passes  ms a pass  over one row's  ms a row");
    let ms = |k: usize| 1e3 * secs[k] / n[k].max(1) as f64;
    (1..=8).for_each(|k| println!("{k:>4} {:>7} {:>10.1} {:>10.2} {:>13.1}", n[k], ms(k), ms(k) / ms(1), ms(k) / k as f64));
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let usage = || e("ling ref MODEL LIST OUT | rows MODEL [FILE] | bench MODEL LIST | cost MODEL LIST | kernels MODEL");
    let (what, model) = (a.first().ok_or_else(usage)?, a.get(1).ok_or_else(usage)?);
    if what == "kernels" {
        let k = nextcuda_llm_ling3::engine::kind().kernels.ok_or_else(|| e("no kernel checks"))?;
        return k(Path::new(model), 0).map_err(e);
    }
    let f = Gguf::open(Path::new(model)).map_err(|x| e(x.0))?;
    let tok = Tokenizer::from_gguf(&f).map_err(e)?;
    let g = Gpu::open(0)?;
    let texts = match what.as_str() {
        "ref" | "bench" | "cost" | "follow" | "ab" | "prompts" => list(a.get(2).ok_or_else(usage)?, &tok)?,
        _ => Vec::new(),
    };
    let ctx = std::env::var("CTX").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| texts.iter().map(|t| t.toks.len() + t.gen + 16).max().unwrap_or(4096).max(4096));
    // (rows: a session of its own, the one it copies from and a third)
    let opt = options(&LoadOptions { kv: if what == "rows" { (3 * ctx, 3) } else { (ctx, 1) }, ..Default::default() })?;
    let mut show = opt.clone();
    show.profile = None;
    println!("{show:?}");
    let mut m = Model::load(&f, &g, opt, &mut |l| println!("{l}"))?;
    let r = match what.as_str() {
        "ref" => reference(&m, &tok, &texts, Path::new(a.get(3).ok_or_else(usage)?)),
        "bench" => bench(&m, &tok, &texts),
        "follow" => follow(&m, &texts, Path::new(a.get(3).ok_or_else(usage)?)),
        "ab" => ab(&mut m, &texts),
        "prompts" => prompts(&mut m, &texts.iter().max_by_key(|t| t.toks.len()).ok_or_else(usage)?.toks),
        "cost" => cost(&m, &texts),
        "rows" => {
            let t = match a.get(2) {
                Some(p) => std::fs::read_to_string(p).map_err(e)?,
                None => std::fs::read_to_string("docs/ports/ling33.md").map_err(e)?,
            };
            let toks = tok.encode(&t);
            let mut bad = 0;
            for at in [41usize, 2100] {
                bad += rows(&m, &toks, at)?;
            }
            if bad > 0 { Err(e(format!("{bad} checks failed"))) } else { Ok(()) }
        }
        _ => Err(usage()),
    };
    report(&m).iter().for_each(|l| println!("{l}"));
    // PROFILE_OUT: what this run used, for a later load (NS_LING3_PROFILE)
    if let Some(p) = std::env::var_os("PROFILE_OUT") {
        let st = m.store.lock().unwrap_or_else(|x| x.into_inner());
        println!("{} experts in the profile", st.profile().write(Path::new(&p), st.experts).map_err(e)?);
    }
    r
}
