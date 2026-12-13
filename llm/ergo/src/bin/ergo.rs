//! ergo MODEL.gguf [--prompt TEXT | --ids 1,2,3] [--raw] [--think] [--n 32] [--ctx 2048] [--dump DIR [--force DIR]]: a prompt, greedy, the answer
//! streamed. --score OUT reads the file --text names teacher-forced and writes each position's top log-probabilities, compared
//! with another run's by --against. --parity DIR [--names a,b] holds the top tokens against reference/ergo's dumps. --dump writes every tapped tensor of the prompt's pass as DIR/NAME.f32 (compared by reference/ergo);
//! with --force every layer starts from that other dump's rows
use std::io::Write;
use std::time::Instant;

use nextcuda_llm_ergo::{Ergo, Options, Tap};
use nextcuda_tok::{ergo_chat, Effort, Message};

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1).then(y.0.cmp(&x.0))).map_or(0, |x| x.0 as u32)
}

/// The positions' top log-probabilities a score file keeps
const TOP: usize = 64;

/// The best TOP tokens' log-probabilities (highest first), and that of `next`
fn top(l: &[f32], next: u32) -> (Vec<(u32, f32)>, f32) {
    let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z = mx as f64 + l.iter().map(|x| ((x - mx) as f64).exp()).sum::<f64>().ln();
    let lp = |x: f32| (x as f64 - z) as f32;
    let mut v: Vec<(u32, f32)> = l.iter().enumerate().map(|(i, x)| (i as u32, *x)).collect();
    v.select_nth_unstable_by(TOP, |a, b| b.1.total_cmp(&a.1));
    v.truncate(TOP);
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    (v.into_iter().map(|(i, x)| (i, lp(x))).collect(), lp(l[next as usize]))
}

/// `ids` teacher-forced: a line a position, "NLL id:logp ...". Against `other`'s lines: the top token's agreement and the mean
/// KL(other || this) over other's top tokens, what is outside either's list taken as one more token
fn score(m: &Ergo, ctx: usize, ids: &[u32], out: &str, other: Option<String>) -> Result<(), String> {
    let other: Option<Vec<Vec<(u32, f64)>>> = match other {
        Some(p) => Some(std::fs::read_to_string(&p).map_err(|x| format!("{p}: {x}"))?.lines()
            .map(|l| l.split(' ').skip(1).filter_map(|x| x.split_once(':')).filter_map(|(i, p)| Some((i.parse().ok()?, p.parse().ok()?))).collect()).collect()),
        None => None,
    };
    let (mut text, mut nll, mut n, mut same, mut kl) = (String::new(), 0f64, 0usize, 0usize, 0f64);
    for win in ids.chunks(ctx) {
            let mut s = m.session(ctx).map_err(|x| x.0)?;
        for (ci, c) in win.chunks(m.group).enumerate() {
            let rows = m.pass(&mut s, c, c.len(), None).map_err(|x| x.0)?;
            for (j, l) in rows.iter().enumerate() {
                let Some(next) = win.get(ci * m.group + j + 1) else { continue };
                let (t, lp) = top(l, *next);
                nll -= lp as f64;
                if let Some(o) = other.as_ref().and_then(|o| o.get(n)) {
                    same += (o.first().map(|x| x.0) == Some(t[0].0)) as usize;
                    let mine: std::collections::HashMap<u32, f64> = t.iter().map(|x| (x.0, x.1 as f64)).collect();
                    let floor = t[TOP - 1].1 as f64;
                    let (mut po, mut pm) = (0f64, 0f64);
                    for (i, p) in o {
                        let q = mine.get(i).copied().unwrap_or(floor);
                        kl += p.exp() * (p - q);
                        po += p.exp();
                        pm += q.exp();
                    }
                    let (ro, rm) = ((1.0 - po).max(1e-9), (1.0 - pm).max(1e-9));
                    kl += ro * (ro / rm).ln();
                }
                n += 1;
                text += &format!("{:.5} {}\n", -lp, t.iter().map(|(i, p)| format!("{i}:{p:.5}")).collect::<Vec<_>>().join(" "));
            }
            eprintln!("{n} positions: perplexity {:.4}{}", (nll / n.max(1) as f64).exp(),
                      if other.is_some() { format!(", top token the same {:.2} %, KL {:.5}", 100.0 * same as f64 / n.max(1) as f64, kl / n.max(1) as f64) } else { String::new() });
        }
    }
    std::fs::write(out, text).map_err(|x| format!("{out}: {x}"))
}

/// The prompts of reference/ergo's dumps under `dir`: our top token after every prompt position against llama.cpp's (one long
/// pass), then after every token it generated, fed one at a time. A miss prints the reference's own margin there.
fn parity(m: &Ergo, ctx: usize, dir: &str, names: &str) -> Result<(), String> {
    let ints = |p: String| -> Result<Vec<u32>, String> {
        Ok(std::fs::read(&p).map_err(|x| format!("{p}: {x}"))?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    };
    for name in names.split(',') {
        let (toks, tops) = (ints(format!("{dir}/{name}/tokens.i32"))?, ints(format!("{dir}/{name}/argmax.i32"))?);
        let margins: Vec<f32> = std::fs::read_to_string(format!("{dir}/{name}/gen.tsv")).map_err(|x| x.to_string())?.lines().filter_map(|l| l.split('\t').nth(2)?.trim().parse().ok()).collect();
        let n = tops.len();
        let mut s = m.session(ctx).map_err(|x| x.0)?;
        let t0 = Instant::now();
        let (mut same, mut last) = (0, 0);
        for (c, want) in toks[..n].chunks(m.group).zip(tops.chunks(m.group)) {
            let rows = m.pass(&mut s, c, c.len(), None).map_err(|x| x.0)?;
            same += rows.iter().zip(want).filter(|(l, w)| argmax(l) == **w).count();
            last = rows.last().map_or(0, |l| argmax(l));
        }
        let (pt, t1) = (t0.elapsed().as_secs_f64(), Instant::now());
        let (mut ok, mut miss) = (0, Vec::new());
        for (i, w) in toks[n..].iter().enumerate() {
            if last == *w { ok += 1 } else { miss.push(format!("{i} ({last} for {w}, its margin {:.2})", margins.get(i).unwrap_or(&f32::NAN))) }
            if n + i + 1 < toks.len() {
                last = argmax(&m.pass(&mut s, &[*w], 1, None).map_err(|x| x.0)?[0]);
            }
        }
        println!("{name}: prompt {same} of {n} top tokens ({:.1} tok/s with every row's logits), generated {ok} of {} ({:.2} tok/s){}", n as f64 / pt, toks.len() - n,
                 (toks.len() - n - 1) as f64 / t1.elapsed().as_secs_f64(), if miss.is_empty() { String::new() } else { format!("; differs at {}", miss.join(", ")) });
    }
    eprintln!("{:?}", m.times.lock().unwrap());
    Ok(())
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let has = |k: &str| a.iter().any(|x| x == k);
    let num = |k: &str, d: usize| opt(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let path = a.first().ok_or("usage: ergo MODEL.gguf [--prompt TEXT | --ids 1,2,3] [--raw] [--think] [--n 32] [--ctx 2048] [--dump DIR]")?;
    let prompt = opt("--prompt").unwrap_or_else(|| "What is the capital of France?".into());
    if has("--tokens") {
        let t = nextcuda_tok::Tokenizer::from_gguf(&nextcuda_gguf::Gguf::open(std::path::Path::new(path)).map_err(|x| x.0)?)?;
        println!("{:?}", t.encode(&prompt));
        return Ok(());
    }
    let ctx = num("--ctx", 2048);
    let m = Ergo::load(std::path::Path::new(path), &Options::of_env(0, ctx, 1), &mut |s| eprintln!("{s}")).map_err(|x| x.0)?;
    let tok = m.tokenizer()?;
    let ids: Vec<u32> = match opt("--ids") {
        Some(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        None if has("--raw") => tok.encode(&prompt),
        None => tok.encode(&ergo_chat(&[Message { role: "user", content: &prompt, ..Default::default() }], if has("--think") { Effort::High } else { Effort::Off }, &[])),
    };
    eprintln!("prompt: {} tokens {:?}", ids.len(), &ids[..ids.len().min(40)]);
    if let Some(dir) = opt("--parity") {
        return parity(&m, ctx, &dir, &opt("--names").unwrap_or_else(|| "short,code,prose,tool,long".into()));
    }
    if let Some(out) = opt("--score") {
        let ids = match opt("--text") {
            Some(p) => tok.encode(&std::fs::read_to_string(&p).map_err(|x| format!("{p}: {x}"))?),
            None => ids,
        };
        return score(&m, ctx, &ids[..ids.len().min(num("--max", usize::MAX))], &out, opt("--against"));
    }
    let mut s = m.session(ctx).map_err(|x| x.0)?;
    let t0 = Instant::now();
    let mut logits = match opt("--dump") {
        Some(dir) => {
            std::fs::create_dir_all(&dir).map_err(|x| x.to_string())?;
            let force = opt("--force");
            let mut put = |name: &str, b: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> {
                let v = b.to_f32()?;
                std::fs::write(format!("{dir}/{name}.f32"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|x| nextcuda_core::Error(x.to_string()))?;
                // a layer's error on its own: what goes into the next layer is the other dump's
                if let Some(from) = force.as_ref().filter(|_| name.starts_with("l_out-")) {
                    let raw = std::fs::read(format!("{from}/{name}.f32")).map_err(|x| nextcuda_core::Error(format!("{from}/{name}.f32: {x}")))?;
                    // (a shorter prompt's rows are the first of a longer one's: every layer looks back only)
                    let raw = raw.get(..v.len() * 4).ok_or_else(|| nextcuda_core::Error(format!("{from}/{name}.f32: {} bytes, not {}", raw.len(), v.len() * 4)))?;
                    b.write(0, raw)?;
                }
                Ok(())
            };
            let tap: Tap = &mut put;
            let l = m.pass(&mut s, &ids[..ids.len().min(m.group)], 1, Some(tap)).map_err(|x| x.0)?;
            std::fs::write(format!("{dir}/result_output.f32"), l[0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|x| x.to_string())?;
            l
        }
        None => m.feed(&mut s, &ids, 1, &|_| false).map_err(|x| x.0)?.1,
    };
    eprintln!("prompt read in {:.2} s; {:?}", t0.elapsed().as_secs_f64(), m.times.lock().unwrap());
    *m.times.lock().unwrap() = Default::default();
    let (n, t1) = (num("--n", 32), Instant::now());
    let mut out = Vec::new();
    for _ in 0..n {
        let next = argmax(&logits[0]);
        out.push(next);
        if tok.stop.contains(&next) {
            break;
        }
        print!("{}", tok.decode(&[next]));
        let _ = std::io::stdout().flush();
        logits = m.pass(&mut s, &[next], 1, None).map_err(|x| x.0)?;
    }
    println!();
    eprintln!("ids {out:?}\n{} tokens, {:.2} tok/s; {:?}", out.len(), out.len() as f64 / t1.elapsed().as_secs_f64(), m.times.lock().unwrap());
    Ok(())
}

fn main() {
    if let Err(x) = run() {
        eprintln!("ergo: {x}");
        std::process::exit(1);
    }
}
