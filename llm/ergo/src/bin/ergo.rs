//! ergo MODEL.gguf [--prompt TEXT | --ids 1,2,3] [--raw] [--think] [--n 32] [--ctx 2048] [--dump DIR [--force DIR]]: a prompt, greedy, the answer
//! streamed. --score OUT reads the file --text names teacher-forced and writes each position's top log-probabilities, compared
//! with another run's by --against. --exact settles who is right where two
//! dumps' routed experts differ. --parity DIR [--names a,b] holds the top tokens against reference/ergo's dumps. --dump writes every tapped tensor of the prompt's pass as DIR/NAME.f32 (compared by reference/ergo);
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
    let t0 = Instant::now();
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
            eprintln!("{n} positions, {:.0} s: perplexity {:.4}{}", t0.elapsed().as_secs_f64(), (nll / n.max(1) as f64).exp(),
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
                 (toks.len() - n).saturating_sub(1) as f64 / t1.elapsed().as_secs_f64(), if miss.is_empty() { String::new() } else { format!("; differs at {}", miss.join(", ")) });
    }
    eprintln!("{:?}", m.times.lock().unwrap());
    Ok(())
}

/// One layer's routed experts computed without any quantized activation (float64 sums of the stored weights' values), from
/// llama.cpp's own input of the layer in `refd` (ffn_inp) and its routing, against its sum and the ones in `others`: who is
/// right where they differ. The CPU alone, seconds a row
fn exact(path: &str, refd: &str, others: &str, layer: usize, rows: usize) -> Result<(), String> {
    use nextcuda_llm_ergo::cpu::blocks::dequant;
    let f = nextcuda_gguf::Gguf::open(std::path::Path::new(path)).map_err(|x| x.0)?;
    let g = nextcuda_llm_ergo::Geometry::read(&f)?;
    let floats = |p: String| -> Result<Vec<f32>, String> { Ok(std::fs::read(&p).map_err(|x| format!("{p}: {x}"))?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
    let tensor = |s: &str| f.tensor(&format!("blk.{layer}.{s}.weight")).ok_or_else(|| format!("no {s}"));
    let plain = |s: &str| -> Result<Vec<f32>, String> { Ok(f.read(tensor(s)?).map_err(|x| x.0)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
    let (d, nf) = (g.n_embd, g.n_ff_exp);
    let (norm, en) = (plain("ffn_norm")?, plain("ffn_post_exp_norm")?);
    let (router, bias) = (plain("ffn_gate_inp")?, f.read(f.tensor(&format!("blk.{layer}.exp_probs_b.bias")).ok_or("no bias")?).map_err(|x| x.0)?);
    let bias: Vec<f32> = bias.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let inp = floats(format!("{refd}/ffn_inp-{layer}.f32"))?;
    let weights = |s: &str, x: usize| -> Result<Vec<f32>, String> {
        let t = tensor(s)?;
        let n = t.bytes / t.shape[0];
        let mut raw = vec![0u8; n as usize];
        f.read_into(t, x as u64 * n, &mut raw).map_err(|x| x.0)?;
        let mut v = vec![0f32; (t.shape[1] * t.shape[2]) as usize];
        dequant(t.ty.code() as i32, &raw, &mut v);
        Ok(v)
    };
    let mul = |w: &[f32], x: &[f64]| -> Vec<f64> { w.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect() };
    let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + g.eps as f64).sqrt();
    for r in 0..rows {
        let h: Vec<f64> = inp[r * d..(r + 1) * d].iter().map(|v| *v as f64).collect();
        let k = rms(&h);
        let x: Vec<f64> = h.iter().zip(&norm).map(|(v, n)| v / k * *n as f64).collect();
        let p: Vec<f64> = mul(&router, &x).into_iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
        let mut idx: Vec<usize> = (0..p.len()).collect();
        idx.sort_by(|a, b| (p[*b] + bias[*b] as f64).total_cmp(&(p[*a] + bias[*a] as f64)));
        // how far the last chosen expert is ahead of the first left out: closer than float32 scores are exact, either is right
        let v = |i: usize| p[idx[i]] + bias[idx[i]] as f64;
        let lead = (idx[g.used - 1], idx[g.used], v(g.used - 1) - v(g.used));
        idx.truncate(g.used);
        let s: f64 = idx.iter().map(|i| p[*i]).sum();
        let mut out = vec![0f64; d];
        for e in &idx {
            let u: Vec<f64> = mul(&weights("ffn_up_exps", *e)?, &x).into_iter().map(|v| v.max(0.0).powi(2)).collect();
            let y = mul(&weights("ffn_down_exps", *e)?, &u);
            let k = p[*e] / s * g.w_scale as f64 / rms(&y);
            out.iter_mut().zip(&y).zip(&en[e * d..]).for_each(|((o, y), n)| *o += k * y * *n as f64);
        }
        let size = out.iter().map(|v| v * v).sum::<f64>();
        // how uneven the input is: the largest value beside the typical one, in the blocks of 256 and of 32
        let peak = x.iter().fold(0f64, |a, b| a.max(b.abs())) / rms(&x);
        let mut line = format!("layer {layer} row {r}: nf {nf}, the input's peak {peak:.0} x its RMS; expert {} chosen ahead of {} by {:.1e}; off the exact sum:", lead.0, lead.1, lead.2);
        for dir in std::iter::once(refd).chain(others.split(',')) {
            let v = floats(format!("{dir}/ffn_moe_out-{layer}.f32"))?;
            if let Some(v) = v.get(r * d..(r + 1) * d) {
                let off = v.iter().zip(&out).map(|(a, b)| (*a as f64 - b).powi(2)).sum::<f64>();
                line += &format!(" {} {:.2e}", dir.trim_end_matches('/').rsplit('/').next().unwrap_or(dir), (off / size).sqrt());
            }
        }
        println!("{line}");
    }
    Ok(())
}

/// The hottest of the NVMe drives' sensors, degrees C (what a long run throttles by)
fn drive_temp() -> f64 {
    let dirs = |p: &std::path::Path| std::fs::read_dir(p).into_iter().flatten().flatten().map(|d| d.path()).collect::<Vec<_>>();
    dirs(std::path::Path::new("/sys/class/nvme")).iter().flat_map(|d| dirs(d)).filter(|d| d.file_name().is_some_and(|n| n.to_string_lossy().starts_with("hwmon")))
        .flat_map(|h| dirs(&h)).filter(|f| f.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("temp") && n.ends_with("_input") }))
        .filter_map(|f| std::fs::read_to_string(f).ok()?.trim().parse::<f64>().ok()).fold(0.0, f64::max) / 1000.0
}

/// What `n` tokens in `s` seconds did with the store, since the counters `a`
fn used(m: &Ergo, a: Option<nextcuda_llm_ergo::store::Stats>, n: usize, s: f64) -> String {
    let (Some(a), Some(b)) = (a, m.store_stats()) else { return String::new() };
    let (v, r, miss) = (b.vram - a.vram, b.ram - a.ram, b.missed - a.missed);
    format!("{:.2} GB read a token ({:.1} GB/s, the early reads and the fill of the RAM among them), experts: {:.1} % VRAM, {:.1} % RAM, {:.1} % from the drive; {:.0} ms a token waiting for it; drive {:.0} C",
            (b.read_bytes - a.read_bytes) as f64 / 1e9 / n.max(1) as f64, (b.read_bytes - a.read_bytes) as f64 / 1e9 / s, 100.0 * v as f64 / (v + r + miss).max(1) as f64,
            100.0 * r as f64 / (v + r + miss).max(1) as f64, 100.0 * miss as f64 / (v + r + miss).max(1) as f64, 1e3 * (b.wait_s - a.wait_s) / n.max(1) as f64, drive_temp())
}

/// The ways "split,ahead,serial,keep;.." take turns of `each` tokens along one answer, so that a machine that slows down with heat
/// weighs on all alike: ms a token of each. The first token of a turn is not counted (it has the guesses of the way before)
fn turns(m: &mut Ergo, s: &mut nextcuda_llm_ergo::Session, ways: &str, first: u32, n: usize, each: usize, tok: &nextcuda_tok::Tokenizer) -> Result<(), String> {
    let ways: Vec<[usize; 4]> = ways.split(';').map(|w| {
        let v: Vec<usize> = w.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        <[usize; 4]>::try_from(v).map_err(|_| format!("--turns: {w}: split,ahead,serial,keep"))
    }).collect::<Result<_, _>>()?;
    let mut at: Vec<(Vec<f64>, f64, u64)> = vec![Default::default(); ways.len()];
    let (mut next, mut out, t0) = (first, vec![first], Instant::now());
    for i in 0..n {
        // (every other round backwards: no way always follows the same one)
        let (round, k) = (i / each / ways.len(), i / each % ways.len());
        let w = if round % 2 == 0 { k } else { ways.len() - 1 - k };
        m.set_ways(ways[w][0] != 0, ways[w][1], ways[w][2] != 0, ways[w][3] != 0);
        let (a, t) = (m.store_stats(), Instant::now());
        next = argmax(&m.pass(s, &[next], 1, None).map_err(|x| x.0)?[0]);
        if i % each > 0 {
            at[w].0.push(1e3 * t.elapsed().as_secs_f64());
            if let (Some(a), Some(b)) = (a, m.store_stats()) {
                at[w].1 += 1e3 * (b.wait_s - a.wait_s);
                at[w].2 += b.read_bytes - a.read_bytes;
            }
        }
        out.push(next);
        if tok.stop.contains(&next) {
            break;
        }
    }
    println!("{}", tok.decode(&out));
    for (w, (ms, wait, read)) in ways.iter().zip(&mut at) {
        let n = ms.len().max(1) as f64;
        let mean = ms.iter().sum::<f64>() / n;
        let sd = (ms.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
        ms.sort_by(f64::total_cmp);
        println!("turns split {} ahead {} serial {} keep {}: {mean:.0} ms a token (+- {:.0}, median {:.0}, {n} tokens), {:.0} ms of it waiting for reads, {:.2} GB read", w[0], w[1], w[2], w[3], sd / n.sqrt(), ms.get(ms.len() / 2).unwrap_or(&0.0), *wait / n, *read as f64 / 1e9 / n);
    }
    println!("{} tokens in {:.0} s; drive {:.0} C", out.len() - 1, t0.elapsed().as_secs_f64(), drive_temp());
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
    if let Some(l) = opt("--exact") {
        let refd = opt("--ref").ok_or("--exact LAYERS --ref DIR --others DIR,DIR [--rows N]")?;
        return l.split(',').filter_map(|l| l.parse().ok()).try_for_each(|l| exact(path, &refd, &opt("--others").unwrap_or_default(), l, num("--rows", 1)));
    }
    let ctx = num("--ctx", 2048);
    let mut m = Ergo::load(std::path::Path::new(path), &Options::of_env(0, ctx, 1), &mut |s| eprintln!("{s}")).map_err(|x| x.0)?;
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
    // (the RAM fills in the background after the load: a server that has been up a while is past that)
    if num("--settle", 0) > 0 {
        let t = Instant::now();
        while m.filling() > 0 && t.elapsed().as_secs() < num("--settle", 0) as u64 {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        eprintln!("settled after {:.0} s, {} experts of the fill to come, RAM for {} of {}; drive {:.0} C", t.elapsed().as_secs_f64(), m.filling(), m.room().0, m.room().1, drive_temp());
    }
    // (runs to compare start from the same drive temperature: it throttles by heat)
    if num("--cool", 0) > 0 {
        let t = Instant::now();
        while drive_temp() > num("--cool", 0) as f64 && t.elapsed().as_secs() < 600 {
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
        eprintln!("cooled for {:.0} s; drive {:.0} C", t.elapsed().as_secs_f64(), drive_temp());
    }
    let (t0, s0) = (Instant::now(), m.store_stats());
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
    let pt = t0.elapsed().as_secs_f64();
    eprintln!("prompt read in {pt:.2} s, {:.2} tok/s; {}\n  {:?}", ids.len() as f64 / pt, used(&m, s0, ids.len(), pt), m.times.lock().unwrap());
    if let Some(ways) = opt("--turns") {
        return turns(&mut m, &mut s, &ways, argmax(&logits[0]), num("--n", 320), num("--each", 8), &tok);
    }
    let (mut tw, mut sw, mut nw) = (Instant::now(), m.store_stats(), 0);
    *m.times.lock().unwrap() = Default::default();
    let (n, t1, s1) = (num("--n", 32), Instant::now(), m.store_stats());
    let mut out = Vec::new();
    // (--follow FILE: these tokens whatever the model says, so that runs to compare do the same work)
    let follow: Option<Vec<u32>> = match opt("--follow") {
        Some(p) => Some(std::fs::read_to_string(&p).map_err(|x| format!("{p}: {x}"))?.split(',').filter_map(|x| x.trim().parse().ok()).collect()),
        None => None,
    };
    for i in 0..follow.as_ref().map_or(n, |f| n.min(f.len())) {
        let next = follow.as_ref().map_or_else(|| argmax(&logits[0]), |f| f[i]);
        out.push(next);
        if tok.stop.contains(&next) {
            break;
        }
        print!("{}", tok.decode(&[next]));
        let _ = std::io::stdout().flush();
        logits = m.pass(&mut s, &[next], 1, None).map_err(|x| x.0)?;
        // (a long answer's speed as the drive warms up)
        nw += 1;
        if tw.elapsed().as_secs() >= 60 {
            let w = tw.elapsed().as_secs_f64();
            eprintln!("\n[{:.0} s: {:.2} tok/s over the last {nw}; {}]", t1.elapsed().as_secs_f64(), nw as f64 / w, used(&m, sw, nw, w));
            (tw, sw, nw) = (Instant::now(), m.store_stats(), 0);
        }
    }
    println!();
    let dt = t1.elapsed().as_secs_f64();
    let (have, all) = m.room();
    eprintln!("ids {out:?}\n{} tokens, {:.2} tok/s; {}; RAM for {have} of {all} experts\n  {:?}", out.len(), out.len() as f64 / dt, used(&m, s1, out.len(), dt), m.times.lock().unwrap());
    Ok(())
}

fn main() {
    if let Err(x) = run() {
        eprintln!("ergo: {x}");
        std::process::exit(1);
    }
}
