//! The DSpark drafter against its reference, and what it buys.
//!   ergo_draft MODEL DRAFTER check DIR [--max 64] [--drafter q4k]   the blocks of reference/ergo's draft.bin from its taps.f32
//!   ergo_draft MODEL DRAFTER gen PROMPT_FILE [--n 64] [--ctx 2048] [--max 8] [--floor 0.5]
//!   ergo_draft MODEL DRAFTER turns PROMPT_FILE[,..] [--n 300] [--turn 8] [--pols 0,7:0.7,7:0.5]
//!     those policies in turns along one answer, so that heat and cache weigh on all alike: the one to compare speeds with
//!   ergo_draft MODEL DRAFTER record LIST OUT [--max 8] [--floor 0.5] [--ctx 2048]
//!     LIST: name<TAB>prompt file (text, or *.i32 ids)<TAB>tokens to make[<TAB>inp: the prompt's ffn_inp-<layer>.f32 too]. Greedy with drafts, and in OUT/name what
//!     reference/ergo's tools read: tokens.i32, taps.f32, route.u8, draft.bin (a block at every position of the answer),
//!     and reject.u8: for every rejected row u32 position, u32 token, u8 [63][8] its experts
//!     (gen:) greedy without drafts, then with them: the tokens (the same, or it says where not) and the speed of both
use std::time::Instant;

use nextcuda_core::{DevBuf, Gpu};
use nextcuda_gguf::Gguf;
use nextcuda_llm_ergo::dspark::{Drafter, Policy};
use nextcuda_llm_ergo::{Ergo, Geometry, Options, Session};

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1).then(y.0.cmp(&x.0))).map_or(0, |x| x.0 as u32)
}

fn words(p: &str) -> Result<Vec<[u8; 4]>, String> {
    Ok(std::fs::read(p).map_err(|x| format!("{p}: {x}"))?.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect())
}

fn check(m: &Ergo, d: &Drafter, dir: &str, max: usize, ctx: usize) -> Result<(), String> {
    let taps: Vec<f32> = words(&format!("{dir}/taps.f32"))?.into_iter().map(f32::from_le_bytes).collect();
    let width = d.taps.len() * m.g.n_embd;
    let blocks = words(&format!("{dir}/draft.bin"))?;
    let toks: Vec<u32> = words(&format!("{dir}/tokens.i32"))?.into_iter().map(u32::from_le_bytes).collect();
    let mut st = m.draft_state(d, ctx).map_err(|x| x.0)?;
    let (mut whole, mut ours, mut theirs) = (0, 0, 0);
    let (mut n, mut same, mut first, mut off, mut worst, mut s) = (0, 0, 0, 0f64, 0f64, 0f64);
    for b in blocks.chunks_exact(1 + 2 * d.block).take(max) {
        let p = u32::from_le_bytes(b[0]) as usize;
        let from = st.pos * width;
        m.draft_feed_from(d, &mut st, &taps[from..p * width]).map_err(|x| x.0)?;
        let t0 = Instant::now();
        let got = m.draft(d, &st, toks[p]).map_err(|x| x.0)?;
        s += t0.elapsed().as_secs_f64();
        // the Markov chain follows its own tokens: after the first difference the rest may differ
        let eq = got.iter().zip(&b[1..]).take_while(|(g, r)| g.0 == u32::from_le_bytes(**r)).count();
        for (g, c) in got.iter().zip(&b[1 + d.block..]).take(eq) {
            let x = (g.1 as f64 - f32::from_le_bytes(*c) as f64).abs();
            off += x;
            worst = worst.max(x);
        }
        (n, same, first) = (n + 1, same + eq, first + (eq > 0) as usize);
        if p + d.block < toks.len() {
            let right = |x: &mut dyn Iterator<Item = u32>| x.zip(&toks[p + 1..]).take_while(|(g, t)| g == *t).count();
            (whole, ours, theirs) = (whole + 1, ours + right(&mut got.iter().map(|g| g.0)), theirs + right(&mut b[1..1 + d.block].iter().map(|r| u32::from_le_bytes(*r))));
        }
    }
    let (nf, bl) = (n as f64, d.block as f64);
    println!("{n} blocks: first token the same {:.1} %, {:.2} of {bl} before a difference, confidence off by {:.4} (at most {:.4}); {:.1} ms a block", 100.0 * first as f64 / nf,
             same as f64 / nf, off / same.max(1) as f64, worst, 1e3 * s / nf);
    println!("right against the text: {:.3} tokens a block, the reference's {:.3}", ours as f64 / whole.max(1) as f64, theirs as f64 / whole.max(1) as f64);
    Ok(())
}

/// One pass with its rows' features [rows][taps][n_embd] and experts [rows][MoE layers][used]
fn pass(m: &Ergo, d: &Drafter, s: &mut Session, rows: &[u32], n_out: usize, inp: Option<&str>) -> nextcuda_core::Result<(Vec<Vec<f32>>, Vec<f32>, Vec<u8>)> {
    let (c, n, t, moe) = (m.g.n_embd, d.taps.len(), rows.len(), m.g.layers - m.g.dense_layers);
    let (mut feats, mut route) = (vec![0f32; t * n * c], vec![0u8; t * moe * m.g.used]);
    let mut tap = |name: &str, b: &DevBuf| {
        let Some((kind, l)) = name.rsplit_once('-') else { return Ok(()) };
        let l: usize = l.parse().unwrap_or(usize::MAX);
        if let (Some(dir), "ffn_inp") = (inp, kind) {
            std::fs::write(format!("{dir}/{name}.f32"), bytes4(&b.to_f32()?[..t * c], f32::to_le_bytes)).map_err(|x| nextcuda_core::Error(x.to_string()))?;
        }
        if kind == "ffn_moe_topk" {
            let (x, u) = (b.to_f32()?, m.g.used);
            for (r, ids) in x.chunks_exact(u).enumerate() {
                let at = (r * moe + l - m.g.dense_layers) * u;
                route[at..at + u].iter_mut().zip(ids).for_each(|(o, x)| *o = *x as u8);
            }
        } else if let (Some(i), true) = (d.taps.iter().position(|x| *x == l), kind == "l_out") {
            let x = b.to_f32()?;
            for (r, row) in x.chunks_exact(c).take(t).enumerate() {
                feats[(r * n + i) * c..(r * n + i + 1) * c].copy_from_slice(row);
            }
        }
        Ok(())
    };
    let l = m.pass(s, rows, n_out, Some(&mut tap))?;
    Ok((l, feats, route))
}

fn bytes4<T: Copy>(v: &[T], f: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    v.iter().flat_map(|x| f(*x)).collect()
}

fn record(m: &Ergo, d: &Drafter, list: &str, out: &str, pol: Policy, ctx: usize) -> Result<(), String> {
    let tok = m.tokenizer()?;
    let er = |x: nextcuda_core::Error| x.0;
    let io = |x: std::io::Error| x.to_string();
    for line in std::fs::read_to_string(list).map_err(|x| format!("{list}: {x}"))?.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let [name, file, n, ..] = f[..] else { continue };
        let n: usize = n.parse().map_err(|_| format!("{line}: how many tokens?"))?;
        let mut all: Vec<u32> = if file.ends_with(".i32") { words(file)?.into_iter().map(u32::from_le_bytes).collect() }
                                else { tok.encode(&std::fs::read_to_string(file).map_err(|x| format!("{file}: {x}"))?) };
        let np = all.len();
        let dir = format!("{out}/{name}");
        std::fs::create_dir_all(&dir).map_err(io)?;
        let (mut s, mut st) = (m.session(ctx).map_err(er)?, m.draft_state(d, ctx).map_err(er)?);
        let t0 = Instant::now();
        let (l, mut taps, mut route) = pass(m, d, &mut s, &all, 1, f.get(3).filter(|x| **x == "inp").map(|_| &dir[..])).map_err(er)?;
        let prompt_s = t0.elapsed().as_secs_f64();
        m.draft_feed_from(d, &mut st, &taps).map_err(er)?;
        let (w, u) = (taps.len() / np, route.len() / np);
        let mut reject = Vec::new();
        if n > 0 {
            all.push(argmax(&l[0]));
        }
        *m.times.lock().unwrap() = Default::default();
        let (t0, mut passes, mut sent) = (Instant::now(), 0, 0);
        while all.len() < np + n && !all[np..].iter().any(|t| tok.stop.contains(t)) && all.len() + d.block < ctx {
            let p = all.len() - 1;
            let block = m.draft(d, &st, all[p]).map_err(er)?;
            let rows: Vec<u32> = std::iter::once(all[p]).chain(block[..pol.cut(&block)].iter().map(|x| x.0)).collect();
            let (l, tp, rt) = pass(m, d, &mut s, &rows, rows.len(), None).map_err(er)?;
            let mut k = 0;
            for l in &l {
                let y = argmax(l);
                all.push(y);
                k += 1;
                if rows.get(k) != Some(&y) {
                    break;
                }
            }
            taps.extend_from_slice(&tp[..k * w]);
            route.extend_from_slice(&rt[..k * u]);
            for i in k..rows.len() {
                reject.extend([(p + i) as u32, rows[i]].iter().flat_map(|x| x.to_le_bytes()));
                reject.extend_from_slice(&rt[i * u..(i + 1) * u]);
            }
            m.rollback_to(&mut s, p + k).map_err(er)?;
            m.draft_feed_from(d, &mut st, &tp[..k * w]).map_err(er)?;
            (passes, sent) = (passes + 1, sent + rows.len() - 1);
        }
        let (gen_s, made) = (t0.elapsed().as_secs_f64(), all.len() - np);
        println!("{name}: {np} prompt tokens in {prompt_s:.1} s; {made} made in {gen_s:.1} s, {:.3} tok/s, {passes} passes, {sent} drafts sent, {} taken; {:?}; {:?}",
                 made.saturating_sub(1) as f64 / gen_s, made.saturating_sub(1 + passes), m.times.lock().unwrap(), m.store_stats());
        std::fs::write(format!("{dir}/tokens.i32"), bytes4(&all, u32::to_le_bytes)).map_err(io)?;
        std::fs::write(format!("{dir}/taps.f32"), bytes4(&taps, f32::to_le_bytes)).map_err(io)?;
        std::fs::write(format!("{dir}/route.u8"), &route).map_err(io)?;
        std::fs::write(format!("{dir}/reject.u8"), &reject).map_err(io)?;
        std::fs::write(format!("{dir}/meta.txt"), format!("prompt {np}\ngenerated {made}\nrows {}\nmoe_layers {}\nprompt_s {prompt_s:.3}\ngen_s {gen_s:.3}\n", route.len() / u, m.g.layers - m.g.dense_layers)).map_err(io)?;
        // a block at every position of the answer
        let mut st = m.draft_state(d, ctx).map_err(er)?;
        let mut o = Vec::new();
        for p in np..(all.len() - 1).min(taps.len() / w + 1) {
            let from = st.pos * w;
            m.draft_feed_from(d, &mut st, &taps[from..p * w]).map_err(er)?;
            let b = m.draft(d, &st, all[p]).map_err(er)?;
            o.extend((p as u32).to_le_bytes());
            o.extend(b.iter().flat_map(|x| x.0.to_le_bytes()));
            o.extend(b.iter().flat_map(|x| x.1.to_le_bytes()));
        }
        std::fs::write(format!("{dir}/draft.bin"), &o).map_err(io)?;
        println!("{}", tok.decode(&all[np..]));
    }
    Ok(())
}

/// MAX:FLOOR (0: no drafts)
fn policy(p: &str) -> Result<Policy, String> {
    let (max, floor) = p.split_once(':').unwrap_or((p, "0.5"));
    Ok(Policy { max: max.parse().map_err(|_| format!("--pols {p}"))?, floor: floor.parse().map_err(|_| format!("--pols {p}"))? })
}

/// Policies taking turns of a few tokens along one greedy answer: the drive's heat, the cores' clocks and what the RAM holds
/// drift over minutes, and weigh on all of them alike this way
fn turns(m: &Ergo, d: &Drafter, file: &str, n: usize, turn: usize, pols: &[Policy], ctx: usize) -> Result<(), String> {
    let er = |x: nextcuda_core::Error| x.0;
    let tok = m.tokenizer()?;
    let ids = tok.encode(&std::fs::read_to_string(file).map_err(|x| format!("{file}: {x}"))?);
    let (mut s, mut st) = (m.session(ctx).map_err(er)?, m.draft_state(d, ctx).map_err(er)?);
    let mut out = vec![argmax(&m.draft_prompt(d, &mut s, &mut st, &ids).map_err(er)?)];
    // a first round that is not counted: the prompt's experts make room for the answer's
    let mut sums = vec![[0f64; 7]; pols.len()];
    let mut round = 0;
    while out.len() < n && !out.iter().any(|t| tok.stop.contains(t)) && s.pos + 16 < ctx {
        // (every other round backwards, so that none always follows the same one)
        for i in 0..pols.len() {
            let i = if round % 2 == 0 { i } else { pols.len() - 1 - i };
            let (a, t0, from, mut passes, mut sent) = (m.store_stats().unwrap_or_default(), Instant::now(), out.len(), 0, 0);
            while out.len() < from + turn && !tok.stop.contains(&out[out.len() - 1]) && s.pos + 16 < ctx {
                let (y, k) = m.draft_step(d, &mut s, &mut st, out[out.len() - 1], pols[i], &mut |l| argmax(l)).map_err(er)?;
                out.extend(y);
                (passes, sent) = (passes + 1, sent + k);
            }
            let b = m.store_stats().unwrap_or_default();
            if round > 0 {
                let one = [t0.elapsed().as_secs_f64(), (out.len() - from) as f64, passes as f64, sent as f64, (b.missed - a.missed) as f64, (b.ram + b.vram - a.ram - a.vram) as f64, b.wait_s - a.wait_s];
                sums[i].iter_mut().zip(one).for_each(|(x, y)| *x += y);
            }
        }
        round += 1;
        if round % 4 == 0 {
            println!("after {} tokens, tok/s: {}", out.len(), sums.iter().map(|x| format!("{:.3}", x[1] / x[0])).collect::<Vec<_>>().join(" "));
        }
    }
    println!("{file}: {} tokens, {round} rounds of {turn} tokens a policy", out.len());
    for (p, [t, made, passes, sent, missed, held, wait]) in pols.iter().zip(sums) {
        println!("max {} floor {}: {:.3} tok/s over {made} tokens; {:.2} tokens a pass, {:.0} % of {sent} drafts right, {:.0} ms a pass; a token: {:.0} experts, {:.1} of them read, {:.0} ms waiting",
                 p.max, p.floor, made / t, made / passes, 100.0 * (made - passes) / f64::max(sent, 1.0), 1e3 * t / passes, (missed + held) / made, missed / made, 1e3 * wait / made);
    }
    println!("{}", tok.decode(&out));
    Ok(())
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [path, dpath, mode, what, ..] = &a[..] else { return Err("usage: ergo_draft MODEL DRAFTER check DIR | gen PROMPT_FILE".into()) };
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let num = |k: &str, d: usize| opt(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let ctx = num("--ctx", 2048);
    let g = Geometry::read(&Gguf::open(std::path::Path::new(path)).map_err(|x| x.0)?)?;
    let gpu = Gpu::open(0).map_err(|x| x.0)?;
    let d = Drafter::load(std::path::Path::new(dpath), &g, &gpu, &opt("--drafter").unwrap_or_else(|| "file".into())).map_err(|x| x.0)?;
    eprintln!("the drafter: {:.2} GiB in VRAM", d.bytes as f64 / (1u64 << 30) as f64);
    let m = Ergo::load(std::path::Path::new(path), &Options::of_env(0, ctx, 1), &mut |s| eprintln!("{s}")).map_err(|x| x.0)?;
    if mode == "check" {
        return check(&m, &d, what, num("--max", 64), ctx);
    }
    if mode == "record" {
        let pol = Policy { max: num("--max", 8), floor: opt("--floor").and_then(|v| v.parse().ok()).unwrap_or(0.5) };
        return record(&m, &d, what, a.get(4).ok_or("record LIST OUT")?, pol, ctx);
    }
    if mode == "turns" {
        let pols = opt("--pols").unwrap_or_else(|| "0,7:0.7,7:0.5".into());
        let pols = pols.split(',').map(policy).collect::<Result<Vec<_>, _>>()?;
        for f in what.split(',') {
            turns(&m, &d, f, num("--n", 300), num("--turn", 8), &pols, ctx)?;
        }
        return Ok(());
    }
    let tok = m.tokenizer()?;
    let ids = tok.encode(&std::fs::read_to_string(what).map_err(|x| format!("{what}: {x}"))?);
    let n = num("--n", 64);
    let mut plain: Vec<u32> = Vec::new();
    // the policies in turn, MAX:FLOOR (0: no drafts). The same text each time, so the experts in RAM favour whoever comes later:
    // the first is there to fill the RAM, and the plain one belongs at both ends
    let pols = opt("--pols").unwrap_or_else(|| format!("0,{}:{}", num("--max", 7), opt("--floor").unwrap_or_else(|| "0.5".into())));
    for p in pols.split(',') {
        let pol = policy(p)?;
        let (mut s, mut st) = (m.session(ctx).map_err(|x| x.0)?, m.draft_state(&d, ctx).map_err(|x| x.0)?);
        let first = argmax(&m.draft_prompt(&d, &mut s, &mut st, &ids).map_err(|x| x.0)?);
        *m.times.lock().unwrap() = Default::default();
        let before = m.store_stats();
        let (t0, mut out, mut passes, mut sent) = (Instant::now(), vec![first], 0, 0);
        while out.len() < n && !out.iter().any(|t| tok.stop.contains(t)) {
            let (y, k) = m.draft_step(&d, &mut s, &mut st, out[out.len() - 1], pol, &mut |l| argmax(l)).map_err(|x| x.0)?;
            out.extend(y);
            (passes, sent) = (passes + 1, sent + k);
        }
        let s = t0.elapsed().as_secs_f64();
        let made = out.len() - 1;
        println!("{pol:?}: {made} tokens in {s:.1} s, {:.3} tok/s, {passes} passes, {:.2} tokens a pass, {} of {sent} drafts taken; {:?}", made as f64 / s,
                 made as f64 / passes.max(1) as f64, made - passes, m.times.lock().unwrap());
        if let (Some(a), Some(b)) = (before, m.store_stats()) {
            println!("   {} experts from VRAM, {} from RAM, {} read ({:.2} GB a token), {:.1} s waiting for them", b.vram - a.vram, b.ram - a.ram, b.missed - a.missed, (b.read_bytes - a.read_bytes) as f64 / 1e9 / made as f64, b.wait_s - a.wait_s);
        }
        if plain.is_empty() {
            println!("{}", tok.decode(&out));
            plain = out;
        } else {
            match plain.iter().zip(&out).position(|(x, y)| x != y) {
                None => println!("the same tokens"),
                Some(i) => println!("DIFFERENT from token {i} on: {:?} / {:?}", &plain[i..(i + 4).min(plain.len())], &out[i..(i + 4).min(out.len())]),
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(x) = run() {
        eprintln!("ergo_draft: {x}");
        std::process::exit(1);
    }
}
