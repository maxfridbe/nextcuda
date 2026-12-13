//! The DSpark drafter against its reference, and what it buys.
//!   ergo_draft MODEL DRAFTER check DIR [--max 64] [--drafter q4k]   the blocks of reference/ergo's draft.bin from its taps.f32
//!   ergo_draft MODEL DRAFTER gen PROMPT_FILE [--n 64] [--ctx 2048] [--max 8] [--floor 0.5]
//!     greedy without drafts, then with them: the tokens (the same, or it says where not) and the speed of both
use std::time::Instant;

use nextcuda_core::Gpu;
use nextcuda_gguf::Gguf;
use nextcuda_llm_ergo::dspark::{Drafter, Policy};
use nextcuda_llm_ergo::{Ergo, Geometry, Options};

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
    let tok = m.tokenizer()?;
    let ids = tok.encode(&std::fs::read_to_string(what).map_err(|x| format!("{what}: {x}"))?);
    let n = num("--n", 64);
    let mut plain: Vec<u32> = Vec::new();
    for pol in [Policy { max: 0, floor: 1.0 }, Policy { max: num("--max", 8), floor: opt("--floor").and_then(|v| v.parse().ok()).unwrap_or(0.5) }] {
        let (mut s, mut st) = (m.session(ctx).map_err(|x| x.0)?, m.draft_state(&d, ctx).map_err(|x| x.0)?);
        let first = argmax(&m.draft_prompt(&d, &mut s, &mut st, &ids).map_err(|x| x.0)?);
        *m.times.lock().unwrap() = Default::default();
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
        if pol.max == 0 {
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
