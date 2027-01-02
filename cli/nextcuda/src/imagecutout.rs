//! `nextcuda image cutout`: a background remover in this process - each picture's cut-out and its mask as
//! image.remove_background answers them, clocked, with the most memory the cards held.
//!
//!     nextcuda image cutout PICTURE... [--model ID] [--out DIR] [--runs N] [--post] [--gpu 0,1]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nextcuda_image::{LoadOptions, Picture};
use nextcuda_models::config::Config;

use crate::image::{engines, gpus, model, opt};

const USAGE: &str = "nextcuda image cutout PICTURE... [--model isnet-general-use|birefnet|rmbg-3.0] [--out DIR] [--runs N] [--post] [--gpu 0,1]";

fn free(g: &nextcuda_core::Gpu) -> u64 {
    g.memory().ok().and_then(|m| m.1).unwrap_or(0)
}

pub fn cutout_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let post = args.iter().any(|a| a == "--post");
    let args: Vec<String> = args.iter().filter(|a| *a != "--post").cloned().collect();
    let pics: Vec<&String> = args.iter().enumerate().filter(|(i, a)| !a.starts_with("--") && (*i == 0 || !args[i - 1].starts_with("--"))).map(|(_, a)| a).collect();
    if pics.is_empty() {
        return Err(USAGE.into());
    }
    nextcuda_core::use_kind("image");
    let (m, files) = model(cfg, Some(opt(&args, "--model").unwrap_or("isnet-general-use")))?;
    let arch = m["arch"].as_str().unwrap_or("").to_string();
    let kind = engines().into_iter().find(|k| k.archs.contains(&arch.as_str())).ok_or_else(|| format!("no engine for {arch}"))?;
    let gs = gpus(&args)?;
    // the least free memory each card had from here on, looked at every 10 ms
    let before: Vec<u64> = gs.iter().map(|g| free(g)).collect();
    let low: Arc<Vec<AtomicU64>> = Arc::new(before.iter().map(|b| AtomicU64::new(*b)).collect());
    let stop = Arc::new(AtomicBool::new(false));
    let watch = {
        let (gs, low, stop) = (gs.clone(), low.clone(), stop.clone());
        std::thread::spawn(move || while !stop.load(Ordering::Relaxed) {
            gs.iter().zip(low.iter()).for_each(|(g, l)| { l.fetch_min(free(g), Ordering::Relaxed); });
            std::thread::sleep(Duration::from_millis(10));
        })
    };
    let held = |what: &str| eprintln!("{what}: {}", gs.iter().zip(&before).zip(low.iter()).map(|((g, b), l)| format!("{} {:.2} GiB", g.name, b.saturating_sub(l.load(Ordering::Relaxed)) as f64 / (1u64 << 30) as f64))
        .collect::<Vec<_>>().join(", "));
    let run = || -> Result<(), String> {
        let t0 = Instant::now();
        let e = (kind.load)(&files, &gs, &LoadOptions::default(), &mut |l| eprintln!("{l}")).map_err(|e| e.0)?;
        if !e.removes_background() {
            return Err(format!("{arch} does not remove backgrounds"));
        }
        eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
        held("most memory held, loading");
        let out = PathBuf::from(opt(&args, "--out").unwrap_or("."));
        std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        let runs: usize = opt(&args, "--runs").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
        for p in &pics {
            let pic = Picture::decode(&std::fs::read(p).map_err(|e| format!("{p}: {e}"))?)?;
            let stem = Path::new(p).file_stem().and_then(|s| s.to_str()).unwrap_or("picture").to_string();
            let mut made = None;
            let mut times = Vec::new();
            for _ in 0..runs {
                let t = Instant::now();
                made = Some(e.remove_background(&pic, post).map_err(|e| e.0)?);
                times.push(format!("{:.2}", t.elapsed().as_secs_f64()));
            }
            let (cut, mask) = made.expect("one run at the least");
            cut.write_png(&out.join(format!("{stem}-cut.png")), &[])?;
            mask.write_png(&out.join(format!("{stem}-mask.png")), &[])?;
            println!("{stem}: {}x{}, {} s", pic.width, pic.height, times.join(" "));
        }
        held("most memory held, loading and running");
        Ok(())
    };
    let r = run();
    stop.store(true, Ordering::Relaxed);
    let _ = watch.join();
    r
}
