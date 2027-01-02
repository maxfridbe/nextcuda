//! `nextcuda image ...`: the image commands. `gen --local` runs the engine in this process (inside the image; the
//! server path comes with `image serve`); `check` compares an engine's stages with a reference's dumps.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextcuda_image::{ImageRequest, LoraUse, ModelFiles, Sampler, Schedule};
use nextcuda_models::{config::Config, registry as models};
use serde_json::Value;

const USAGE: &str = "nextcuda image edit \"<instructions>\" --image PICTURE [--image REFERENCE]... [gen's options]
nextcuda image gen \"<prompt>\" [--model ID] [--size WxH | --aspect W:H] [--steps N] [--seed N] [--n N] [--sampler S]
                   [--schedule S] [--lora NAME[:SCALE]]... [--set NAME=VALUE]... [--out FILE|DIR] [--rgba] [--local] [--gpu N]
nextcuda image serve [MODEL] [--port 8086] [--host 127.0.0.1] [--gpu N] [--lora NAME[:SCALE]]... [--set NAME=VALUE]...
                     [--wfe] [--out DIR] [--cors ORIGIN]
nextcuda image start [serve's options] [--slot N]   (in the background; slot N: another server beside the first) | ps | logs [-f] | stop  [--slot N]
nextcuda image ocr PICTURE|PDF... [--one-pass] [--no-columns] [--model ID|FILE.gguf] [--prompt TEXT] [--no-tiles] [--no-figures] [--max N] [--temp T] [--out FILE] [--gpu N] [--dump-views DIR]
nextcuda image check <dump dir> [--model ID|FILE.gguf] [--stages te,dit,steps,vae] [--lora NAME[:SCALE]]... [--tokens N] [--gpu N]
nextcuda image vae-roundtrip PICTURE --vae NAME=FILE.safetensors... [--out DIR] [--gpu N]   (H3 / P-H3-Image: each VAE's encoder through each one's decoder, no denoiser)
nextcuda image deblock PICTURE OUT.png [--strength S] [--gpu N] [--runs N]   (P-H3-Image's deblock filter on a picture: the GPU's, timed, against the host reference)
nextcuda image bench [--models ID,...] [--sizes WxH,...] [--steps N] [--runs N] [--gpu N] [--out DIR] [--note TEXT]
nextcuda image upscale PICTURE [--model real-esrgan|waifu2x | --dir NCNN_DIR] [--variant V] [--scale N] [--noise N] [--tile N] [--out FILE] [--gpu N]
nextcuda image upscale-check PICTURE REFERENCE.png [upscale's options]   (against realesrgan- / waifu2x-ncnn-vulkan's output: PSNR, worst pixel)
nextcuda image upscale-clip IN.mp4 OUT.mp4 [--model flashvsr] [--variant V] [--scale 2] [--start SECONDS] [--frames N] [--seed N] [--set NAME=VALUE]... [--gpu 0,1]
                          (a video super-resolution model over a clip, in this process: the frames streamed, the sound copied)
nextcuda image layers PICTURE --caption TEXT [--model qwen-image-layered-q4km] [--layers N] [--steps N] [--cfg X] [--resolution 640|1024] [--seed N] [--out DIR] [--gpu N]
                          (a picture taken apart into RGBA layers, Qwen-Image-Layered: DIR/layer-<i>.png bottom first and DIR/caption.txt, default DIR ./layers)
nextcuda image inpaint-clip IN.mp4 MASK.mkv OUT.mov [--model propainter] [--size WxH] [--crop X,Y,W,H] [--start SECONDS] [--mask-start SECONDS] [--frames N] [--set NAME=VALUE]... [--gpu N] [--free-cards [--serve-dir DIR]]
                          (a video inpainting model over a clip, in this process: IN scaled to --size, MASK a grey video of that size (non-zero
                           = remove), --crop the region inpainted (the rest of each frame as it was); ProRes 422 HQ out, IN's sound copied)
nextcuda image vectorize PICTURE [--model starvector-1b-im2svg | --dir CHECKPOINT_DIR] [--max-length N] [--beams N] [--greedy] [--top-p P] [--seed S] [--out FILE.svg] [--gpu N]
nextcuda image vectorize PICTURE --check REFERENCE_DIR [--stages pixels,encoder,prefill,logits,greedy] [--dir ...]   (against reference/starvector/ref.py's dumps)
nextcuda image svg-fit PICTURE [--style iconography|pixelart|sketch|painting] [--paths N] [--schedule 4,4,8] [--iters N] [--segments N] [--size N]
                       [--stroke-width W] [--no-udf] [--background RRGGBB] [--seed S] [--out FILE.svg] [--png FILE.png] [--gpu N]
                       (svgrender: the picture fitted with SVG paths - LIVE's layer-wise optimisation on the vector rasterizer)
nextcuda image svg-check REFERENCE_DIR [--only raster,udf,xing,sparse,live] [--gpu N]   (against reference/svgrender/ref.py's dumps)
nextcuda image svg-selftest [--gpu N]   (the rasterizer's kernels against the host's float64 arithmetic: pixels and gradients)
nextcuda image svg-bench [--sizes 240,512] [--paths 64,256] [--gpu N]   (a backward pass's time by canvas and path count)
nextcuda image describe PICTURE [--model ID] [--system TEXT] [--prompt TEXT] [--max-tokens N] [--temp T] [--seed S] [--max-pixels N] [--gpu N]
                        (an image model's own text encoder reading the picture and writing: image.describe's native describer)
nextcuda image cutout PICTURE... [--model isnet-general-use|birefnet|rmbg-3.0] [--out DIR] [--runs N] [--post] [--gpu 0,1]
                     (a background remover in this process: <stem>-cut.png and <stem>-mask.png, clocked, with the most memory the cards held; --post: a hard mask)
nextcuda image depth PICTURE... [--model ID | --file model.safetensors] [--out DIR] [--runs N] [--gpu N]
                     (Depth Anything V2: each picture's depth as a grey PNG and the network's own output, <stem>.<w>x<h>.f32; --runs: clocked)
nextcuda image depth-clip SRC.mp4 DST.mp4 [--width W --height H] [--frames N] [--start S] [--model ID | --file F] [--gpu N]
                     (a clip made a depth control video in this process: what video.control's depth runs on an image server)
nextcuda image engines | selftest [--gpu N]";

/// The image engines this program has (image/<arch>)
pub fn engines() -> Vec<nextcuda_image::ImageKind> {
    vec![nextcuda_image_qwenimage21::kind(), nextcuda_image_qwenimage21::kind_2512(), nextcuda_image_qwenimage21::kind_layered(), nextcuda_image_unlimitedocr::kind(), nextcuda_image_unlimitedocr::svg_kind(), nextcuda_image_paddleocrvl::kind(),
         nextcuda_image_olmocr2::kind(), nextcuda_image_mingimage::kind(), nextcuda_image_upscale::kind(), nextcuda_image_flashvsr::kind(), nextcuda_image_propainter::kind(), nextcuda_image_rembg::kind(), nextcuda_image_rmbg3::kind(),
         nextcuda_image_starvector::kind(), nextcuda_image_mossimage::kind(), nextcuda_image_ph3image::kind(),
         nextcuda_image_zimage::kind(), nextcuda_image_cosmos3::kind(), nextcuda_image_svgrender::kind(), nextcuda_image_depthanything::kind(),
         nextcuda_image_jeveration::kind(), nextcuda_image_janus::kind(), nextcuda_image_nemotronimage::kind()]
}

/// The native describer of an image architecture: its text encoder reads pictures and writes (image.describe with
/// describer "native"); None when it does not
pub fn describer_for(arch: &str) -> Option<nextcuda_image::DescribeLoadFn> {
    match arch {
        nextcuda_image_qwenimage21::ARCH => Some(nextcuda_image_qwenimage21::describe::load),
        nextcuda_image_ph3image::ARCH => Some(nextcuda_image_ph3image::describe::load),
        _ => None,
    }
}

/// `nextcuda image describe`: the native describer in this process (what the image server's /internal_api/images/describe runs)
fn describe_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let input = args.iter().enumerate().find(|(i, a)| !a.starts_with("--") && (*i == 0 || !args[i - 1].starts_with("--"))).map(|(_, a)| a.clone())
        .ok_or(USAGE)?;
    nextcuda_core::use_kind("image");
    let (m, files) = model(cfg, Some(opt(args, "--model").unwrap_or("qwen-image-2.1-turbo-q8")))?;
    let arch = m["arch"].as_str().unwrap_or("");
    let load = describer_for(arch).ok_or_else(|| format!("{}: its text encoder ({arch}) does not read pictures", m["id"].as_str().unwrap_or("?")))?;
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let d = load(&files, &gs, &mut log).map_err(|e| e.0)?;
    let pic = nextcuda_image::Picture::decode(&std::fs::read(&input).map_err(|e| format!("{input}: {e}"))?)?.rgb();
    let max_px: u64 = opt(args, "--max-pixels").and_then(|v| v.parse().ok()).unwrap_or(1_048_576);
    let px = pic.width as u64 * pic.height as u64;
    let pic = if px > max_px {
        let k = (max_px as f64 / px as f64).sqrt();
        pic.resize_lanczos(((pic.width as f64 * k) as u32).max(1), ((pic.height as f64 * k) as u32).max(1))
    } else {
        pic
    };
    let req = nextcuda_image::DescribeRequest {
        picture: pic,
        system: opt(args, "--system").unwrap_or("You write prompts for a text-to-image model. Describe only what is visible. Answer in this shape and nothing else:\nPROMPT: <the prompt>").to_string(),
        user: opt(args, "--prompt").unwrap_or("Write the prompt for this picture.").to_string(),
        max_tokens: opt(args, "--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(220),
        temperature: opt(args, "--temp").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        seed: opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(0),
    };
    let out = d.describe(&req, &mut |_| Ok(())).map_err(|e| e.0)?;
    eprintln!("{}: {} prompt rows read in {:.2} s ({:.0}/s, the vision tower included; seen {}x{}), {} tokens written in {:.2} s ({:.1}/s), finish {}; \
               loaded in {:.1} s, {} MiB held on {}", d.encoder(), out.prompt_tokens, out.read_seconds, out.prompt_tokens as f64 / out.read_seconds.max(1e-9),
              out.seen.0, out.seen.1, out.generated, out.generate_seconds, out.generated as f64 / out.generate_seconds.max(1e-9), out.finish, d.load_seconds(),
              out.held_mb, gs[0].name);
    println!("{}", out.text);
    Ok(())
}

/// `--gpu 0` or `--gpu 0,1` (an engine that splits over two cards takes the second too: olmOCR 2's vision tower)
pub(crate) fn gpus(args: &[String]) -> Result<Vec<std::sync::Arc<nextcuda_core::Gpu>>, String> {
    let list = opt(args, "--gpu").unwrap_or("0");
    let mut v = Vec::new();
    for i in list.split(',').filter(|x| !x.trim().is_empty()) {
        let i: usize = i.trim().parse().map_err(|_| format!("--gpu {list}: card numbers, comma separated"))?;
        v.push(nextcuda_core::Gpu::open(i).map_err(|e| e.0)?);
    }
    if v.is_empty() {
        v.push(nextcuda_core::Gpu::open(0).map_err(|e| e.0)?);
    }
    Ok(v)
}

pub(crate) fn opt<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// The registered image model `id`, or the first one: (entry, files by role). A GGUF file named instead of an id is
/// read as it is: its architecture, and an OCR decoder's projector (mmproj-*.gguf) found beside it
pub(crate) fn model(cfg: &Config, id: Option<&str>) -> Result<(Value, ModelFiles), String> {
    if let Some(p) = id.map(Path::new).filter(|p| p.is_file()) {
        let g = nextcuda_gguf::Gguf::open(p).map_err(|e| e.0)?;
        let mut files = ModelFiles::new();
        files.insert("model".into(), p.to_path_buf());
        if let Some(mm) = std::fs::read_dir(p.parent().unwrap_or(Path::new("."))).map_err(|e| e.to_string())?.flatten().map(|e| e.path())
            .find(|q| q != p && q.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("mmproj") && n.ends_with(".gguf"))) {
            files.insert("mmproj".into(), mm);
        }
        // a tokenizer.json beside it (PaddleOCR-VL reads the original one)
        let tj = p.with_file_name("tokenizer.json");
        if tj.is_file() {
            files.insert("tokenizer".into(), tj);
        }
        let m = serde_json::json!({"id": p.file_stem().and_then(|s| s.to_str()).unwrap_or("model"), "arch": g.architecture(), "kind": "image"});
        return Ok((m, files));
    }
    let all = models::all(cfg)?;
    let m = match id {
        Some(id) => all.into_iter().find(|m| m["id"] == id).ok_or_else(|| format!("no model {id} (nextcuda models search --kind image)"))?,
        None => all.into_iter().find(|m| models::kind_of(m) == "image").ok_or("no image model (nextcuda models pull qwen-image-2.1-q8)")?,
    };
    if models::kind_of(&m) != "image" {
        return Err(format!("{} is a {} model, not an image one", m["id"].as_str().unwrap_or("?"), models::kind_of(&m)));
    }
    // not while its files move to another drive (nextcuda models move)
    crate::drives::not_moving(cfg, m["id"].as_str().unwrap_or(""))?;
    let files: ModelFiles = m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect();
    Ok((m, files))
}

/// The load options: every `--lora` and the settings of the model's registry entry and of those LoRAs' entries (a
/// few-step LoRA brings its sigma preset), then `--set NAME=VALUE`s
fn options(cfg: &Config, m: &Value, args: &[String]) -> Result<nextcuda_image::LoadOptions, String> {
    let merge_loras = loras(cfg, args)?;
    let all = models::all(cfg)?;
    // nextcuda's own settings (NC_*: the sd-cli binary ...) from nextcuda.conf and the environment; the model's `env`,
    // `--set` and `--opt-` win over them
    let mut settings: std::collections::BTreeMap<String, String> = cfg.with_prefix("NC_").into_iter().collect();
    let mut take = |e: &Value| {
        for (k, v) in e["env"].as_object().into_iter().flatten() {
            if let Some(v) = v.as_str() {
                settings.insert(k.clone(), v.to_string());
            }
        }
    };
    take(m);
    for l in &merge_loras {
        if let Some(e) = all.iter().find(|e| e["id"] == l.name.as_str()) {
            take(e);
        }
    }
    for (i, a) in args.iter().enumerate() {
        if a == "--set" {
            let (k, v) = args.get(i + 1).and_then(|x| x.split_once('=')).ok_or("--set NAME=VALUE")?;
            settings.insert(k.to_string(), v.to_string());
        }
    }
    // the --opt-NAMEs the engine takes at load, by the variables they name (an unknown one: its options listed)
    let arch = m["arch"].as_str().unwrap_or("");
    let ks = engines();
    let k = nextcuda_image::kind_for(&ks, arch)?;
    for (var, v) in super::opt_env(k.options, nextcuda_core::At::Load, k.name)? {
        settings.insert(var, v);
    }
    // the silo variant's settings (every GPU of the process matching it): below all of the above (CONTRIBUTING rule 5)
    for line in nextcuda_core::variant_settings_into(k.archs, &[], k.options, &mut settings).map_err(|e| e.0)? {
        eprintln!("{line}");
    }
    Ok(nextcuda_image::LoadOptions { merge_loras, settings })
}

/// Every `--lora NAME[:SCALE]`: a registered LoRA's id or a file
fn loras(cfg: &Config, args: &[String]) -> Result<Vec<LoraUse>, String> {
    let all = models::all(cfg)?;
    let find = |n: &str| -> Option<PathBuf> {
        all.iter()
            .find(|m| m["id"] == n && models::kind_of(m) == "lora")
            .and_then(|m| m["file"].as_str().map(PathBuf::from))
            .or_else(|| Path::new(n).is_file().then(|| PathBuf::from(n)))
    };
    args.iter().enumerate().filter(|(_, a)| *a == "--lora").map(|(i, _)| {
        let v = args.get(i + 1).ok_or("--lora NAME[:SCALE]")?;
        LoraUse::parse(v, &find)
    }).collect()
}

pub(crate) fn load(cfg: &Config, args: &[String]) -> Result<(Value, Box<dyn nextcuda_image::ImageEngine>), String> {
    nextcuda_core::use_kind("image");
    let (m, files) = model(cfg, opt(args, "--model"))?;
    let arch = m["arch"].as_str().unwrap_or("");
    let ks = engines();
    let k = nextcuda_image::kind_for(&ks, arch)?;
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let o = options(cfg, &m, args)?;
    let e = (k.load)(&files, &gs, &o, &mut log).map_err(|e| e.0)?;
    Ok((m, e))
}

/// `--size WxH`, or `--aspect W:H` at about the default's area (sides multiples of 16)
fn size(args: &[String], d: (u32, u32)) -> Result<(u32, u32), String> {
    if let Some(s) = opt(args, "--size") {
        let (w, h) = s.split_once('x').ok_or("--size WxH")?;
        return Ok((w.parse().map_err(|_| "--size WxH")?, h.parse().map_err(|_| "--size WxH")?));
    }
    if let Some(a) = opt(args, "--aspect") {
        let (w, h) = a.split_once(':').ok_or("--aspect W:H")?;
        let (w, h): (f64, f64) = (w.parse().map_err(|_| "--aspect W:H")?, h.parse().map_err(|_| "--aspect W:H")?);
        let area = d.0 as f64 * d.1 as f64;
        let hh = (area * h / w).sqrt();
        let r = |x: f64| ((x / 16.0).round() as u32 * 16).max(16);
        return Ok((r(hh * w / h), r(hh)));
    }
    Ok(d)
}

fn gen(cfg: &Config, args: &[String]) -> Result<(), String> {
    gen_or_edit(cfg, args, false)
}

/// `nextcuda image ocr PICTURE...`: the pages read here (an OCR model), the text streamed to stdout (and --out)
fn ocr(cfg: &Config, args: &[String]) -> Result<(), String> {
    let mut pages: Vec<nextcuda_image::Picture> = Vec::new();
    for p in args.iter().take_while(|a| !a.starts_with("--")) {
        let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
        if nextcuda_image::Picture::is_pdf(&b) {
            // a PDF: its pages at 150 dpi
            pages.extend(nextcuda_image::Picture::from_pdf(&b, 150.0, 64).map_err(|e| format!("{p}: {e}"))?.0);
        } else {
            pages.push(nextcuda_image::Picture::decode(&b).map_err(|e| format!("{p}: {e}"))?);
        }
    }
    if pages.is_empty() {
        return Err(USAGE.into());
    }
    // the views as the model sees them, written as float32 planes (a check of the preprocessing) - no model needed
    if let Some(dir) = opt(args, "--dump-views") {
        let seen = nextcuda_image_unlimitedocr::prep::see(&pages, !args.iter().any(|a| a == "--no-tiles"));
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let put = |name: String, v: &[f32]| std::fs::write(Path::new(dir).join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        for (i, t) in seen.tiles.iter().enumerate() {
            put(format!("tile-{i}.f32"), &t.planes).map_err(|e| e.to_string())?;
        }
        for (i, g) in seen.globals.iter().enumerate() {
            put(format!("global-{i}.f32"), &g.planes).map_err(|e| e.to_string())?;
        }
        println!("grid {}x{}: {} tiles, {} global views", seen.grid.0, seen.grid.1, seen.tiles.len(), seen.globals.len());
        return Ok(());
    }
    let (_, e) = load(cfg, args)?;
    if !e.reads() {
        return Err(format!("{} makes pictures; an OCR model reads them (--model)", e.arch()));
    }
    let req = nextcuda_image::OcrRequest {
        pages,
        prompt: opt(args, "--prompt").unwrap_or("").to_string(),
        tiles: Some(!args.iter().any(|a| a == "--no-tiles")),
        figures: Some(!args.iter().any(|a| a == "--no-figures")),
        each_page: Some(!args.iter().any(|a| a == "--one-pass")),
        columns: Some(!args.iter().any(|a| a == "--no-columns")),
        max_tokens: opt(args, "--max").and_then(|v| v.parse().ok()).unwrap_or(0),
        temperature: opt(args, "--temp").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        ngram: opt(args, "--ngram").and_then(|v| v.parse().ok()),
        ..Default::default()
    };
    use std::io::Write;
    let mut streamed = String::new();
    let out = e.ocr(&req, &mut |t| {
        streamed.push_str(t);
        print!("{t}");
        let _ = std::io::stdout().flush();
    }).map_err(|e| e.0)?;
    println!();
    // the pictures inside the page are read after it: the whole reading again, with them in
    if out.text != streamed {
        println!("--- with the text inside its pictures ---\n{}", out.text);
    }
    eprintln!("[{} prompt tokens in {:.2} s ({:.0} tok/s); {} written in {:.2} s ({:.1} tok/s)]", out.prompt_tokens, out.prompt_seconds,
              out.prompt_tokens as f64 / out.prompt_seconds.max(1e-9), out.tokens, out.seconds, out.tokens as f64 / out.seconds.max(1e-9));
    if let Some(f) = opt(args, "--out") {
        std::fs::write(f, &out.text).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(())
}

/// `nextcuda image edit "<instructions>" --image P [--image R]...`: the first picture changed as described, the others
/// as references ("put the hat from picture 2 on the fox")
fn edit(cfg: &Config, args: &[String]) -> Result<(), String> {
    gen_or_edit(cfg, args, true)
}

fn gen_or_edit(cfg: &Config, args: &[String], editing: bool) -> Result<(), String> {
    let prompt = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    let pics: Vec<nextcuda_image::Picture> = args.iter().enumerate().filter(|(_, a)| *a == "--image")
        .map(|(i, _)| args.get(i + 1).ok_or("--image PICTURE".to_string()).and_then(|p| nextcuda_image::Picture::read_png(Path::new(p))))
        .collect::<Result<_, _>>()?;
    if editing && pics.is_empty() {
        return Err("image edit: --image PICTURE (a PNG)".into());
    }
    // the server path comes with `image serve`; until then every generation runs here
    let (m, e) = load(cfg, args)?;
    let d = e.defaults();
    // an edit's size: its picture's aspect unless one is given
    let given = opt(args, "--size").is_some() || opt(args, "--aspect").is_some();
    let (width, height) = size(args, (d.width, d.height))?;
    let seed: u64 = opt(args, "--seed").map(|s| s.parse().map_err(|_| "--seed N")).transpose()?.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_nanos() as u64 % 100_000).unwrap_or(0)
    });
    let req = ImageRequest {
        prompt: prompt.clone(),
        width: (!editing || given).then_some(width),
        height: (!editing || given).then_some(height),
        steps: opt(args, "--steps").map(|s| s.parse().map_err(|_| "--steps N")).transpose()?,
        seed,
        n: opt(args, "--n").map(|s| s.parse().map_err(|_| "--n N")).transpose()?.unwrap_or(1),
        sampler: opt(args, "--sampler").map(|s| Sampler::parse(s).ok_or(format!("--sampler: {s}?"))).transpose()?,
        schedule: opt(args, "--schedule").map(|s| Schedule::parse(s).ok_or(format!("--schedule: {s}?"))).transpose()?,
        rgba: args.iter().any(|a| a == "--rgba"),
        negative: opt(args, "--negative").map(str::to_string),
        cfg: opt(args, "--cfg").map(|s| s.parse().map_err(|_| "--cfg X")).transpose()?,
        edit: editing.then(|| nextcuda_image::Edit { image: pics[0].clone(), refs: pics[1..].to_vec(), mask: None, strength: 1.0, condition: true }),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let mut last = 0f64;
    let pics = e.generate(&req, &mut |s| {
        if s.at > 0 {
            let per = (s.seconds - last).max(0.0);
            last = s.seconds;
            eprint!("\rpicture {}  step {}/{}  {:.2} s/step  {:.0} s   ", s.picture + 1, s.at, s.of, per, s.seconds);
        } else {
            last = s.seconds;
            eprintln!("prompt encoded in {:.1} s", s.seconds);
        }
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!();
    let id = m["id"].as_str().unwrap_or("image");
    let out = opt(args, "--out").map(PathBuf::from);
    let mut saved = Vec::new();
    for (i, p) in pics.iter().enumerate() {
        let name = format!("{id}-{seed}-{}.png", i + 1);
        let path = match &out {
            Some(o) if o.is_dir() => o.join(name),
            Some(o) if pics.len() == 1 => o.clone(),
            Some(o) => o.with_file_name(format!("{}-{}.png", o.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), i + 1)),
            None => PathBuf::from(name),
        };
        let lora_list: Vec<String> = loras(cfg, args)?.iter().map(|l| format!("{}:{}", l.name, l.scale)).collect();
        let meta = [("prompt", prompt.clone()), ("model", id.to_string()), ("seed", (seed + i as u64).to_string()),
                    ("size", format!("{}x{}", p.width, p.height)), ("steps", req.steps.unwrap_or(d.steps).to_string()),
                    ("edit", if editing { format!("{} picture(s)", pics.len()) } else { String::new() }),
                    ("loras", lora_list.join(","))];
        p.write_png(&path, &meta)?;
        saved.push(path.display().to_string());
    }
    let (pw, ph) = pics_size(&saved);
    println!("saved {}  ({pw}x{ph}, {:.1} s, settings in the PNG)", saved.join(", "), t0.elapsed().as_secs_f64());
    Ok(())
}

/// The first saved picture's size
fn pics_size(saved: &[String]) -> (u32, u32) {
    saved.first().and_then(|p| nextcuda_image::Picture::read_png(Path::new(p)).ok()).map_or((0, 0), |p| (p.width, p.height))
}

/// An ncnn bundle's files by role, as the upscalers' cards name them: a Real-ESRGAN `models/` directory
/// (`realesrgan-x4plus.param` ...) or waifu2x's directory of `models-*/` (`models-cunet/noise1_scale2.0x_model.param` ...)
fn ncnn_files(dir: &Path) -> Result<ModelFiles, String> {
    let mut files = ModelFiles::new();
    let mut add = |sub: Option<&str>, d: &Path| -> Result<(), String> {
        for e in std::fs::read_dir(d).map_err(|e| format!("{}: {e}", d.display()))?.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".param") || name.ends_with(".bin") {
                files.insert(sub.map(|s| format!("{s}/{name}")).unwrap_or(name), p);
            }
        }
        Ok(())
    };
    add(None, dir)?;
    for e in std::fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if e.path().is_dir() && (n.starts_with("models-") || n == "models") {
            if n == "models" {
                add(None, &e.path())?;
            } else {
                add(Some(&n), &e.path())?;
            }
        }
    }
    if files.is_empty() {
        return Err(format!("{}: no .param / .bin files (a realesrgan models/ directory, or waifu2x's with models-*/)", dir.display()));
    }
    Ok(files)
}

/// `image upscale-clip`: a clip through a video super-resolution model in this process (ffmpeg decodes and encodes)
fn upscale_clip_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    let pos: Vec<&String> = {
        let mut v = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if a.starts_with("--") {
                it.next();
            } else {
                v.push(a);
            }
        }
        v
    };
    let (input, output) = (pos.first().ok_or(USAGE)?, pos.get(1).ok_or(USAGE)?);
    nextcuda_core::use_kind("image");
    let (m, files) = model(cfg, Some(opt(args, "--model").unwrap_or("flashvsr")))?;
    let arch = m["arch"].as_str().unwrap_or("");
    let kinds = engines();
    let kind = nextcuda_image::kind_for(&kinds, arch)?;
    let gs = gpus(args)?;
    let mut lo = nextcuda_image::LoadOptions::default();
    let mut extra = nextcuda_image::Given::new();
    for (k, v) in args.iter().zip(args.iter().skip(1)).filter(|(k, _)| *k == "--set").map(|(_, v)| v) .filter_map(|v| v.split_once('=')) {
        if k.starts_with("NC_") {
            lo.settings.insert(k.to_string(), v.to_string());
        } else {
            extra.insert(k.to_string(), v.to_string());
        }
    }
    let mut log = |s: String| eprintln!("{s}");
    let e = (kind.load)(&files, &gs, &lo, &mut log).map_err(|e| e.0)?;
    if !e.upscales_clips() {
        return Err(format!("{} does not upscale clips", m["id"]));
    }
    let probe = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate", "-of", "csv=p=0"])
        .arg(input).output().map_err(|e| format!("ffprobe: {e}"))?;
    let line = String::from_utf8_lossy(&probe.stdout).trim().to_string();
    let f: Vec<&str> = line.split(',').collect();
    let (w, h): (usize, usize) = (f.first().and_then(|v| v.parse().ok()).ok_or(format!("{input}: {line}"))?, f.get(1).and_then(|v| v.parse().ok()).ok_or(format!("{input}: {line}"))?);
    let fps = f.get(2).unwrap_or(&"24/1").to_string();
    let mut dec = Command::new("ffmpeg");
    dec.args(["-v", "error"]);
    if let Some(s) = opt(args, "--start") {
        dec.args(["-ss", s]);
    }
    dec.arg("-i").arg(input);
    let limit: Option<u32> = opt(args, "--frames").and_then(|v| v.parse().ok());
    if let Some(n) = limit {
        dec.args(["-frames:v", &n.to_string()]);
    }
    let mut dec = dec.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| format!("ffmpeg: {e}"))?;
    let mut stdout = dec.stdout.take().ok_or("ffmpeg's output")?;
    // ffmpeg's frames read on a thread of their own, a few ahead (the engine's thread drives the cards)
    let (ftx, frx) = std::sync::mpsc::sync_channel::<Vec<u8>>(16);
    let reader = std::thread::spawn(move || {
        let mut buf = vec![0u8; w * h * 3];
        while stdout.read_exact(&mut buf).is_ok() {
            if ftx.send(buf.clone()).is_err() {
                break;
            }
        }
    });
    let mut enc: Option<std::process::Child> = None;
    let mut writer: Option<(std::sync::mpsc::SyncSender<Vec<u8>>, std::thread::JoinHandle<bool>)> = None;
    let mut n = 0u32;
    let t0 = std::time::Instant::now();
    let req = nextcuda_image::ClipUpscaleRequest { width: w as u32, height: h as u32, frames: limit, variant: opt(args, "--variant").map(str::to_string),
                                                   scale: opt(args, "--scale").and_then(|v| v.parse().ok()), seed: opt(args, "--seed").and_then(|v| v.parse().ok()), extra };
    let info = e.upscale_clip(&req, &mut || Ok(frx.recv().ok()), &mut |pic| {
        if enc.is_none() {
            let mut child = Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{}x{}", pic.width, pic.height), "-r", &fps, "-i", "-"])
                .args(["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]).arg(output.as_str())
                .stdin(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| nextcuda_core::Error(format!("ffmpeg: {e}")))?;
            // the encoder fed from a thread of its own: a full pipe does not hold the cards up
            let mut stdin = child.stdin.take().ok_or_else(|| nextcuda_core::Error("ffmpeg's input".into()))?;
            let (wtx, wrx) = std::sync::mpsc::sync_channel::<Vec<u8>>(16);
            writer = Some((wtx, std::thread::spawn(move || wrx.iter().all(|f| stdin.write_all(&f).is_ok()))));
            enc = Some(child);
        }
        writer.as_ref().ok_or_else(|| nextcuda_core::Error("the encoder".into()))?.0.send(pic.data)
            .map_err(|_| nextcuda_core::Error("the encoder stopped".into()))?;
        n += 1;
        Ok(())
    }, &mut |st| {
        let s = t0.elapsed().as_secs_f64();
        eprintln!("{} frames in {s:.1} s ({:.3} s a frame)", st.at, s / st.at.max(1) as f64);
        Ok(())
    }).map_err(|e| e.0)?;
    let _ = dec.kill();
    drop(frx);
    let _ = reader.join();
    if let Some((tx, h)) = writer {
        drop(tx);
        let _ = h.join();
    }
    if let Some(mut c) = enc {
        let _ = c.wait();
    }
    let s = t0.elapsed().as_secs_f64();
    eprintln!("{} {}x: {n} frames {w}x{h} in {s:.1} s ({:.3} s a frame) -> {output}", info.variant, info.scale, s / n.max(1) as f64);
    Ok(())
}

/// `image inpaint-clip`: a video inpainting model over a clip in this process. The source scaled to --size (ffmpeg's
/// default bicubic) and the mask video (the same size, frame for frame from the start) read on threads of their own;
/// the --crop region of each frame and its mask go to the engine and its frames are pasted back into the scaled
/// frames (outside the dilated mask the engine gives the crop's own pixels back, so the rest of each frame is the
/// `image layers`: a picture taken apart into RGBA layers by a model that decomposes (Qwen-Image-Layered), in this process:
/// DIR/layer-<i>.png (RGBA, bottom first) and DIR/caption.txt; the denoising step on stderr
fn layers_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    // the picture comes first
    let input = args.first().filter(|a| !a.starts_with("--")).ok_or(USAGE)?;
    let num = |k: &str| -> Result<Option<f64>, String> { opt(args, k).map(|v| v.parse::<f64>().map_err(|_| format!("{k} {v}: a number"))).transpose() };
    let layers = num("--layers")?.unwrap_or(4.0);
    if layers.fract() != 0.0 || !(2.0..=10.0).contains(&layers) {
        return Err(format!("--layers {layers}: a whole number from 2 to 10"));
    }
    let caption = opt(args, "--caption").filter(|c| !c.trim().is_empty()).ok_or("--caption: what the picture shows (the server writes one; here it is given)")?;
    nextcuda_core::use_kind("image");
    let (m, files) = model(cfg, Some(opt(args, "--model").unwrap_or("qwen-image-layered-q4km")))?;
    let arch = m["arch"].as_str().unwrap_or("").to_string();
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let kinds = engines();
    let k = nextcuda_image::kind_for(&kinds, &arch)?;
    let e = (k.load)(&files, &gs, &Default::default(), &mut log).map_err(|e| e.0)?;
    if !e.decomposes() {
        return Err(format!("{} does not decompose pictures into layers (qwen-image-layered-q4km does)", m["id"].as_str().unwrap_or(&arch)));
    }
    let pic = nextcuda_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    let req = nextcuda_image::LayersRequest {
        picture: pic,
        caption: Some(caption.to_string()),
        negative: opt(args, "--negative").map(str::to_string),
        layers: layers as u32,
        steps: num("--steps")?.map(|s| s as u32),
        cfg: num("--cfg")?.map(|c| c as f32),
        resolution: num("--resolution")?.map(|r| r as u32),
        seed: num("--seed")?.unwrap_or(0.0) as u64,
        cfg_normalize: None,
        extra: Default::default(),
    };
    let t0 = std::time::Instant::now();
    let out = e.decompose(&req, &mut |st| {
        eprintln!("step {} of {}  {:.1} s", st.at, st.of, st.seconds);
        Ok(())
    }).map_err(|e| e.0)?;
    let dir = PathBuf::from(opt(args, "--out").unwrap_or("layers"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (i, layer) in out.layers.iter().enumerate() {
        layer.write_png(&dir.join(format!("layer-{i}.png")), &[("model", arch.clone()), ("layer", i.to_string()), ("prompt", out.caption.clone())])?;
    }
    std::fs::write(dir.join("caption.txt"), format!("{}\n", out.caption)).map_err(|e| format!("{}: {e}", dir.display()))?;
    eprintln!("{} layers at {}x{} in {:.1} s on {}: saved in {}", out.layers.len(), out.width, out.height, t0.elapsed().as_secs_f64(), gs[0].name, dir.display());
    Ok(())
}

/// scaled source exactly). Out: ProRes 422 HQ at the source's rate, as many frames as went in, the sound copied.
fn inpaint_clip_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    let pos: Vec<&String> = {
        let mut v = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if a.starts_with("--") {
                it.next();
            } else {
                v.push(a);
            }
        }
        v
    };
    let (input, mask, output) = (pos.first().ok_or(USAGE)?, pos.get(1).ok_or(USAGE)?, pos.get(2).ok_or(USAGE)?);
    nextcuda_core::use_kind("image");
    let (m, files) = model(cfg, Some(opt(args, "--model").unwrap_or("propainter")))?;
    let kinds = engines();
    let kind = nextcuda_image::kind_for(&kinds, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let mut lo = nextcuda_image::LoadOptions::default();
    let mut extra = nextcuda_image::Given::new();
    for (k, v) in args.iter().zip(args.iter().skip(1)).filter(|(k, _)| *k == "--set").filter_map(|(_, v)| v.split_once('=')) {
        if k.starts_with("NC_") {
            lo.settings.insert(k.to_string(), v.to_string());
        } else {
            extra.insert(k.to_string(), v.to_string());
        }
    }
    // --free-cards: the front door's idle models off this run's cards first (system.unloadIdle; refused while a job is
    // open on the box)
    if args.iter().any(|a| a == "--free-cards") {
        for g in &gs {
            let r = unload_idle(cfg, Some(g.index as u64), opt(args, "--serve-dir")).map_err(|e| format!("--free-cards: {e}"))?;
            eprintln!("--free-cards: card {}: unloaded {}", g.index, r["unloaded"]);
        }
    }
    let mut log = |s: String| eprintln!("{s}");
    let e = (kind.load)(&files, &gs, &lo, &mut log).map_err(|e| e.0)?;
    if !e.inpaints_clips() {
        return Err(format!("{} does not inpaint clips", m["id"]));
    }
    let probe = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate", "-of", "csv=p=0"])
        .arg(input.as_str()).output().map_err(|e| format!("ffprobe: {e}"))?;
    let line = String::from_utf8_lossy(&probe.stdout).trim().to_string();
    let f: Vec<&str> = line.split(',').collect();
    let num = |i: usize| -> Result<usize, String> { f.get(i).and_then(|v| v.parse().ok()).ok_or(format!("{input}: {line}")) };
    let (sw, sh) = (num(0)?, num(1)?);
    let fps = f.get(2).unwrap_or(&"24/1").to_string();
    let (w, h) = match opt(args, "--size") {
        Some(s) => {
            let (a, b) = s.split_once('x').ok_or("--size WxH")?;
            (a.parse::<usize>().map_err(|_| "--size WxH")?, b.parse::<usize>().map_err(|_| "--size WxH")?)
        }
        None => (sw, sh),
    };
    let (cx, cy, cw, ch) = match opt(args, "--crop") {
        Some(s) => {
            let v: Vec<usize> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if v.len() != 4 || v[0] + v[2] > w || v[1] + v[3] > h {
                return Err(format!("--crop X,Y,W,H inside {w} x {h}"));
            }
            (v[0], v[1], v[2], v[3])
        }
        None => (0, 0, w, h),
    };
    let start = opt(args, "--start");
    let limit: Option<u32> = opt(args, "--frames").and_then(|v| v.parse().ok());
    // the mask video's own start (--mask-start; default --start: a mask video aligned with the source from 0)
    let mask_start = opt(args, "--mask-start").or(start);
    let spawn_reader = |file: &str, pix: &str, scale: Option<(usize, usize)>, bytes: usize, start: Option<&str>| -> Result<(std::process::Child, std::sync::mpsc::Receiver<Vec<u8>>), String> {
        let mut c = Command::new("ffmpeg");
        c.args(["-v", "error"]);
        if let Some(s) = start.filter(|s| s.trim() != "0") {
            c.args(["-ss", s]);
        }
        c.arg("-i").arg(file);
        if let Some(n) = limit {
            c.args(["-frames:v", &n.to_string()]);
        }
        if let Some((sw, sh)) = scale {
            c.args(["-vf", &format!("scale={sw}:{sh}")]);
        }
        let mut child = c.args(["-fps_mode", "passthrough", "-an", "-f", "rawvideo", "-pix_fmt", pix, "-"]).stdout(Stdio::piped()).stderr(Stdio::null())
            .spawn().map_err(|e| format!("ffmpeg: {e}"))?;
        let mut out = child.stdout.take().ok_or("ffmpeg's output")?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(32);
        std::thread::spawn(move || {
            let mut buf = vec![0u8; bytes];
            while out.read_exact(&mut buf).is_ok() {
                if tx.send(buf.clone()).is_err() {
                    break;
                }
            }
        });
        Ok((child, rx))
    };
    let (mut dv, vrx) = spawn_reader(input, "rgb24", Some((w, h)), w * h * 3, start)?;
    let (mut dm, mrx) = spawn_reader(mask, "gray", None, w * h, mask_start)?;
    // the full frames in flight, for pasting the engine's crops back in order
    let (ftx, frx) = std::sync::mpsc::channel::<Vec<u8>>();
    let mut enc = Command::new("ffmpeg");
    enc.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &fps, "-i", "-"]);
    if let Some(s) = start {
        enc.args(["-ss", s]);
    }
    enc.arg("-i").arg(input.as_str()).args(["-map", "0:v", "-map", "1:a?", "-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0",
                                            "-c:a", "copy", "-shortest"]).arg(output.as_str());
    let mut enc = enc.stdin(Stdio::piped()).stderr(Stdio::inherit()).spawn().map_err(|e| format!("ffmpeg: {e}"))?;
    let mut stdin = enc.stdin.take().ok_or("ffmpeg's input")?;
    let (wtx, wrx) = std::sync::mpsc::sync_channel::<Vec<u8>>(16);
    let writer = std::thread::spawn(move || wrx.iter().all(|f| stdin.write_all(&f).is_ok()));
    let crop = move |full: &[u8], c: usize| -> Vec<u8> {
        let mut o = Vec::with_capacity(cw * ch * c);
        for y in cy..cy + ch {
            o.extend_from_slice(&full[(y * w + cx) * c..(y * w + cx + cw) * c]);
        }
        o
    };
    let t0 = std::time::Instant::now();
    let mut n = 0u32;
    let req = nextcuda_image::ClipInpaintRequest { width: cw as u32, height: ch as u32, frames: limit, extra };
    let info = e.inpaint_clip(&req, &mut || {
        let Ok(v) = vrx.recv() else { return Ok(None) };
        let mk = mrx.recv().map_err(|_| nextcuda_core::Error("the mask video ended before the video".into()))?;
        let pair = (crop(&v, 3), crop(&mk, 1));
        ftx.send(v).map_err(|_| nextcuda_core::Error("frames in flight".into()))?;
        Ok(Some(pair))
    }, &mut |pic| {
        let mut full = frx.recv().map_err(|_| nextcuda_core::Error("a made frame with no frame in flight".into()))?;
        for (r, y) in (cy..cy + ch).enumerate() {
            full[(y * w + cx) * 3..(y * w + cx + cw) * 3].copy_from_slice(&pic.data[r * cw * 3..(r + 1) * cw * 3]);
        }
        wtx.send(full).map_err(|_| nextcuda_core::Error("the encoder stopped".into()))?;
        n += 1;
        Ok(())
    }, &mut |st| {
        if st.at % 50 == 0 {
            let s = t0.elapsed().as_secs_f64();
            eprintln!("{} frames in {s:.1} s ({:.3} s a frame)", st.at, s / st.at.max(1) as f64);
        }
        Ok(())
    }).map_err(|e| e.0)?;
    let _ = dv.kill();
    let _ = dm.kill();
    drop(wtx);
    let ok = writer.join().unwrap_or(false);
    let st = enc.wait().map_err(|e| format!("ffmpeg: {e}"))?;
    if !ok || !st.success() {
        return Err(format!("the encoder failed writing {output}"));
    }
    let s = t0.elapsed().as_secs_f64();
    eprintln!("propainter: {n} frames ({} made), crop {cw}x{ch} at {cx},{cy} of {w}x{h}, in {s:.1} s ({:.3} s a frame) -> {output}", info.frames, s / n.max(1) as f64);
    Ok(())
}

/// `image upscale` and `image upscale-check`: the engine in this process
fn upscale_cmd(cfg: &Config, args: &[String], check: bool) -> Result<(), String> {
    let pos: Vec<&String> = {
        let mut v = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if a.starts_with("--") {
                it.next();
            } else {
                v.push(a);
            }
        }
        v
    };
    let input = pos.first().ok_or(USAGE)?;
    nextcuda_core::use_kind("image");
    let files = match opt(args, "--dir") {
        Some(d) => ncnn_files(Path::new(d))?,
        None => model(cfg, Some(opt(args, "--model").unwrap_or("real-esrgan")))?.1,
    };
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let t0 = std::time::Instant::now();
    let e = nextcuda_image_upscale::Upscaler::load(&files, &gs, &mut log).map_err(|e| e.0)?;
    eprintln!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let pic = nextcuda_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    let req = nextcuda_image::UpscaleRequest {
        picture: pic,
        variant: opt(args, "--variant").map(str::to_string),
        scale: opt(args, "--scale").and_then(|v| v.parse().ok()),
        noise: opt(args, "--noise").and_then(|v| v.parse().ok()),
        tile: opt(args, "--tile").and_then(|v| v.parse().ok()),
    };
    use nextcuda_image::ImageEngine;
    let runs: usize = opt(args, "--runs").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let mut out = None;
    for r in 0..runs {
        let (p, info) = e.upscale(&req, &mut |_| Ok(())).map_err(|e| e.0)?;
        // (memory: nvidia-smi's per-process figure; the card's free memory moves with every other program on it)
        eprintln!("run {}: {} {}x{} -> {}x{} ({}x{}, {} tiles of {}) in {:.3} s on {}",
                  r + 1, info.variant, req.picture.width, req.picture.height, p.width, p.height, info.scale,
                  info.noise.map(|n| format!(" denoise {n}")).unwrap_or_default(), info.tiles, info.tile, info.seconds, gs[0].name);
        out = Some(p);
    }
    let p = out.unwrap();
    if let Some(o) = opt(args, "--out") {
        p.write_png(Path::new(o), &[]).map_err(|e| format!("{o}: {e}"))?;
        eprintln!("saved {o}");
    }
    if check {
        let r = pos.get(1).ok_or("upscale-check PICTURE REFERENCE.png")?;
        let want = nextcuda_image::Picture::decode(&std::fs::read(r).map_err(|e| format!("{r}: {e}"))?)?;
        if (want.width, want.height) != (p.width, p.height) {
            return Err(format!("the reference is {}x{}, ours {}x{}", want.width, want.height, p.width, p.height));
        }
        let c = p.channels.min(want.channels) as usize;
        let (pc, wc) = (p.channels as usize, want.channels as usize);
        let (mut se, mut worst, mut same, mut near) = (0f64, 0i32, 0usize, 0usize);
        let n = (p.width * p.height) as usize;
        for i in 0..n {
            for ch in 0..c {
                let d = p.data[i * pc + ch] as i32 - want.data[i * wc + ch] as i32;
                se += (d * d) as f64;
                worst = worst.max(d.abs());
                same += (d == 0) as usize;
                near += (d.abs() <= 2) as usize;
            }
        }
        let mse = se / (n * c) as f64;
        let psnr = if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / mse).log10() };
        println!("against {r}: PSNR {psnr:.2} dB, worst {worst}/255, {:.2}% values equal, {:.2}% within 2", 100.0 * same as f64 / (n * c) as f64,
                 100.0 * near as f64 / (n * c) as f64);
    }
    Ok(())
}

/// `image vectorize`: StarVector in this process (`--check DIR`: its stages against the reference's dumps)
fn vectorize_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--greedy" {
            continue;
        }
        if a.starts_with("--") {
            it.next();
        } else {
            pos.push(a.clone());
        }
    }
    let input = pos.first().ok_or(USAGE)?;
    nextcuda_core::use_kind("image");
    let files = match opt(args, "--dir") {
        Some(d) => nextcuda_image_starvector::files_in(Path::new(d)).map_err(|e| e.0)?,
        None => model(cfg, Some(opt(args, "--model").unwrap_or("starvector-1b-im2svg")))?.1,
    };
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = nextcuda_image_starvector::StarVector::load(&files, &gs[0], &mut log).map_err(|e| e.0)?;
    if let Some(d) = opt(args, "--check") {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("pixels,encoder,prefill,logits,greedy").split(',').collect();
        let worst = nextcuda_image_starvector::check::run(&e, Path::new(d), Path::new(input), &stages, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    let pic = nextcuda_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    let greedy = args.iter().any(|a| a == "--greedy");
    let req = nextcuda_image::VectorizeRequest {
        picture: pic,
        max_length: opt(args, "--max-length").and_then(|v| v.parse().ok()).unwrap_or(0),
        beams: if greedy { Some(1) } else { opt(args, "--beams").and_then(|v| v.parse().ok()) },
        sample: if greedy { Some(false) } else { None },
        top_p: opt(args, "--top-p").and_then(|v| v.parse().ok()),
        seed: opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(0),
        ..Default::default()
    };
    use nextcuda_image::ImageEngine;
    let out = e.vectorize(&req, &mut |_| Ok(())).map_err(|e| e.0)?;
    eprintln!("{} tokens in {:.2} s after {:.2} s for the picture and prompt ({:.1} tokens/s){} on {}", out.tokens, out.seconds, out.prompt_seconds,
              out.tokens as f64 / out.seconds.max(1e-9), if out.closed { ", ended by </svg>" } else { ", stopped at the length limit" }, gs[0].name);
    match opt(args, "--out") {
        Some(o) => {
            std::fs::write(o, &out.svg).map_err(|e| format!("{o}: {e}"))?;
            eprintln!("saved {o}");
        }
        None => println!("{}", out.svg),
    }
    Ok(())
}

/// `image svg-fit`: svgrender in this process, the progress on stderr
fn svg_fit_cmd(args: &[String]) -> Result<(), String> {
    let input = args.iter().enumerate().find(|(i, a)| !a.starts_with("--") && (*i == 0 || !args[i - 1].starts_with("--") || args[i - 1] == "--no-udf"))
        .map(|(_, a)| a.clone()).ok_or(USAGE)?;
    nextcuda_core::use_kind("image");
    let gs = gpus(args)?;
    let pic = nextcuda_image::Picture::decode(&std::fs::read(&input).map_err(|e| format!("{input}: {e}"))?)?;
    let num = |k: &str| opt(args, k).and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let bg = match opt(args, "--background") {
        Some(h) => {
            let h = h.trim_start_matches('#');
            let c = |i: usize| u8::from_str_radix(h.get(i..i + 2).unwrap_or("ff"), 16).map(|v| v as f32 / 255.0).map_err(|e| format!("--background {h}: {e}"));
            Some([c(0)?, c(2)?, c(4)?])
        }
        None => None,
    };
    let req = nextcuda_image::SvgFitRequest {
        picture: pic,
        style: opt(args, "--style").unwrap_or("iconography").to_string(),
        paths: num("--paths"),
        schedule: opt(args, "--schedule").map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default(),
        iters: num("--iters"),
        segments: num("--segments"),
        size: num("--size"),
        stroke_width: opt(args, "--stroke-width").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        udf: if args.iter().any(|a| a == "--no-udf") { Some(false) } else { None },
        background: bg,
        seed: opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(0),
        ..Default::default()
    };
    let e = nextcuda_image_svgrender::SvgRender::load(&gs[0]).map_err(|e| e.0)?;
    use nextcuda_image::ImageEngine;
    let mut last = 0u32;
    let out = e.svg_fit(&req, &mut |p| {
        if p.layer != last || p.at == p.of {
            last = p.layer;
            eprintln!("layer {}/{}: {} paths, step {}/{}, loss {:.5}, {:.2} s", p.layer, p.layers, p.paths, p.at, p.of, p.loss, p.seconds);
        }
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!("{} paths, {} layers, {} steps in {:.2} s ({:.2} ms a step) on {}: {}x{}, MSE {:.5}, PSNR {:.2} dB", out.paths, out.layers, out.steps, out.seconds,
              1e3 * out.seconds / out.steps.max(1) as f64, gs[0].name, out.width, out.height, out.mse, out.psnr);
    if let (Some(p), Some(r)) = (opt(args, "--png"), &out.render) {
        r.write_png(Path::new(p), &[("svgrender", format!("{} paths", out.paths))])?;
        eprintln!("saved {p}");
    }
    match opt(args, "--out") {
        Some(o) => {
            std::fs::write(o, &out.svg).map_err(|e| format!("{o}: {e}"))?;
            eprintln!("saved {o}");
        }
        None => println!("{}", out.svg),
    }
    Ok(())
}

/// `image vae-roundtrip`: a picture through H3-family VAE encoders and decoders, the denoiser skipped
fn vae_roundtrip_cmd(args: &[String]) -> Result<(), String> {
    let input = args.first().filter(|a| !a.starts_with("--")).ok_or("vae-roundtrip PICTURE --vae NAME=FILE ...")?;
    let mut vaes = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--vae" {
            let v = args.get(i + 1).ok_or("--vae NAME=FILE")?;
            let (n, f) = v.split_once('=').ok_or("--vae NAME=FILE")?;
            vaes.push((n.to_string(), std::path::PathBuf::from(f)));
            i += 1;
        }
        i += 1;
    }
    if vaes.is_empty() {
        return Err("vae-roundtrip: at least one --vae NAME=FILE".into());
    }
    let out = Path::new(opt(args, "--out").unwrap_or("."));
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let gpu: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
    let pic = nextcuda_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    nextcuda_image_ph3image::check::vae_roundtrip(gpu, &vaes, &pic, out, &mut |s| eprintln!("{s}")).map_err(|e| e.0)
}

/// `image deblock PICTURE OUT.png`: P-H3-Image's deblock filter on a picture (the GPU kernels), timed, and how far its
/// pixels are from the host reference's
fn deblock_cmd(args: &[String]) -> Result<(), String> {
    use nextcuda_image_ph3image::deblock;
    let pos: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    let [input, out] = pos[..] else { return Err("deblock PICTURE OUT.png [--strength S] [--gpu N] [--runs N]".into()) };
    let strength: f32 = opt(args, "--strength").map(|v| v.parse().map_err(|_| format!("--strength {v}"))).transpose()?.unwrap_or(1.0);
    let gpu_i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
    let runs: usize = opt(args, "--runs").and_then(|v| v.parse().ok()).unwrap_or(5).max(1);
    let pic = nextcuda_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    let (w, h) = (pic.width as usize, pic.height as usize);
    let (plane, ch) = (w * h, pic.channels as usize);
    let mut px = vec![0f32; 3 * plane];
    for i in 0..plane {
        for c in 0..3 {
            px[c * plane + i] = pic.data[i * ch + c] as f32 / 255.0;
        }
    }
    nextcuda_core::use_kind("image");
    let gpu = nextcuda_image::Gpu::open(gpu_i).map_err(|e| e.0)?;
    let mut ours = px.clone();
    let mut times = Vec::new();
    let mut rep = deblock::Report::default();
    for _ in 0..runs {
        ours.copy_from_slice(&px);
        let t = std::time::Instant::now();
        rep = deblock::gpu(&gpu, &mut ours, w, h, strength).map_err(|e| e.0)?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut host = px.clone();
    let th = std::time::Instant::now();
    deblock::host(&mut host, w, h, strength);
    let host_ms = th.elapsed().as_secs_f64() * 1e3;
    let worst = ours.iter().zip(&host).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) * 255.0;
    let moved = (ours.iter().zip(&px).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / ours.len() as f32).sqrt() * 255.0;
    times.sort_by(f64::total_cmp);
    let mp = plane as f64 / 1e6;
    println!("{input}: {w}x{h} ({mp:.2} MP), strength {strength}: GPU {:.1} ms (best of {runs}; {:.1} ms a megapixel, the copies in), host reference {host_ms:.0} ms",
             times[0], times[0] / mp);
    println!("  pattern RMS {:.2} {:.2} {:.2} levels; the picture moved {moved:.2} levels RMS; GPU against host: worst {worst:.3} levels",
             rep.pattern_rms[0] * 255.0, rep.pattern_rms[1] * 255.0, rep.pattern_rms[2] * 255.0);
    let data = (0..plane * 3).map(|i| (ours[(i % 3) * plane + i / 3] * 255.0).round().clamp(0.0, 255.0) as u8).collect();
    nextcuda_image::Picture { width: w as u32, height: h as u32, channels: 3, data }.write_png(Path::new(out.as_str()), &[("deblock_strength", strength.to_string())])?;
    Ok(())
}

/// `image svg-check DIR`: svgrender against ref.py's DiffVG and LIVE dumps
fn svg_check_cmd(args: &[String]) -> Result<(), String> {
    let dir = args.first().filter(|a| !a.starts_with("--")).ok_or(USAGE)?;
    nextcuda_core::use_kind("image");
    let gs = gpus(args)?;
    let only: Vec<&str> = opt(args, "--only").map(|s| s.split(',').collect()).unwrap_or_default();
    let worst = nextcuda_image_svgrender::check::run(&gs[0], Path::new(dir), &only, &mut |s| println!("{s}")).map_err(|e| e.0)?;
    println!("worst relative error (the rasterizer's exact parts) {worst:.2e}");
    Ok(())
}

/// `image svg-selftest`: the rasterizer's kernels against the host
fn svg_selftest_cmd(args: &[String]) -> Result<(), String> {
    nextcuda_core::use_kind("image");
    let gs = gpus(args)?;
    let rows = nextcuda_image_svgrender::selftest(&gs[0], &mut |s| println!("{s}")).map_err(|e| e.0)?;
    let worst = rows.iter().map(|r| r.1).fold(0.0f64, f64::max);
    println!("worst {worst:.2e} on {}", gs[0].name);
    if worst > 1e-3 {
        return Err(format!("svg selftest: {worst:.2e} off the host"));
    }
    Ok(())
}

/// `image svg-bench`: a LIVE step's time (bounds, the distance weight, the backward pass, xing, Adam) by canvas and paths
fn svg_bench_cmd(args: &[String]) -> Result<(), String> {
    nextcuda_core::use_kind("image");
    let gs = gpus(args)?;
    let list = |k: &str, d: &str| opt(args, k).unwrap_or(d).split(',').filter_map(|x| x.trim().parse::<u32>().ok()).collect::<Vec<_>>();
    for size in list("--sizes", "240,512") {
        for paths in list("--paths", "32,128,512") {
            let r = nextcuda_image_svgrender::bench(&gs[0], size, paths).map_err(|e| e.0)?;
            println!("{size} x {size}, {paths} paths: {:.3} ms a step (backward {:.3} ms, render {:.3} ms) on {}", r.0, r.1, r.2, gs[0].name);
        }
    }
    Ok(())
}

fn check(cfg: &Config, args: &[String]) -> Result<(), String> {
    let dir = Path::new(args.first().ok_or(USAGE)?);
    nextcuda_core::use_kind("image");
    let (m, files) = model(cfg, opt(args, "--model"))?;
    if nextcuda_image_unlimitedocr::ARCHS.contains(&m["arch"].as_str().unwrap_or("")) {
        let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
        let gpu = nextcuda_core::Gpu::open(i).map_err(|e| e.0)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextcuda_image_unlimitedocr::UnlimitedOcr::load(&files, &gpu, &mut log).map_err(|e| e.0)?;
        let n: usize = opt(args, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(64);
        let worst = nextcuda_image_unlimitedocr::check::run(&e, dir, n, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if nextcuda_image_paddleocrvl::ARCHS.contains(&m["arch"].as_str().unwrap_or("")) {
        let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
        let gpu = nextcuda_core::Gpu::open(i).map_err(|e| e.0)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextcuda_image_paddleocrvl::PaddleOcrVl::load(&files, &gpu, &mut log).map_err(|e| e.0)?;
        let n: usize = opt(args, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(64);
        let pic = opt(args, "--picture").map(|p| nextcuda_image::Picture::read_png(Path::new(p))).transpose()?;
        let worst = nextcuda_image_paddleocrvl::check::run(&e, dir, pic.as_ref(), n, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if nextcuda_image_olmocr2::ARCHS.contains(&m["arch"].as_str().unwrap_or("")) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextcuda_image_olmocr2::OlmOcr::load_on(&files, &gs[0], gs.get(1), &mut log).map_err(|e| e.0)?;
        let n: usize = opt(args, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(32);
        let pic = opt(args, "--picture").map(|p| nextcuda_image::Picture::read_png(Path::new(p))).transpose()?;
        let worst = nextcuda_image_olmocr2::check::run(&e, dir, pic.as_ref(), n, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextcuda_image_mingimage::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextcuda_image_mingimage::MingImage::load(&files, &gs, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("tokens,te,dit,steps,vae");
        let worst = nextcuda_image_mingimage::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextcuda_image_ph3image::ARCH) {
        let mut log = |s: String| eprintln!("{s}");
        // --denoiser FILE: that denoiser alone over the cards (a larger quantization than the engine's, for its error)
        if let Some(f) = opt(args, "--denoiser") {
            let gs: Vec<usize> = opt(args, "--gpu").unwrap_or("0,1").split(',').filter_map(|x| x.trim().parse().ok()).collect();
            let st = opt(args, "--stages").unwrap_or("dit,steps");
            let worst = nextcuda_image_ph3image::check::run_denoiser(Path::new(f), &gs, 400u64 << 20, dir, &st.split(',').collect::<Vec<_>>(), &mut log)
                .map_err(|e| e.0)?;
            println!("worst relative error {worst:.2e}");
            return Ok(());
        }
        let gs = gpus(args)?;
        let e = nextcuda_image_ph3image::PH3Image::load(&files, &gs, 2u64 << 30, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("tokens,vision,te,venc,dit,steps,vae");
        let worst = nextcuda_image_ph3image::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextcuda_image_zimage::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextcuda_image_zimage::ZImage::load(&files, &gs, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("noise,tokens,te,dit,steps,vae,full");
        let worst = nextcuda_image_zimage::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextcuda_image_mossimage::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextcuda_image_mossimage::MossImage::load(&files, &gs, &[], &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("tokens,te,sched,dit,steps,vae");
        let worst = nextcuda_image_mossimage::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("lowest cosine {worst:.6}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextcuda_image_rmbg3::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextcuda_image_rmbg3::Rmbg3::load(&files, &gs, &mut log).map_err(|e| e.0)?;
        nextcuda_image_rmbg3::check::run(&e, dir, &mut log).map_err(|e| e.0)?;
        println!("every stage within its bound");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextcuda_image_rembg::ARCH_ISNET) {
        let gs = gpus(args)?;
        let f = files.get("isnet").ok_or("isnet: no file")?;
        let net = nextcuda_image_rembg::isnet::IsNet::load(&nextcuda_image_rembg::onnx::Model::open(f).map_err(|e| e.0)?, &gs[0]).map_err(|e| e.0)?;
        let mut log = |s: String| eprintln!("{s}");
        let worst = nextcuda_image_rembg::check::run(&net, dir, &mut log).map_err(|e| e.0)?;
        println!("worst relative error of the prediction {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextcuda_image_propainter::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let half = args.iter().zip(args.iter().skip(1)).any(|(k, v)| k == "--set" && v == "NC_PROPAINTER_PRECISION=half");
        let e = nextcuda_image_propainter::ProPainter::load(&files, &gs, None, half, &mut log).map_err(|e| e.0)?;
        let mut extra = nextcuda_image::Given::new();
        for (k, v) in args.iter().zip(args.iter().skip(1)).filter(|(k, _)| *k == "--set").filter_map(|(_, v)| v.split_once('=')).filter(|(k, _)| !k.starts_with("NC_")) {
            extra.insert(k.to_string(), v.to_string());
        }
        let set = nextcuda_image_propainter::ProPainter::settings(&extra).map_err(|e| e.0)?;
        let worst = nextcuda_image_propainter::check::run(&e, dir, set, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextcuda_image_flashvsr::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextcuda_image_flashvsr::FlashVsr::load(&files, &gs, opt(args, "--split"), opt(args, "--decoder"), &mut log).map_err(|e| e.0)?;
        let worst = nextcuda_image_flashvsr::check::run(&e, dir, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    let _ = cfg;
    Err(format!("check knows the OCR engines, Ming-Image and MOSS-Image here ({}, {}, {}); Qwen-Image's stage checks are nextsycl's (docs/PHASES.md)",
                nextcuda_image_unlimitedocr::ARCHS.join("/"), nextcuda_image_paddleocrvl::ARCHS.join("/"), nextcuda_image_olmocr2::ARCHS.join("/")))
}

/// The LoRAs registered for the model's architecture
fn loras_for(cfg: &Config, m: &Value) -> Result<Vec<Value>, String> {
    Ok(models::all(cfg)?.into_iter().filter(|e| models::kind_of(e) == "lora" && e["arch"] == m["arch"] && e["enabled"] != false).collect())
}

/// Where pictures go: --out, NS_IMAGE_OUT, ~/.local/share/nextcuda/images
fn out_dir(cfg: &Config, args: &[String]) -> PathBuf {
    opt(args, "--out").map(PathBuf::from).or_else(|| cfg.get("NS_IMAGE_OUT").map(PathBuf::from)).unwrap_or_else(|| {
        PathBuf::from(format!("{}/.local/share/nextcuda/images", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())))
    })
}

/// `nextcuda image serve`: from the host, the build image as container `nextcuda-image` (the GPU, the program and its
/// libraries, the registry, the model's and its LoRAs' files read-only, the output directory) running this command
/// inside with `--here`; there, the engine loaded and served (nextcuda_serve::image)
/// The image server's container (`image serve` in the foreground, `image start` in the background)
const SERVED: crate::served::Served = crate::served::Served { name: "nextcuda-image", kind: "image", port: "8086" };

fn serve(cfg: &Config, args: &[String]) -> Result<(), String> {
    run(cfg, args, false)
}

fn run(cfg: &Config, args: &[String], detach: bool) -> Result<(), String> {
    let id = args.first().filter(|a| !a.starts_with("--")).map(String::as_str).or_else(|| opt(args, "--model"));
    let (m, files) = model(cfg, id)?;
    let model_id = m["id"].as_str().unwrap_or("image").to_string();
    let out = out_dir(cfg, args);
    if args.iter().any(|a| a == "--here") {
        return serve_here(cfg, &m, files, args, out);
    }
    // no container program asked for: the server is this program, as a process
    if crate::native::native(cfg) {
        options(cfg, &m, args)?;
        std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        let name = SERVED.name_for(args)?;
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut a = vec!["image".to_string(), "serve".into(), model_id.clone()];
        let mut it = args.iter().skip(if id.is_some() && !args.first().is_some_and(|x| x.starts_with("--")) { 1 } else { 0 });
        while let Some(x) = it.next() {
            if x == "--out" || x == "--model" || x == "--slot" {
                it.next();
                continue;
            }
            a.push(x.clone());
        }
        a.extend(["--out".into(), out.to_string_lossy().into_owned(), "--here".into()]);
        let port = opt(args, "--port").unwrap_or(SERVED.port).to_string();
        return crate::native::launch(cfg, &name, &port, &exe, &a, !detach);
    }
    use crate::container::{mount, Ce};
    // the engine options checked here, before a container starts (they travel inside with the other arguments)
    options(cfg, &m, args)?;
    let ce = Ce::new(cfg)?;
    ce.need_image()?;
    for f in ["nextcuda", "libnextcuda-image.so"] {
        crate::service::need_dist(cfg, f)?;
    }
    if args.iter().any(|a| a == "--wfe") && !nextcuda_serve::wfe::exists(&cfg.dist.join("wfe"), "image/index.html") {
        return Err(format!("{}: the web front end is not built yet (./build.sh wfe)", cfg.dist.join("wfe").display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let name = SERVED.name_for(args)?;
    if ce.running(&name) {
        return Err(format!("{name} is running already ({} stop {name})", ce.bin));
    }
    ce.remove(&name);
    // --init: the server is not PID 1, so a stop's SIGTERM ends it (PID 1 ignores signals it does not handle)
    let mut a = SERVED.run_args(detach, args)?;
    a.extend(ce.user_args());
    a.extend(ce.gpu_args());
    a.extend(mount(&cfg.dist, "/app", true));
    let reg = models::registry(cfg);
    let mut dirs = std::collections::BTreeSet::new();
    let mut paths = models::paths(&m);
    for l in loras_for(cfg, &m)? {
        paths.extend(models::paths(&l));
    }
    paths.push(reg.clone());
    for p in paths {
        let d = if p.is_dir() { p } else { p.parent().map(PathBuf::from).unwrap_or_default() };
        if !d.as_os_str().is_empty() && d.exists() && dirs.insert(d.clone()) {
            a.extend(mount(&d, &d.to_string_lossy(), true));
        }
    }
    a.extend(mount(&out, &out.to_string_lossy(), false));
    a.extend(["-e".into(), format!("NS_REGISTRY={}", reg.display()), "-e".into(), "ONEAPI_DEVICE_SELECTOR=level_zero:*".into()]);
    // the engines' own settings from the configuration (NS_QI_INT8=1 ...)
    for (k, v) in cfg.with_prefix("NS_QI_").into_iter().chain(cfg.with_prefix("NS_HI_")).chain(cfg.with_prefix("NSD_")) {
        a.extend(["-e".into(), format!("{k}={v}")]);
    }
    a.extend([ce.image.clone(), "bash".into(), "-c".into(),
              "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextcuda image serve \"$@\"".into(), "nextcuda".into()]);
    a.push(model_id);
    let mut it = args.iter().skip(if id.is_some() && !args.first().is_some_and(|x| x.starts_with("--")) { 1 } else { 0 });
    while let Some(x) = it.next() {
        if x == "--out" || x == "--model" || x == "--slot" {
            it.next();
            continue;
        }
        a.push(x.clone());
    }
    a.extend(["--out".into(), out.to_string_lossy().into_owned(), "--here".into()]);
    SERVED.launch(&ce, &a, detach)
}

fn serve_here(cfg: &Config, m: &Value, files: ModelFiles, args: &[String], out: PathBuf) -> Result<(), String> {
    use nextcuda_serve::image::{ImageServer, KnownLora};
    nextcuda_core::use_kind("image");
    let arch = m["arch"].as_str().unwrap_or("").to_string();
    let ks = engines();
    let load_fn = nextcuda_image::kind_for(&ks, &arch)?.load;
    let gs = gpus(args)?;
    let gpu = gs[0].clone();
    let first = options(cfg, m, args)?;
    let loras = loras_for(cfg, m)?;
    let known: Vec<KnownLora> = loras.iter().filter_map(|l| Some(KnownLora {
        id: l["id"].as_str()?.to_string(), path: PathBuf::from(l["file"].as_str()?), title: l["title"].as_str().unwrap_or("").to_string(),
    })).collect();
    // the settings without any LoRA's: a reload adds those of the LoRAs it merges
    let mut base = first.clone();
    base.merge_loras.clear();
    let lora_env: Vec<(String, Vec<(String, String)>)> = loras.iter().map(|l| (
        l["id"].as_str().unwrap_or("").to_string(),
        l["env"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect(),
    )).collect();
    for (id, env) in &lora_env {
        if first.merge_loras.iter().all(|u| &u.name != id) {
            for (k, _) in env {
                if !m["env"].get(k.as_str()).is_some() && !args.iter().any(|a| a.starts_with(&format!("{k}="))) {
                    base.settings.remove(k);
                }
            }
        }
    }
    // the native describer, when the model's text encoder reads pictures (image.describe's describer "native")
    let describe_load: Option<nextcuda_serve::image::DescribeLoader> = describer_for(&arch).map(|f| {
        let (files, g) = (files.clone(), gs.clone());
        Box::new(move |log: &mut dyn FnMut(String)| f(&files, &g, log).map_err(|e| e.0)) as nextcuda_serve::image::DescribeLoader
    });
    let g = gs.clone();
    let loader: nextcuda_serve::image::Loader = Box::new(move |use_: &[LoraUse], log: &mut dyn FnMut(String)| {
        let mut o = base.clone();
        o.merge_loras = use_.to_vec();
        for u in use_ {
            if let Some((_, env)) = lora_env.iter().find(|(id, _)| *id == u.name) {
                o.settings.extend(env.iter().cloned());
            }
        }
        load_fn(&files, &g, &o, log).map_err(|e| e.0)
    });
    let wfe = args.iter().any(|a| a == "--wfe").then(|| cfg.dist.join("wfe"));
    let cors: Vec<String> = opt(args, "--cors").or(cfg.get("NS_CORS").as_deref()).map(|c| c.split(',').map(|x| x.trim().to_string()).collect()).unwrap_or_default();
    let addr = format!("{}:{}", opt(args, "--host").unwrap_or("127.0.0.1"), opt(args, "--port").unwrap_or("8086"));
    // started for a describe (the front door's --describe-first): the pipeline waits for the first picture
    let defer = describe_load.is_some() && args.iter().any(|a| a == "--describe-first");
    let mut srv = ImageServer::new(m["id"].as_str().unwrap_or("image").to_string(), gpu, loader, first.merge_loras, known, Some(out), wfe, cors, defer)?;
    srv.idle = crate::served::idle_exit(args)?;
    srv.license = nextcuda_serve::page::licence_of(m);
    srv.describe_load = describe_load;
    std::sync::Arc::new(srv).run(&addr)
}

/// `nextcuda image <command>`
pub fn cmd(cfg: &Config, args: &[String], selftest: impl Fn(&[String]) -> Result<(), String>) -> Result<(), String> {
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("engines") => {
            super::list_engines(engines().iter().map(|k| (k.archs.join(", "), k.name, k.options.to_vec())));
            Ok(())
        }
        Some("selftest") => selftest(rest),
        Some("gen") => gen(cfg, rest),
        Some("edit") => edit(cfg, rest),
        Some("check") => check(cfg, rest),
        Some("upscale") => upscale_cmd(cfg, rest, false),
        Some("upscale-check") => upscale_cmd(cfg, rest, true),
        Some("vae-roundtrip") => vae_roundtrip_cmd(rest),
        Some("deblock") => deblock_cmd(rest),
        Some("upscale-clip") => upscale_clip_cmd(cfg, rest),
        Some("inpaint-clip") => inpaint_clip_cmd(cfg, rest),
        Some("layers") => layers_cmd(cfg, rest),
        Some("vectorize") => vectorize_cmd(cfg, rest),
        Some("describe") => describe_cmd(cfg, rest),
        Some("svg-fit") => svg_fit_cmd(rest),
        Some("svg-check") => svg_check_cmd(rest),
        Some("svg-selftest") => svg_selftest_cmd(rest),
        Some("svg-bench") => svg_bench_cmd(rest),
        Some("bench") => crate::imagebench::run(cfg, rest),
        Some("cutout") => crate::imagecutout::cutout_cmd(cfg, rest),
        Some("depth") => crate::imagedepth::depth_cmd(cfg, rest),
        Some("depth-clip") => crate::imagedepth::depth_clip_cmd(cfg, rest),
        Some("ocr") => ocr(cfg, rest),
        Some("serve") => serve(cfg, rest),
        Some("start") => SERVED.start(cfg, rest, |d| run(cfg, rest, d)),
        Some("ps") => SERVED.ps(cfg, rest),
        Some("stop") => SERVED.stop(cfg, rest),
        Some("logs") => SERVED.logs(cfg, rest),
        _ => Err(USAGE.into()),
    }
}

/// `nextcuda models unload-idle [--gpu N] [--serve-dir DIR]`: the front door's system.unloadIdle - every idle model
/// unloaded when the box has no job open (else it says busy and nothing is unloaded), so a tool run on the host has the
/// cards. The token is the front door's own (NS_API_TOKEN, else serve.json in --serve-dir or beside the registry).
pub fn unload_idle_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let r = unload_idle(cfg, opt(args, "--gpu").and_then(|g| g.parse().ok()), opt(args, "--serve-dir"))?;
    let un: Vec<&str> = r["unloaded"].as_array().into_iter().flatten().filter_map(|v| v.as_str()).collect();
    println!("unloaded: {}", if un.is_empty() { "nothing (no idle model loaded)".to_string() } else { un.join(", ") });
    for l in r["left"].as_array().into_iter().flatten() {
        println!("left {}: {}", l["model"].as_str().unwrap_or("?"), l["why"].as_str().unwrap_or(""));
    }
    Ok(())
}

/// `nextcuda rpc METHOD [JSON | @FILE] [--serve-dir DIR] [--timeout S]`: one method of this host's front door, with its
/// own token (as unload-idle); the answer's result printed as JSON. A body too large for the command line (a clip as
/// base64) is read from @FILE
pub fn rpc_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let pos: Vec<&String> = {
        let mut v = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if a.starts_with("--") {
                it.next();
            } else {
                v.push(a);
            }
        }
        v
    };
    let method = pos.first().ok_or("nextcuda rpc METHOD [JSON | @FILE]")?;
    let body: serde_json::Value = match pos.get(1) {
        Some(b) if b.starts_with('@') => serde_json::from_str(&std::fs::read_to_string(&b[1..]).map_err(|e| format!("{}: {e}", &b[1..]))?)
            .map_err(|e| format!("{}: {e}", &b[1..]))?,
        Some(b) => serde_json::from_str(b).map_err(|e| format!("the body: {e}"))?,
        None => serde_json::json!({}),
    };
    let secs = opt(args, "--timeout").and_then(|v| v.parse().ok()).unwrap_or(86400);
    let (t, token) = front_door(cfg, opt(args, "--serve-dir"))?;
    let r = nextcuda_serve::http::rpc(&t, &token, method, &body, secs)?;
    println!("{}", serde_json::to_string_pretty(&r).unwrap_or_default());
    Ok(())
}

/// This host's front door and its token (NS_API_TOKEN, else serve.json in `serve_dir` or beside the registry)
fn front_door(cfg: &Config, serve_dir: Option<&str>) -> Result<(nextcuda_serve::http::Target, String), String> {
    let reg = models::registry(cfg);
    let state = match serve_dir {
        Some(d) => Path::new(d).join("serve.json"),
        None => reg.with_file_name("serve.json"),
    };
    let token = cfg.get("NS_API_TOKEN").or_else(|| {
        std::fs::read_to_string(&state).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).and_then(|v| v["token"].as_str().map(str::to_string))
    }).ok_or(format!("the front door's token (NS_API_TOKEN, or {}): is nextcuda serve running?", state.display()))?;
    let port = cfg.get("NS_SERVE_PORT").unwrap_or_else(|| "8000".into());
    Ok((nextcuda_serve::http::Target::Tcp(format!("127.0.0.1:{port}")), token))
}

/// system.unloadIdle on this host's front door (see unload_idle_cmd)
pub fn unload_idle(cfg: &Config, gpu: Option<u64>, serve_dir: Option<&str>) -> Result<serde_json::Value, String> {
    let (t, token) = front_door(cfg, serve_dir)?;
    let body = match gpu {
        Some(g) => serde_json::json!({"gpu": g}),
        None => serde_json::json!({}),
    };
    nextcuda_serve::http::rpc(&t, &token, "system.unloadIdle", &body, 120)
}

