//! A single-model program: one model card's server (the OpenAI-compatible API of `nextcuda llm serve`), with the card,
//! the engine and the kernel libraries inside, for whoever wants that one model and nothing else of nextcuda. Built a
//! card at a time (tooling/solo.sh, tooling/solo-targets.txt: `nextcuda_qwen4_nvfp4` ...). It finds or downloads the
//! card's files, and takes its settings from the command line, else from the settings it saved, else by asking in the
//! terminal (`setup` asks again).
use nextcuda_llm::{EngineKind, LoadOptions};
use nextcuda_serve::{cache, serve};
use serde_json::{json, Value};
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const CARD_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/card.json"));
const ID: &str = env!("NS_SOLO_ID");

fn card() -> &'static Value {
    static C: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    C.get_or_init(|| serde_json::from_str(CARD_JSON).expect("the embedded card is JSON"))
}

/// The engines this binary has (its card's)
fn kinds() -> Vec<EngineKind> {
    #[allow(unused_mut)]
    let mut v = Vec::new();
    #[cfg(feature = "qwen4")]
    v.push(nextcuda_llm_qwen4::kind());
    v
}

fn exe_name() -> String {
    std::env::current_exe().ok().and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned())).unwrap_or_else(|| "nextcuda-solo".into())
}

fn usage() -> String {
    let c = card();
    let me = exe_name();
    format!(
        "{me} - {title}
{summary}

  {me} [serve] [OPTIONS]   serve the model (the first run asks what it needs and saves it)
  {me} setup               ask again (where the files are, the GPU, the context, the address)
  {me} download            fetch the card's files that are missing (resumes; checked by SHA-256)
  {me} gpus                the GPUs this program sees
  {me} info                the model card

OPTIONS (each beats the saved settings; the saved settings: {cfg})
  --models DIR        where the model's files are or go (default {models})
  --model FILE        the model file itself (another copy of it)
  --gpu N[,M]         the GPU(s), as nvidia-smi numbers them (default the card's, {gpu}, when this machine has it; else 0)
  --ctx N|max         tokens of context a session (default the card's: {ctx})
  --host H --port P   the address of the API (default 127.0.0.1:8085; 0.0.0.0: the network, no password)
  --parallel N        requests decoded together (default the card's, else 1)
  --name ID           the model id clients see (default {id})
  --preset NAME       one of the card's presets ({presets})
  --download          fetch missing files without asking
  --yes               never ask (no terminal questions): missing settings take their defaults
  --prompt-cache-mib N, --max-tokens N, --cors ORIGINS, --effort off|low|high|max
  --opt-NAME VALUE    an engine option (NS_* variables work too)

The API: http://HOST:PORT/v1/chat/completions (OpenAI's), /v1/models.",
        title = c["title"].as_str().unwrap_or(ID),
        summary = c["summary"].as_str().unwrap_or(""),
        cfg = config_path().display(),
        models = default_models().display(),
        gpu = c["gpus"].as_str().unwrap_or("0"),
        ctx = c["ctx"].as_str().unwrap_or("8192"),
        id = ID,
        presets = c["presets"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>().join(", ")).unwrap_or_else(|| "none".into()),
    )
}

// ---- settings: the command line, else the saved ones, else the questions, else the defaults

fn home() -> PathBuf {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

fn default_models() -> PathBuf {
    std::env::var_os("NS_MODELS").map(PathBuf::from).unwrap_or_else(|| home().join("nextcuda").join("models"))
}

fn config_path() -> PathBuf {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(|| home().join("AppData").join("Roaming"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".config"))
    };
    base.join("nextcuda").join(format!("{ID}.json"))
}

#[derive(Default, Clone)]
struct Settings {
    models: Option<PathBuf>,
    model: Option<PathBuf>,
    gpu: Option<String>,
    ctx: Option<String>,
    host: Option<String>,
    port: Option<String>,
    parallel: Option<String>,
    preset: Option<String>,
}

impl Settings {
    fn load() -> Settings {
        let Ok(t) = std::fs::read_to_string(config_path()) else { return Settings::default() };
        let v: Value = serde_json::from_str(&t).unwrap_or(Value::Null);
        let s = |k: &str| v[k].as_str().map(String::from);
        Settings { models: s("models").map(PathBuf::from), model: s("model").map(PathBuf::from), gpu: s("gpu"), ctx: s("ctx"), host: s("host"),
                   port: s("port"), parallel: s("parallel"), preset: s("preset") }
    }
    fn save(&self) -> Result<(), String> {
        let p = config_path();
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        let mut o = serde_json::Map::new();
        let mut put = |k: &str, v: &Option<String>| {
            if let Some(v) = v {
                o.insert(k.into(), json!(v));
            }
        };
        put("models", &self.models.as_ref().map(|p| p.display().to_string()));
        put("model", &self.model.as_ref().map(|p| p.display().to_string()));
        put("gpu", &self.gpu);
        put("ctx", &self.ctx);
        put("host", &self.host);
        put("port", &self.port);
        put("parallel", &self.parallel);
        put("preset", &self.preset);
        std::fs::write(&p, serde_json::to_string_pretty(&Value::Object(o)).unwrap()).map_err(|e| format!("{}: {e}", p.display()))
    }
    /// the command line's over these
    fn with_args(mut self, opt: &dyn Fn(&str) -> Option<String>) -> Settings {
        if let Some(v) = opt("--models") {
            self.models = Some(v.into());
        }
        if let Some(v) = opt("--model") {
            self.model = Some(v.into());
        }
        for (k, f) in [("--gpu", &mut self.gpu), ("--ctx", &mut self.ctx), ("--host", &mut self.host), ("--port", &mut self.port),
                       ("--parallel", &mut self.parallel), ("--preset", &mut self.preset)] {
            if let Some(v) = opt(k) {
                *f = Some(v);
            }
        }
        self
    }
    fn models(&self) -> PathBuf {
        self.models.clone().unwrap_or_else(default_models)
    }
}

// ---- the card's files

struct CardFile {
    role: String,
    url: String,
    size: u64,
    sha256: String,
    path: PathBuf,
}

fn files(models: &Path) -> Vec<CardFile> {
    card()["files"].as_object().into_iter().flatten().filter_map(|(role, f)| {
        Some(CardFile { role: role.clone(), url: f["url"].as_str()?.into(), size: f["size"].as_u64().unwrap_or(0), sha256: f["sha256"].as_str().unwrap_or("").into(),
                        path: models.join(f["path"].as_str()?) })
    }).collect()
}

fn have(f: &CardFile) -> bool {
    std::fs::metadata(&f.path).is_ok_and(|m| f.size == 0 || m.len() == f.size)
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

/// One file: curl (Linux, and Windows 10's own curl.exe) into FILE.part, resumed when run again, its SHA-256 checked,
/// then put in place
fn download(f: &CardFile) -> Result<(), String> {
    if let Some(d) = f.path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let part = f.path.with_file_name(format!("{}.part", f.path.file_name().unwrap_or_default().to_string_lossy()));
    println!("{}: {:.2} GB from {}", f.role, gb(f.size), f.url);
    let st = std::process::Command::new(if cfg!(windows) { "curl.exe" } else { "curl" })
        .args(["-fL", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o"]).arg(&part).arg(&f.url).status()
        .map_err(|e| format!("curl: {e} (the download needs curl)"))?;
    if !st.success() {
        return Err(format!("{}: the download failed (run again: it resumes)", f.url));
    }
    let got = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if f.size > 0 && got != f.size {
        return Err(format!("{}: {got} bytes, the card says {}", part.display(), f.size));
    }
    if !f.sha256.is_empty() {
        print!("  checking its SHA-256 ");
        let h = sha256(&part)?;
        if h != f.sha256 {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{}: SHA-256 {h}, the card says {} (the partial file is removed: run again)", f.url, f.sha256));
        }
        println!(" ok");
    }
    std::fs::rename(&part, &f.path).map_err(|e| format!("{}: {e}", f.path.display()))
}

fn sha256(p: &Path) -> Result<String, String> {
    use sha2::Digest;
    let mut file = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut h = sha2::Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    let mut n = 0u64;
    loop {
        let k = file.read(&mut buf).map_err(|e| format!("{}: {e}", p.display()))?;
        if k == 0 {
            break;
        }
        h.update(&buf[..k]);
        n += k as u64;
        if n % (4 << 30) < k as u64 {
            print!(".");
            let _ = std::io::stdout().flush();
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn fetch_missing(models: &Path) -> Result<(), String> {
    for f in files(models).iter().filter(|f| !have(f)) {
        download(f)?;
    }
    Ok(())
}

/// The card's GPUs (its `gpus`, made for the box it was measured on), or GPU 0 when this machine has not got them all
fn card_gpus() -> String {
    let want = card()["gpus"].as_str().unwrap_or("0").to_string();
    let n = gpu_list().map(|g| g.len()).unwrap_or(0);
    let ok = want.split(',').all(|v| v.trim().parse::<usize>().is_ok_and(|i| i < n));
    if ok { want } else { "0".into() }
}

// ---- the questions

fn ask(q: &str, default: &str) -> String {
    print!("{q} [{default}]: ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line).unwrap_or(0) == 0 {
        return default.to_string();
    }
    let t = line.trim();
    if t.is_empty() { default.to_string() } else { t.to_string() }
}

fn yes(q: &str, default: bool) -> bool {
    let a = ask(q, if default { "Y/n" } else { "y/N" });
    match a.to_lowercase().as_str() {
        "y" | "yes" => true,
        "n" | "no" => false,
        _ => default,
    }
}

/// The GPUs: (nvidia-smi's number, name, memory MiB, compute capability)
fn gpu_list() -> Result<Vec<(usize, String, u64, u32)>, String> {
    let a = nextcuda_core::api().map_err(|e| e.0)?;
    // SAFETY: a plain call into the loaded kernel library.
    let n = unsafe { (a.gpu_count)() };
    if n < 0 {
        return Err(a.error());
    }
    Ok((0..n as usize).filter_map(|i| a.device_info(i).ok()).map(|d| (d.index, d.name, d.vram_mb.unwrap_or(0), d.cc.unwrap_or(0))).collect())
}

fn setup(mut s: Settings, download_ok: bool) -> Result<Settings, String> {
    let c = card();
    println!("\n{}\n{}\n", c["title"].as_str().unwrap_or(ID), c["summary"].as_str().unwrap_or(""));
    if let Some(l) = c["license"].as_str() {
        println!("License: {l}{}\n", c["license_note"].as_str().map(|n| format!(" - {n}")).unwrap_or_default());
    }
    let m = ask("Where are (or should go) the model's files", &s.models().display().to_string());
    s.models = Some(m.into());
    let fs = files(&s.models());
    let missing: Vec<&CardFile> = fs.iter().filter(|f| !have(f)).collect();
    if missing.is_empty() {
        println!("  every file of the card is there");
    } else {
        for f in &missing {
            println!("  missing: {} ({:.2} GB) {}", f.role, gb(f.size), f.path.display());
        }
        let total: u64 = missing.iter().map(|f| f.size).sum();
        if download_ok || yes(&format!("Download them now ({:.1} GB)?", gb(total)), true) {
            for f in missing {
                download(f)?;
            }
        } else if missing.iter().any(|f| f.role == "model") {
            let p = ask("The model file, if you have it elsewhere", "");
            if !p.is_empty() {
                s.model = Some(p.into());
            }
        }
    }
    match gpu_list() {
        Ok(g) if !g.is_empty() => {
            println!("\nGPUs:");
            for (i, name, mib, cc) in &g {
                println!("  {i}: {name} ({:.1} GiB, compute capability {}.{})", *mib as f64 / 1024.0, cc / 10, cc % 10);
            }
            let def = s.gpu.clone().unwrap_or_else(card_gpus);
            s.gpu = Some(ask("Which GPU(s) (N or N,M)", &def));
        }
        Ok(_) => println!("\nno NVIDIA GPU seen (the driver: 570 or newer)"),
        Err(e) => println!("\nthe GPUs could not be listed: {e}"),
    }
    let def_ctx = s.ctx.clone().unwrap_or_else(|| c["ctx"].as_str().unwrap_or("8192").to_string());
    s.ctx = Some(ask("Tokens of context (N, or max: as many as the card holds)", &def_ctx));
    if let Some(p) = c["presets"].as_object().filter(|o| !o.is_empty()) {
        let def = s.preset.clone().unwrap_or_else(|| "auto".into());
        let a = ask(&format!("Preset ({}, or auto: the card's pick for the GPU)", p.keys().cloned().collect::<Vec<_>>().join(", ")), &def);
        s.preset = (a != "auto").then_some(a);
    }
    s.host = Some(ask("Listen on (127.0.0.1: this machine; 0.0.0.0: the network, no password)", s.host.as_deref().unwrap_or("127.0.0.1")));
    s.port = Some(ask("Port", s.port.as_deref().unwrap_or("8085")));
    if yes(&format!("Save these for the next start ({})?", config_path().display()), true) {
        s.save()?;
    }
    Ok(s)
}

// ---- serving

/// The card's env (its `{model}` the model file's path) and presets, each variable the environment does not have yet
fn card_env(model: &Path, preset: Option<&str>) {
    let c = card();
    for (k, v) in c["env"].as_object().into_iter().flatten() {
        if std::env::var_os(k).is_none() {
            let v = v.as_str().map(String::from).unwrap_or_else(|| v.to_string()).replace("{model}", &model.display().to_string());
            std::env::set_var(k, v);
        }
    }
    if let Some(p) = c["presets"].as_object() {
        std::env::set_var("NS_PRESETS", json!({"presets": p, "recommended": c["recommended"]}).to_string());
    }
    if let Some(p) = preset {
        std::env::set_var("NS_PRESET", p);
    }
}

fn host_available() -> Option<usize> {
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    Some(m.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<usize>().ok()? * 1024)
}

fn serve_model(s: &Settings, args: &[String]) -> Result<(), String> {
    let e = |x: nextcuda_core::Error| x.0;
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let c = card();
    let model = match &s.model {
        Some(m) => m.clone(),
        None => files(&s.models()).into_iter().find(|f| f.role == "model").map(|f| f.path).ok_or("the card names no model file")?,
    };
    if !model.exists() {
        return Err(format!("{}: not there - `{} download` fetches it, `{} setup` asks where it is", model.display(), exe_name(), exe_name()));
    }
    card_env(&model, s.preset.as_deref());
    let g = s.gpu.clone().unwrap_or_else(card_gpus);
    let gpus: Vec<usize> = g.split(',').map(|v| v.trim().parse().map_err(|_| format!("--gpu {v}"))).collect::<Result<_, _>>()?;
    let addr = format!("{}:{}", s.host.as_deref().unwrap_or("127.0.0.1"), s.port.as_deref().unwrap_or("8085"));
    let ctx_s = s.ctx.clone().or_else(|| c["ctx"].as_str().map(String::from)).unwrap_or_else(|| "8192".into());
    let ctx_max = ctx_s.trim() == "max";
    let ctx: usize = if ctx_max { 256 } else { ctx_s.trim().parse().map_err(|_| format!("--ctx {ctx_s}: tokens, or max"))? };
    let parallel: usize = s.parallel.clone().or_else(|| std::env::var("NS_PARALLEL").ok()).and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 8);
    let effort = nextcuda_tok::Effort::parse(&opt("--effort").unwrap_or_else(|| "default".into())).ok_or("--effort off|low|high|max")?;
    let f: &'static nextcuda_gguf::Gguf = Box::leak(Box::new(nextcuda_gguf::Gguf::open(&model).map_err(|x| x.0)?));
    let name = opt("--name").unwrap_or_else(|| ID.to_string());
    let tok = nextcuda_tok::Tokenizer::from_gguf(f)?;
    let gs: Vec<std::sync::Arc<nextcuda_core::Gpu>> = gpus.iter().map(|i| nextcuda_core::Gpu::open(*i)).collect::<Result<_, _>>().map_err(e)?;
    let mut log = |l: String| eprintln!("[{l}]");
    let cache_mib: usize = opt("--prompt-cache-mib").and_then(|v| v.parse().ok()).unwrap_or(2048);
    let mirror = host_available().map(|a| a.saturating_sub((10 << 30) + (cache_mib << 20)));
    let slot_ctx = vec![ctx; parallel];
    let kv = if ctx_max { (usize::MAX, 1) } else { (slot_ctx.iter().sum::<usize>() + 4 * slot_ctx.len(), 1) };
    let kinds = kinds();
    let given = nextcuda_core::options::given(args);
    let eng = nextcuda_llm::load::load_engine(&kinds, &given, f, &gs, LoadOptions { expert_bytes: None, mirror_bytes: mirror, draft: true, kv }, &mut log)?;
    let slot_ctx = if ctx_max {
        let fit = eng.max_ctx().ok_or("--ctx max: this engine plans no largest context (give the tokens)")?;
        let trained = f.arch_meta("context_length").and_then(|v| v.as_u64()).map(|v| v as usize);
        vec![nextcuda_llm::load::ctx_max_capped(fit, trained)]
    } else {
        slot_ctx
    };
    eprintln!("[{name} loaded on {} in {:.1} s; the API on http://{addr}/v1]", gs.iter().map(|g| g.name.as_str()).collect::<Vec<_>>().join(" + "), eng.load_seconds());
    let cors: Vec<String> = opt("--cors").unwrap_or_default().split([',', ' ']).filter(|o| !o.is_empty()).map(String::from).collect();
    let default_max = opt("--max-tokens").and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0);
    let chat = nextcuda_llm::kind_for(&kinds, f)?.chat;
    let srv = std::sync::Arc::new(serve::Server::new(eng, tok, chat, name, slot_ctx, effort, cache::PromptCache::new(cache_mib << 20), cors, 100, default_max)?);
    srv.run(&addr, None)
}

fn run(args: Vec<String>) -> Result<(), String> {
    if args.iter().any(|a| a == "--help" || a == "-h" || a == "help") {
        println!("{}", usage());
        return Ok(());
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("{} {} ({ID})", exe_name(), option_env!("NS_VERSION").unwrap_or(env!("CARGO_PKG_VERSION")));
        return Ok(());
    }
    // this binary's kernels are the llm library's (in it)
    nextcuda_core::use_kind("llm");
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let cmd = args.first().filter(|a| !a.starts_with("--")).cloned().unwrap_or_else(|| "serve".into());
    let rest: Vec<String> = if args.first().is_some_and(|a| !a.starts_with("--")) { args[1..].to_vec() } else { args.clone() };
    let interactive = std::io::stdin().is_terminal() && !args.iter().any(|a| a == "--yes");
    let download_ok = args.iter().any(|a| a == "--download");
    let saved = config_path().exists();
    let s = Settings::load().with_args(&opt);
    match cmd.as_str() {
        "info" => {
            println!("{}", serde_json::to_string_pretty(card()).unwrap());
            Ok(())
        }
        "gpus" => {
            for (i, name, mib, cc) in gpu_list()? {
                println!("{i}: {name} ({:.1} GiB, compute capability {}.{})", mib as f64 / 1024.0, cc / 10, cc % 10);
            }
            Ok(())
        }
        "download" => fetch_missing(&s.models()),
        "setup" => setup(s, download_ok).map(|_| ()),
        "serve" => {
            // the first start with nothing saved and nothing given asks; --download fetches what is missing
            let given = ["--models", "--model", "--gpu", "--ctx", "--port"].iter().any(|k| opt(k).is_some());
            let s = if interactive && !saved && !given { setup(s, download_ok)? } else { s };
            if download_ok {
                fetch_missing(&s.models())?;
            }
            serve_model(&s, &rest)
        }
        other => Err(format!("{other}: not a command of this program ({} --help)", exe_name())),
    }
}

fn main() -> ExitCode {
    // CUDA numbers its GPUs as nvidia-smi does
    if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    }
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}: {e}", exe_name());
            ExitCode::FAILURE
        }
    }
}
