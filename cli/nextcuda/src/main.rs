//! `nextcuda`: the command line - the server as a service (start / stop / status / ps / cache / chat / logs, sycl-h3's
//! scheme: a container, a control socket, NS_* settings), and the tools that run in this process.
//!
//!     nextcuda info <model.gguf>      the architecture, its geometry, every tensor checked by role, bytes by group
//!     nextcuda gpus                   each GPU in its own context: memory, copies and their rates, GPU to GPU, and
//!                                     that device memory costs no host RAM
//!     nextcuda serve <model.gguf> [--gpu 0,1] [--host 0.0.0.0] [--port 8085] [--name ID] [--ctx 8192] [--effort low]
//!                                     the OpenAI-compatible server (serve.rs)
//!     nextcuda check <model.gguf> <dump dir> [--gpu N]
//!                                     the forward pass on a reference dump's prompt (reference/llama-dump), every
//!                                     step compared: cosine and relative error per tensor, then the next token

mod audit;
mod bench;
mod modelbench;
mod client;
mod container;
mod native;
mod drives;
mod audio;
mod model3d;
mod host;
mod image;
mod imagebench;
mod imagecutout;
mod imagedepth;
mod video;
mod service;
mod served;

use nextcuda_llm::sampling::{dist, sample, Rng};
use nextcuda_models::{config, registry as models};
use nextcuda_serve::{cache, http, serve};

use std::path::Path;
use std::process::ExitCode;

use nextcuda_gguf::Gguf;
use nextcuda_llm::{Engine, EngineKind, LoadOptions};

/// yy.mmdd.### from git (version.sh), handed in by build.sh; "dev" for a build without it
pub const VERSION: &str = match option_env!("NS_VERSION") {
    Some(v) => v,
    None => "dev",
};

const USAGE: &str = "nextcuda - language, image, video, audio and 3D models on NVIDIA GPUs (Rust + CUDA)

every kind:
  nextcuda models [list] [--json]           the registry (NS_REGISTRY): every model this machine serves, its kind
  nextcuda models add <id> <file.gguf> [--title T] [--gpu 0[,1] | all] [--ctx N[,M...]] [--set NAME=VALUE]...
                      [--no-tools] [--no-tasks] [--disabled]
  nextcuda models search [TEXT] [--kind llm|image|video|audio|model3d|lora]     the catalog of supported models
  nextcuda models pull <id>... [--dir DIR] [--from DIR]... [--verify] [--again]
                                its files downloaded (resumed when run again; each checked by SHA-256) or linked
                                (the same file already here; --from DIR: copies elsewhere on the machine), registered
  nextcuda models pull <id> <url | hf:org/repo/path/file.gguf> [--dir DIR] [add's options]
                                a file outside the catalog (every shard of a split file); then added
  nextcuda models refresh <id>... | --all [--dry-run] [--keep FIELD,..] [--reset FIELD,..] [--adopt]
                                an installed entry's card fields (gpus, vram_gib, env, speech, does ...) made again from
                                its card, files untouched; what was set on the entry stays; the registry backed up first
  nextcuda models remove <id> [--files]     --files: its files deleted too
  nextcuda models enable <id> | disable <id>
  nextcuda models move <id> --to <drive | mount> [--yes]   its files to another drive: copied, read back (SHA-256),
                                the registry repointed, the old files removed (those another model names stay);
                                the front door's job when it is up; --cancel stops the move under way
  nextcuda models unload-idle [--gpu N] [--serve-dir DIR]   the front door's idle models unloaded when the box has no
                                job open (system.unloadIdle): the cards free for a run on the host
  nextcuda rpc METHOD [JSON | @FILE] [--serve-dir DIR] [--timeout S]   one method of this host's front door, with its
                                own token; the result as JSON (video.inpaint, system.load ...)
  nextcuda drives [--json]      the drives the models are on: device, PCIe link, mount, size, free, models, read speed
  nextcuda drives measure <drive>   its read speed: 4 GiB of model files past the page cache (O_DIRECT), kept
  nextcuda gpus                 each GPU in its own context: memory, copy rates, GPU to GPU, host RAM unaffected
  nextcuda silo [ARCH]          what each GPU reports (SMs, clock, memory, compute capability), its id in the merge gate's
                                baselines, and for each silo (or ARCH's) the variant each GPU takes and its settings
                                (NS_SILO_VARIANT forces one; no GPU is opened)
  nextcuda maintenance [on|off|status] [--message TEXT] [--eta MINUTES] [--unload]
                                the front door's maintenance mode: callers told, new work refused, queues waiting
  nextcuda switch [--port 8001] [--upstream 127.0.0.1:8085] [--studio URL] [--alias OLD=NEW]...
                                the chat front end's model switcher: every registered chat model on one endpoint,
                                a swap (through the studio's llm.mode) when a request names another
  nextcuda gpustat [--out /run/gpustat.json] [--interval 3] [--pci ADDR] [--once]
                                GPU telemetry (VRAM from the DRM clients, busy %, power, temperatures, the PCIe link)
                                into a JSON file, as root
  nextcuda maintenance [on|off|status] [--message TEXT] [--eta MINUTES] [--unload]
                                the front door's maintenance mode: callers told, new work refused, queues waiting;
                                on prints the bypass key (header X-Maintenance-Bypass) for testing meanwhile
  nextcuda serve restart-when-idle [--cancel]
                                the front door ends itself at the first idle moment (two idle looks, 2 s apart) so systemd
                                starts it on the new binary; new work is still taken
  nextcuda serve drain-and-shutdown [--cancel]
                                the same, but new work is refused (503 draining, Retry-After 60) from now; --cancel lifts it
  nextcuda version

language models (nextcuda llm ...; the names without `llm` still work):
  nextcuda llm start <id>       a registered model as a service (a container; the model stays loaded on the GPUs);
                                flags beside it win: [--gpu N ...] [--port N] [--host H] [--ctx N | N,M,...] [--name ID]
                                [--effort low|high|max] [--prompt-cache-mib N] [--no-mtp]
  nextcuda llm serve <id>       the same in the foreground, its log here (Ctrl-C ends it)
  nextcuda llm stop             gracefully: the request running finishes, then the server ends
  nextcuda llm status [--no-stream]   live, like docker stats: the model, its GPUs, the request running, the cache
  nextcuda llm ps [-a]          the request running and the last ones
  nextcuda llm inspect <id>     one request (an ID from ps) as JSON: settings, messages, timings, previews
  nextcuda llm chat <text> [--effort E] [--max N] [--temp T]     one request, streamed
  nextcuda llm cache [ls | clear]     the prompt cache's checkpoints
  nextcuda llm logs [--no-follow]     the server's log, followed
  nextcuda llm audit <model.gguf> (--prompts FILE [--n N] | --follow RECORD) --out RECORD [--note TEXT] [--gpu 0,1] [--no-mtp] [--mirror-gib G]
                                a reference's greedy run recorded, or a quant's teacher-forced on such a record
  nextcuda llm audit-report --ref RECORD --run RECORD [--gates 0.1,0.45,0.9,inf] [--exact]
                                agreement token by token, at each gate, the differences by margin band
  nextcuda llm bench [--sizes 20,2185,8000,40000] [--new 256] [--parallel 1,2,4] [--out DIR]
  nextcuda llm bench --needle [--sizes 32768,131072,250000] [--depths 10,50,90] [--out DIR]
  nextcuda llm engines          the architectures this build serves
  nextcuda llm selftest [--gpu N]    the llm kernel library, an engine's own symbol, a kernel on the GPU

  in this process (inside the image: the kernels need the oneAPI runtime):
  nextcuda llm serve <model.gguf> [--gpu 0,1 | all] [--host H] [--port N] [--name ID] [--ctx N | N,M,... | max | max:N] [--effort E]
                 [--socket PATH] [--expert-gib G] [--mirror-gib G] [--no-mtp] [--prompt-cache-mib N (4096; 0 = off)]
                 [--cors ORIGINS] [--keep-requests N (100)] [--parallel N (2)] [--max-tokens N]
                 [--cache-dir DIR [--cache-disk-gib G (32)] [--cache-ttl-hours H (24)]]
                                the server itself (what start runs in its container)
  nextcuda llm generate <model.gguf> --prompt TEXT | --prompt-file PATH | --ids FILE [--ignore-eos] [--ctx N]
                 [--effort low|high|max] [--max N] [--temp T] [--top-p P] [--seed S] [--gpu N[,M]] [--no-mtp] [--top N] [--rows-bench] [--ids-out FILE]
                 [--score TEXT_FILE | --score-ids IDS_FILE [--score-max N] [--dump OUT] [--ref OUT]]
                 [--prompt-files A,B,... [--maxes N,M,...]]   several prompts in one load, a fresh session each (the experts'
                                VRAM placement warm from one to the next, as a server's), a summary line each
  nextcuda llm info <model.gguf>      the architecture and geometry, every tensor checked by role, bytes by group
  nextcuda llm tokenize <model.gguf> <text>
  nextcuda llm check <model.gguf> <dump dir> [--gpu N[,M]]    the forward pass against a reference dump
  nextcuda llm spec-check <model.gguf> --prompt TEXT [--n N] [--rows R (2..5)] [--gpu 0,1] [--replay]
                                verify passes against one-token decode, logits compared
  nextcuda llm kernels <model.gguf> [--gpu N]   each weight type's decode kernel against the exact path
  nextcuda llm prepare <model.gguf>             the files its engine makes beside it (deepseek4: the MTP sidecar)

images (nextcuda image ...):
  nextcuda image engines        the architectures this build serves (gen, edit, start, serve come with the first)
  nextcuda image selftest [--gpu N]  the image kernel library, an engine's own symbol, a kernel on the GPU

video (nextcuda video ...):
  nextcuda video engines        the architectures this build serves (H3's commands move here)
  nextcuda video selftest [--gpu N]  the video kernel library, an engine's own symbol, a kernel on the GPU

audio (nextcuda audio ...):
  nextcuda audio gen \"<description>\" --lyrics TEXT | --lyrics-file FILE [--seconds N] [--seed N] [--out FILE]
                                a song (MiniMax Music 3), in this process (inside the image)
  nextcuda audio serve [MODEL] [--wfe] [--port 8087] [--host H] [--out DIR]
                                the speech API (/v1/audio/speech: input = lyrics, instructions = description) in a
                                container (nextcuda-audio); --wfe: the web page at /
  nextcuda audio check <dump dir> [--stages ar,dit,voc,chunks]    the engine against a reference's dumps
  nextcuda audio engines        the architectures this build serves
  nextcuda audio selftest [--gpu N]  the audio kernel library, an engine's own symbol, a kernel on the GPU

3D (nextcuda model3d ... or nextcuda 3d ...):
  nextcuda model3d gen PICTURE [PICTURE:SIDE]... [--model ID] [--texture] [--seed N] [--faces N] [--out FILE.glb]
                                a mesh from a picture or several views (TRELLIS.2, Hunyuan3D, Pixal3D), in this process
  nextcuda model3d rig MESH.glb [--model ID] [--prompt \"the motion\"]   a skeleton and skin weights, or motion
  nextcuda model3d serve [MODEL] [--wfe] [--port 8088] [--out DIR]    the 3D API (/internal_api/model3d/generate, /rig) in a container
  nextcuda model3d tool decimate|remesh|uv|convert IN OUT [...]       the CPU mesh tools (no GPU)
  nextcuda model3d engines | selftest [--gpu N]

settings (environment, or NAME=value lines in nextcuda.conf beside the repository or ~/.config/nextcuda.conf):
  NS_MODELS        host directory with the model files, seen as /models                  (required for start)
  NS_MODEL         the model as seen in the container (default /models/glm53-iq2/GLM-5.3-Flash-Uncensored-IQ2-imatrix-MTP-ds4.gguf)
  NS_GPUS          GPUs, e.g. \"0 1\" (default all)
  NS_HOST, NS_PORT the OpenAI API and /internal_api/chat (default 127.0.0.1, 8085; 0.0.0.0 = the network, no password)
  NS_CORS          web pages that may call the API from a browser, beyond the loopback ones, e.g.
                   \"http://studio:8095\" (comma-separated; * = any)
  NS_CTX           tokens of context per session (default 65536), or one a session: 262144,32768 (one long, one short)
  NS_NAME          the model id clients see (glm-5.3-flash-uncensored)
  NS_EFFORT        default reasoning effort (low)        NS_NO_MTP=1   decode without the draft block
  NS_KV            the latent cache's form: q8 (default, 544 bytes a token and layer) or f16 (1,024)
  NS_PROMPT_CACHE_MIB   host memory for the prompt cache's checkpoints (default 4096; 0 = off)
  NS_CACHE_DIR, NS_CACHE_DISK_GIB, NS_CACHE_TTL_HOURS   checkpoints pushed out of memory (and those in it at a stop)
                   on disk (default ~/.cache/nextcuda/prompts, 32 GiB - 0 = none, 24 h unused before removal)
  NS_KEEP_REQUESTS ended requests the server keeps for ps and inspect (default 100)
  NS_PARALLEL      requests decoded together, each with a session of its own (default 2; 1 = one at a time)
  NS_MAX_TOKENS    the tokens a request without max_tokens may make (default: to the end of the context)
  NS_SOCKET_DIR    where the control socket lives (default $XDG_RUNTIME_DIR/nextcuda)
  NS_IMAGE, NS_CONTAINER_ENGINE   the image with the oneAPI runtime (localhost/nextcuda-build: ./build.sh image) and podman / docker
  NS_MOUNTS        more read-only directories for the container, host:inside[,host:inside] (another model folder, ...)
  NS_QW_*          the qwen4exp engine's settings, passed to the server (docs/engines.md): NS_QW_MTP (the draft
                   layer), NS_QW_EXPERT_PROFILE, NS_QW_CVEC / _LAYERS / _MODE / _DIR (a control vector), NS_QW_CHUNK";

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// The llm engines this program has, one a model architecture (llm/<arch>)
pub(crate) fn engines() -> Vec<EngineKind> {
    vec![nextcuda_llm_nemotronh::engine::kind(), nextcuda_llm_qwen35::kind(), nextcuda_llm_qwen35loop::kind(), nextcuda_llm_inkling2::kind(),
         nextcuda_llm_llama::kind(), nextcuda_llm_qwen4::kind(), nextcuda_llm_ergo::engine::kind(), nextcuda_llm_glm5next::kind(),
         nextcuda_llm_deepseek41::kind(), nextcuda_llm_ling3::kind(), nextcuda_llm_nemochonk::kind(), nextcuda_llm_museglimmer::kind()]
}

/// The architectures whose prompts run products on cuBLAS. It is opened at its first call, inside the first prompt; with
/// eager loading all of its kernels came with it: 1.2-1.8 s more on that prompt, and VRAM (Looped Qwen3.8 over a 3060
/// and a 5070 had no room left for its session). These load each kernel at its first launch.
/// (nemochonk calls cuBLAS too, but was not measured either way: as it was.)
const CUBLAS_PROMPTS: &[&str] = &["nemotron_h_moe", "qwen35", "qwen35_loop", "inkling2_loop", "inkling2"];

/// CUDA_MODULE_LOADING for an `llm` command (its arguments after `llm`), by the engine of the model file it names: LAZY
/// for CUBLAS_PROMPTS; EAGER for the rest, whose first prompt would pay each kernel's load (5070, 2026-12-26:
/// Janus-Pro-7B, 1,155 tokens 1,700 -> 2,865 tok/s; Qwen4-35B-A3B NVFP4, 1,133 tokens 1,575 -> 2,060). None when it names
/// no file (`llm start ID`): the process that opens the file decides, and must not inherit a choice made without it.
fn module_loading(args: &[String]) -> Option<&'static str> {
    let file = args.iter().skip(1).map(Path::new).find(|p| p.extension().is_some_and(|e| e == "gguf" || e == "basalt") && p.is_file())?;
    // (a file that does not open: its command says why)
    let g = Gguf::open(file).ok()?;
    let lazy = nextcuda_llm::kind_for(&engines(), &g).is_ok_and(|k| lazy_kernels(k.archs));
    Some(if lazy { "LAZY" } else { "EAGER" })
}

/// Whether an engine serving these architectures is one of CUBLAS_PROMPTS
fn lazy_kernels(archs: &[&str]) -> bool {
    archs.iter().any(|a| CUBLAS_PROMPTS.contains(a))
}

/// The engine for `f`'s architecture, loaded on `gpus` (nextcuda_llm::load)
fn load_engine<'g>(f: &'g Gguf, gpus: &[std::sync::Arc<nextcuda_core::Gpu>], o: LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>, String> {
    nextcuda_llm::load::load_engine(&engines(), engine_opts(), f, gpus, o, log)
}

/// The chat template of the engine serving `f`
fn chat_of(f: &Gguf) -> Result<nextcuda_llm::ChatFn, String> {
    Ok(nextcuda_llm::kind_for(&engines(), f)?.chat)
}

fn info(path: &Path) -> Result<(), String> {
    let f = Gguf::open(path).map_err(|e| e.0)?;
    println!("file     : {} ({} file{}, {:.2} GiB of tensors, {} tensors)", path.display(), f.paths.len(), if f.paths.len() > 1 { "s" } else { "" },
             gib(f.total_bytes()), f.tensors.len());
    let kinds = engines();
    let k = nextcuda_llm::kind_for(&kinds, &f)?;
    println!("engine   : {}", k.name);
    print!("{}", (k.info)(&f)?);
    Ok(())
}

/// MemAvailable, bytes.
fn host_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map_or(0, |kb| kb * 1024)
}

/// `nextcuda silo [ARCH]`: each GPU as a variant's match rule reads it (and its id in the gate's baselines: `card N ID
/// {json}` lines), and per silo (or ARCH's) the variant each GPU takes - `silo ARCH GPU N: NAME` / `default` lines, the
/// variant's settings under it (tooling/gate.sh reads them). No GPU is opened.
fn silo_cmd(args: &[String]) -> Result<(), String> {
    let e = |x: nextcuda_core::Error| x.0;
    let api = nextcuda_core::api().map_err(e)?;
    let n = nextcuda_core::gpus().map_err(e)?.len();
    let devs: Vec<nextcuda_core::variant::DeviceInfo> = (0..n).map(|i| api.device_info(i)).collect::<Result<_, _>>()?;
    for d in &devs {
        println!("GPU {}: {}, {} SMs at {} MHz, {}, compute capability {}", d.index, d.name, d.units, d.mhz,
                 d.vram_mb.map_or("memory not reported".into(), |m| format!("{m} MiB")),
                 d.cc.map_or("?".into(), |c| format!("{}.{}", c / 10, c % 10)));
    }
    for d in &devs {
        println!("card {} {} {}", d.index, d.card_id(), d.to_json());
    }
    // the silos: libnextcuda-<arch>.so (and its variants libnextcuda-<arch>@<name>.so) beside the kind's library
    let dir = api.silo_dir();
    let mut archs: Vec<String> = match args.first() {
        Some(a) => vec![a.clone()],
        None => {
            let mut v: Vec<String> = std::fs::read_dir(&dir).into_iter().flatten().flatten()
                .filter_map(|f| f.file_name().to_str()?.strip_prefix("libnextcuda-")?.strip_suffix(".so").map(|r| r.split('@').next().unwrap_or(r).to_string()))
                .collect();
            v.sort();
            v.dedup();
            v
        }
    };
    archs.retain(|a| !a.is_empty());
    if archs.is_empty() {
        println!("no silo in {}", dir.display());
    }
    let force = std::env::var("NS_SILO_VARIANT").ok().filter(|v| !v.trim().is_empty());
    for arch in archs {
        let vs = api.silo_variants(&api.silo_name(&arch))?;
        if vs.is_empty() {
            println!("silo {arch}: no variants (every GPU takes the default silo)");
        }
        for d in &devs {
            if let Some(w) = nextcuda_core::variant::ambiguity(&vs, std::slice::from_ref(d), force.as_deref()) {
                println!("{w} (silo {arch})");
            }
            match nextcuda_core::variant::choose(&vs, std::slice::from_ref(d), force.as_deref())? {
                Some(v) => {
                    println!("silo {arch} GPU {}: {} - {}", d.index, v.name, v.manifest.description);
                    if !v.manifest.settings.is_empty() {
                        let s: Vec<String> = v.manifest.settings.iter().map(|(k, x)| format!("{k}={x}")).collect();
                        println!("  settings (the engine's defaults where every GPU it loads on takes {}): {}", v.name, s.join(", "));
                    }
                }
                None => println!("silo {arch} GPU {}: default", d.index),
            }
        }
    }
    Ok(())
}

fn gpus() -> Result<(), String> {
    use nextcuda_core::{DevBuf, Gpu, HostBuf};
    use std::time::Instant;
    let e = |x: nextcuda_core::Error| x.0;
    let list = nextcuda_core::gpus().map_err(e)?;
    if list.is_empty() {
        return Err("no Level Zero GPU".into());
    }
    let mut open = Vec::new();
    for (i, name) in &list {
        let g = Gpu::open(*i).map_err(e)?;
        let (total, free) = g.memory().map_err(e)?;
        let units = nextcuda_core::gpu_units(*i).map_or(String::new(), |(u, m)| format!(", {u} compute units at {m} MHz"));
        let link = nextcuda_core::pcie_link(*i).map_or(String::new(), |l| format!(", PCIe {l}"));
        println!("GPU {i}: {name}, {:.1} GiB{}{units}{link}", gib(total), free.map_or(String::new(), |f| format!(" ({:.1} GiB free)", gib(f))));
        open.push(g);
    }
    // copies: 256 MiB through pinned memory, each way, checked
    const N: usize = 256 << 20;
    for g in &open {
        let d = DevBuf::new(g, N).map_err(e)?;
        let mut h = HostBuf::new(g, N).map_err(e)?;
        for (i, b) in h.as_mut_slice().iter_mut().enumerate() {
            *b = (i * 7 + g.index) as u8;
        }
        let t = Instant::now();
        d.write(0, h.as_slice()).map_err(e)?;
        g.sync().map_err(e)?;
        let up = N as f64 / t.elapsed().as_secs_f64() / 1e9;
        let mut back = HostBuf::new(g, N).map_err(e)?;
        let t = Instant::now();
        d.read(0, back.as_mut_slice()).map_err(e)?;
        let down = N as f64 / t.elapsed().as_secs_f64() / 1e9;
        let ok = back.as_slice() == h.as_slice();
        println!("GPU {}: 256 MiB to the GPU {up:.1} GB/s, back {down:.1} GB/s, {}", g.index, if ok { "identical" } else { "DIFFERENT" });
        if !ok {
            return Err(format!("GPU {}: the round trip changed the data", g.index));
        }
    }
    // GPU to GPU, through host memory
    if open.len() > 1 {
        let (a, b) = (&open[0], &open[1]);
        let (src, dst) = (DevBuf::new(a, N).map_err(e)?, DevBuf::new(b, N).map_err(e)?);
        let mut h = HostBuf::new(a, N).map_err(e)?;
        for (i, x) in h.as_mut_slice().iter_mut().enumerate() {
            *x = (i * 13) as u8;
        }
        src.write(0, h.as_slice()).map_err(e)?;
        a.sync().map_err(e)?;
        let mut staging = vec![0u8; N];
        let t = Instant::now();
        dst.copy_from_peer(&src, &mut staging).map_err(e)?;
        let rate = N as f64 / t.elapsed().as_secs_f64() / 1e9;
        let mut back = vec![0u8; N];
        dst.read(0, &mut back).map_err(e)?;
        let ok = back == h.as_slice();
        println!("GPU 0 -> GPU 1: 256 MiB through host memory {rate:.1} GB/s, {}", if ok { "identical" } else { "DIFFERENT" });
        if !ok {
            return Err("the GPU-to-GPU copy changed the data".into());
        }
    }
    // device memory must not cost host memory (a context spanning both GPUs made xe mirror it); 1 GiB a card,
    // small enough beside a loaded model (a card past its memory spills, and on this box that can livelock)
    let before = host_available();
    let held: Vec<DevBuf> = open.iter().map(|g| {
        let b = DevBuf::new(g, 1 << 30)?;
        b.fill(1)?;
        g.sync()?;
        Ok(b)
    }).collect::<Result<_, nextcuda_core::Error>>().map_err(e)?;
    std::thread::sleep(std::time::Duration::from_millis(500));
    let after = host_available();
    let used = before.saturating_sub(after);
    println!("{} GiB of device memory (1 a card) took {:.2} GiB of host memory{}", held.len(), gib(used),
             if used < 1 << 29 { " - no mirror" } else { " - MIRRORED" });
    if used >= 1 << 29 {
        return Err("device memory is being mirrored into host RAM".into());
    }
    Ok(())
}

/// (cosine, relative L2 error, max |a - b|)
fn compare(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let (mut ab, mut aa, mut bb, mut dd, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
        dd += (x - y) * (x - y);
        mx = mx.max((x - y).abs());
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-30), (dd / bb.max(1e-30)).sqrt(), mx)
}

fn check(model: &Path, dump: &Path, gpus: &[usize]) -> Result<(), String> {
    use std::collections::BTreeMap;
    let e = |x: nextcuda_core::Error| x.0;
    let f = Gguf::open(model).map_err(|e| e.0)?;
    let read = |n: &str| std::fs::read_to_string(dump.join(n)).map_err(|e| format!("{}: {e}", dump.join(n).display()));
    let tokens: Vec<u32> = read("tokens.txt")?.split_whitespace().map(|t| t.parse().map_err(|_| format!("token {t}"))).collect::<Result<_, _>>()?;
    let want_next: Option<u32> = read("next.txt").ok().and_then(|s| s.trim().parse().ok());
    // name -> element count (the last line of a name wins: its file holds the last write)
    let mut index: BTreeMap<String, usize> = BTreeMap::new();
    for line in read("index.tsv")?.lines() {
        let c: Vec<&str> = line.split('\t').collect();
        if c.len() >= 6 {
            let n: usize = c[2..6].iter().map(|v| v.parse::<usize>().unwrap_or(1)).product();
            index.insert(c[0].to_string(), n);
        }
    }
    let gs: Vec<std::sync::Arc<nextcuda_core::Gpu>> = gpus.iter().map(|i| nextcuda_core::Gpu::open(*i)).collect::<Result<_, _>>().map_err(e)?;
    for g in &gs {
        println!("gpu      : {} ({})", g.name, g.index);
    }
    let mut log = |l: String| println!("load     : {l}");
    // one GPU: no host mirror (bring-up); several: the mirror as generate has it (a long prompt touches every expert)
    let mirror = if gs.len() == 1 { Some(0) } else { None };
    let eng = load_engine(&f, &gs, LoadOptions { expert_bytes: None, mirror_bytes: mirror, draft: false, kv: (tokens.len() + 8, 2) }, &mut log)?;
    println!("load     : {:.2} GiB in {:.1} s", gib(eng.load_bytes()), eng.load_seconds());
    println!("prompt   : {} tokens {:?}", tokens.len(), tokens);
    println!("{:<26} {:>10} {:>10} {:>10}", "tensor", "cosine", "rel err", "max diff");
    let mut worst: (f64, String) = (1.0, String::new());
    let t0 = std::time::Instant::now();
    // a prompt longer than a chunk: all but the last chunk first, then the last one compared - its rows against the
    // reference's last rows (the dump holds the whole prompt when llama.cpp ran it as one ubatch)
    let total = tokens.len();
    let last = total - (total - 1) % eng.prefill_chunk() - 1;
    let tc = total - last;
    let mut tap = |name: &str, b: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> {
        let Some(&n) = index.get(name) else { return Ok(()) };
        let mine = b.to_f32()?;
        // NS_CHECK_SAVE=DIR: this engine's tensors too, as <name>.f32 (for a closer look than a cosine)
        if let Ok(dir) = std::env::var("NS_CHECK_SAVE") {
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{name}.f32")), mine.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        }
        let path = dump.join(format!("{name}.f32"));
        let raw = std::fs::read(&path).map_err(|x| nextcuda_core::Error(format!("{}: {x}", path.display())))?;
        let theirs: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if theirs.len() != n {
            println!("{name:<26} the reference file holds {} values, its index {n}", theirs.len());
            return Ok(());
        }
        // per-token tensors: the reference has `total` rows (or one: the head), mine the last chunk's
        let (mine, theirs): (&[f32], &[f32]) = if n % total == 0 && total > tc && mine.len() >= n / total * tc {
            let row = n / total;
            (&mine[..row * tc], &theirs[row * (total - tc)..])
        } else if mine.len() >= n {
            (&mine[..n], &theirs[..])
        } else {
            println!("{name:<26} sizes differ: mine {}, the reference {n}", mine.len());
            return Ok(());
        };
        let (cos, rel, mx) = compare(mine, theirs);
        println!("{name:<26} {cos:>10.6} {rel:>10.2e} {mx:>10.3e}");
        if cos < worst.0 {
            worst = (cos, name.to_string());
        }
        Ok(())
    };
    let mut sess = eng.session(tokens.len().max(16)).map_err(e)?;
    if last > 0 {
        let mut quiet = |_: &str, _: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> { Ok(()) };
        eng.feed(&mut sess, &tokens[..last], &mut quiet).map_err(e)?;
        println!("prefix   : {last} tokens fed, comparing the last {tc} (positions {last}-{})", total - 1);
    }
    let logits = eng.forward(&mut sess, &tokens[last..], &mut tap).map_err(e)?;
    let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
    let vocab = f.meta("tokenizer.ggml.tokens").and_then(|v| v.as_array());
    let word = |id: u32| vocab.and_then(|v| v.get(id as usize)).and_then(|v| v.as_str()).unwrap_or("?").replace('\u{120}', " ").to_string();
    println!("forward  : {:.1} s", t0.elapsed().as_secs_f64());
    // the same prompt incrementally: all but the last token, then the last alone (decode's path)
    if tokens.len() > 1 && tokens.len() <= eng.prefill_chunk() {
        let mut none = |_: &str, _: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> { Ok(()) };
        let mut s2 = eng.session(tokens.len()).map_err(e)?;
        eng.forward(&mut s2, &tokens[..tokens.len() - 1], &mut none).map_err(e)?;
        let inc = eng.forward(&mut s2, &tokens[tokens.len() - 1..], &mut none).map_err(e)?;
        let (cos, rel, _) = compare(&inc, &logits);
        println!("decode   : the last token alone after the rest: logits cosine {cos:.7}, rel err {rel:.2e} against the whole prompt at once");
    }
    println!("worst    : {} (cosine {:.6})", worst.1, worst.0);
    println!("next     : {best} {:?}{}", word(best), want_next.map_or(String::new(), |w| format!(", the reference {w} {:?}{}", word(w),
                                                         if w == best { " - the same" } else { " - DIFFERENT" })));
    // how close the call is: the top logits, and where the reference's token stands
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    let top: Vec<String> = order.iter().take(5).map(|&i| format!("{:?} {:.3}", word(i as u32), logits[i])).collect();
    println!("top      : {}{}", top.join(", "), want_next.map_or(String::new(), |w| format!("; the reference's token {:.3}", logits[w as usize])));
    Ok(())
}

/// `nextcuda tokenize <model.gguf> <text>`: the ids and their pieces (special tokens parsed).
fn tokenize(model: &Path, text: &str) -> Result<(), String> {
    let f = Gguf::open(model).map_err(|e| e.0)?;
    let t = nextcuda_tok::Tokenizer::from_gguf(&f)?;
    let ids = t.encode(text);
    println!("{} tokens: {:?}", ids.len(), ids);
    for id in &ids {
        println!("  {id:>7} {:?}", t.decode(&[*id]));
    }
    let back = t.decode(&ids);
    println!("round trip: {}", if back == text { "identical" } else { "DIFFERENT" });
    Ok(())
}

/// A sampler for `Engine::step` at a temperature and top-p: speculative sampling of the drafts (nextcuda-llm's Sampler)
pub(crate) struct TempSampler<'a> {
    pub temp: f32,
    pub top_p: f32,
    pub rng: &'a mut Rng,
    /// draws on the GPU (Sampler::device) from this seed
    pub seed: u64,
    /// --top N: each step's N likeliest tokens and their log-probabilities on stderr (a reference to compare with)
    pub top: usize,
}

impl nextcuda_llm::Sampler for TempSampler<'_> {
    fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.top > 0 {
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + logits.iter().map(|x| ((x - mx) as f64).exp()).sum::<f64>().ln() as f32;
            let mut ix: Vec<usize> = (0..logits.len()).collect();
            ix.select_nth_unstable_by(self.top, |a, b| logits[*b].total_cmp(&logits[*a]));
            ix.truncate(self.top);
            ix.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            eprintln!("[top] {}", ix.iter().map(|i| format!("{i}:{:.3}", logits[*i] - lse)).collect::<Vec<_>>().join(" "));
        }
        sample(logits, self.temp, self.top_p, self.rng)
    }
    fn dist(&mut self, logits: &[f32]) -> Option<Vec<(u32, f32)>> {
        dist(logits, self.temp, self.top_p)
    }
    fn uniform(&mut self) -> f32 {
        self.rng.next_f32()
    }
    fn greedy(&self) -> bool {
        self.temp <= 0.0 && self.top == 0
    }
    fn device(&self) -> Option<nextcuda_llm::DeviceSampling> {
        (self.temp > 0.0 && self.top == 0).then_some(nextcuda_llm::DeviceSampling { temperature: self.temp, top_p: self.top_p, seed: self.seed })
    }
}

/// `nextcuda generate <model.gguf> --prompt TEXT [--effort low|high|max] [--max N] [--temp T] [--top-p P] [--gpu N]`
/// A language model's file, and NS_GGUF_SIDECAR's (paths split by ':'): further files whose tensors join the model's -
/// e.g. llamAmpere's Qwen4 files keep the per-layer embedding table in a file of its own (a card names it as a file
/// and passes `{key}`). The metadata stays the model's.
fn open_llm(path: &Path) -> Result<Gguf, nextcuda_gguf::Error> {
    let extra: Vec<std::path::PathBuf> = std::env::var("NS_GGUF_SIDECAR").map(|v| v.split(':').filter(|p| !p.is_empty()).map(Into::into).collect()).unwrap_or_default();
    Gguf::open_with(path, &extra)
}

fn generate(args: &[String]) -> Result<(), String> {
    use std::io::Write;
    let e = |x: nextcuda_core::Error| x.0;
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let model = args.get(1).ok_or("generate <model.gguf> --prompt ...")?;
    // --ids FILE: the prompt as token ids (comma-separated, the chat template already in them - Strata's bench files)
    let ids_file = opt("--ids");
    // --ignore-eos: the full --max tokens whatever is generated (a bench's fixed output length)
    let ignore_eos = args.iter().any(|a| a == "--ignore-eos");
    // --prompt-files A,B,...: each file's prompt in turn in one load (a fresh session each; the experts' VRAM placement
    // carried from one to the next, as a server's), a summary line each
    let multi: Option<Vec<String>> = opt("--prompt-files").map(|v| v.split(',').map(String::from).collect());
    let prompt = match (opt("--prompt-file").or_else(|| multi.as_ref().map(|m| m[0].clone())), &ids_file) {
        (_, Some(_)) => String::new(),
        (Some(f), None) => std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?,
        (None, None) => opt("--prompt").ok_or("--prompt TEXT, --prompt-file PATH or --ids FILE")?,
    };
    let effort = nextcuda_tok::Effort::parse(&opt("--effort").unwrap_or_else(|| "default".into())).ok_or("--effort none|low|medium|high|max (default: the template's own)")?;
    let max: usize = opt("--max").and_then(|v| v.parse().ok()).unwrap_or(256);
    let temp: f32 = opt("--temp").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let top_p: f32 = opt("--top-p").and_then(|v| v.parse().ok()).unwrap_or(0.95);
    let gpus: Vec<usize> = opt("--gpu").unwrap_or_else(|| "0".into()).split(',').map(|v| v.trim().parse().map_err(|_| format!("--gpu {v}: a GPU number"))).collect::<Result<_, _>>()?;
    let f = open_llm(Path::new(model)).map_err(|e| e.0)?;
    let tok = nextcuda_tok::Tokenizer::from_gguf(&f)?;
    let ids = match &ids_file {
        Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?
            .split([',', ' ', '\n']).filter(|v| !v.trim().is_empty())
            .map(|v| v.trim().parse::<u32>().map_err(|_| format!("{p}: {v:?} is not a token id")))
            .collect::<Result<Vec<u32>, String>>()?,
        None => tok.encode(&chat_of(&f)?(&[nextcuda_tok::Message { role: "user", content: &prompt, ..Default::default() }], effort, &[])),
    };
    // --prompt-ids-out FILE: the prompt's token ids written (comma-separated) and nothing run - the same ids for another
    // engine (Basalt's --tokens-file) or a later --ids
    if let Some(f) = opt("--prompt-ids-out") {
        std::fs::write(&f, ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).map_err(|x| format!("{f}: {x}"))?;
        eprintln!("[{} prompt tokens written to {f}]", ids.len());
        return Ok(());
    }
    let gs: Vec<std::sync::Arc<nextcuda_core::Gpu>> = gpus.iter().map(|i| nextcuda_core::Gpu::open(*i)).collect::<Result<_, _>>().map_err(e)?;
    let expert_gib: Option<f64> = opt("--expert-gib").and_then(|v| v.parse().ok());
    let mirror_gib: Option<f64> = opt("--mirror-gib").and_then(|v| v.parse().ok());
    let mut log = |l: String| eprintln!("[{l}]");
    let mtp = !args.iter().any(|a| a == "--no-mtp");
    // --ctx N: the session's context (default the prompt and --max: the server's sessions are larger)
    let ctx = opt("--ctx").and_then(|v| v.parse().ok()).unwrap_or(ids.len() + max + 1).max(ids.len() + max + 1);
    let chat = chat_of(&f)?;
    let multi_ids: Vec<Vec<u32>> = match &multi {
        Some(m) => m.iter().map(|p| std::fs::read_to_string(p).map_err(|x| format!("{p}: {x}"))
            .map(|t| tok.encode(&chat(&[nextcuda_tok::Message { role: "user", content: &t, ..Default::default() }], effort, &[]))))
            .collect::<Result<Vec<_>, String>>()?,
        None => Vec::new(),
    };
    // (--maxes N,M,...: each prompt's own --max)
    let maxes: Vec<usize> = opt("--maxes").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let ctx = multi_ids.iter().enumerate().map(|(i, v)| v.len() + maxes.get(i).copied().unwrap_or(max) + 1).fold(ctx, usize::max);
    let eng = load_engine(&f, &gs, LoadOptions { expert_bytes: expert_gib.map(|x| (x * (1u64 << 30) as f64) as usize),
                                                 mirror_bytes: mirror_gib.map(|x| (x * (1u64 << 30) as f64) as usize), draft: mtp,
                                                 kv: (ctx, 1) }, &mut log)?;
    eprintln!("[{} on {}, {} prompt tokens, loaded in {:.1} s]", f.meta("general.name").and_then(|v| v.as_str()).unwrap_or("?"),
              gs.iter().map(|g| g.name.as_str()).collect::<Vec<_>>().join(" + "), ids.len(), eng.load_seconds());
    let mut none = |_: &str, _: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> { Ok(()) };
    if !multi_ids.is_empty() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        // --seed S: each prompt sampled from the same start (as a run of its own), so that runs of the same prompt in one
        // load compare token for token; else one generator through them all
        let seed: Option<u64> = opt("--seed").and_then(|v| v.parse().ok());
        for (pi, ids) in multi_ids.iter().enumerate() {
            let mut sess = eng.session(ctx).map_err(e)?;
            let t0 = std::time::Instant::now();
            let logits = eng.feed(&mut sess, ids, &mut none).map_err(e)?;
            let prefill = t0.elapsed().as_secs_f64();
            if seed.is_some() {
                rng = Rng(0x9E3779B97F4A7C15);
            }
            let mut draw = TempSampler { temp, top_p, rng: &mut rng, seed: seed.unwrap_or(1), top: 0 };
            let mut dec = eng.decoder(logits, mtp);
            dec.set_context(ids);
            let t1 = std::time::Instant::now();
            let mut gen: Vec<u32> = Vec::new();
            let mut steps = 0usize;
            let max = maxes.get(pi).copied().unwrap_or(max);
            'mg: while gen.len() < max {
                steps += 1;
                for next in eng.step(&mut sess, &mut dec, &mut draw, &mut none).map_err(e)? {
                    if (!ignore_eos && tok.stop.contains(&next)) || gen.len() >= max {
                        break 'mg;
                    }
                    gen.push(next);
                }
            }
            let dt = t1.elapsed().as_secs_f64();
            println!("=== {} ===\n{}", multi.as_ref().unwrap()[pi], String::from_utf8_lossy(&tok.decode_bytes(&gen)));
            let (drafted, accepted) = dec.drafts();
            let (ng_drafted, ng_accepted) = dec.lookup_drafts();
            eprintln!("[prompt {} tokens in {prefill:.1} s ({:.1} tok/s); {} generated in {dt:.1} s ({:.2} tok/s) in {steps} steps; drafts {accepted} of {drafted} accepted{}]",
                      ids.len(), ids.len() as f64 / prefill, gen.len(), gen.len() as f64 / dt.max(1e-9),
                      if ng_drafted > 0 { format!(" (prompt lookup {ng_accepted} of {ng_drafted})") } else { String::new() });
            // --ids-out FILE: each prompt's generated ids in FILE.N (N its place in --prompt-files)
            if let Some(f) = opt("--ids-out") {
                let f = format!("{f}.{pi}");
                std::fs::write(&f, gen.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).map_err(|x| format!("{f}: {x}"))?;
            }
            drop(dec);
        }
        for line in eng.report(0) {
            eprintln!("{line}");
        }
        return Ok(());
    }
    let mut sess = eng.session(ctx).map_err(e)?;
    let t0 = std::time::Instant::now();
    let logits = eng.feed(&mut sess, &ids, &mut none).map_err(e)?;
    let prefill = t0.elapsed().as_secs_f64();
    // --rows-bench: after the prompt, passes of 1..8 rows (the prompt's tokens again; the session moves on), each timed -
    // what a verify pass of that many rows costs
    if args.iter().any(|a| a == "--rows-bench") {
        // (NS_ROWS_BENCH: these row counts instead, e.g. "1,2" or "1,16,32")
        let counts: Vec<usize> = std::env::var("NS_ROWS_BENCH").ok().map_or((1..=8).collect(), |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
        for t in counts {
            let rows: Vec<u32> = ids.iter().cycle().take(t).copied().collect();
            let mut ms = Vec::new();
            for i in 0..8 {
                let t1 = std::time::Instant::now();
                eng.forward_rows(&mut sess, &rows, t, &mut none).map_err(e)?;
                if i >= 2 {
                    ms.push(t1.elapsed().as_secs_f64() * 1e3);
                }
            }
            ms.sort_by(f64::total_cmp);
            eprintln!("[rows-bench: {t} rows a pass: {:.2} ms (median of {}; min {:.2})]", ms[ms.len() / 2], ms.len(), ms[0]);
        }
        for line in eng.report(0) {
            eprintln!("{line}");
        }
        return Ok(());
    }
    // --score FILE: the text teacher-forced after the prompt, each next token's distribution kept: --dump OUT writes
    // them (float32 rows), --ref OUT compares with ones written before (a cache type against another: KL, top-1, perplexity)
    // (--score-ids FILE: the tokens as ids, comma-separated - a generation's --ids-out, with no re-tokenizing)
    let score_ids = opt("--score-ids");
    if let Some(sf) = opt("--score").or(score_ids.clone()) {
        let text = std::fs::read_to_string(&sf).map_err(|x| format!("{sf}: {x}"))?;
        let sc: Vec<u32> = if score_ids.is_some() {
            text.split([',', ' ', '\n']).filter(|v| !v.trim().is_empty()).map(|v| v.trim().parse::<u32>().map_err(|_| format!("{sf}: {v:?} is not a token id")))
                .collect::<Result<_, _>>()?
        } else {
            tok.encode(&text)
        };
        let n = sc.len().min(opt("--score-max").and_then(|v| v.parse().ok()).unwrap_or(256));
        let mut rows: Vec<Vec<f32>> = vec![logits];
        let mut at = 0;
        // NS_SCORE_STEP: the rows a scoring pass (64; 16 or fewer: decode's and verify's kernels)
        let step = std::env::var("NS_SCORE_STEP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64).max(1);
        while at + 1 < n {
            let end = (at + step).min(n - 1);
            rows.extend(eng.forward_rows(&mut sess, &sc[at..end], end - at, &mut none).map_err(e)?);
            at = end;
        }
        // rows[i] predicts sc[i]
        let lsm = |l: &[f32]| -> Vec<f64> {
            let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let z: f64 = l.iter().map(|v| (*v as f64 - m).exp()).sum::<f64>().ln() + m;
            l.iter().map(|v| *v as f64 - z).collect()
        };
        let argmax = |l: &[f32]| l.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
        let nll: f64 = rows.iter().zip(&sc).map(|(r, y)| -lsm(r)[*y as usize]).sum::<f64>() / n as f64;
        eprintln!("[score: {n} tokens, perplexity {:.4}]", nll.exp());
        if let Some(out) = opt("--dump") {
            let mut b = Vec::with_capacity(rows.len() * rows[0].len() * 4);
            for r in &rows {
                for v in r {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(&out, b).map_err(|x| format!("{out}: {x}"))?;
        }
        if let Some(rf) = opt("--ref") {
            let raw = std::fs::read(&rf).map_err(|x| format!("{rf}: {x}"))?;
            let v = rows[0].len();
            let (mut kl, mut top1, mut rnll, mut kmax) = (0f64, 0usize, 0f64, 0f64);
            for (i, r) in rows.iter().enumerate() {
                let refr: Vec<f32> = raw[i * v * 4..(i + 1) * v * 4].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let (p, q) = (lsm(&refr), lsm(r));
                let k: f64 = p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum();
                kl += k;
                kmax = kmax.max(k);
                top1 += (argmax(&refr) == argmax(r)) as usize;
                rnll -= p[sc[i] as usize];
            }
            let m = rows.len() as f64;
            eprintln!("[against {rf}: KL mean {:.5} max {:.4}, top-1 the same {:.1}%, perplexity {:.4} (the reference's {:.4})]", kl / m, kmax,
                      100.0 * top1 as f64 / m, nll.exp(), (rnll / m).exp());
        }
        return Ok(());
    }
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let seed: u64 = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
    let top: usize = opt("--top").and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut draw = TempSampler { temp, top_p, rng: &mut rng, seed, top };
    let mut dec = eng.decoder(logits, mtp);
    dec.set_context(&ids);
    let mut pending: Vec<u8> = Vec::new();
    let mut out = std::io::stdout();
    // Mistral's bracket tags (NemoChonk's template ends at `[/INST]`): the model opens its thinking itself with `[THINK]`,
    // shown as `<think>` (and `[/THINK]` as `</think>`)
    let bracket = ids_file.is_none() && tok.decode(&ids[ids.len().saturating_sub(4)..]).ends_with("[/INST]");
    // the template has opened the thinking in the prompt; with --effort none it is closed there already
    if effort != nextcuda_tok::Effort::Off && !bracket {
        print!("<think>");
    }
    let t1 = std::time::Instant::now();
    let mut n = 0;
    // --ids-out FILE: the generated token ids, comma-separated (a reference's greedy tokens to compare with)
    let mut gen_ids: Vec<u32> = Vec::new();
    'gen: while n < max {
        for next in eng.step(&mut sess, &mut dec, &mut draw, &mut none).map_err(e)? {
            if (!ignore_eos && tok.stop.contains(&next)) || n >= max {
                break 'gen;
            }
            n += 1;
            gen_ids.push(next);
            pending.extend(tok.decode_bytes(&[next]));
            // print what is valid UTF-8 so far; keep a cut character for the next token
            let valid = match std::str::from_utf8(&pending) {
                Ok(s) => s.len(),
                Err(err) => err.valid_up_to(),
            };
            let shown = String::from_utf8_lossy(&pending[..valid]);
            if bracket {
                print!("{}", shown.replace("[THINK]", "<think>").replace("[/THINK]", "</think>"));
            } else {
                print!("{shown}");
            }
            pending.drain(..valid);
            let _ = out.flush();
        }
    }
    println!("{}", String::from_utf8_lossy(&pending));
    let dt = t1.elapsed().as_secs_f64();
    if let Some(f) = opt("--ids-out") {
        std::fs::write(&f, gen_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).map_err(|x| format!("{f}: {x}"))?;
    }
    for line in eng.report(n) {
        eprintln!("{line}");
    }
    // the experts this run asked for, for the next load's VRAM fill (as the server writes it when it stops)
    if let Ok(p) = std::env::var("NS_EXPERT_PROFILE") {
        match eng.save_profile(Path::new(&p)) {
            Ok(k) => eprintln!("[expert profile: {k} experts written to {p}]"),
            Err(x) => eprintln!("[expert profile: writing {p} failed: {x}]"),
        }
    }
    let x = eng.expert_stats();
    let (drafted, accepted) = dec.drafts();
    eprintln!("[prompt {} tokens in {prefill:.1} s ({:.1} tok/s); {n} generated in {dt:.1} s ({:.2} tok/s); drafts {accepted} of {drafted} accepted; experts: {} VRAM hits, {} read from host memory by prompt passes, {} swapped in ({} of them from host memory), {} prefetched ({} of them asked for)]",
              ids.len(), ids.len() as f64 / prefill, n as f64 / dt.max(1e-9), x.vram_hits, x.read_direct, x.swapped_in, x.from_host, x.prefetched, x.prefetch_used);
    let (ng_drafted, ng_accepted) = dec.lookup_drafts();
    if ng_drafted > 0 {
        eprintln!("[prompt lookup: {ng_accepted} of {ng_drafted} drafts accepted]");
    }
    Ok(())
}

/// `nextcuda kernels <model.gguf> [--gpu N]`: each stored weight type of the file through the decode kernels against
/// the exact path (expand to float32, multiply), on a real matrix of that type; and the decode kernel's rate.
fn kernels(model: &Path, gpu: usize) -> Result<(), String> {
    let f = Gguf::open(model).map_err(|e| e.0)?;
    let kinds = engines();
    let k = nextcuda_llm::kind_for(&kinds, &f)?;
    (k.kernels.ok_or(format!("{} has no kernel test", k.name))?)(model, gpu)
}

/// `nextcuda spec-check`: greedy decode one token at a time (the reference), then the same tokens as 2-row verify
/// passes each rolled back to its first row; every row's logits against the reference's at that position.
/// `nextcuda batch-check <model.gguf> [--prompts "a|b|c"] [--n N] [--gpu 1,0]`: several conversations decoded
/// together (`forward_batch`) against each decoded alone - the same greedy tokens, the logits' largest difference -
/// and the speed of both.
fn batch_check(args: &[String]) -> Result<(), String> {
    let e = |x: nextcuda_core::Error| x.0;
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let model = args.get(1).ok_or("batch-check <model.gguf> ...")?;
    let prompts: Vec<String> = opt("--prompts")
        .unwrap_or_else(|| "Write a haiku about rivers.|Explain TCP slow start.|List five prime numbers and why.|What is a monad?".into())
        .split('|').map(String::from).collect();
    let n: usize = opt("--n").and_then(|v| v.parse().ok()).unwrap_or(32);
    let gpus: Vec<usize> = opt("--gpu").unwrap_or_else(|| "1,0".into()).split(',').map(|v| v.trim().parse().map_err(|_| format!("--gpu {v}"))).collect::<Result<_, _>>()?;
    let f = open_llm(Path::new(model)).map_err(|e| e.0)?;
    let tok = nextcuda_tok::Tokenizer::from_gguf(&f)?;
    let chat = chat_of(&f)?;
    let ids: Vec<Vec<u32>> = prompts.iter()
        .map(|p| tok.encode(&chat(&[nextcuda_tok::Message { role: "user", content: p, ..Default::default() }], nextcuda_tok::Effort::Default, &[])))
        .collect();
    let ctx = ids.iter().map(|v| v.len()).max().unwrap_or(0) + n + 8;
    let gs: Vec<std::sync::Arc<nextcuda_core::Gpu>> = gpus.iter().map(|i| nextcuda_core::Gpu::open(*i)).collect::<Result<_, _>>().map_err(e)?;
    let mut log = |l: String| eprintln!("[{l}]");
    let mtp = args.iter().any(|a| a == "--mtp"); // the draft block loaded (it is not used here; its experts take store slots)
    let eng = load_engine(&f, &gs, LoadOptions { expert_bytes: None, mirror_bytes: None, draft: mtp, kv: (ctx, prompts.len() + 1) }, &mut log)?;
    let mut none = |_: &str, _: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> { Ok(()) };
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i) as u32;
    // alone: each conversation, one token a pass
    let mut solo_toks: Vec<Vec<u32>> = Vec::new();
    let mut solo_logits: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut solo_s = 0.0;
    // --no-solo: the batch alone (its profile; the tokens are then taken greedily from the batch itself)
    let solo = !args.iter().any(|a| a == "--no-solo");
    for p in ids.iter().filter(|_| solo) {
        let mut s = eng.session(ctx).map_err(e)?;
        let mut l = eng.feed(&mut s, p, &mut none).map_err(e)?;
        let (mut ts, mut ls) = (Vec::new(), Vec::new());
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            let t = argmax(&l);
            ts.push(t);
            l = eng.forward(&mut s, &[t], &mut none).map_err(e)?;
            ls.push(l.clone());
        }
        solo_s += t0.elapsed().as_secs_f64();
        solo_toks.push(ts);
        solo_logits.push(ls);
    }
    // together
    let mut sess: Vec<nextcuda_llm::Session> = Vec::new();
    let mut last: Vec<Vec<f32>> = Vec::new();
    for p in &ids {
        let mut s = eng.session(ctx).map_err(e)?;
        last.push(eng.feed(&mut s, p, &mut none).map_err(e)?);
        sess.push(s);
    }
    let mut worst = 0f32;
    let mut differ = 0;
    let t0 = std::time::Instant::now();
    for step in 0..n {
        let toks: Vec<u32> = last.iter().map(|l| argmax(l)).collect();
        if solo {
            for (b, t) in toks.iter().enumerate() {
                if *t != solo_toks[b][step] {
                    differ += 1;
                }
            }
        }
        // each session takes the token its own run took, so the comparison stays aligned
        let feed: Vec<u32> = if solo { (0..ids.len()).map(|b| solo_toks[b][step]).collect() } else { toks.clone() };
        let mut refs: Vec<&mut nextcuda_llm::Session> = sess.iter_mut().collect();
        last = eng.forward_batch(&mut refs, &feed, &mut none).map_err(e)?;
        for (b, l) in last.iter().enumerate().filter(|_| solo) {
            let r = &solo_logits[b][step];
            worst = worst.max(l.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
        }
    }
    let batch_s = t0.elapsed().as_secs_f64();
    let b = ids.len();
    println!("{b} conversations, {n} tokens each: alone {:.2} tok/s (each, {:.1} s in all); together {:.2} tok/s in all ({:.2} each)",
             n as f64 * b as f64 / solo_s, solo_s, n as f64 * b as f64 / batch_s, n as f64 / batch_s);
    println!("greedy tokens different in {differ} of {} steps; the logits' largest difference {worst:.3e}", n * b);
    let x = eng.expert_stats();
    println!("experts (both runs): {} VRAM hits, {} swapped in, {} prefetched ({} asked for)", x.vram_hits, x.swapped_in, x.prefetched, x.prefetch_used);
    for line in eng.report(n * b) {
        println!("{line}");
    }
    Ok(())
}

fn spec_check(args: &[String]) -> Result<(), String> {
    let e = |x: nextcuda_core::Error| x.0;
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let model = args.get(1).ok_or("spec-check <model.gguf> --prompt ...")?;
    let prompt = match opt("--prompt-file") {
        Some(f) => std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?,
        None => opt("--prompt").ok_or("--prompt TEXT or --prompt-file PATH")?,
    };
    let n: usize = opt("--n").and_then(|v| v.parse().ok()).unwrap_or(32);
    let gpus: Vec<usize> = opt("--gpu").unwrap_or_else(|| "0,1".into()).split(',').map(|v| v.trim().parse().map_err(|_| format!("--gpu {v}"))).collect::<Result<_, _>>()?;
    let f = open_llm(Path::new(model)).map_err(|e| e.0)?;
    let tok = nextcuda_tok::Tokenizer::from_gguf(&f)?;
    let ids = tok.encode(&chat_of(&f)?(&[nextcuda_tok::Message { role: "user", content: &prompt, ..Default::default() }], nextcuda_tok::Effort::Default, &[]));
    let gs: Vec<std::sync::Arc<nextcuda_core::Gpu>> = gpus.iter().map(|i| nextcuda_core::Gpu::open(*i)).collect::<Result<_, _>>().map_err(e)?;
    let mut log = |l: String| eprintln!("[{l}]");
    let eng = load_engine(&f, &gs, LoadOptions { expert_bytes: None, mirror_bytes: None, draft: true, kv: (ids.len() + n + 4, 2) }, &mut log)?;
    let mut none = |_: &str, _: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> { Ok(()) };
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
    // the margin between the best two logits
    let margin = |v: &[f32]| {
        let mut s: Vec<f32> = v.to_vec();
        s.sort_by(|a, b| b.total_cmp(a));
        s[0] - s[1]
    };
    let mut a = eng.session(ids.len() + n + 4).map_err(e)?;
    let mut la = eng.feed(&mut a, &ids, &mut none).map_err(e)?;
    let mut toks = Vec::new();
    let mut refs = Vec::new(); // refs[i]: the logits after toks[i]
    for _ in 0..n {
        let t = argmax(&la) as u32;
        toks.push(t);
        la = eng.forward(&mut a, &[t], &mut none).map_err(e)?;
        refs.push(la.clone());
    }
    let mut b = eng.session(ids.len() + n + 4).map_err(e)?;
    eng.feed(&mut b, &ids, &mut none).map_err(e)?;
    if args.iter().any(|a| a == "--replay") {
        // each token after a pass undone: even steps a one-row pass of another token rolled back to none of it, odd
        // steps a 2-row pass rolled back to one row and then to none; then the token one row a pass, its logits against
        // the reference's bit for bit (the state a rollback leaves the same as never having made the pass)
        let mut differ = 0;
        for (i, &t) in toks.iter().enumerate() {
            let other = if t == 0 { 1 } else { t - 1 };
            if i % 2 == 0 {
                eng.forward(&mut b, &[other], &mut none).map_err(e)?;
                eng.rollback(&mut b, 0).map_err(e)?;
            } else {
                eng.forward_rows(&mut b, &[t, other], 2, &mut none).map_err(e)?;
                eng.rollback(&mut b, 1).map_err(e)?;
                eng.rollback(&mut b, 0).map_err(e)?;
            }
            let got = eng.forward(&mut b, &[t], &mut none).map_err(e)?;
            let same = got.iter().zip(&refs[i]).all(|(x, y)| x.to_bits() == y.to_bits());
            differ += usize::from(!same);
            if !same || i % 16 == 0 {
                println!("replay {:>4} (pos {:>5}) {}", i, ids.len() + i, if same { "same bits" } else { "DIFFERENT" });
            }
        }
        println!("replay: {differ} of {n} steps with other logits than the reference");
        return Ok(());
    }
    if args.iter().any(|a| a == "--layers") {
        // a verify pass's row against a one-token pass from the same state, step by step; --at N: N one-token passes
        // first
        let at: usize = opt("--at").and_then(|v| v.parse().ok()).unwrap_or(0);
        for &t in &toks[..at] {
            eng.forward(&mut b, &[t], &mut none).map_err(e)?;
        }
        let toks = &toks[at..];
        let mut c = eng.session(ids.len() + n + 4).map_err(e)?;
        eng.copy_session(&mut c, &b).map_err(e)?;
        let mut one: Vec<(String, Vec<f32>)> = Vec::new();
        let mut keep = |name: &str, x: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> {
            one.push((name.to_string(), x.to_f32()?));
            Ok(())
        };
        // --rows R --row k: row k of an R-row pass against a one-token pass at its position (k one-token passes first)
        let width: usize = opt("--rows").and_then(|v| v.parse().ok()).unwrap_or(2).clamp(2, eng.max_verify());
        let row: usize = opt("--row").and_then(|v| v.parse().ok()).unwrap_or(0).min(width - 1);
        for &t in &toks[..row] {
            eng.forward(&mut c, &[t], &mut none).map_err(e)?;
        }
        eng.forward(&mut c, &[toks[row]], &mut keep).map_err(e)?;
        let mut two: Vec<(String, Vec<f32>)> = Vec::new();
        let mut keep2 = |name: &str, x: &nextcuda_core::DevBuf| -> nextcuda_core::Result<()> {
            two.push((name.to_string(), x.to_f32()?));
            Ok(())
        };
        let mut d = eng.session(ids.len() + n + 4).map_err(e)?;
        eng.copy_session(&mut d, &b).map_err(e)?;
        eng.forward_rows(&mut d, &toks[..width], 1, &mut keep2).map_err(e)?;
        // matched by name (a pass of several rows taps some steps it splits by row only once, or not at all)
        let by_name: std::collections::HashMap<&str, &Vec<f32>> = two.iter().map(|(k, v)| (k.as_str(), v)).collect();
        for (na, va) in &one {
            let Some(vb) = by_name.get(na.as_str()) else { continue };
            // row `row` of the R-row tensor (rows are outermost)
            let w = va.len();
            if na.starts_with("result") || vb.len() < w * width {
                continue;
            }
            let rb = &vb[row * w..(row + 1) * w];
            let dd = va.iter().zip(rb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let mx = va.iter().map(|x| x.abs()).fold(0f32, f32::max).max(1e-20);
            println!("{na:<24} {:.3e}", dd / mx);
        }
        return Ok(());
    }
    // --rows R: verify passes of R tokens (2 = one draft; up to 5 with NS_NGRAM=4's snapshots); --rows A-B: each width
    // from A to B in turn, each from the prompt's state (a copy of it), its rows bit for bit or not
    let asked = opt("--rows").unwrap_or_else(|| "2".into());
    let (lo, hi) = match asked.split_once('-') {
        Some((a, b)) => (a.trim().parse().unwrap_or(2usize), b.trim().parse().unwrap_or(2usize)),
        None => (asked.trim().parse().unwrap_or(2usize), asked.trim().parse().unwrap_or(2usize)),
    };
    let top = eng.max_verify().max(2);
    for asked in lo.max(2)..=hi.max(lo.max(2)) {
        let width = asked.clamp(2, top);
        if width < asked {
            eprintln!("[--rows {asked}: this engine verifies {width} rows at most as configured (NS_NGRAM=4 or NS_DRAFTS=2 widen it)]");
            break;
        }
        if width > n {
            break;
        }
        // (the reference's session holds the prompt and every token: a copy of the prompt's state for each width)
        eng.copy_session(&mut a, &b).map_err(e)?;
        println!("{:>4} {:>4} {:>12} {:>10} {:>6} {:>8}", "pos", "row", "max |diff|", "max |ref|", "top1", "margin");
        let (mut worst, mut flips, mut differ) = (0f32, 0, 0);
        for i in 0..n + 1 - width {
            let rows = eng.forward_rows(&mut a, &toks[i..i + width], width, &mut none).map_err(e)?;
            for (r, (got, want)) in rows.iter().zip(&refs[i..i + width]).enumerate() {
                let d = got.iter().zip(want.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let mx = want.iter().map(|x| x.abs()).fold(0f32, f32::max);
                let same = argmax(got) == argmax(want);
                worst = worst.max(d / mx);
                flips += usize::from(!same);
                differ += usize::from(got.iter().zip(want.iter()).any(|(x, y)| x.to_bits() != y.to_bits()));
                if i < 4 || !same || i % 8 == 0 || d > 0.0 {
                    println!("{:>4} {:>4} {:>12.5} {:>10.3} {:>6} {:>8.4}", i, r, d, mx, if same { "same" } else { "FLIP" }, margin(want));
                }
            }
            eng.rollback(&mut a, 1).map_err(e)?;
        }
        println!("worst max|diff| / max|ref| {worst:.2e}; top-1 differs in {flips} of {} rows ({width}-row passes); {differ} rows not bit for bit", width * (n + 1 - width));
    }
    Ok(())
}

/// `nextcuda serve`: load, then answer on HTTP (serve.rs).
fn serve_cmd(args: &[String]) -> Result<(), String> {
    let e = |x: nextcuda_core::Error| x.0;
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let model = args.get(1).ok_or("serve <model.gguf> ...")?;
    let g = opt("--gpu").unwrap_or_else(|| "0".into());
    let gpus: Vec<usize> = if g == "all" {
        // the one that computes most (SMs x clock) last: it takes the head and the draft block (nextsycl, B65 + B70:
        // the B70 last reads prompts 6% faster; here the 5070 last, as the registry's 1,0 for Qwen3.8)
        nextcuda_core::gpus_weakest_first().map_err(e)?
    } else {
        g.split(',').map(|v| v.trim().parse().map_err(|_| format!("--gpu {v}"))).collect::<Result<_, _>>()?
    };
    let addr = format!("{}:{}", opt("--host").unwrap_or_else(|| "127.0.0.1".into()), opt("--port").unwrap_or_else(|| "8085".into()));
    // --ctx N (every session N tokens) or N,M,... (a session each: one long, others short - a 256K session's attention
    // cache is 3.4 GiB of VRAM)
    // --ctx max: one session of the most tokens the engine's load leaves room for (engines that plan that way)
    // (max:N: at most N - a model card's cap below the model's own context)
    let ctx_max = opt("--ctx").is_some_and(|v| v.trim() == "max" || v.trim().starts_with("max:"));
    let ctx_cap: Option<usize> = opt("--ctx").and_then(|v| v.trim().strip_prefix("max:").and_then(|n| n.trim().parse().ok()));
    let ctx_list: Vec<usize> = if ctx_max { vec![256] } else { opt("--ctx").unwrap_or_else(|| "8192".into()).split(',').filter_map(|v| v.trim().parse().ok()).collect() };
    if ctx_list.is_empty() || ctx_list.iter().any(|c| *c < 256) {
        return Err("--ctx N or N,M,... (tokens, at least 256 each)".into());
    }
    let effort = nextcuda_tok::Effort::parse(&opt("--effort").unwrap_or_else(|| "default".into())).ok_or("--effort none|low|medium|high|max (default: the template's own)")?;
    let gib_opt = |k: &str| opt(k).and_then(|v| v.parse::<f64>().ok()).map(|x| (x * (1u64 << 30) as f64) as usize);
    // the model's file lives as long as the server
    let f: &'static Gguf = Box::leak(Box::new(open_llm(Path::new(model)).map_err(|e| e.0)?));
    let name = opt("--name").unwrap_or_else(|| Path::new(model).file_stem().map_or("model".into(), |s| s.to_string_lossy().to_lowercase()));
    let tok = nextcuda_tok::Tokenizer::from_gguf(f)?;
    let gs: Vec<std::sync::Arc<nextcuda_core::Gpu>> = gpus.iter().map(|i| nextcuda_core::Gpu::open(*i)).collect::<Result<_, _>>().map_err(e)?;
    let mut log = |l: String| eprintln!("[{l}]");
    let mtp = !args.iter().any(|a| a == "--no-mtp");
    // the prompt cache lives in host memory: what it may take comes out of the expert mirror's default share
    let cache_mib: usize = opt("--prompt-cache-mib").and_then(|v| v.parse().ok()).unwrap_or(4096);
    let cache = cache_mib << 20;
    let mirror = gib_opt("--mirror-gib").or_else(|| {
        let avail = std::fs::read_to_string("/proc/meminfo").ok()?
            .lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<usize>().ok()? * 1024;
        Some(avail.saturating_sub((10 << 30) + cache))
    });
    // the sessions decoding together (their attention caches come out of the expert store)
    let parallel: usize = opt("--parallel").and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 8);
    let slot_ctx: Vec<usize> = if ctx_list.len() > 1 { ctx_list.clone() } else { vec![ctx_list[0]; parallel] };
    if slot_ctx.len() > 8 {
        return Err("at most 8 sessions".into());
    }
    // the attention reserve is per token: the sessions' tokens in all (a pool row each besides)
    // (each slot a session of its own: its fixed state - recurrent matrices, rings, rollback copies - counted once a
    // slot; counted once in all, a second qwen4 session found no room)
    let kv = if ctx_max { (usize::MAX, 1) } else { (slot_ctx.iter().sum::<usize>() + 4 * slot_ctx.len(), slot_ctx.len()) };
    let eng = load_engine(f, &gs, LoadOptions { expert_bytes: gib_opt("--expert-gib"), mirror_bytes: mirror, draft: mtp, kv }, &mut log)?;
    // --ctx max: the one session the load left room for
    let slot_ctx = if ctx_max {
        let fit = eng.max_ctx().ok_or("--ctx max: this model's engine plans no largest context (give the tokens)")?;
        // never past the context the model was made for (its GGUF's context_length), whatever the cards hold
        let trained = f.arch_meta("context_length").and_then(|v| v.as_u64()).map(|v| v as usize);
        let n = ctx_max_capped(ctx_max_capped(fit, trained), ctx_cap);
        log(format!("--ctx max: one session of {n} tokens (the cards hold {fit}{})", trained.map_or(String::new(), |t| format!("; the model's context {t}"))));
        vec![n]
    } else {
        slot_ctx
    };
    eprintln!("[{} loaded on {} in {:.1} s]", name, gs.iter().map(|g| g.name.as_str()).collect::<Vec<_>>().join(" + "), eng.load_seconds());
    let cors: Vec<String> = opt("--cors").unwrap_or_default().split([',', ' ']).filter(|o| !o.is_empty()).map(String::from).collect();
    let keep: usize = opt("--keep-requests").and_then(|v| v.parse().ok()).unwrap_or(100);
    // what a request without max_tokens may make: --max-tokens N (0 or none: to the end of the context)
    let default_max = opt("--max-tokens").and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0);
    // the prompt cache's disk tier: --cache-dir DIR [--cache-disk-gib G (32)]
    let mut pc = cache::PromptCache::new(cache);
    if let Some(dir) = opt("--cache-dir") {
        let g: f64 = opt("--cache-disk-gib").and_then(|v| v.parse().ok()).unwrap_or(32.0);
        let hours: f64 = opt("--cache-ttl-hours").and_then(|v| v.parse().ok()).unwrap_or(24.0);
        // what a checkpoint must match to fit these sessions: the model file, the cache's form, the draft block
        let size = std::fs::metadata(model).map_or(0, |m| m.len());
        let fp = format!("{model} {size} {}", eng.cache_fingerprint());
        pc = pc.with_disk(std::path::PathBuf::from(dir), (g * (1u64 << 30) as f64) as usize, &fp,
                          std::time::Duration::from_secs_f64(hours.max(0.0) * 3600.0))?;
    }
    let srv = std::sync::Arc::new(serve::Server::new(eng, tok, chat_of(f)?, name, slot_ctx, effort, pc, cors, keep, default_max)?);
    srv.run(&addr, opt("--socket").map(std::path::PathBuf::from))
}

/// `nextcuda llm <command>`: the language-model commands (the old top-level names still work)
fn llm(cfg: &nextcuda_models::Config, args: &[String]) -> Result<(), String> {
    // this process's kernels are the llm library's (set before the first GPU call)
    nextcuda_core::use_kind("llm");
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("start") => service::start(cfg, rest),
        Some("stop") => service::stop_args(cfg, rest),
        Some("logs") => service::logs(cfg, rest),
        Some("status") => client::status(rest),
        Some("ps") => client::ps(rest),
        Some("inspect") => client::inspect(rest),
        Some("bench") => bench::bench(rest),
        Some("cache") => client::cache(rest),
        Some("chat") => client::chat(rest),
        // a registered model in the foreground (its container, its log here), or a file in this process (inside the
        // image: what `start` runs)
        Some("serve") => match rest.first() {
            Some(m) if Path::new(m).exists() => serve_cmd(args),
            Some(_) => service::serve_foreground(cfg, rest),
            None => Err("nextcuda llm serve <model>".into()),
        },
        Some("engines") => {
            list_engines(engines().iter().map(|k| (k.archs.join(", "), k.name, llm_options(k))));
            Ok(())
        }
        Some("selftest") => Err("selftest: nextcuda has no llm engine yet".to_string()),
        Some("info") if args.len() == 2 => info(Path::new(&args[1])),
        Some("tokenize") if args.len() == 3 => tokenize(Path::new(&args[1]), &args[2]),
        Some("generate") => generate(args),
        Some("audit") => audit::run(args),
        Some("audit-report") => audit::report(args),
        Some("spec-check") => spec_check(args),
        Some("batch-check") => batch_check(args),
        // the files an engine makes beside a model (as after a pull: deepseek4's draft block from its shard)
        Some("prepare") if args.len() == 2 => {
            let f = Gguf::open(Path::new(&args[1])).map_err(|e| e.0)?;
            match nextcuda_llm::kind_for(&engines(), &f)?.prepare {
                Some(p) => p(&f),
                None => Ok(()),
            }
        }
        Some("kernels") if args.len() >= 2 => {
            let gpu = args.iter().position(|a| a == "--gpu").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(0);
            kernels(Path::new(&args[1]), gpu)
        }
        Some("check") if args.len() >= 3 => {
            let gpus: Vec<usize> = args.iter().position(|a| a == "--gpu").and_then(|i| args.get(i + 1)).map_or(vec![0], |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
            check(Path::new(&args[1]), Path::new(&args[2]), &gpus)
        }
        _ => Err(USAGE.into()),
    }
}


/// `nextcuda <kind> selftest [--gpu N]`: the kind's kernel library opens, an engine's own symbol binds, a kernel runs
/// on the GPU and its result comes back right (the kind's template engine's kernel)
fn selftest(kind: &'static str, args: &[String], run: fn(&std::sync::Arc<nextcuda_core::Gpu>) -> nextcuda_core::Result<Vec<f32>>) -> Result<(), String> {
    nextcuda_core::use_kind(kind);
    let i: usize = args.iter().position(|a| a == "--gpu").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(0);
    let gpu = nextcuda_core::Gpu::open(i).map_err(|e| e.0)?;
    let y = run(&gpu).map_err(|e| e.0)?;
    println!("{kind}: libnextcuda-{kind}.so on {} (GPU {i}): [1, 2, 3, 4] x 2 = {y:?} - ok", gpu.name);
    Ok(())
}

/// The --opt-NAME [VALUE]s given on this command line
pub(crate) static ENGINE_OPTS: std::sync::OnceLock<nextcuda_core::options::Given> = std::sync::OnceLock::new();

pub(crate) fn engine_opts() -> &'static nextcuda_core::options::Given {
    ENGINE_OPTS.get_or_init(Default::default)
}

/// The variables the --opt-NAMEs set for an engine that takes `declared` (an error lists its options)
pub(crate) fn opt_env(declared: &[nextcuda_core::EngineOption], at: nextcuda_core::At, engine: &str) -> Result<Vec<(String, String)>, String> {
    nextcuda_core::options::resolve(engine_opts(), declared, at, engine)
}

/// The engines and, under each, the options it takes (`--opt-NAME`)
fn list_engines(rows: impl Iterator<Item = (String, &'static str, Vec<nextcuda_core::EngineOption>)>) {
    println!("{:<24} ENGINE", "ARCHITECTURE");
    for (a, n, opts) in rows {
        println!("{a:<24} {n}");
        if !opts.is_empty() {
            println!("{}", nextcuda_core::options::usage(&opts));
        }
    }
    println!("\n--opt-NAME VALUE on any command (or NAME the variable it sets) reaches the engine; `options` in an API request too");
}

/// An llm engine's options and the runtime's common ones
fn llm_options(k: &EngineKind) -> Vec<nextcuda_core::EngineOption> {
    nextcuda_llm::load::options_of(k)
}


extern "C" {
    fn signal(sig: i32, handler: usize) -> usize;
}

fn main() -> ExitCode {
    // a closed pipe (`nextcuda models list | head`) ends the program quietly, as other tools do, not with a panic:
    // Rust ignores SIGPIPE by default
    // SAFETY: SIGPIPE (13) back to its default action (0), before any thread starts.
    unsafe { signal(13, 0) };
    // CUDA numbers its GPUs as nvidia-smi does (its own default puts the fastest first: GPU 0 would be another card)
    if std::env::var_os("CUDA_DEVICE_ORDER").is_none() {
        // SAFETY: before any thread starts.
        unsafe { std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID") };
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    // how CUDA loads an `llm` command's kernels: with their libraries or at each kernel's first launch (module_loading).
    // CUDA_MODULE_LOADING given: as given
    if args.first().is_some_and(|a| a == "llm") && std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        if let Some(how) = module_loading(&args[1..]) {
            // SAFETY: before any thread starts and before CUDA initializes.
            unsafe { std::env::set_var("CUDA_MODULE_LOADING", how) };
        }
    }
    // every --opt-NAME [VALUE]: the engine's own options, checked and forwarded where it loads (nextcuda_core::options)
    let _ = ENGINE_OPTS.set(nextcuda_core::options::given(&args));
    let cfg = config::Config::load();
    // a command that runs the kernels here, on a host without oneAPI: the same command inside the image
    if let Some(r) = container::rerun_in_image(&cfg, &args) {
        return match r {
            Ok(code) => ExitCode::from(code.clamp(0, 255) as u8),
            Err(e) => {
                eprintln!("nextcuda: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let _ = client::SERVER.set(http::Target::Unix(cfg.socket()));
    let rest = args.get(1..).unwrap_or(&[]);
    let r = match args.first().map(String::as_str) {
        Some("llm") => llm(&cfg, &args[1..]),
        Some("image") => image::cmd(&cfg, &args[1..], |r| selftest("image", r, nextcuda_image_qwenimage21::selftest)),
        Some("video") => video::cmd(&cfg, &args[1..], |_r| Err("selftest: nextcuda has no video engine yet".to_string())),
        Some("audio") => audio::cmd(&cfg, &args[1..], |_r| Err("selftest: nextcuda has no audio engine yet".to_string())),
        Some("model3d" | "3d") => model3d::cmd(&cfg, &args[1..], |_r| Err("selftest: the 3D engines are checked by model3d check (their reference dumps)".to_string())),
        // the llm commands' names from before the kinds (nextcuda start = nextcuda llm start, ...)
        Some("start") => service::start(&cfg, rest),
        Some("models") if rest.first().is_some_and(|a| a == "move") => drives::move_cmd(&cfg, rest),
        Some("models") if rest.first().is_some_and(|a| a == "bench") => modelbench::cmd(&cfg, rest),
        Some("models") if rest.first().is_some_and(|a| a == "unload-idle") => image::unload_idle_cmd(&cfg, rest),
        Some("rpc") => image::rpc_cmd(&cfg, rest),
        Some("drives") => drives::cmd(&cfg, rest),
        Some("models") => models::cmd(&cfg, rest, &|g: &Gguf| {
            let all = engines();
            let k = nextcuda_llm::kind_for(&all, g)?;
            if let Some(p) = k.prepare {
                p(g)?;
            }
            Ok(k.name.to_string())
        }),
        Some("stop") => service::stop(&cfg),
        Some("logs") => service::logs(&cfg, rest),
        Some("status") => client::status(rest),
        Some("ps") => client::ps(rest),
        Some("inspect") => client::inspect(rest),
        Some("bench") => bench::bench(rest),
        Some("cache") => client::cache(rest),
        Some("chat") => client::chat(rest),
        // what the front door's #[rpc] methods make (the wfe pages' typed client), written under the repo root
        Some("gen-api") => {
            let root = std::path::PathBuf::from(rest.first().map(String::as_str).unwrap_or("."));
            nextcuda_serve::home::api_files().into_iter().try_for_each(|(name, text)| {
                let p = root.join(name);
                if let Some(d) = p.parent() {
                    std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
                }
                std::fs::write(&p, text).map_err(|e| format!("{}: {e}", p.display()))?;
                println!("{}", p.display());
                Ok::<(), String>(())
            })
        }
        Some("version") => {
            println!("nextcuda {VERSION}");
            Ok(())
        }
        Some("help") | Some("--help") | Some("-h") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("info") if args.len() == 2 => info(Path::new(&args[1])),
        Some("gpus") => gpus(),
        Some("silo") => silo_cmd(rest),
        Some("switch") => host::switch(rest),
        Some("maintenance") => host::maintenance(&cfg, rest),
        Some("serve") if matches!(rest.first().map(String::as_str), Some("restart-when-idle" | "drain-and-shutdown")) => host::serve_restart(&cfg, rest),
        Some("gpustat") => host::gpustat(rest),
        Some("tokenize") if args.len() == 3 => tokenize(Path::new(&args[1]), &args[2]),
        Some("generate") => generate(&args),
        // `serve FILE` (the llm server's old name), else the box at a glance
        Some("serve") if args.get(1).is_some_and(|a| Path::new(a).exists()) => serve_cmd(&args),
        Some("serve") => host::home(&cfg, rest),
        Some("spec-check") => spec_check(&args),
        Some("batch-check") => batch_check(&args),
        Some("kernels") if args.len() >= 2 => {
            let gpu = args.iter().position(|a| a == "--gpu").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(0);
            kernels(Path::new(&args[1]), gpu)
        }
        Some("check") if args.len() >= 3 => {
            let gpus: Vec<usize> = args.iter().position(|a| a == "--gpu").and_then(|i| args.get(i + 1)).map_or(vec![0], |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
            check(Path::new(&args[1]), Path::new(&args[2]), &gpus)
        }
        _ => Err(USAGE.into()),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nextcuda: {e}");
            ExitCode::FAILURE
        }
    }
}

use nextcuda_llm::load::ctx_max_capped;

#[cfg(test)]
mod ctx_max_tests {
    #[test]
    fn ctx_max_never_passes_the_models_context() {
        assert_eq!(super::ctx_max_capped(296_960, Some(262_144)), 262_144);
        assert_eq!(super::ctx_max_capped(215_040, Some(262_144)), 215_040);
        assert_eq!(super::ctx_max_capped(215_040, None), 215_040);
    }
}

#[cfg(test)]
mod module_loading_tests {
    use super::{engines, lazy_kernels, module_loading, CUBLAS_PROMPTS};

    #[test]
    fn every_cublas_architecture_is_an_engines() {
        let all = engines();
        for a in CUBLAS_PROMPTS {
            assert!(all.iter().any(|k| k.archs.contains(a)), "{a}: no engine serves it");
        }
        let lazy = all.iter().filter(|k| lazy_kernels(k.archs)).count();
        assert_eq!(lazy, 4, "nemotronh, qwen35, qwen35loop and inkling2; the others load eagerly");
    }

    #[test]
    fn a_command_that_names_no_model_file_chooses_nothing() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(module_loading(&args(&["start", "qwen3.8-27b-gsq-iq3s"])), None);
        assert_eq!(module_loading(&args(&["generate", "/no/such/model.gguf"])), None);
        assert_eq!(module_loading(&args(&[])), None);
    }
}
