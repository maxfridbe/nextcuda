//! The image server: OpenAI's images API over one image engine (`nextcuda_image::ImageEngine`), and with `wfe` a web
//! page that drives it with every option the engine has.
//!
//! ```text
//!   POST /v1/images/generations   OpenAI's body - prompt, n, size, response_format (b64_json | url), background
//!                                 (transparent: RGBA) - and ours: steps, seed, sampler, schedule, shift, cfg,
//!                                 negative_prompt, loras ["name:scale" | {name, scale}], options {NAME: value} (the
//!                                 engine's own: /internal_api/info lists them)
//!   POST /v1/images/edits         OpenAI's form (multipart: image / image[] files - the picture to change, then
//!                                 references -, prompt, the fields above) or JSON with `images`: [base64 or data
//!                                 URLs]; the instructions name the pictures ("the hat from picture 2"); the size
//!                                 follows the last picture's aspect unless one is given; strength (0.05 to 1,
//!                                 default 1): below 1 the picture starts from the first one, noised that far;
//!                                 reference (default true; false: a plain img2img, the pictures do not condition)
//!                                 generations take image (an init picture: a plain img2img, strength below 1)
//!   POST /internal_api/ocr                  an OCR model's reading: images [base64 or data URLs: pictures or PDFs, split into
//!                                 their pages here] (pages, in order), each_page (several pages each read on its
//!                                 own; default true - false: the model's one-pass multi-page reading), prompt,
//!                                 tiles (a single page's tiles too; default true), figures (read the text inside
//!                                 the pictures it marks; default true), max_tokens, temperature, ngram (0: no
//!                                 repetition rule) -> text (the model's markup kept), tokens, seconds; the text
//!                                 so far is in /internal_api/progress while it is written
//!   GET  /v1/images/files/<f>     a picture made here (saved in the output directory)
//!   GET  /v1/models, /health
//!   GET  /internal_api/info                the model, its defaults, samplers, schedules, the LoRAs it can take
//!   GET  /internal_api/progress            the request running: its picture, step, seconds; requests waiting
//!   GET  /internal_api/history             the pictures made since the server started, newest first
//!   GET  /internal_api/gpu                 the card: VRAM, power, temperatures
//!   GET  /, /ui/..., /static/...  the web front end (--wfe: wfe/image, or wfe/ocr for a model that reads, built into
//!                                 dist/wfe - TSX on snabbdom, H3's scheme; the page's CSS inlined at __CSS__ as H3's
//!                                 server does)
//! ```
//!
//! One request runs at a time (one engine on its GPU); the others wait their turn. A request asking for LoRAs other
//! than those merged in reloads the engine with them (the old one is dropped first: its VRAM is the new one's) - until
//! the engines take a LoRA per request on a side path.

pub(crate) mod routes;

pub use routes::infos as route_infos;

use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nextcuda_core::Gpu;
use nextcuda_image::{DescribeRequest, Describer, ImageEngine, ImageRequest, LoraUse, Sampler, Schedule};
use serde_json::{json, Value};

use crate::http::{self, Conn};
use crate::page::{self, Cx};
use crate::serve::cors_headers;
use crate::telemetry::Telemetry;

/// Loads the engine with these LoRAs merged
pub type Loader = Box<dyn Fn(&[LoraUse], &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>, String> + Send + Sync>;

/// Loads the model's native describer (its text encoder that reads pictures: image.describe's describer "native")
pub type DescribeLoader = Box<dyn Fn(&mut dyn FnMut(String)) -> Result<Box<dyn Describer>, String> + Send + Sync>;

/// The engine and the LoRAs merged into it
type Loaded = (Box<dyn ImageEngine>, Vec<LoraUse>);

/// A LoRA the server can merge: its id, file, title
#[derive(Clone, Debug)]
pub struct KnownLora {
    pub id: String,
    pub path: PathBuf,
    pub title: String,
}

pub struct ImageServer {
    /// the model id clients name
    pub model: String,
    pub loras_known: Vec<KnownLora>,
    /// where pictures are saved (and served from); none: only returned
    pub out_dir: Option<PathBuf>,
    /// the built front ends (dist/wfe); none: no page
    pub wfe: Option<PathBuf>,
    pub cors: Vec<String>,
    gpu: Arc<Gpu>,
    tele: Arc<Telemetry>,
    load: Loader,
    engine: Mutex<Option<Loaded>>,
    progress: Mutex<Value>,
    /// info's last answer: given while the engine is busy with a request (info would wait for its lock - a long
    /// svg fit held a front door's image.status for the fit's whole length)
    info_cache: Mutex<Option<Value>>,
    waiting: AtomicUsize,
    history: Mutex<VecDeque<Value>>,
    cancel: crate::cancel::Cancel,
    /// ends the process after an idle stretch (`--idle-exit`; none: never)
    pub idle: Option<&'static crate::idle::Idle>,
    /// its registry entry's licence (`license`, `commercial`, `license_note`; null: none): /internal_api/info says it
    pub license: Value,
    /// the model's native describer, when its text encoder reads pictures (POST /internal_api/images/describe); it is loaded in
    /// the pipeline's place - the pipeline dropped first, loaded again by the next request that draws
    pub describe_load: Option<DescribeLoader>,
    describer: Mutex<Option<Box<dyn Describer>>>,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// A name no other request has, in this process or another (several servers of a model share an output folder) or after
/// a restart: the second, the process, a count, random bytes. Two requests in the same second once named their files by
/// the second alone - two video.upscale jobs 0.7 s apart shared their input (one decoded the other's clip, the other
/// none) and their output (one's failure deleted the other's result: a 404) - 2026-11-05. The files are created with
/// `owned_file` besides, which never takes a name that exists
pub(crate) fn unique() -> String {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut r = [0u8; 4];
    if std::fs::File::open("/dev/urandom").and_then(|mut f| std::io::Read::read_exact(&mut f, &mut r)).is_err() {
        r = (SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0)).to_le_bytes();
    }
    format!("{}-{}-{}-{:08x}", now(), std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed), u32::from_le_bytes(r))
}

/// A file a request created and owns: removed when dropped unless kept (only this exact path, never by pattern)
struct Owned {
    path: PathBuf,
    keep: bool,
}

impl Owned {
    fn name(&self) -> String {
        self.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// A new file in `dir` named `name(unique())` holding `bytes`, created exclusively (O_EXCL: a name that exists is never
/// truncated; another is taken)
fn owned_file(dir: &std::path::Path, name: impl Fn(&str) -> String, bytes: &[u8]) -> Result<Owned, (u16, String)> {
    use std::io::Write;
    for _ in 0..16 {
        let path = dir.join(name(&unique()));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                let o = Owned { path, keep: false };
                f.write_all(bytes).map_err(|e| (500u16, format!("{}: {e}", o.path.display())))?;
                return Ok(o);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err((500, format!("{}: {e}", path.display()))),
        }
    }
    Err((500, format!("{}: no free name", dir.display())))
}

/// A made file that stays: `owned_file`'s unique name and exclusive creation, for the 3D and audio servers (their
/// files were named by the second, the model and the seed: two cards ending in one second gave both callers the later
/// file - hardac1, 2027-01-01)
pub(crate) fn new_file(dir: &std::path::Path, name: impl Fn(&str) -> String, bytes: &[u8]) -> Result<PathBuf, (u16, String)> {
    let mut o = owned_file(dir, name, bytes)?;
    o.keep = true;
    Ok(o.path.clone())
}

fn err(m: impl Into<String>) -> Value {
    json!({"error": {"message": m.into(), "type": "invalid_request_error"}})
}

/// The pictures already in `dir` (an earlier session's), newest first, from the settings in their PNGs
fn earlier(dir: &std::path::Path) -> VecDeque<Value> {
    let mut files: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "png"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.0));
    files.truncate(200);
    files.into_iter().filter_map(|(t, p)| {
        let text: std::collections::BTreeMap<String, String> = nextcuda_image::Picture::png_text(&p).ok()?.into_iter().collect();
        let (w, h) = text.get("size")?.split_once('x')?;
        let num = |k: &str| text.get(k).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        Some(json!({"url": format!("/v1/images/files/{}", p.file_name()?.to_string_lossy()), "prompt": text.get("prompt")?,
                    "seed": num("seed"), "steps": num("steps"), "width": w.parse::<u32>().ok()?, "height": h.parse::<u32>().ok()?,
                    "loras": text.get("loras").map(|l| l.split(',').filter(|x| !x.is_empty()).collect::<Vec<_>>()).unwrap_or_default(),
                    "seconds": text.get("seconds").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0),
                    "pictures": num("pictures"),
                    "wh": text.get("wh").and_then(|v| v.parse::<f64>().ok()),
                    "created": t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)}))
    }).collect()
}

/// The most pictures an edit takes (each is a block of the denoiser's prefix: memory and time grow with them)
const MAX_PICTURES: usize = 8;
/// pages one OCR request reads at most (each a global view of 273 tokens)
const MAX_PAGES: usize = 24;
/// The most pixels a picture sent may have (it is resized to the model's area, about a megapixel, anyway)
pub const MAX_PICTURE_PIXELS: u64 = 40_000_000;

/// A picture sent, checked against the pixel limit
pub(crate) fn picture(bytes: &[u8], what: &str) -> Result<nextcuda_image::Picture, String> {
    let p = nextcuda_image::Picture::decode(bytes).map_err(|e| format!("{what}: {e}"))?;
    let px = p.width as u64 * p.height as u64;
    if px > MAX_PICTURE_PIXELS {
        return Err(format!("{what}: {}x{} is {:.1} MP; at most {} MP (it is resized to about 1 MP anyway)", p.width, p.height, px as f64 / 1e6,
                           MAX_PICTURE_PIXELS / 1_000_000));
    }
    Ok(p)
}

/// image.generate's init picture (base64 or a data URL)
fn init_picture(s: &str) -> Result<nextcuda_image::Picture, String> {
    picture(&http::unbase64(s).map_err(|e| format!("image: {e}"))?, "image")
}

/// a PDF's pages are rendered at this (a letter page: 1275 x 1650)
const PDF_DPI: f32 = 150.0;

/// An edit request's fields (as the JSON body a generation takes) and its pictures: OpenAI's multipart form (image /
/// image[] files, the other fields as text; `options` and `loras` as JSON text), or JSON with `images` (or `image`):
/// base64 / data URLs
fn edit_body(req: &http::Request) -> Result<(Value, Vec<nextcuda_image::Picture>), String> {
    let ct = http::header(&req.head, "content-type").unwrap_or_default();
    let mut pics = Vec::new();
    let body = if ct.to_ascii_lowercase().starts_with("multipart/form-data") {
        let boundary = ct.split(';').map(str::trim).find_map(|a| a.strip_prefix("boundary=")).ok_or("multipart without a boundary")?.trim_matches('"');
        let mut b = serde_json::Map::new();
        for p in http::multipart(&req.body, boundary)? {
            let name = p.name.trim_end_matches("[]");
            if name == "mask" {
                if !p.data.is_empty() {
                    return Err("masks are not part of this model's edits (describe the change instead)".into());
                }
                continue;
            }
            if name == "image" || name.starts_with("image_") {
                pics.push(picture(&p.data, p.filename.as_deref().unwrap_or(name))?);
                continue;
            }
            let text = String::from_utf8_lossy(&p.data).to_string();
            let v = match name {
                "options" | "loras" => serde_json::from_str(&text).map_err(|e| format!("{name}: {e}"))?,
                "prompt" | "negative_prompt" => Value::String(text),
                _ => match (text.trim().parse::<u64>(), text.trim().parse::<f64>()) {
                    (Ok(i), _) => json!(i),
                    (_, Ok(x)) => json!(x),
                    _ => Value::String(text),
                },
            };
            b.insert(name.to_string(), v);
        }
        Value::Object(b)
    } else {
        let v: Value = serde_json::from_slice(&req.body).map_err(|e| format!("the body is not JSON or a multipart form: {e}"))?;
        let list: Vec<&str> = match (&v["images"], &v["image"]) {
            (Value::Array(a), _) => a.iter().filter_map(Value::as_str).collect(),
            (_, Value::String(s)) => vec![s.as_str()],
            (_, Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        for (i, s) in list.iter().enumerate() {
            let bytes = http::unbase64(s).map_err(|e| format!("images[{i}]: {e}"))?;
            pics.push(picture(&bytes, &format!("images[{i}]"))?);
        }
        v
    };
    if pics.is_empty() {
        return Err("an edit needs a picture (image, image[] or images)".into());
    }
    if pics.len() > MAX_PICTURES {
        return Err(format!("{} pictures: at most {MAX_PICTURES}", pics.len()));
    }
    Ok((body, pics))
}

impl ImageServer {
    /// The server, its engine loaded first with `loras` merged (`defer`: not yet - a server started for a describe
    /// loads its describer when asked, its pipeline when a picture is drawn)
    #[allow(clippy::too_many_arguments)]
    pub fn new(model: String, gpu: Arc<Gpu>, load: Loader, loras: Vec<LoraUse>, loras_known: Vec<KnownLora>, out_dir: Option<PathBuf>,
               wfe: Option<PathBuf>, cors: Vec<String>, defer: bool) -> Result<ImageServer, String> {
        let e = if defer { None } else { Some(load(&loras, &mut |l| eprintln!("{l}"))?) };
        if let Some(d) = &out_dir {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        if let Some(w) = &wfe {
            if !crate::wfe::exists(w, "image/index.html") {
                return Err(format!("{}: no web front end built there (./build.sh wfe)", w.display()));
            }
        }
        let tele = Telemetry::start(std::slice::from_ref(&gpu.pci));
        let history = Mutex::new(out_dir.as_deref().map(earlier).unwrap_or_default());
        Ok(ImageServer { model, loras_known, out_dir, wfe, cors, gpu, tele, load, engine: Mutex::new(e.map(|e| (e, loras))), progress: Mutex::new(json!({"busy": false})), info_cache: Mutex::new(None),
                         idle: None, license: Value::Null, waiting: AtomicUsize::new(0), history, cancel: Default::default(), describe_load: None,
                         describer: Mutex::new(None) })
    }

    /// Answers on `addr` until the process ends
    pub fn run(self: Arc<Self>, addr: &str) -> Result<(), String> {
        let l = TcpListener::bind(addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
        if let Some(i) = self.idle {
            let me = self.clone();
            i.watch("nextcuda image", Box::new(move || {
                me.waiting.load(Ordering::Relaxed) > 0 || me.progress.lock().map(|p| p["busy"] == true).unwrap_or(true)
            }));
        }
        eprintln!("nextcuda image: {} on http://{addr}/v1/images/generations{}", self.model,
                  if self.wfe.is_some() { format!(" and http://{addr}/ (the web front end)") } else { String::new() });
        for c in l.incoming().flatten() {
            let me = self.clone();
            std::thread::spawn(move || me.handle(Conn::Tcp(c)));
        }
        Ok(())
    }

    fn handle(&self, mut s: Conn) {
        let req = match http::read_request(&mut s) {
            Ok(r) if r.method == "POST" || r.path == "/" => {
                // work (a request, a page opened) keeps the server; the page's polling does not
                if let Some(i) = self.idle {
                    i.touch();
                }
                r
            }
            Ok(r) => r,
            Err(e) => return http::respond(&mut s, 400, &err(e)),
        };
        let cors = cors_headers(req.origin.as_deref(), &self.cors);
        let mut cx = Cx { s, req, cors };
        if cx.req.method == "OPTIONS" {
            let h = "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";
            return cx.bytes(204, "text/plain", b"", h);
        }
        if self.wfe.is_some() && cx.req.method == "GET" {
            let p = cx.req.path.clone();
            if p == "/" || p == "/index.html" {
                return self.page(&mut cx.s, &cx.cors);
            }
            if p.starts_with("/ui/") || p.starts_with("/static/") {
                return self.asset(&mut cx.s, &p, &cx.cors);
            }
        }
        // the API: what routes.rs declares
        if !page::serve(routes::table(), self, &mut cx, routes::fail) {
            let m = format!("no route {} {}", cx.req.method, cx.req.path);
            cx.json(404, &err(m));
        }
    }

    /// The page: index.html with the stylesheet inlined (H3's server does the same)
    fn page(&self, s: &mut Conn, cors: &str) {
        // a model that reads pictures gets the OCR page; Nemotron-Labs-Image its own (the picture drawn row by row)
        let (reads, arch) = self.engine.lock().map(|g| g.as_ref().map_or((false, ""), |(e, _)| (e.reads(), e.arch()))).unwrap_or((false, ""));
        let vectorizes = self.engine.lock().map(|g| g.as_ref().is_some_and(|(e, _)| e.vectorizes())).unwrap_or(false);
        // a video inpainting model gets its own page: a clip, the mask painted on its first frame, the result beside it
        let inpaints = self.engine.lock().map(|g| g.as_ref().is_some_and(|(e, _)| e.inpaints_clips())).unwrap_or(false);
        let app = if reads { "ocr" } else if arch == "nemotron-labs-image" { "nli" } else if vectorizes { "svg" } else if inpaints { "inpaint" } else { "image" };
        let root = self.wfe.as_ref().expect("checked by the route");
        let dir = root.join(app);
        match (crate::wfe::text(root, &format!("{app}/index.html")), crate::wfe::text(root, &format!("{app}/style.css"))) {
            (Some(h), Some(c)) => http::respond_bytes(s, 200, "text/html; charset=utf-8", h.replace("__CSS__", &c).as_bytes(),
                                                  &format!("{cors}Cache-Control: no-cache\r\n")),
            _ => http::respond_with(s, 500, &err(format!("{}: the page is not built (./build.sh wfe)", dir.display())), cors),
        }
    }

    /// A built module or a static file: /ui/<path> from dist/wfe, /static/<f> from dist/wfe/static
    fn asset(&self, s: &mut Conn, path: &str, cors: &str) {
        let root = self.wfe.as_ref().expect("checked by the route");
        let rel = path.strip_prefix("/ui/").unwrap_or(path.trim_start_matches('/'));
        if rel.split('/').any(|c| c == ".." || c.is_empty()) {
            return http::respond_with(s, 404, &err("no such file"), cors);
        }
        let kind = match rel.rsplit('.').next() {
            Some("js") => "text/javascript; charset=utf-8",
            Some("css") => "text/css; charset=utf-8",
            Some("woff2") => "font/woff2",
            Some("svg") => "image/svg+xml",
            Some("png") => "image/png",
            Some("html") => "text/html; charset=utf-8",
            _ => "application/octet-stream",
        };
        match crate::wfe::read(root, rel).ok_or(()) {
            Ok(b) => http::respond_bytes(s, 200, kind, &b, &format!("{cors}Cache-Control: no-cache\r\n")),
            Err(_) => http::respond_with(s, 404, &err(format!("no file {rel}")), cors),
        }
    }

    fn gpu_json(&self) -> page::Gpu {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        let used = free.map(|f| total.saturating_sub(f)).unwrap_or(0);
        let r = self.tele.readings().first().copied().unwrap_or_default();
        page::Gpu { name: self.gpu.name.clone(), vram_used_mb: used >> 20, vram_total_mb: total >> 20, power_w: r.watts, temp_pkg: r.temp_c, temp_vram: r.vram_c }
    }

    fn info(&self) -> Value {
        let g = match self.engine.try_lock() {
            Ok(g) => Ok(g),
            Err(std::sync::TryLockError::Poisoned(p)) => Ok(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => match self.info_cache.lock().unwrap().clone() {
                // what it said before this request took the engine: an engine's capabilities do not change
                Some(v) => return v,
                None => self.engine.lock(),
            },
        };
        let (arch, d, edits, loaded, samplers, schedules, guidance, opts, reads, prompts, caps) = match g.as_ref().ok().and_then(|g| {
            g.as_ref().map(|(e, l)| (e.arch(), e.defaults(), e.edits(), l.clone(), e.samplers(), e.schedules(), e.guidance(), e.options(), e.reads(),
                                     e.ocr_prompts(), (e.grid(), e.transparent(), e.shift_schedules(), e.size_presets(), e.negative(), e.steps_free(), e.takes_loras(), e.sides(), e.ocr_takes())))
        }) {
            Some(x) => x,
            None if self.progress.lock().map(|p| p["loading"] == true).unwrap_or(false) => return json!({"model": self.model, "loading": true}),
            // the pipeline not loaded (dropped for the describer, or deferred at start): what it said before - its
            // capabilities are the same - or the model alone until a picture loads it
            None => return self.info_cache.lock().unwrap().clone().unwrap_or_else(|| json!({"model": self.model})),
        };
        let max_pixels = g.as_ref().ok().and_then(|g| g.as_ref().map(|(e, _)| e.max_pixels())).flatten();
        let able = g.as_ref().ok().and_then(|g| g.as_ref().map(|(e, _)| (e.vectorizes(), e.fits_svg(), e.upscale_variants(), e.inpaints_clips(), e.decomposes())));
        drop(g);
        let (vectorizes, fits_svg, upscale_variants, inpaints, decomposes) = able.unwrap_or((false, false, Vec::new(), false, false));
        let (grid, transparent, shift_on, sizes, negative, steps_free, takes_loras, sides, ocr_takes) = caps;
        let v = json!({
            "model": self.model, "arch": arch, "edits": edits, "reads": reads, "inpaints_clips": inpaints, "layers": decomposes, "guidance": guidance, "grid": grid, "transparent": transparent, "shift": !shift_on.is_empty(),
            "shift_schedules": shift_on.iter().map(|s| s.name()).collect::<Vec<_>>(),
            "sizes": sizes.map(|s| json!({"ratios": s.ratios, "pixels": s.pixels})), "negative": negative, "steps_free": steps_free, "takes_loras": takes_loras,
            "ocr_takes": ocr_takes, "min_side": sides.0, "max_side": sides.1, "max_pixels": max_pixels, "max_pictures": MAX_PICTURES,
            "max_pages": MAX_PAGES,
            "prompts": prompts.iter().map(|p| json!({"id": p.id, "prompt": p.prompt, "title": p.title})).collect::<Vec<_>>(),
            "defaults": {"width": d.width, "height": d.height, "steps": d.steps, "cfg": d.cfg, "sampler": d.sampler.name(),
                         "schedule": d.schedule.name(), "shift": d.shift},
            "samplers": samplers.iter().map(|s| s.name()).collect::<Vec<_>>(),
            "schedules": schedules.iter().map(|s| s.name()).collect::<Vec<_>>(),
            "options": opts.iter().filter(|o| o.at != nextcuda_core::At::Load)
                .map(|o| json!({"name": o.name, "value": o.value, "help": o.help})).collect::<Vec<_>>(),
            "loras": self.loras_known.iter().map(|k| json!({"id": k.id, "title": k.title,
                "loaded": loaded.iter().find(|l| l.name == k.id).map(|l| l.scale)})).collect::<Vec<_>>(),
            "saves": self.out_dir.is_some(), "wfe": self.wfe.is_some(),
            "vectorize": vectorizes,
            "svg_fit": fits_svg,
            "upscale": upscale_variants.iter().map(|v| json!({"variant": v.id, "about": v.about, "scales": v.scales, "noise": v.noise})).collect::<Vec<_>>(),
        });
        *self.info_cache.lock().unwrap() = Some(v.clone());
        v
    }

    fn file(&self, cx: &mut Cx, name: &str) {
        let ok = !name.is_empty() && (name.ends_with(".png") || name.ends_with(".mp4")) && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
            && !name.contains("..");
        let kind = if name.ends_with(".mp4") { "video/mp4" } else { "image/png" };
        match (&self.out_dir, ok) {
            (Some(d), true) => match std::fs::read(d.join(name)) {
                Ok(b) => cx.bytes(200, kind, &b, "Cache-Control: max-age=31536000, immutable\r\n"),
                Err(_) => cx.json(404, &err(format!("no picture {name}"))),
            },
            _ => cx.json(404, &err(format!("no picture {name}"))),
        }
    }

    /// The request's LoRAs: names (registered ids or files) and scales
    fn loras_of(&self, body: &Value) -> Result<Option<Vec<LoraUse>>, String> {
        let Some(list) = body.get("loras") else { return Ok(None) };
        let find = |n: &str| -> Option<PathBuf> {
            self.loras_known.iter().find(|k| k.id == n).map(|k| k.path.clone()).or_else(|| std::path::Path::new(n).is_file().then(|| PathBuf::from(n)))
        };
        let mut out = Vec::new();
        for l in list.as_array().ok_or("loras: a list of \"name:scale\" or {name, scale}")? {
            let u = match l {
                Value::String(t) => LoraUse::parse(t, &find)?,
                Value::Object(_) => {
                    let n = l["name"].as_str().ok_or("loras: {name, scale}")?;
                    let mut u = LoraUse::parse(n, &find)?;
                    u.scale = l["scale"].as_f64().unwrap_or(1.0) as f32;
                    u
                }
                _ => return Err("loras: a list of \"name:scale\" or {name, scale}".into()),
            };
            if u.scale != 0.0 {
                out.push(u);
            }
        }
        Ok(Some(out))
    }

    /// A reading (an OCR model): the pages decoded, read one request at a time, the text so far in the progress
    fn ocr(&self, b: &Value) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let list: Vec<&str> = match (&b["images"], &b["image"]) {
            (Value::Array(a), _) => a.iter().filter_map(Value::as_str).collect(),
            (_, Value::String(s)) => vec![s.as_str()],
            _ => Vec::new(),
        };
        if list.is_empty() {
            return Err(bad("images: one or more pages (base64 or data: URLs)".into()));
        }
        if list.len() > MAX_PAGES {
            return Err(bad(format!("{} pages: at most {MAX_PAGES} a request", list.len())));
        }
        let mut pages = Vec::with_capacity(list.len());
        for (i, s) in list.iter().enumerate() {
            let bytes = http::unbase64(s).map_err(|e| bad(format!("images[{i}]: {e}")))?;
            if nextcuda_image::Picture::is_pdf(&bytes) {
                // a PDF: its pages, rendered here (150 dpi), as many as a request takes
                let room = MAX_PAGES.saturating_sub(pages.len());
                let (got, total) = nextcuda_image::Picture::from_pdf(&bytes, PDF_DPI, room).map_err(|e| bad(format!("images[{i}]: {e}")))?;
                if total > got.len() {
                    return Err(bad(format!("images[{i}]: a PDF of {total} pages - at most {MAX_PAGES} pages a request")));
                }
                pages.extend(got);
                continue;
            }
            pages.push(nextcuda_image::Picture::decode(&bytes).map_err(|e| bad(format!("images[{i}]: {e}")))?);
        }
        if pages.len() > MAX_PAGES {
            return Err(bad(format!("{} pages: at most {MAX_PAGES} a request", pages.len())));
        }
        let prompt = b["prompt"].as_str().unwrap_or("").to_string();
        let req = nextcuda_image::OcrRequest {
            pages,
            prompt: prompt.clone(),
            tiles: b["tiles"].as_bool(),
            max_tokens: b["max_tokens"].as_u64().unwrap_or(0) as u32,
            ngram: b["ngram"].as_u64().map(|v| v as u32),
            ngram_window: b["ngram_window"].as_u64().map(|v| v as u32),
            temperature: b["temperature"].as_f64().unwrap_or(0.0) as f32,
            seed: b["seed"].as_u64().unwrap_or(0),
            figures: b["figures"].as_bool(),
            each_page: b["each_page"].as_bool(),
            columns: b["columns"].as_bool(),
            extra: Default::default(),
        };
        let n_pages = req.pages.len();
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = self.locked();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let (engine, _) = g.as_ref().ok_or((503, "the engine is not loaded".to_string()))?;
        if !engine.reads() {
            return Err(bad(format!("{} makes pictures; it does not read them (an OCR model does)", self.model)));
        }
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let p = &self.progress;
        *p.lock().unwrap() = json!({"busy": true, "reading": true, "pages": n_pages, "prompt": prompt, "text": "", "tokens": 0, "seconds": 0});
        let mut text = String::new();
        let mut pieces = 0u64;
        let out = engine.ocr(&req, &mut |t| {
            text.push_str(t);
            pieces += 1;
            // the page polls this: the text so far, about a token a piece
            if pieces.is_multiple_of(4) {
                *p.lock().unwrap() = json!({"busy": true, "reading": true, "pages": n_pages, "prompt": prompt, "text": text, "tokens": pieces,
                                            "seconds": t0.elapsed().as_secs_f64()});
            }
        });
        *p.lock().unwrap() = json!({"busy": false});
        let out = out.map_err(|e| engine_fail(e, false))?;
        let seconds = t0.elapsed().as_secs_f64();
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let tok_s = out.tokens as f64 / out.seconds.max(1e-9);
        let read_tok_s = out.prompt_tokens as f64 / out.prompt_seconds.max(1e-9);
        let mut h = self.history.lock().unwrap();
        h.push_front(json!({"kind": "ocr", "prompt": out.prompt, "pages": n_pages, "text": out.text, "tokens": out.tokens, "prompt_tokens": out.prompt_tokens,
                            "seconds": seconds, "tok_s": tok_s, "wh": wh, "created": now()}));
        h.truncate(50);
        Ok(json!({"created": now(), "model": self.model, "text": out.text, "prompt": out.prompt, "pages": n_pages, "tokens": out.tokens, "prompt_tokens": out.prompt_tokens,
                  "prompt_seconds": out.prompt_seconds, "read_tok_s": read_tok_s, "write_seconds": out.seconds, "tok_s": tok_s, "seconds": seconds, "wh": wh}))
    }

    /// POST /internal_api/images/vectorize: {image (base64 / data URL), max_length, beams, sample, top_p, temperature,
    /// repetition_penalty, seed} - the picture written as SVG by a vectorizer (StarVector)
    fn vectorize(&self, b: &Value) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        let raw = b["image"].as_str().filter(|v| !v.is_empty()).ok_or_else(|| bad("image: the picture (base64 or a data: URL) is required".into()))?;
        let pic = init_picture(raw).map_err(bad)?;
        let int = |k: &str| -> Result<Option<i64>, (u16, String)> {
            match &b[k] {
                Value::Null => Ok(None),
                v => v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).map(Some).ok_or_else(|| bad(format!("{k}: a whole number"))),
            }
        };
        let num = |k: &str| -> Result<Option<f32>, (u16, String)> {
            match &b[k] {
                Value::Null => Ok(None),
                v => v.as_f64().map(|x| Some(x as f32)).ok_or_else(|| bad(format!("{k}: a number"))),
            }
        };
        let req = nextcuda_image::VectorizeRequest {
            picture: pic,
            // the engine holds it to its model's positions (StarCoder 8192, Unlimited-SVG 32768)
            max_length: int("max_length")?.map(|v| v.clamp(1, 32768) as u32).unwrap_or(0),
            max_tokens: int("max_tokens")?.map(|v| v.clamp(1, 32768) as u32).unwrap_or(0),
            beams: int("beams")?.map(|v| v.clamp(1, 64) as u32),
            sample: b["sample"].as_bool(),
            top_p: num("top_p")?,
            temperature: num("temperature")?,
            repetition_penalty: num("repetition_penalty")?,
            seed: int("seed")?.map(|v| v as u64).unwrap_or_else(|| now() ^ 0x5f37),
        };
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = self.locked();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let (engine, _) = match g.as_ref() {
            None => return Err((503, "the engine is not loaded".into())),
            Some((e, _)) if !e.vectorizes() => return Err((400, format!("{} does not write pictures as SVG (starvector-1b-im2svg does)", self.model))),
            Some(x) => x,
        };
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let j0 = self.tele.joules();
        let t0 = Instant::now();
        let p = &self.progress;
        let what = format!("vectorize {}x{}", req.picture.width, req.picture.height);
        let mut n = 0u32;
        // the SVG so far, in the progress (as an OCR reading's text) at most ten times a second: a page draws it live
        let mut text = String::new();
        let mut shown = 0f64;
        let of = if req.max_tokens > 0 { req.max_tokens } else { req.max_length };
        let out = engine.vectorize(&req, &mut |piece| {
            n += 1;
            text.push_str(piece);
            let secs = t0.elapsed().as_secs_f64();
            if secs - shown >= 0.1 || n == 1 {
                shown = secs;
                *p.lock().unwrap() = json!({"busy": true, "prompt": what, "at": n, "of": of.max(n), "phase": "tokens", "tokens": n, "text": text, "seconds": secs});
            }
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        let out = out.map_err(|e| engine_fail(e, false))?;
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let tok_s = out.tokens as f64 / out.seconds.max(1e-9);
        {
            let mut h = self.history.lock().unwrap();
            h.push_front(json!({"kind": "vectorize", "prompt": format!("{} tokens{}", out.tokens, if out.closed { "" } else { ", cut at max_length" }),
                                "seconds": out.prompt_seconds + out.seconds, "wh": wh, "created": now()}));
            h.truncate(200);
        }
        // the answer's SVG checked as XML here too (whatever the engine): valid, or the parser's reason
        let parse_error = nextcuda_image::svg::parse_error(&out.svg);
        let mut one = json!({"svg": out.svg, "closed": out.closed, "truncated": out.truncated, "repaired": out.repaired, "tokens": out.tokens,
                             "max_length": out.max_length, "valid": parse_error.is_none(), "parse_error": parse_error});
        // render: true - the SVG drawn here too (a PNG on white, its longer side render_size, default 1024)
        if b["render"].as_bool() == Some(true) {
            let side = b["render_size"].as_u64().unwrap_or(1024).clamp(16, crate::svgrender::MAX_SIDE as u64) as u32;
            match crate::svgrender::png(&out.svg, side) {
                Ok((png, w, h)) => {
                    one["png"] = json!(http::base64(&png));
                    one["png_width"] = json!(w);
                    one["png_height"] = json!(h);
                }
                Err(e) => one["render_error"] = json!(e),
            }
        }
        Ok(json!({"created": now(), "model": self.model, "data": [one],
                  "nextsycl": {"seconds": out.prompt_seconds + out.seconds, "prompt_seconds": out.prompt_seconds, "prompt_tokens": out.prompt_tokens, "tokens": out.tokens,
                               "tok_s": tok_s, "pp_tok_s": out.prompt_tokens as f64 / out.prompt_seconds.max(1e-9), "wh": wh}}))
    }

    /// POST /internal_api/images/svg-fit: {image (base64 / data URL), style, paths, schedule, iters, segments, size, stroke_width,
    /// udf, xing_weight, background, preview_every, png, seed} - the picture fitted with SVG paths (svgrender); the
    /// progress carries each step, and the SVG so far every preview_every steps; a cancel stops it at the next step
    fn svg_fit(&self, b: &Value) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        let raw = b["image"].as_str().filter(|v| !v.is_empty()).ok_or_else(|| bad("image: the picture (base64 or a data: URL) is required".into()))?;
        let pic = init_picture(raw).map_err(bad)?;
        let int = |k: &str| -> Result<u32, (u16, String)> {
            match &b[k] {
                Value::Null => Ok(0),
                v => v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).map(|x| x.min(u32::MAX as u64) as u32)
                    .ok_or_else(|| bad(format!("{k}: a whole number"))),
            }
        };
        let background = match b["background"].as_str().filter(|v| !v.is_empty()) {
            None => None,
            Some(h) => {
                let x = h.trim_start_matches('#');
                if x.len() != 6 || !x.chars().all(|c| c.is_ascii_hexdigit()) {
                    return Err(bad(format!("background {h:?}: #rrggbb")));
                }
                let c = |i: usize| u8::from_str_radix(&x[i..i + 2], 16).unwrap_or(255) as f32 / 255.0;
                Some([c(0), c(2), c(4)])
            }
        };
        let req = nextcuda_image::SvgFitRequest {
            picture: pic,
            style: b["style"].as_str().unwrap_or("").to_string(),
            paths: int("paths")?,
            schedule: b["schedule"].as_array().map(|a| a.iter().filter_map(Value::as_u64).map(|v| v.min(4096) as u32).collect()).unwrap_or_default(),
            iters: int("iters")?,
            segments: int("segments")?,
            size: int("size")?,
            stroke_width: b["stroke_width"].as_f64().unwrap_or(0.0) as f32,
            udf: b["udf"].as_bool(),
            xing_weight: b["xing_weight"].as_f64().map(|v| v as f32),
            background,
            preview_every: if b["preview_every"].is_null() { 25 } else { int("preview_every")? },
            seed: b["seed"].as_u64().unwrap_or(0),
        };
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = self.locked();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let (engine, _) = match g.as_ref() {
            None => return Err((503, "the engine is not loaded".into())),
            Some((e, _)) if !e.fits_svg() => return Err((400, format!("{} does not fit pictures with SVG paths (svgrender-live does)", self.model))),
            Some(x) => x,
        };
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let j0 = self.tele.joules();
        let p = &self.progress;
        let what = format!("svg {} {}x{}", if req.style.is_empty() { "iconography" } else { &req.style }, req.picture.width, req.picture.height);
        let mut svg: Option<(String, u32)> = None;
        let out = engine.svg_fit(&req, &mut |st| {
            if let Some(s) = &st.svg {
                svg = Some((s.clone(), st.at));
            }
            let mut v = json!({"busy": true, "prompt": what, "at": st.at, "of": st.of, "phase": "steps", "seconds": st.seconds, "layer": st.layer,
                               "layers": st.layers, "paths": st.paths, "loss": st.loss});
            if let Some((s, at)) = &svg {
                v["svg"] = json!(s);
                v["svg_at"] = json!(at);
            }
            *p.lock().unwrap() = v;
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        let out = out.map_err(|e| engine_fail(e, false))?;
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let png = match (b["png"].as_bool().unwrap_or(false), &out.render) {
            (true, Some(r)) => Some(http::base64(&r.png_bytes(&[("model", self.model.clone())]).map_err(|e| (500u16, e))?)),
            _ => None,
        };
        {
            let mut h = self.history.lock().unwrap();
            h.push_front(json!({"kind": "svg-fit", "prompt": format!("{} paths, {} steps, PSNR {:.1} dB", out.paths, out.steps, out.psnr),
                                "seconds": out.seconds, "wh": wh, "created": now()}));
            h.truncate(200);
        }
        let mut item = json!({"svg": out.svg, "paths": out.paths, "layers": out.layers, "steps": out.steps, "width": out.width, "height": out.height,
                              "loss": out.loss, "mse": out.mse, "psnr": out.psnr});
        if let Some(p) = png {
            item["png_b64_json"] = json!(p);
        }
        Ok(json!({"created": now(), "data": [item],
                  "nextsycl": {"seconds": out.seconds, "steps": out.steps, "ms_per_step": 1e3 * out.seconds / out.steps.max(1) as f64, "wh": wh}}))
    }

    /// POST /internal_api/images/remove-background: {image (base64 / data URL), model, mask, response_format}: the RGBA picture
    /// (straight alpha) and with mask the mask, kept and linked (url) or as base64 (b64_json, the default)
    /// The engine's lock, the pipeline loaded again when the describer took its place
    fn locked(&self) -> std::sync::MutexGuard<'_, Option<Loaded>> {
        let mut g = self.engine.lock().unwrap_or_else(|p| p.into_inner());
        if g.is_none() {
            *self.progress.lock().unwrap() = json!({"busy": true, "loading": true, "prompt": format!("{} loading", self.model), "seconds": 0});
            let _ = self.reload(&mut g);
            *self.progress.lock().unwrap() = json!({"busy": false});
        }
        g
    }

    /// The plain pipeline loaded in the describer's place (the describer let go first: its memory is the pipeline's)
    fn reload(&self, g: &mut Option<Loaded>) -> Result<(), (u16, String)> {
        *self.describer.lock().unwrap_or_else(|p| p.into_inner()) = None;
        match (self.load)(&[], &mut |l| eprintln!("{l}")) {
            Ok(e) => {
                *g = Some((e, Vec::new()));
                Ok(())
            }
            Err(e) => {
                *self.progress.lock().unwrap() = json!({"busy": false});
                let m = nextcuda_image::tag_device_oom(&format!("loading {} again after the describer: {e}", self.model), None);
                Err((engine_fail_status(&m), m))
            }
        }
    }

    /// POST /internal_api/images/describe: {image (base64 / data URL), system, user, max_tokens, temperature, seed, request_id} -
    /// the model's own text encoder reading the picture and writing (image.describe's describer "native"). The
    /// pipeline is dropped for it (one or the other on the card) and loaded again by the next request that draws
    pub(crate) fn describe(&self, b: &Value) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        let Some(load) = &self.describe_load else {
            return Err(bad(format!("{}: its text encoder does not read pictures (describer native)", self.model)));
        };
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let raw = b["image"].as_str().filter(|v| !v.is_empty()).ok_or_else(|| bad("image: the picture (base64 or a data: URL) is required".into()))?;
        let picture = init_picture(raw).map_err(bad)?.rgb();
        let req = DescribeRequest {
            picture,
            system: b["system"].as_str().unwrap_or("").to_string(),
            user: b["user"].as_str().unwrap_or("Write the prompt for this picture.").to_string(),
            max_tokens: b["max_tokens"].as_u64().unwrap_or(220).clamp(1, 4096) as usize,
            temperature: b["temperature"].as_f64().unwrap_or(0.0) as f32,
            seed: b["seed"].as_u64().unwrap_or(0),
        };
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let mut g = self.engine.lock().unwrap_or_else(|p| p.into_inner());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let mut d = self.describer.lock().unwrap_or_else(|p| p.into_inner());
        let mut load_seconds = None;
        if d.is_none() {
            *self.progress.lock().unwrap() = json!({"busy": true, "loading": true, "prompt": "the describer (the text encoder) loading", "seconds": 0});
            // the pipeline's memory first
            *g = None;
            match load(&mut |l| eprintln!("{l}")) {
                Ok(x) => {
                    load_seconds = Some(x.load_seconds());
                    *d = Some(x);
                }
                Err(e) => {
                    drop(d);
                    // back to the pipeline, so the server keeps serving
                    let _ = self.reload(&mut g);
                    *self.progress.lock().unwrap() = json!({"busy": false});
                    let m = nextcuda_image::tag_device_oom(&format!("loading {}'s describer: {e}", self.model), None);
                    return Err((engine_fail_status(&m), m));
                }
            }
        }
        let describer = d.as_ref().expect("loaded above");
        let p = &self.progress;
        let out = describer.describe(&req, &mut |n| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": "describing the picture", "at": n, "of": req.max_tokens, "seconds": t0.elapsed().as_secs_f64()});
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *self.progress.lock().unwrap() = json!({"busy": false});
        let stopped = self.cancel.stopping();
        let out = out.map_err(|e| engine_fail(e, stopped))?;
        let energy = self.tele.joules().zip(j0).map(|(a, b)| (a - b).max(0.0) / 3600.0);
        Ok(json!({
            "text": out.text, "encoder": describer.encoder(), "model": self.model,
            "prompt_tokens": out.prompt_tokens, "generated": out.generated, "finish": out.finish,
            "read_seconds": out.read_seconds, "generate_seconds": out.generate_seconds, "seconds": t0.elapsed().as_secs_f64(),
            "load_seconds": load_seconds, "seen": {"width": out.seen.0, "height": out.seen.1}, "held_mb": out.held_mb, "energy_wh": energy,
        }))
    }

    fn remove_background(&self, b: &Value, base: &str) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        let raw = b["image"].as_str().filter(|v| !v.is_empty()).ok_or_else(|| bad("image: the picture (base64 or a data: URL) is required".into()))?;
        let pic = init_picture(raw).map_err(bad)?;
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let url = b["response_format"].as_str() == Some("url");
        if url && self.out_dir.is_none() {
            return Err(bad("response_format url: this server keeps no files (start it with an output directory)".into()));
        }
        let want_mask = b["mask"].as_bool().unwrap_or(false);
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = self.locked();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let (engine, _) = match g.as_ref() {
            None => return Err((503, "the engine is not loaded".into())),
            Some((e, _)) if !e.removes_background() => return Err(bad(format!("{} does not remove backgrounds (birefnet, isnet-general-use, rmbg-3.0 do)", self.model))),
            Some(x) => x,
        };
        let t0 = Instant::now();
        *self.progress.lock().unwrap() = json!({"busy": true, "prompt": format!("remove the background of {}x{}", pic.width, pic.height), "at": 0, "of": 1, "phase": "mask"});
        let out = engine.remove_background(&pic, b["post_process_mask"].as_bool().unwrap_or(false));
        *self.progress.lock().unwrap() = json!({"busy": false});
        let (rgba, mask) = out.map_err(|e| (500u16, e.0))?;
        let seconds = t0.elapsed().as_secs_f64();
        let png = rgba.png_bytes(&[("model", self.model.clone()), ("seconds", format!("{seconds:.3}"))]).map_err(|e| (500u16, e))?;
        let mpng = if want_mask { Some(mask.png_bytes(&[("model", self.model.clone())]).map_err(|e| (500u16, e))?) } else { None };
        let mut item = json!({"width": pic.width, "height": pic.height, "model": self.model});
        if let (true, Some(dir)) = (url, &self.out_dir) {
            let model = self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
            let mut f = owned_file(dir, |u| format!("{u}-{model}-cutout.png"), &png)?;
            let name = f.name();
            item["url"] = json!(format!("{base}/v1/images/files/{name}"));
            if let Some(m) = &mpng {
                let mut mf = owned_file(dir, |_| format!("{}-mask.png", name.trim_end_matches(".png")), m)?;
                mf.keep = true;
                item["mask_url"] = json!(format!("{base}/v1/images/files/{}", mf.name()));
            }
            f.keep = true;
            let mut h = self.history.lock().unwrap();
            h.push_front(json!({"kind": "cutout", "url": format!("/v1/images/files/{name}"), "prompt": "background removed", "width": pic.width,
                                "height": pic.height, "seconds": seconds, "created": now()}));
            h.truncate(200);
        } else {
            item["b64_json"] = json!(http::base64(&png));
            if let Some(m) = &mpng {
                item["mask_b64_json"] = json!(http::base64(m));
            }
        }
        Ok(json!({"created": now(), "data": [item], "nextsycl": {"seconds": seconds}}))
    }

    /// POST /internal_api/images/layers: {image, model, prompt, negative_prompt, layers, steps, cfg, resolution, seed, cfg_normalize,
    /// response_format} - the picture taken apart (Qwen-Image-Layered): the layers as RGBA PNGs at the working size, kept and
    /// linked (url: <name>-layer<i>.png, the default) or as base64 (b64_json); the denoising step is in the progress. The
    /// caption (`prompt`) is needed here: image.layers on the front door writes one with a describer when the caller gives none
    fn layers(&self, b: &Value, base: &str) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        let raw = b["image"].as_str().filter(|v| !v.is_empty()).ok_or_else(|| bad("image: the picture (base64 or a data: URL) is required".into()))?;
        let pic = init_picture(raw).map_err(bad)?;
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let num = |k: &str, lo: u64, hi: u64| -> Result<Option<u64>, (u16, String)> {
            match &b[k] {
                Value::Null => Ok(None),
                v => {
                    let x = v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).ok_or_else(|| bad(format!("{k}: a whole number")))?;
                    if !(lo..=hi).contains(&x) {
                        return Err(bad(format!("{k} {x}: from {lo} to {hi}")));
                    }
                    Ok(Some(x))
                }
            }
        };
        let layers = num("layers", 2, 10)?.unwrap_or(4) as u32;
        let steps = num("steps", 10, 100)?.map(|v| v as u32);
        let resolution = match num("resolution", 0, u64::MAX)? {
            Some(r) if r != 640 && r != 1024 => return Err(bad(format!("resolution {r}: 640 or 1024"))),
            r => r.map(|r| r as u32),
        };
        let cfg = match &b["cfg"] {
            Value::Null => None,
            v => {
                let x = v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).ok_or_else(|| bad("cfg: a number".into()))?;
                if !(1.0..=20.0).contains(&x) {
                    return Err(bad(format!("cfg {x}: from 1 to 20")));
                }
                Some(x as f32)
            }
        };
        let seed = num("seed", 0, u64::MAX)?.unwrap_or(0);
        let caption = b["prompt"].as_str().map(str::trim).filter(|p| !p.is_empty()).map(str::to_string)
            .ok_or_else(|| bad("prompt: the caption (what the picture shows) is needed here; image.layers writes one when none is given".into()))?;
        let url = b["response_format"].as_str() != Some("b64_json");
        if url && self.out_dir.is_none() {
            return Err(bad("response_format url: this server keeps no files (start it with an output directory, or ask b64_json)".into()));
        }
        let req = nextcuda_image::LayersRequest {
            picture: pic,
            caption: Some(caption),
            negative: b["negative_prompt"].as_str().map(str::to_string),
            layers,
            steps,
            cfg,
            resolution,
            seed,
            cfg_normalize: b["cfg_normalize"].as_bool(),
            extra: Default::default(),
        };
        let (pw, ph) = (req.picture.width, req.picture.height);
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = self.locked();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let (engine, _) = match g.as_ref() {
            None => return Err((503, "the engine is not loaded".into())),
            Some((e, _)) if !e.decomposes() => return Err(bad(format!("{} does not decompose pictures into layers (qwen-image-layered-q4km does)", self.model))),
            Some(x) => x,
        };
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let j0 = self.tele.joules();
        let t0 = Instant::now();
        let what = format!("{layers} layers of a {pw}x{ph} picture");
        let p = &self.progress;
        *p.lock().unwrap() = json!({"busy": true, "prompt": what, "at": 0, "of": steps.unwrap_or(50), "phase": "prepare", "seconds": 0.0});
        let out = engine.decompose(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": what, "at": st.at, "of": st.of, "phase": if st.at == 0 { "prepare" } else { "layers" },
                                        "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        let out = out.map_err(|e| engine_fail(e, false))?;
        let seconds = t0.elapsed().as_secs_f64();
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let model = self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        let stem = unique();
        let mut data = Vec::with_capacity(out.layers.len());
        let mut kept = Vec::new();
        for (i, layer) in out.layers.iter().enumerate() {
            let meta = [("prompt", out.caption.clone()), ("model", self.model.clone()), ("seed", seed.to_string()), ("layer", i.to_string()),
                        ("size", format!("{}x{}", layer.width, layer.height)), ("steps", out.steps.to_string()), ("seconds", format!("{seconds:.2}"))];
            let png = layer.png_bytes(&meta).map_err(|e| (500u16, e))?;
            let mut item = json!({"index": i, "width": layer.width, "height": layer.height});
            match (url, &self.out_dir) {
                (true, Some(dir)) => {
                    let f = owned_file(dir, |_| format!("{stem}-{model}-layer{i}.png"), &png)?;
                    let name = f.name();
                    item["url"] = json!(format!("{base}/v1/images/files/{name}"));
                    kept.push(f);
                    let mut h = self.history.lock().unwrap();
                    h.push_front(json!({"kind": "layer", "url": format!("/v1/images/files/{name}"), "prompt": out.caption, "seed": seed, "steps": out.steps,
                                        "width": layer.width, "height": layer.height, "layer": i, "seconds": seconds, "created": now()}));
                    h.truncate(200);
                }
                _ => item["b64_json"] = json!(http::base64(&png)),
            }
            data.push(item);
        }
        for f in &mut kept {
            f.keep = true;
        }
        Ok(json!({"created": now(), "model": self.model, "data": data, "caption": out.caption, "captioned": false, "layers": layers,
                  "width": out.width, "height": out.height, "steps": out.steps, "cfg": cfg.unwrap_or(4.0), "resolution": resolution.unwrap_or(640),
                  "seed": seed, "nextsycl": {"seconds": seconds, "wh": wh, "steps": out.steps, "seed": seed}}))
    }

    /// An upscale request's settings (image.upscale and video.upscale share them)
    fn upscale_req(b: &Value, picture: nextcuda_image::Picture) -> Result<nextcuda_image::UpscaleRequest, (u16, String)> {
        let bad = |m: String| (400u16, m);
        let int = |k: &str| -> Result<Option<i64>, (u16, String)> {
            match &b[k] {
                Value::Null => Ok(None),
                v => v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).map(Some).ok_or_else(|| bad(format!("{k}: a whole number"))),
            }
        };
        Ok(nextcuda_image::UpscaleRequest {
            picture,
            variant: b["variant"].as_str().filter(|v| !v.is_empty()).map(str::to_string),
            scale: int("scale")?.map(|v| v.clamp(1, 32) as u32),
            noise: int("noise")?.map(|v| v as i32),
            tile: int("tile")?.map(|v| v.clamp(32, 4096) as u32),
        })
    }

    /// The engine for an upscale, one request at a time (as a generation)
    fn upscaler(&self, b: &Value) -> Result<std::sync::MutexGuard<'_, Option<(Box<dyn ImageEngine>, Vec<LoraUse>)>>, (u16, String)> {
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = self.locked();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        match g.as_ref() {
            None => Err((503, "the engine is not loaded".into())),
            Some((e, _)) if e.upscale_variants().is_empty() => Err((400, format!("{} makes pictures; it does not upscale them (real-esrgan, waifu2x do)", self.model))),
            _ => Ok(g),
        }
    }

    /// POST /internal_api/images/upscale: {image (base64 / data URL), variant, scale, noise, tile, response_format} (the vectorize route: see `vectorize`)
    fn upscale(&self, b: &Value, base: &str) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        let raw = b["image"].as_str().filter(|v| !v.is_empty()).ok_or_else(|| bad("image: the picture (base64 or a data: URL) is required".into()))?;
        let pic = init_picture(raw).map_err(bad)?;
        let req = Self::upscale_req(b, pic)?;
        let url = b["response_format"].as_str() == Some("url");
        if url && self.out_dir.is_none() {
            return Err(bad("response_format url: this server keeps no files (start it with an output directory)".into()));
        }
        let g = self.upscaler(b)?;
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let (engine, _) = g.as_ref().expect("checked");
        let j0 = self.tele.joules();
        let p = &self.progress;
        let what = format!("upscale {}x{}", req.picture.width, req.picture.height);
        let out = engine.upscale(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": what, "at": st.at, "of": st.of, "phase": "tiles", "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        let (pic, info) = out.map_err(|e| engine_fail(e, false))?;
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let meta = [("model", self.model.clone()), ("variant", info.variant.clone()), ("scale", info.scale.to_string()),
                    ("noise", info.noise.map(|n| n.to_string()).unwrap_or_default()), ("size", format!("{}x{}", pic.width, pic.height)),
                    ("seconds", format!("{:.2}", info.seconds))];
        let png = pic.png_bytes(&meta).map_err(|e| (500u16, e))?;
        let mut item = json!({"width": pic.width, "height": pic.height, "variant": info.variant, "scale": info.scale, "noise": info.noise});
        if let Some(dir) = &self.out_dir {
            let model = self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
            let mut file = owned_file(dir, |u| format!("{u}-{model}-x{}.png", info.scale), &png)?;
            file.keep = true;
            let name = file.name();
            let mut h = self.history.lock().unwrap();
            h.push_front(json!({"kind": "upscale", "url": format!("/v1/images/files/{name}"), "prompt": format!("{} {}x", info.variant, info.scale),
                                "width": pic.width, "height": pic.height, "seconds": info.seconds, "wh": wh, "created": now()}));
            h.truncate(200);
            if url {
                item["url"] = json!(format!("{base}/v1/images/files/{name}"));
            }
        }
        if !url {
            item["b64_json"] = json!(http::base64(&png));
        }
        Ok(json!({"created": now(), "data": [item], "nextsycl": {"seconds": info.seconds, "tiles": info.tiles, "tile": info.tile, "wh": wh}}))
    }

    /// POST /internal_api/videos/upscale: {video (base64 / data URL) | path (a clip on this machine: the front door's `file`),
    /// variant, scale, noise, tile, crf} - every frame through the upscaler (ffmpeg decodes and encodes, the audio
    /// copied as it was), an MP4 back as a link (the server keeps it) or base64
    fn upscale_video(&self, b: &Value, base: &str) -> Result<Value, (u16, String)> {
        use std::io::{Read, Write};
        use std::process::{Command, Stdio};
        let bad = |m: String| (400u16, m);
        let dir = self.out_dir.clone().ok_or_else(|| bad("video.upscale needs a server that keeps files (start it with an output directory)".into()))?;
        // an inline clip: a temporary file of this request's own, removed whatever happens (the guard)
        let mut _src_file: Option<Owned> = None;
        let src = match (b["video"].as_str().filter(|v| !v.is_empty()), b["path"].as_str().filter(|v| !v.is_empty())) {
            (Some(v), _) => {
                let bytes = http::unbase64(v).map_err(|e| bad(format!("video: {e}")))?;
                let f = owned_file(&std::env::temp_dir(), |u| format!("nc-upscale-{u}.in"), &bytes)?;
                let p = f.path.clone();
                _src_file = Some(f);
                (p, false)
            }
            (None, Some(p)) if std::path::Path::new(p).is_file() => (PathBuf::from(p), false),
            (None, Some(p)) => return Err((404, format!("{p}: no such clip"))),
            _ => return Err(bad("video: the clip (base64 or a data: URL), or file (a clip made here), is required".into())),
        };
        let cleanup = |f: &PathBuf, tmp: bool| {
            if tmp {
                let _ = std::fs::remove_file(f);
            }
        };
        let probe = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                                 "stream=width,height,avg_frame_rate,nb_read_packets", "-of", "json"]).arg(&src.0).output();
        let info: Value = probe.ok().and_then(|o| serde_json::from_slice(&o.stdout).ok()).unwrap_or(Value::Null);
        let st = &info["streams"][0];
        let (w, h) = (st["width"].as_u64().unwrap_or(0) as usize, st["height"].as_u64().unwrap_or(0) as usize);
        if w == 0 || h == 0 {
            cleanup(&src.0, src.1);
            return Err(bad("video: not a clip ffprobe reads (no video stream)".into()));
        }
        let fps = st["avg_frame_rate"].as_str().unwrap_or("24/1").to_string();
        let frames: u32 = st["nb_read_packets"].as_str().and_then(|v| v.parse().ok()).unwrap_or(0);
        let probe_pic = nextcuda_image::Picture { width: w as u32, height: h as u32, channels: 3, data: Vec::new() };
        let req0 = Self::upscale_req(b, probe_pic)?;
        let g = self.upscaler(b)?;
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            cleanup(&src.0, src.1);
            return Err((499, "cancelled".into()));
        };
        let (engine, _) = g.as_ref().expect("checked");
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        // the result's name reserved now (created empty, exclusively): ffmpeg writes into this request's own file
        let model = self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        let mut out_file = owned_file(&dir, |u| format!("{u}-{model}-upscaled.mp4"), &[])?;
        let name = out_file.name();
        let out_path = out_file.path.clone();
        let crf = b["crf"].as_u64().unwrap_or(16).min(40).to_string();
        let mut dec = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(&src.0).args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| (500u16, format!("ffmpeg: {e}")))?;
        let mut enc: Option<std::process::Child> = None;
        let mut out_size = (0usize, 0usize);
        let mut info_last = None;
        let mut n = 0u32;
        let mut buf = vec![0u8; w * h * 3];
        let p = &self.progress;
        let clips = engine.upscales_clips();
        let r: Result<(), (u16, String)> = (|| {
            let mut stdout = dec.stdout.take().ok_or((500u16, "ffmpeg's output".to_string()))?;
            if clips {
                // a video super-resolution model: the whole clip through it, frames in and out as they come
                let mut extra = nextcuda_image::Given::new();
                for (k, v) in b["options"].as_object().into_iter().flatten().chain(b.as_object().into_iter().flatten()) {
                    if ["sparse_ratio", "local_range", "color_fix"].contains(&k.as_str()) {
                        extra.insert(k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string));
                    }
                }
                let creq = nextcuda_image::ClipUpscaleRequest { width: w as u32, height: h as u32, frames: (frames > 0).then_some(frames), variant: req0.variant.clone(),
                                                                scale: req0.scale, seed: b["seed"].as_u64(), extra };
                let mut stopped = None;
                // ffmpeg's frames read on a thread of their own and the encoder fed from another, through short queues: the
                // engine's thread drives the cards and waits for neither pipe
                let (ftx, frx) = std::sync::mpsc::sync_channel::<Vec<u8>>(16);
                let info = std::thread::scope(|sc| -> Result<nextcuda_image::UpscaleInfo, (u16, String)> {
                    let (fw, fh) = (w, h);
                    sc.spawn(move || {
                        let mut buf = vec![0u8; fw * fh * 3];
                        while stdout.read_exact(&mut buf).is_ok() {
                            if ftx.send(buf.clone()).is_err() {
                                break;
                            }
                        }
                    });
                    let mut wtx: Option<std::sync::mpsc::SyncSender<Vec<u8>>> = None;
                    let r = {
                        let mut next = || -> nextcuda_core::Result<Option<Vec<u8>>> {
                            if self.cancel.stopping() {
                                return Err(nextcuda_core::Error("cancelled".into()));
                            }
                            Ok(frx.recv().ok())
                        };
                        let mut emit = |pic: nextcuda_image::Picture| -> nextcuda_core::Result<()> {
                            if enc.is_none() {
                                out_size = (pic.width as usize, pic.height as usize);
                                let mut child = Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{}x{}", pic.width, pic.height),
                                                                   "-r", &fps, "-i", "-", "-i"]).arg(&src.0)
                                    .args(["-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium", "-crf", &crf, "-pix_fmt", "yuv420p", "-c:a", "copy",
                                           "-movflags", "+faststart"]).arg(&out_path)
                                    .stdin(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| nextcuda_core::Error(format!("ffmpeg: {e}")))?;
                                let mut stdin = child.stdin.take().ok_or_else(|| nextcuda_core::Error("ffmpeg's input".into()))?;
                                let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(16);
                                sc.spawn(move || rx.iter().all(|f| stdin.write_all(&f).is_ok()));
                                wtx = Some(tx);
                                enc = Some(child);
                            }
                            wtx.as_ref().ok_or_else(|| nextcuda_core::Error("the encoder".into()))?.send(pic.data)
                                .map_err(|_| nextcuda_core::Error("the encoder stopped".into()))?;
                            n += 1;
                            Ok(())
                        };
                        engine.upscale_clip(&creq, &mut next, &mut emit, &mut |st| {
                            *p.lock().unwrap() = json!({"busy": true, "prompt": format!("upscale a clip {w}x{h}"), "at": st.at, "of": st.of.max(st.at), "phase": "frames",
                                                        "seconds": t0.elapsed().as_secs_f64()});
                            if self.cancel.stopping() {
                                stopped = Some(());
                                return Err(nextcuda_core::Error("cancelled".into()));
                            }
                            Ok(())
                        })
                    };
                    // the reader stops at its next frame, the writer when its queue is drained
                    drop(frx);
                    drop(wtx);
                    r.map_err(|e| engine_fail(e, stopped.is_some()))
                })?;
                info_last = Some(info);
                return Ok(());
            }
            loop {
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                let mut req = req0.clone();
                req.picture = nextcuda_image::Picture { width: w as u32, height: h as u32, channels: 3, data: buf.clone() };
                let (pic, info) = engine.upscale(&req, &mut |_| if self.cancel.stopping() { Err(nextcuda_core::Error("cancelled".into())) } else { Ok(()) })
                    .map_err(|e| engine_fail(e, false))?;
                if enc.is_none() {
                    out_size = (pic.width as usize, pic.height as usize);
                    // the source's audio, as it was; H.264 4:2:0 for any player
                    enc = Some(Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{}x{}", pic.width, pic.height),
                                                       "-r", &fps, "-i", "-", "-i"]).arg(&src.0)
                        .args(["-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium", "-crf", &crf, "-pix_fmt", "yuv420p", "-c:a", "copy",
                               "-movflags", "+faststart"]).arg(&out_path)
                        .stdin(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| (500u16, format!("ffmpeg: {e}")))?);
                }
                enc.as_mut().and_then(|e| e.stdin.as_mut()).ok_or((500u16, "ffmpeg's input".to_string()))?
                    .write_all(&pic.data).map_err(|e| (500u16, format!("the encoder: {e}")))?;
                n += 1;
                info_last = Some(info);
                *p.lock().unwrap() = json!({"busy": true, "prompt": format!("upscale a clip {w}x{h}"), "at": n, "of": frames.max(n), "phase": "frames",
                                            "seconds": t0.elapsed().as_secs_f64()});
            }
            Ok(())
        })();
        *p.lock().unwrap() = json!({"busy": false});
        let _ = dec.kill();
        let _ = dec.wait();
        let enc_ok = match enc {
            Some(mut e) => {
                drop(e.stdin.take());
                e.wait().map(|s| s.success()).unwrap_or(false)
            }
            None => false,
        };
        cleanup(&src.0, src.1);
        if let Err(e) = r {
            let _ = std::fs::remove_file(&out_path);
            return Err(e);
        }
        if n == 0 || !enc_ok {
            let _ = std::fs::remove_file(&out_path);
            return Err((500, if n == 0 { "the clip had no frames ffmpeg could decode".into() } else { "the encoder failed (ffmpeg)".into() }));
        }
        out_file.keep = true;
        let seconds = t0.elapsed().as_secs_f64();
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let info = info_last.unwrap_or_default();
        let mut item = json!({"width": out_size.0, "height": out_size.1, "frames": n, "fps": fps, "variant": info.variant, "scale": info.scale, "noise": info.noise,
                              "name": name, "url": format!("{base}/v1/images/files/{name}")});
        if b["response_format"].as_str() == Some("b64_json") {
            let bytes = std::fs::read(&out_path).map_err(|e| (500u16, format!("{}: {e}", out_path.display())))?;
            item["b64_json"] = json!(http::base64(&bytes));
        }
        let mut hist = self.history.lock().unwrap();
        hist.push_front(json!({"kind": "upscale-video", "url": format!("/v1/images/files/{name}"), "prompt": format!("{} {}x, {n} frames", info.variant, info.scale),
                               "width": out_size.0, "height": out_size.1, "seconds": seconds, "wh": wh, "created": now()}));
        hist.truncate(200);
        Ok(json!({"created": now(), "data": [item], "nextsycl": {"seconds": seconds, "frames": n, "fps_done": n as f64 / seconds.max(1e-9), "wh": wh}}))
    }

    /// POST /internal_api/videos/inpaint (the page's and the front door's video.inpaint): {video (base64 / data URL) | path (a clip on this machine), mask (a picture: the same
    /// mask on every frame) | mask_video (base64 / data URL) | mask_path, crop "X,Y,W,H", the engine's options
    /// (subvideo_length, neighbor_length, ref_stride, raft_iter, mask_dilation), crf} - what the mask covers (non-zero,
    /// any channel's brightness) taken out of the clip by a video inpainting model (ProPainter) and filled from the rest
    /// of it. Only the crop goes through the model (default: the mask's bounds with 64 pixels round them, or the whole
    /// frame for a mask video; sides rounded down to multiples of 8): the rest of each frame is the source's. An MP4
    /// back (H.264, the audio copied), linked or as base64
    fn inpaint_video(&self, b: &Value, base: &str) -> Result<Value, (u16, String)> {
        use std::io::{Read, Write};
        use std::process::{Command, Stdio};
        let bad = |m: String| (400u16, m);
        let dir = self.out_dir.clone().ok_or_else(|| bad("video.inpaint needs a server that keeps files (start it with an output directory)".into()))?;
        // inline inputs: temporary files of this request's own, removed whatever happens (the guards)
        let mut _guards: Vec<Owned> = vec![];
        let mut input = |data: Option<&str>, path: Option<&str>, what: &str, tag: &str| -> Result<Option<PathBuf>, (u16, String)> {
            match (data.filter(|v| !v.is_empty()), path.filter(|v| !v.is_empty())) {
                (Some(v), _) => {
                    let bytes = http::unbase64(v).map_err(|e| bad(format!("{what}: {e}")))?;
                    let f = owned_file(&std::env::temp_dir(), |u| format!("nc-inpaint-{u}.{tag}"), &bytes)?;
                    let p = f.path.clone();
                    _guards.push(f);
                    Ok(Some(p))
                }
                (None, Some(p)) if std::path::Path::new(p).is_file() => Ok(Some(PathBuf::from(p))),
                (None, Some(p)) => Err((404, format!("{what} {p}: no such file"))),
                _ => Ok(None),
            }
        };
        let src = input(b["video"].as_str(), b["path"].as_str(), "video", "in")?
            .ok_or_else(|| bad("video: the clip (base64 or a data: URL), or file (a clip made here), is required".into()))?;
        let mask_pic = input(b["mask"].as_str(), None, "mask", "mask")?;
        let mask_vid = input(b["mask_video"].as_str(), b["mask_path"].as_str(), "mask_video", "maskv")?;
        let (mask_src, still) = match (mask_pic, mask_vid) {
            (Some(p), None) => (p, true),
            (None, Some(p)) => (p, false),
            (Some(_), Some(_)) => return Err(bad("mask (a picture) or mask_video, not both".into())),
            (None, None) => return Err(bad("mask: what to remove - a picture (white = remove) for every frame, or mask_video, frame for frame".into())),
        };
        let probe = Command::new("ffprobe").args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                                 "stream=width,height,avg_frame_rate,nb_read_packets", "-of", "json"]).arg(&src).output();
        let info: Value = probe.ok().and_then(|o| serde_json::from_slice(&o.stdout).ok()).unwrap_or(Value::Null);
        let st = &info["streams"][0];
        let (w, h) = (st["width"].as_u64().unwrap_or(0) as usize, st["height"].as_u64().unwrap_or(0) as usize);
        if w == 0 || h == 0 {
            return Err(bad("video: not a clip ffprobe reads (no video stream)".into()));
        }
        let fps = st["avg_frame_rate"].as_str().unwrap_or("24/1").to_string();
        let frames: u32 = st["nb_read_packets"].as_str().and_then(|v| v.parse().ok()).unwrap_or(0);
        // a mask picture: read once, at the clip's size
        let gray = |path: &PathBuf, extra: &[&str]| -> Result<std::process::Child, (u16, String)> {
            Command::new("ffmpeg").args(["-v", "error"]).args(extra).arg("-i").arg(path)
                .args(["-vf", &format!("scale={w}:{h}:flags=neighbor,format=gray"), "-f", "rawvideo", "-pix_fmt", "gray", "-"])
                .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| (500u16, format!("ffmpeg: {e}")))
        };
        let still_mask = if still {
            let mut c = gray(&mask_src, &[])?;
            let mut m = vec![0u8; w * h];
            c.stdout.take().ok_or((500u16, "ffmpeg's output".to_string()))?.read_exact(&mut m).map_err(|_| bad("mask: not a picture ffmpeg reads".into()))?;
            let _ = c.wait();
            Some(m)
        } else {
            None
        };
        // the crop: given, else the still mask's bounds plus 64 pixels, else the whole frame; sides to multiples of 8
        let (cx, cy, cw, ch) = match b["crop"].as_str().filter(|c| !c.is_empty()) {
            Some(c) => {
                let v: Vec<usize> = c.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if v.len() != 4 || v[0] + v[2] > w || v[1] + v[3] > h {
                    return Err(bad(format!("crop: X,Y,W,H inside the clip's {w} x {h}")));
                }
                (v[0], v[1], v[2], v[3])
            }
            None => match &still_mask {
                Some(m) => {
                    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
                    for y in 0..h {
                        for x in 0..w {
                            if m[y * w + x] > 127 {
                                x0 = x0.min(x);
                                y0 = y0.min(y);
                                x1 = x1.max(x + 1);
                                y1 = y1.max(y + 1);
                            }
                        }
                    }
                    if x1 <= x0 {
                        return Err(bad("mask: nothing is marked (white = remove)".into()));
                    }
                    let (x0, y0) = (x0.saturating_sub(64), y0.saturating_sub(64));
                    let (x1, y1) = ((x1 + 64).min(w), (y1 + 64).min(h));
                    (x0, y0, x1 - x0, y1 - y0)
                }
                None => (0, 0, w, h),
            },
        };
        let (cw, ch) = (cw / 8 * 8, ch / 8 * 8);
        if cw < 64 || ch < 64 {
            return Err(bad(format!("the region inpainted is {cw} x {ch}: at least 64 x 64 (a larger crop, or a clip of that size)")));
        }
        let mut extra = nextcuda_image::Given::new();
        for (k, v) in b["options"].as_object().into_iter().flatten().chain(b.as_object().into_iter().flatten()) {
            if ["subvideo_length", "neighbor_length", "ref_stride", "raft_iter", "mask_dilation"].contains(&k.as_str()) {
                extra.insert(k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string));
            }
        }
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = self.locked();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let engine = match g.as_ref() {
            None => return Err((503, "the engine is not loaded".into())),
            Some((e, _)) if !e.inpaints_clips() => return Err((400, format!("{} does not inpaint clips (propainter does)", self.model))),
            Some((e, _)) => e,
        };
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let model = self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        let mut out_file = owned_file(&dir, |u| format!("{u}-{model}-inpainted.mp4"), &[])?;
        let name = out_file.name();
        let out_path = out_file.path.clone();
        let crf = b["crf"].as_u64().unwrap_or(16).min(40).to_string();
        let mut dec = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(&src).args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| (500u16, format!("ffmpeg: {e}")))?;
        let mut mdec = if still { None } else { Some(gray(&mask_src, &[])?) };
        let mut enc = Command::new("ffmpeg").args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &fps, "-i", "-", "-i"])
            .arg(&src).args(["-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium", "-crf", &crf, "-pix_fmt", "yuv420p", "-c:a", "copy",
                             "-movflags", "+faststart"]).arg(&out_path)
            .stdin(Stdio::piped()).stderr(Stdio::null()).spawn().map_err(|e| (500u16, format!("ffmpeg: {e}")))?;
        let p = &self.progress;
        let mut n = 0u32;
        let mut stopped = None;
        let crop = move |full: &[u8], c: usize| -> Vec<u8> {
            let mut o = Vec::with_capacity(cw * ch * c);
            for y in cy..cy + ch {
                o.extend_from_slice(&full[(y * w + cx) * c..(y * w + cx + cw) * c]);
            }
            o
        };
        let r: Result<nextcuda_image::InpaintInfo, (u16, String)> = std::thread::scope(|sc| {
            let mut vout = dec.stdout.take().ok_or((500u16, "ffmpeg's output".to_string()))?;
            let mut mout = match mdec.as_mut() {
                Some(c) => Some(c.stdout.take().ok_or((500u16, "ffmpeg's output".to_string()))?),
                None => None,
            };
            let (ftx, frx) = std::sync::mpsc::sync_channel::<(Vec<u8>, Vec<u8>)>(16);
            let sm = still_mask.clone();
            sc.spawn(move || {
                let mut buf = vec![0u8; w * h * 3];
                let mut mb = vec![0u8; w * h];
                while vout.read_exact(&mut buf).is_ok() {
                    let m = match (&mut mout, &sm) {
                        (Some(o), _) => {
                            if o.read_exact(&mut mb).is_err() {
                                break;
                            }
                            mb.clone()
                        }
                        (None, Some(m)) => m.clone(),
                        _ => break,
                    };
                    if ftx.send((buf.clone(), m)).is_err() {
                        break;
                    }
                }
            });
            let mut stdin = enc.stdin.take().ok_or((500u16, "ffmpeg's input".to_string()))?;
            let (wtx, wrx) = std::sync::mpsc::sync_channel::<Vec<u8>>(16);
            sc.spawn(move || wrx.iter().all(|f| stdin.write_all(&f).is_ok()));
            // the full frames in flight, for pasting the made crops back in order
            let (qtx, qrx) = std::sync::mpsc::channel::<Vec<u8>>();
            let req = nextcuda_image::ClipInpaintRequest { width: cw as u32, height: ch as u32, frames: (frames > 0).then_some(frames), extra };
            let mut next = || -> nextcuda_core::Result<Option<(Vec<u8>, Vec<u8>)>> {
                if self.cancel.stopping() {
                    return Err(nextcuda_core::Error("cancelled".into()));
                }
                let Ok((v, m)) = frx.recv() else { return Ok(None) };
                let pair = (crop(&v, 3), crop(&m, 1));
                qtx.send(v).map_err(|_| nextcuda_core::Error("frames in flight".into()))?;
                Ok(Some(pair))
            };
            let mut emit = |pic: nextcuda_image::Picture| -> nextcuda_core::Result<()> {
                let mut full = qrx.recv().map_err(|_| nextcuda_core::Error("a made frame with no frame in flight".into()))?;
                for (r, y) in (cy..cy + ch).enumerate() {
                    full[(y * w + cx) * 3..(y * w + cx + cw) * 3].copy_from_slice(&pic.data[r * cw * 3..(r + 1) * cw * 3]);
                }
                wtx.send(full).map_err(|_| nextcuda_core::Error("the encoder stopped".into()))?;
                n += 1;
                Ok(())
            };
            let r = engine.inpaint_clip(&req, &mut next, &mut emit, &mut |st| {
                *p.lock().unwrap() = json!({"busy": true, "prompt": format!("inpaint a clip {w}x{h} ({cw}x{ch} at {cx},{cy})"), "at": st.at, "of": st.of.max(st.at),
                                            "phase": "frames", "seconds": t0.elapsed().as_secs_f64()});
                if self.cancel.stopping() {
                    stopped = Some(());
                    return Err(nextcuda_core::Error("cancelled".into()));
                }
                Ok(())
            });
            drop(frx);
            drop(wtx);
            r.map_err(|e| engine_fail(e, stopped.is_some()))
        });
        *p.lock().unwrap() = json!({"busy": false});
        let _ = dec.kill();
        let _ = dec.wait();
        if let Some(mut m) = mdec {
            let _ = m.kill();
            let _ = m.wait();
        }
        let enc_ok = enc.wait().map(|s| s.success()).unwrap_or(false);
        drop(g);
        let info = match r {
            Err(e) => {
                let _ = std::fs::remove_file(&out_path);
                return Err(e);
            }
            Ok(i) => i,
        };
        if n == 0 || !enc_ok {
            let _ = std::fs::remove_file(&out_path);
            return Err((500, if n == 0 { "the clip had no frames ffmpeg could decode".into() } else { "the encoder failed (ffmpeg)".into() }));
        }
        out_file.keep = true;
        let seconds = t0.elapsed().as_secs_f64();
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let crop_s = format!("{cx},{cy},{cw},{ch}");
        let mut item = json!({"width": w, "height": h, "frames": n, "fps": fps, "crop": crop_s, "name": name, "url": format!("{base}/v1/images/files/{name}")});
        if b["response_format"].as_str() == Some("b64_json") {
            let bytes = std::fs::read(&out_path).map_err(|e| (500u16, format!("{}: {e}", out_path.display())))?;
            item["b64_json"] = json!(http::base64(&bytes));
        }
        let mut hist = self.history.lock().unwrap();
        hist.push_front(json!({"kind": "inpaint-video", "url": format!("/v1/images/files/{name}"), "prompt": format!("inpainted {n} frames ({cw}x{ch} at {cx},{cy})"),
                               "width": w, "height": h, "seconds": seconds, "wh": wh, "created": now()}));
        hist.truncate(200);
        Ok(json!({"created": now(), "data": [item], "nextsycl": {"seconds": seconds, "frames": n, "engine_frames": info.frames, "fps_done": n as f64 / seconds.max(1e-9), "wh": wh}}))
    }

    /// POST /internal_api/videos/depth: {path (a clip on this machine: the clips directory's), name (the control video's, written
    /// beside it), width, height, frames, start_s} - the front door's video.control with control depth. The clip read
    /// as the studio reads a control video's source, every frame's depth from the engine, the clip scaled by one range
    /// (video/studio/control.rs make_depth)
    fn depth_video(&self, b: &Value) -> Result<Value, (u16, String)> {
        use crate::video::studio::control;
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let src = PathBuf::from(b["path"].as_str().unwrap_or(""));
        if !src.is_file() {
            return Err((404, format!("path {}: no such clip", src.display())));
        }
        // the result beside its source, by a control video's name: nothing else is written
        let name = b["name"].as_str().unwrap_or("");
        if crate::files::plain(name) != Some(name) || !name.starts_with("ref_") || !name.ends_with("-depth.mp4") {
            return Err(bad(format!("name {name:?}: a control video's name (ref_<unix>_<stem>-depth.mp4)")));
        }
        let dst = src.with_file_name(name);
        if dst.exists() {
            return Err((409, format!("{name} exists already")));
        }
        let (w, h, seconds) = control::probe(&src).ok_or_else(|| bad(format!("{}: not a clip ffprobe reads (no video stream)", src.display())))?;
        let mut p = b.clone();
        p["control"] = json!("depth");
        let s = control::settings(&p, (w, h, seconds)).map_err(|e| (e.http, e.message))?;
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = self.locked();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let (engine, _) = match g.as_ref() {
            None => return Err((503, "the engine is not loaded".into())),
            Some((e, _)) if !e.estimates_depth() => return Err(bad(format!("{} does not estimate depth (depth-anything-v2-small does)", self.model))),
            Some(x) => x,
        };
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let prog = &self.progress;
        let what = format!("depth of a clip {}x{}", s.width, s.height);
        let mut net_s = 0.0;
        let r = control::make_depth(&src, &dst, &s, &mut |rgb| {
            let t = Instant::now();
            let pic = nextcuda_image::Picture { width: s.width, height: s.height, channels: 3, data: rgb.to_vec() };
            let d = engine.depth(&pic).map_err(|e| engine_fail(e, false).1);
            net_s += t.elapsed().as_secs_f64();
            d
        }, &mut |n| {
            *prog.lock().unwrap() = json!({"busy": true, "prompt": what, "at": n, "of": s.frames, "phase": "frames", "seconds": t0.elapsed().as_secs_f64()});
            if self.cancel.stopping() {
                return Err("cancelled".into());
            }
            Ok(())
        });
        *prog.lock().unwrap() = json!({"busy": false});
        let (made, range) = r.map_err(|e| {
            if e == "cancelled" || self.cancel.stopping() {
                (499, "cancelled".to_string())
            } else if nextcuda_image::untag_no_room(&e).is_some() {
                (503, e)
            } else {
                (500, e)
            }
        })?;
        let secs = t0.elapsed().as_secs_f64();
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let mut hist = self.history.lock().unwrap();
        hist.push_front(json!({"kind": "depth-video", "prompt": format!("{name}: {made} frames"), "width": s.width, "height": s.height, "seconds": secs,
                               "wh": wh, "created": now()}));
        hist.truncate(200);
        Ok(json!({"name": name, "frames": made, "range": [range.0, range.1], "seconds": secs, "frame_seconds": net_s / made.max(1) as f64,
                  "model": self.model, "wh": wh}))
    }

    fn generate(&self, b: &Value, base: &str, pics: Vec<nextcuda_image::Picture>) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model && *m != "dall-e-3" && *m != "dall-e-2" && *m != "gpt-image-1") {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let prompt = b["prompt"].as_str().filter(|p| !p.trim().is_empty()).ok_or_else(|| bad("prompt: required".into()))?.to_string();
        let (width, height) = match b["size"].as_str() {
            None | Some("auto") => (None, None),
            Some(sz) => {
                let (w, h) = sz.split_once('x').ok_or_else(|| bad(format!("size {sz}: WIDTHxHEIGHT")))?;
                (Some(w.parse::<u32>().map_err(|_| bad(format!("size {sz}")))?), Some(h.parse::<u32>().map_err(|_| bad(format!("size {sz}")))?))
            }
        };
        let num = |k: &[&str]| k.iter().find_map(|k| b[*k].as_f64());
        let n = num(&["n"]).unwrap_or(1.0) as u32;
        if !(1..=8).contains(&n) {
            return Err(bad("n: 1 to 8".into()));
        }
        let seed = match &b["seed"] {
            Value::Number(x) => x.as_u64().ok_or_else(|| bad("seed: a whole number".into()))?,
            _ => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 % 1_000_000).unwrap_or(7),
        };
        let parse_name = |k: &str| b[k].as_str().filter(|v| !v.is_empty() && *v != "default");
        let sampler = parse_name("sampler").map(|v| Sampler::parse(v).ok_or_else(|| bad(format!("sampler {v}?")))).transpose()?;
        let schedule = parse_name("schedule").map(|v| Schedule::parse(v).ok_or_else(|| bad(format!("schedule {v}?")))).transpose()?;
        let want_loras = self.loras_of(b).map_err(bad)?;
        // an edit's strength: how far from the first picture (1: as far as a new one; lower starts from it)
        let strength = match &b["strength"] {
            Value::Null => 1.0,
            v => v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).ok_or_else(|| bad("strength: a number from 0.05 to 1".into()))?,
        };
        if !(0.05..=1.0).contains(&strength) {
            return Err(bad(format!("strength {strength}: from 0.05 to 1")));
        }
        // the pictures are the edit's references too, unless reference is false (a plain img2img)
        let condition = b["reference"] != false;
        if strength < 1.0 && pics.is_empty() {
            return Err(bad("strength: needs a picture to start from (image.generate's image, or image.edit's first picture)".into()));
        }
        if !condition && strength >= 1.0 {
            return Err(bad("an init picture without its use as a reference needs strength below 1 (at 1 the picture would be ignored)".into()));
        }
        let req = ImageRequest {
            prompt: prompt.clone(),
            negative: b["negative_prompt"].as_str().filter(|v| !v.trim().is_empty()).map(str::to_string),
            width,
            height,
            steps: num(&["steps", "num_inference_steps"]).map(|v| v as u32),
            cfg: num(&["cfg", "guidance_scale", "true_cfg_scale"]).map(|v| v as f32),
            seed,
            n,
            sampler,
            schedule,
            shift: num(&["shift"]).map(|v| v as f32),
            loras: Vec::new(),
            edit: (!pics.is_empty()).then(|| nextcuda_image::Edit { image: pics[0].clone(), refs: pics[1..].to_vec(), mask: None, strength: strength as f32, condition }),
            rgba: b["background"].as_str() == Some("transparent") || b["rgba"].as_bool() == Some(true),
            extra: Default::default(),
        };
        // the engine's own options for this request ("options": {NAME: value}), checked against what it declares; the
        // sampler's eta and s_noise, and the deblock filter's deblock and deblock_strength, may also come as fields of
        // their own (an engine that takes none refuses them)
        let mut given: nextcuda_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        for k in ["eta", "s_noise", "deblock_strength"] {
            match &b[k] {
                Value::Null => {}
                Value::Number(x) => {
                    given.entry(k.to_string()).or_insert_with(|| x.to_string());
                }
                v => return Err(bad(format!("{k} {v}: a number"))),
            }
        }
        match &b["deblock"] {
            Value::Null => {}
            Value::Bool(on) => {
                given.entry("deblock".to_string()).or_insert_with(|| on.to_string());
            }
            v => return Err(bad(format!("deblock {v}: true or false"))),
        }
        let url = b["response_format"].as_str() == Some("url");
        if url && self.out_dir.is_none() {
            return Err(bad("response_format url: this server keeps no files (start it with an output directory)".into()));
        }
        if req.edit.is_some() {
            // (a pipeline not loaded yet - dropped for the describer, deferred - is asked once it is)
            let edits = self.engine.lock().map(|g| g.as_ref().is_none_or(|(e, _)| e.edits())).unwrap_or(false);
            if !edits {
                return Err(bad(format!("{} does not take pictures (edits)", self.model)));
            }
        }
        let n_pics = pics.len();
        // one request at a time
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let mut g = self.engine.lock().unwrap_or_else(|p| p.into_inner());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        // the pipeline dropped for the describer: the describer let go, the pipeline loaded again (with the LoRAs
        // asked, below, when they are other than none)
        if g.is_none() && want_loras.as_ref().is_none_or(|w| w.is_empty()) {
            *self.progress.lock().unwrap() = json!({"busy": true, "loading": true, "prompt": prompt, "seconds": 0});
            self.reload(&mut g)?;
        } else if g.is_none() {
            *self.describer.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
        // other LoRAs: the engine reloaded with them merged
        if let Some(want) = &want_loras {
            let same = g.as_ref().is_some_and(|(_, have)| have == want);
            if !same {
                *self.progress.lock().unwrap() = json!({"busy": true, "loading": true, "prompt": prompt, "seconds": 0});
                *g = None; // its VRAM first
                match (self.load)(want, &mut |l| eprintln!("{l}")) {
                    Ok(e) => *g = Some((e, want.clone())),
                    Err(e) => {
                        // back to the plain model, so the server keeps serving
                        *g = (self.load)(&[], &mut |l| eprintln!("{l}")).ok().map(|e| (e, Vec::new()));
                        *self.progress.lock().unwrap() = json!({"busy": false});
                        let m = nextcuda_image::tag_device_oom(&format!("loading with those LoRAs: {e}"), None);
                        return Err((if nextcuda_image::untag_no_room(&m).is_some() { 503 } else { 500 }, m));
                    }
                }
            }
        }
        let (engine, loras) = g.as_ref().ok_or((503, "the engine is not loaded (a reload failed)".to_string()))?;
        let mut req = req;
        if !given.is_empty() {
            nextcuda_core::options::resolve(&given, engine.options(), nextcuda_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextcuda_core::options::by_name(&given, engine.options());
        }
        let steps = engine.steps_for(&req);
        let run_info = engine.run_info(&req);
        let rendered = engine.rendered_prompt(&req);
        let p = &self.progress;
        nextcuda_image::preview::clear();
        let pics = engine.generate(&req, &mut |st| {
            let mut v = json!({"busy": true, "prompt": prompt, "picture": st.picture + 1, "pictures": n, "at": st.at, "of": st.of,
                               "seconds": st.seconds});
            // the picture so far, when the engine shows one (Nemotron-Labs-Image: the rows drawn, decoded)
            if let Some((at, png)) = nextcuda_image::preview::latest() {
                v["preview"] = json!(format!("data:image/png;base64,{}", http::base64(&png)));
                v["preview_at"] = json!(at);
            }
            *p.lock().unwrap() = v;
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        nextcuda_image::preview::clear();
        let pics = pics.map_err(|e| engine_fail(e, false))?;
        let seconds = t0.elapsed().as_secs_f64();
        // the card's energy over the request (its counter's rise), watt-hours
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let lora_txt: Vec<String> = loras.iter().map(|l| format!("{}:{}", l.name, l.scale)).collect();
        let mut data = Vec::new();
        for (i, pic) in pics.iter().enumerate() {
            let s = seed + i as u64;
            let mut meta = vec![("prompt", prompt.clone()), ("model", self.model.clone()), ("seed", s.to_string()),
                        ("size", format!("{}x{}", pic.width, pic.height)), ("steps", steps.to_string()), ("loras", lora_txt.join(",")),
                        ("seconds", format!("{seconds:.2}")), ("wh", wh.map(|w| format!("{:.3}", w / pics.len() as f64)).unwrap_or_default()),
                        ("pictures", if n_pics > 0 { n_pics.to_string() } else { String::new() })];
            meta.extend(run_info.iter().cloned());
            let png = pic.png_bytes(&meta).map_err(|e| (500u16, e))?;
            let mut item = json!({"revised_prompt": rendered, "seed": s, "width": pic.width, "height": pic.height});
            if let Some(dir) = &self.out_dir {
                let model = self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
                let mut file = owned_file(dir, |u| format!("{u}-{model}-{s}.png"), &png)?;
                file.keep = true;
                let name = file.name();
                let link = format!("{base}/v1/images/files/{name}");
                let mut h = self.history.lock().unwrap();
                h.push_front(json!({"url": format!("/v1/images/files/{name}"), "prompt": prompt, "seed": s, "steps": steps,
                                    "width": pic.width, "height": pic.height, "loras": lora_txt, "seconds": seconds,
                                    "wh": wh.map(|w| w / pics.len() as f64), "pictures": n_pics, "created": now()}));
                h.truncate(200);
                if url {
                    item["url"] = json!(link);
                }
            }
            if !url {
                item["b64_json"] = json!(http::base64(&png));
            }
            data.push(item);
        }
        let mut run = json!({"seconds": seconds, "steps": steps, "seed": seed, "loras": lora_txt, "wh": wh});
        for (k, v) in &run_info {
            run[*k] = v.parse::<f64>().map_or_else(|_| json!(v), |x| json!(x));
        }
        Ok(json!({"created": now(), "data": data, "nextsycl": run}))
    }
}

/// An engine's failure as (status, message): any card out of memory (a device allocation that failed, tagged where it
/// happened or wrapped in an error's context) is the tagged no_room, so the front door frees idle workers and retries
fn engine_fail(e: nextcuda_image::Error, stopped: bool) -> (u16, String) {
    if e.0 == "cancelled" || stopped {
        return (499, e.0);
    }
    let m = nextcuda_image::tag_device_oom(&e.0, None);
    (engine_fail_status(&m), m)
}

/// The status of an engine's failure: 499 cancelled, 503 when it ran out of card memory for this work (`no_room_error`: the
/// front door answers no_room, frees idle workers and retries), else 400
fn engine_fail_status(e: &str) -> u16 {
    if e == "cancelled" { 499 } else if nextcuda_image::untag_no_room(e).is_some() { 503 } else { 400 }
}

#[cfg(test)]
mod file_name_tests {
    use super::*;

    #[test]
    fn a_card_memory_refusal_is_503_so_the_front_door_answers_no_room() {
        let e = nextcuda_image::no_room_error(0, 900, "flashvsr: 1280 x 720 needs 4.0 GiB more on a card and it has 3.0 free");
        assert_eq!(engine_fail_status(&e.0), 503);
        assert_eq!(engine_fail_status("cancelled"), 499);
        assert_eq!(engine_fail_status("sparse_ratio 9: 0.25 to 8"), 400);
    }

    #[test]
    fn a_plain_device_allocation_failure_is_a_503_no_room_too() {
        let raw = nextcuda_image::Error("allocating 132120576 bytes on NVIDIA GeForce RTX 5070: device allocation of 132120576 bytes failed: out of memory".into());
        let (st, m) = engine_fail(raw, false);
        assert_eq!(st, 503);
        assert!(nextcuda_image::untag_no_room(&m).is_some());
        assert_eq!(engine_fail(nextcuda_image::Error("cancelled".into()), false), (499, "cancelled".to_string()));
        assert_eq!(engine_fail(nextcuda_image::Error("boom".into()), false).0, 400);
    }

    #[test]
    fn a_picture_short_of_card_memory_is_no_room_not_a_bad_request() {
        // the Rust engine's own refusals and the shared kernels' scratch, as an image.edit at 2048 x 2048 met them
        for raw in [
            "nsd_conv2d: the im2col buffer did not fit in memory (210 MiB for 1x2048x2048x144 -> 144, k3; the card has 90 of 12227 MiB free)",
            "attention: the score table did not fit in memory (even a row of it)",
            "linear: CUBLAS_STATUS_ALLOC_FAILED",
            "allocating 268435456 bytes on NVIDIA GeForce RTX 3060: device allocation of 268435456 bytes failed: out of memory",
        ] {
            let (st, m) = engine_fail(nextcuda_image::Error(raw.into()), false);
            assert_eq!(st, 503, "{raw}");
            assert!(nextcuda_image::untag_no_room(&m).is_some(), "{raw}");
        }
        // an engine's own no_room (the Rust engine's load on a card held by other work)
        let e = nextcuda_image::no_room_error(0, 2092, "qwen-image-2.1 needs about 10.1 GiB on NVIDIA GeForce RTX 5070; 8.0 GiB are free");
        assert_eq!(engine_fail(e, false).0, 503);
        // a request the engine cannot do is still the caller's to change
        assert_eq!(engine_fail(nextcuda_image::Error("1000x1000: the sides are multiples of 16".into()), false).0, 400);
    }

    #[test]
    fn names_differ_and_an_existing_file_is_never_taken() {
        let a: Vec<String> = (0..1000).map(|_| unique()).collect();
        let set: std::collections::BTreeSet<&String> = a.iter().collect();
        assert_eq!(set.len(), a.len(), "unique() repeated a name");
        let dir = std::env::temp_dir().join(format!("nc-names-{}", unique()));
        std::fs::create_dir_all(&dir).unwrap();
        // a file already there under the only name offered: refused, its bytes untouched
        std::fs::write(dir.join("taken.mp4"), b"someone else's").unwrap();
        assert!(owned_file(&dir, |_| "taken.mp4".to_string(), b"mine").is_err());
        assert_eq!(std::fs::read(dir.join("taken.mp4")).unwrap(), b"someone else's");
        // an owned file is removed when dropped, a kept one stays; another's never
        let p = {
            let f = owned_file(&dir, |u| format!("{u}.in"), b"x").unwrap();
            f.path.clone()
        };
        assert!(!p.exists());
        let mut k = owned_file(&dir, |u| format!("{u}.out"), b"y").unwrap();
        k.keep = true;
        let kp = k.path.clone();
        drop(k);
        assert!(kp.exists());
        assert!(dir.join("taken.mp4").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
