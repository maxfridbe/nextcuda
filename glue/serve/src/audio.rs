//! The audio server: the reference server's speech endpoint (SGLang-Omni's, which MiniMax Music 3 ships with) over one
//! audio engine (`nextcuda_audio::AudioEngine`), and with `wfe` a web page that drives it with every option it has.
//!
//! ```text
//!   POST /v1/audio/speech         a song: {input: the lyrics, instructions: the description, seed, max_new_tokens
//!                                 (frames, 25 a second) | seconds, response_format: wav (the file) | url (JSON with its
//!                                 link)} and ours: steps, cfg, options {NAME: value} (the engine's own: /internal_api/info);
//!                                 speech: {input: the text, voice, language, instructions (its style; a designed
//!                                 voice's description), ref_audio (base64 WAV / data URL: a voice to clone),
//!                                 ref_text, continue_from (a speech file made here: its last sentences are the
//!                                 reference, after the voice's - the voice carries on), seconds (the most), seed,
//!                                 response_format, options}
//!   POST /v1/audio/transcriptions a recording written down (a recogniser: whisper): {audio (base64 of WAV, MP3, FLAC, Ogg,
//!                                 M4A, or a data URL), language (a code or a name; none: detected), words (bool, true:
//!                                 each word timed), translate (into English), prompt (text leading the first window),
//!                                 options} -> {text, language, duration, segments [{start, end, text}], words [{start,
//!                                 end, text, probability}], nextsycl: {took, wh}} (JSON only, no multipart form)
//!   POST /internal_api/audio/isolate        a recording's voice isolated (a voice isolator: voice-isolator): {audio (base64 or a data
//!                                 URL), rate (the answer's; none: the recording's), response_format: url (JSON: the voice
//!                                 in data, the rest - the recording less the voice - in background) | wav (the voice)};
//!                                 float32 WAVs, as long as the recording
//!   GET  /v1/audio/files/<f>      a song made here (saved in the output directory; byte ranges for seeking)
//!   GET  /v1/realtime             a live conversation with a full-duplex speech model (Haru-4B): the request upgraded
//!                                 to a WebSocket of OpenAI Realtime's events (crate::realtime; /realtime too)
//!   POST /internal_api/cancel              stops the request running (between frames or steps)
//!   GET  /v1/models, /health
//!   GET  /internal_api/info                the model, its defaults and limits, its options
//!   GET  /internal_api/progress            the request running: its phase (prompt, tokens, flow, decode), how far, seconds
//!   GET  /internal_api/history             the songs in the output directory, newest first (their settings from the WAVs)
//!   GET  /internal_api/gpu                 the card: VRAM, power, temperatures
//!   GET  /, /ui/..., /static/...  the web front end (--wfe: wfe/audio, built into dist/wfe; H3's scheme)
//! ```
//!
//! One request runs at a time (one engine on its GPU); the others wait their turn.

pub(crate) mod routes;
pub mod stream;

pub use routes::infos as route_infos;

use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nextcuda_audio::{AudioEngine, AudioRequest};
use nextcuda_core::Gpu;
use serde_json::{json, Value};

use crate::http::{self, Conn};
use crate::page::{self, Cx};
use crate::serve::cors_headers;
use crate::telemetry::Telemetry;

pub struct AudioServer {
    /// the model id clients name
    pub model: String,
    /// where songs are saved (and served from); none: only returned
    pub out_dir: Option<PathBuf>,
    /// the built front ends (dist/wfe); none: no page
    pub wfe: Option<PathBuf>,
    pub cors: Vec<String>,
    /// the spans the speech text pass leaves as they are: the model's own inline markup (its card's annotations)
    pub keep: Vec<fancy_regex::Regex>,
    gpu: Arc<Gpu>,
    tele: Arc<Telemetry>,
    engine: Mutex<Box<dyn AudioEngine>>,
    progress: Mutex<Value>,
    waiting: AtomicUsize,
    cancel: crate::cancel::Cancel,
    history: Mutex<VecDeque<Value>>,
    /// ends the process after an idle stretch (`--idle-exit`; none: never)
    pub idle: Option<&'static crate::idle::Idle>,
    /// its registry entry's licence (`license`, `commercial`, `license_note`; null: none): /internal_api/info says it
    pub license: Value,
    /// this process's card memory once the model was loaded (MiB), and whether to end after the request in hand: a
    /// GPU error, or memory grown well past the loaded model's (caches that keep a piece of every request's shape) -
    /// the front door starts a fresh server for the next request, so a leak never fills the card
    vram_loaded: AtomicU64,
    retire: AtomicBool,
    /// a speech engine's built-in voices (None: songs, a recogniser): fixed at load, so a request is told its answer's
    /// shape (streamed or not) without waiting for the engine
    speech_voices: Option<Vec<String>>,
    /// live conversations open (/v1/realtime): the server is busy while one is
    sessions: AtomicUsize,
}

/// A float32 setting as JSON without its binary tail (1.7, not 1.7000000476837158)
fn f(x: f32) -> Value {
    json!(((x as f64) * 1e4).round() / 1e4)
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn err(m: impl Into<String>) -> Value {
    json!({"error": {"message": m.into(), "type": "invalid_request_error"}})
}

/// A song's history entry from its file: the description (INAM), lyrics (ILYR), settings (ICMT, JSON)
fn entry(p: &std::path::Path, created: u64) -> Option<Value> {
    let (info, seconds) = nextcuda_audio::wav_info(p).ok()?;
    let get = |k: &str| info.iter().find(|(i, _)| i == k).map(|(_, v)| v.clone());
    let mut e: Value = get("ICMT").and_then(|c| serde_json::from_str(&c).ok()).unwrap_or_else(|| json!({}));
    e["url"] = json!(format!("/v1/audio/files/{}", p.file_name()?.to_string_lossy()));
    e["prompt"] = json!(get("INAM").unwrap_or_default());
    e["lyrics"] = json!(get("ILYR").unwrap_or_default());
    e["seconds"] = json!(seconds);
    if e.get("created").is_none() {
        e["created"] = json!(created);
    }
    Some(e)
}

/// The songs already in `dir`, newest first
fn earlier(dir: &std::path::Path) -> VecDeque<Value> {
    let mut files: Vec<(SystemTime, PathBuf)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "wav"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.0));
    files.truncate(200);
    files.into_iter().filter_map(|(t, p)| entry(&p, t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0))).collect()
}

/// A Range header's first span ("bytes=a-b", "bytes=a-", "bytes=-n") within `len` bytes
fn range(head: &[u8], len: usize) -> Option<(usize, usize)> {
    let h = String::from_utf8_lossy(head);
    let v = h.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim().eq_ignore_ascii_case("range").then(|| v.trim().to_string())
    })?;
    let spec = v.strip_prefix("bytes=")?.split(',').next()?.trim().to_string();
    let (a, b) = spec.split_once('-')?;
    let (start, end) = match (a.trim().parse::<usize>().ok(), b.trim().parse::<usize>().ok()) {
        (Some(a), Some(b)) => (a, b.min(len.saturating_sub(1))),
        (Some(a), None) => (a, len.saturating_sub(1)),
        (None, Some(n)) => (len.saturating_sub(n), len.saturating_sub(1)),
        (None, None) => return None,
    };
    (start <= end && end < len).then_some((start, end))
}

impl AudioServer {
    pub fn new(model: String, gpu: Arc<Gpu>, engine: Box<dyn AudioEngine>, out_dir: Option<PathBuf>, wfe: Option<PathBuf>, cors: Vec<String>)
               -> Result<AudioServer, String> {
        if let Some(d) = &out_dir {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        if let Some(w) = &wfe {
            if !crate::wfe::exists(w, "audio/index.html") {
                return Err(format!("{}: no web front end built there (./build.sh wfe)", w.display()));
            }
        }
        let tele = Telemetry::start(std::slice::from_ref(&gpu.pci));
        let history = Mutex::new(out_dir.as_deref().map(earlier).unwrap_or_default());
        let speech_voices = engine.speech().map(|sp| sp.voices);
        Ok(AudioServer { speech_voices, model, out_dir, wfe, cors, keep: Vec::new(), gpu, tele, engine: Mutex::new(engine), progress: Mutex::new(json!({"busy": false})),
                         idle: None, license: Value::Null, waiting: AtomicUsize::new(0), cancel: Default::default(), history,
                         vram_loaded: AtomicU64::new(own_vram_mb()), retire: AtomicBool::new(false), sessions: AtomicUsize::new(0) })
    }

    /// Answers on `addr` until the process ends
    pub fn run(self: Arc<Self>, addr: &str) -> Result<(), String> {
        let l = TcpListener::bind(addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
        if let Some(i) = self.idle {
            let me = self.clone();
            i.watch("nextcuda audio", Box::new(move || {
                me.waiting.load(Ordering::Relaxed) > 0 || me.sessions.load(Ordering::Relaxed) > 0
                    || me.progress.lock().map(|p| p["busy"] == true).unwrap_or(true)
            }));
        }
        eprintln!("nextcuda audio: {} on http://{addr}/v1/audio/speech{}", self.model,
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
            let h = "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, Range\r\n";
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
        // a live conversation: the WebSocket, not a route of the table (it answers 101, then events both ways)
        if cx.req.method == "GET" && cx.req.path == "/v1/realtime" && http::is_upgrade(&cx.req.head) {
            let Cx { s, req, .. } = cx;
            return self.realtime(s, &req);
        }
        // the API: what routes.rs declares
        if !page::serve(routes::table(), self, &mut cx, routes::fail) {
            let m = format!("no route {} {}", cx.req.method, cx.req.path);
            cx.json(404, &err(m));
        }
    }

    /// Ends the process after an answer when it should (a GPU error; card memory grown past the loaded model's by
    /// more than RETIRE_GROWTH_MB or half of it) and nothing waits; the front door starts a fresh server
    fn maybe_retire(&self) {
        let (was, now) = (self.vram_loaded.load(Ordering::Relaxed), own_vram_mb());
        if was > 0 && now > was + RETIRE_GROWTH_MB.max(was / 2) {
            eprintln!("nextcuda audio: card memory {now} MiB, {was} MiB once loaded - ending so a fresh server takes the next request");
            self.retire.store(true, Ordering::Relaxed);
        }
        // not under a live conversation: it ends with its socket
        if !self.retire.load(Ordering::Relaxed) || self.sessions.load(Ordering::Relaxed) > 0 {
            return;
        }
        // the engine held while ending: a request that got it after this one's answer is on the card (it retires
        // the server after its own answer), and none starts while the runtime is torn down
        let Ok(_engine) = self.engine.try_lock() else { return };
        if self.waiting.load(Ordering::Relaxed) == 0 {
            std::process::exit(0);
        }
    }

    /// The page: index.html with the stylesheet inlined (H3's server does the same)
    fn page(&self, s: &mut Conn, cors: &str) {
        let root = self.wfe.as_ref().expect("checked by the route");
        let dir = root.join("audio");
        match (crate::wfe::text(root, "audio/index.html"), crate::wfe::text(root, "audio/style.css")) {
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
        match crate::wfe::read(root, rel).ok_or(()) {
            Ok(b) => http::respond_bytes(s, 200, http::content_type(rel), &b, &format!("{cors}Cache-Control: no-cache\r\n")),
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
        let Ok(e) = self.engine.try_lock() else {
            // busy: what does not change
            return json!({"model": self.model, "busy": true});
        };
        let d = e.defaults();
        json!({
            "model": self.model, "arch": e.arch(), "lyrics": e.lyrics(), "guidance": e.guidance(), "wfe": self.wfe.is_some(),
            "recogniser": e.recogniser().map(|r| json!({"languages": r.languages, "words": r.words, "translate": r.translate})),
            "speech": e.speech().map(|sp| json!({"voices": sp.voices, "languages": sp.languages, "instructions": sp.instructions, "design": sp.design,
                                                 "clone": sp.clone, "clone_needs_text": sp.clone_needs_text, "clone_takes_text": sp.clone_takes_text,
                                                 "direction": sp.direction, "events": sp.events, "requires": sp.requires,
                                                 "speakers": sp.speakers})),
            "defaults": {"seconds": f(d.seconds), "max_seconds": f(d.max_seconds), "steps": d.steps, "cfg": f(d.cfg), "rate": d.rate},
            "options": e.options().iter().filter(|o| o.at != nextcuda_core::At::Load)
                .map(|o| json!({"name": o.name, "value": o.value, "help": o.help})).collect::<Vec<_>>(),
            "report": e.report(),
            "saves": self.out_dir.is_some(),
            "realtime": e.realtime().map(|r| json!({"input_rate": r.input_rate, "output_rate": r.output_rate, "frame_ms": r.frame_ms, "voices": r.voices,
                                                    "clone": r.clone, "languages": r.languages, "tools": r.tools})),
        })
    }

    /// Live conversations open now (/v1/realtime)
    pub(crate) fn realtime_sessions(&self) -> usize {
        self.sessions.load(Ordering::Relaxed)
    }

    /// A live conversation (/v1/realtime upgraded to a WebSocket: crate::realtime) until either side closes; saved
    /// voices by name are their recordings, cloned (after nextsycl's audio.rs)
    fn realtime(&self, s: Conn, req: &http::Request) {
        self.sessions.fetch_add(1, Ordering::SeqCst);
        if let Some(i) = self.idle {
            i.touch();
        }
        let lib = self.voices();
        let lookup = |name: &str| -> Option<(Vec<f32>, u32)> { lib.as_ref()?.reference(name).ok().map(|r| (r.samples, r.rate)) };
        if let Err(m) = crate::realtime::serve(s, req, &self.engine, &self.model, &lookup) {
            eprintln!("nextcuda audio: a conversation ended: {m}");
        }
        self.sessions.fetch_sub(1, Ordering::SeqCst);
        if let Some(i) = self.idle {
            i.touch();
        }
    }

    /// A song made here, whole or the byte range asked for
    fn file(&self, cx: &mut Cx, name: &str) {
        let ok = !name.is_empty() && name.ends_with(".wav") && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) && !name.contains("..");
        let b = match (&self.out_dir, ok) {
            (Some(d), true) => std::fs::read(d.join(name)).ok(),
            _ => None,
        };
        let Some(b) = b else { return cx.json(404, &err(format!("no song {name}"))) };
        let cache = "Cache-Control: max-age=31536000, immutable\r\nAccept-Ranges: bytes\r\n";
        match range(&cx.req.head, b.len()) {
            Some((a, z)) => cx.bytes(206, "audio/wav", &b[a..=z], &format!("{cache}Content-Range: bytes {a}-{z}/{}\r\n", b.len())),
            None => cx.bytes(200, "audio/wav", &b, cache),
        }
    }

    /// The saved voices (beside the output directory; none without one)
    fn voices(&self) -> Option<crate::voices::Library> {
        self.out_dir.as_deref().map(crate::voices::Library::of)
    }

    /// Save a voice - a recording sent (base64 / a data: URL, any format) or a file made here - or remove one
    fn voice_op(&self, path: &str, b: &Value) -> Result<Value, String> {
        let lib = self.voices().ok_or("this server keeps no files (start it with an output directory)")?;
        let name = b["name"].as_str().unwrap_or("");
        if path.ends_with("/remove") {
            lib.remove(name)?;
            return Ok(json!({"removed": name}));
        }
        let s = |k: &str| b[k].as_str().filter(|x| !x.trim().is_empty()).map(str::to_string);
        let (bytes, from, made) = match (s("sample"), s("file")) {
            (Some(a), _) => (http::unbase64(&a).map_err(|e| format!("sample: {e}"))?, "a recording", Value::Null),
            (None, Some(f)) => {
                // a file made here: what it says, the voice's description (a designed one's instructions), its language
                let f = f.rsplit('/').next().unwrap_or(&f).to_string();
                let dir = self.out_dir.as_ref().expect("checked above");
                if f.contains("..") || !f.ends_with(".wav") {
                    return Err(format!("file {f}: a WAV made here"));
                }
                let p = dir.join(&f);
                (std::fs::read(&p).map_err(|e| format!("{f}: {e}"))?, "made here", entry(&p, 0).unwrap_or_default())
            }
            _ => return Err("sample (a recording, base64 or a data: URL) or file (a WAV made here)".into()),
        };
        let m = |k: &str| made[k].as_str().filter(|x| !x.trim().is_empty()).map(str::to_string);
        let text = s("text").or_else(|| m("prompt"));
        let description = s("description").or_else(|| m("instructions").filter(|_| made["cloned"] == false && made["voice"].is_null()));
        let language = s("language").or_else(|| m("language"));
        let kind = if description.is_some() && from == "made here" { "design" } else { "clone" };
        let from = match m("model") {
            Some(model) => format!("{from} ({model})"),
            None => from.to_string(),
        };
        lib.add(name, &bytes, text.as_deref(), description.as_deref(), language.as_deref(), kind, &from, b["replace"] == true)
    }

    /// Speech editing: the recording with its words changed (JSON with its link and the regions, or the WAV)
    fn edit_speech(&self, b: &Value, base: &str) -> Result<(Option<Value>, Vec<u8>), (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let text = |k: &str| b[k].as_str().map(str::trim).filter(|x| !x.is_empty()).map(str::to_string);
        let a = text("audio").ok_or_else(|| bad("audio (the recording: base64 or a data URL): required".into()))?;
        let bytes = http::unbase64(&a).map_err(|e| bad(format!("audio: {e}")))?;
        let (samples, rate) = nextcuda_audio::decode_audio(&bytes).map_err(|e| bad(format!("audio: {e}")))?;
        let original = text("original_text").ok_or_else(|| bad("original_text (what the recording says): required - audio.transcribe makes one".into()))?;
        let target = text("target_text").ok_or_else(|| bad("target_text (what it should say): required".into()))?;
        let seed = b["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 % 1_000_000).unwrap_or(7));
        let given: nextcuda_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.lock().unwrap_or_else(|p| p.into_inner());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        if !engine.edits() {
            return Err(bad(format!("{} does not edit speech (audio.edit needs a speech model whose card says edit: zonos3-mini, with its edit adapter and aligner)", self.model)));
        }
        let mut req = nextcuda_audio::EditRequest { samples, rate, original: original.clone(), target: target.clone(), language: text("language"), seed, extra: Default::default() };
        if !given.is_empty() {
            nextcuda_core::options::resolve(&given, engine.options(), nextcuda_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextcuda_core::options::by_name(&given, engine.options());
        }
        let t0 = Instant::now();
        let p = &self.progress;
        *p.lock().unwrap() = json!({"busy": true, "prompt": target, "phase": "align", "at": 0, "of": 1, "seconds": 0});
        let out = engine.edit(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": target, "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        drop(engine);
        let e = out.map_err(|e| (if e.0 == "cancelled" { 499 } else { 400 }, e.0))?;
        let took = t0.elapsed().as_secs_f64();
        let created = now();
        let regions: Vec<Value> = e.regions.iter().map(|r| json!({"original": [r.original.0, r.original.1], "edited": [r.edited.0, r.edited.1], "old_words": r.old_words}))
            .collect();
        let meta = json!({"model": self.model, "seed": seed, "took": took, "created": created, "edit": {"original": original, "regions": regions}}).to_string();
        let wav = e.audio.wav(&[("INAM", &target), ("ICMT", &meta)]);
        let mut answer = None;
        if b["response_format"].as_str() != Some("wav") {
            let dir = self.out_dir.as_ref().ok_or_else(|| bad("response_format url: this server keeps no files (response_format wav)".into()))?;
            let name = format!("{created}-{}-edit-{seed}.wav", self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_"));
            let path = dir.join(&name);
            std::fs::write(&path, &wav).map_err(|x| (500u16, format!("{}: {x}", dir.display())))?;
            let mut v = entry(&path, created).unwrap_or_default();
            if let Some(e) = entry(&path, created) {
                let mut h = self.history.lock().unwrap();
                h.push_front(e);
                h.truncate(200);
            }
            v["url"] = json!(format!("{base}/v1/audio/files/{name}"));
            answer = Some(json!({"created": created, "data": [v], "regions": regions, "nextsycl": {"took": took, "seconds": e.audio.seconds(), "seed": seed}}));
        }
        Ok((answer, wav))
    }

    /// A recording's voice isolated (a voice isolator): JSON with the voice's and the rest's links (response_format
    /// wav: the voice's file). Both are float32 WAVs at the recording's rate (or `rate`), as long as the recording
    fn isolate_voice(&self, b: &Value, base: &str) -> Result<(Option<Value>, Vec<u8>), (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let a = b["audio"].as_str().filter(|x| !x.trim().is_empty()).ok_or_else(|| bad("audio (the recording: base64 or a data URL): required".into()))?;
        let bytes = http::unbase64(a).map_err(|e| bad(format!("audio: {e}")))?;
        let (samples, rate) = nextcuda_audio::decode_audio(&bytes).map_err(|e| bad(format!("audio: {e}")))?;
        let out_rate = match b["rate"].as_u64() {
            Some(r) if !(8000..=192_000).contains(&r) => return Err(bad(format!("rate {r}: 8000 to 192000 Hz"))),
            r => r.map(|r| r as u32),
        };
        let num = |k: &str| -> Result<Option<f64>, (u16, String)> {
            match &b[k] {
                Value::Null => Ok(None),
                v => v.as_f64().filter(|x| x.is_finite() && *x >= 0.0).map(Some).ok_or_else(|| bad(format!("{k}: a number of at least 0"))),
            }
        };
        let lookahead_ms = num("lookahead_ms")?.map(|v| v.round() as u32);
        let (chunk_seconds, overlap_seconds) = (num("chunk_seconds")?, num("overlap_seconds")?);
        let keep_background = b["background"] != false;
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.lock().unwrap_or_else(|p| p.into_inner());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        if !engine.isolates() {
            return Err(bad(format!("{} does not isolate voices (audio.isolate needs a voice isolator: voice-isolator, voice-isolator-realtime)", self.model)));
        }
        let secs = samples.len() as f64 / rate.max(1) as f64;
        let req = nextcuda_audio::IsolateRequest { samples, rate, out_rate, lookahead_ms, chunk_seconds, overlap_seconds, extra: Default::default() };
        let t0 = Instant::now();
        let p = &self.progress;
        let what = format!("{secs:.1} s of recording");
        *p.lock().unwrap() = json!({"busy": true, "prompt": what, "phase": "isolate", "at": 0, "of": 1, "seconds": 0});
        let out = engine.isolate(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": what, "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        drop(engine);
        if let Err(e) = &out {
            if gpu_failed(&e.0) {
                eprintln!("nextcuda audio: a GPU error ({}) - ending after this answer", e.0);
                self.retire.store(true, Ordering::Relaxed);
            }
        }
        let iso = out.map_err(|e| (if e.0 == "cancelled" { 499 } else { 400 }, e.0))?;
        let took = t0.elapsed().as_secs_f64();
        let created = now();
        let meta = |part: &str| json!({"model": self.model, "took": took, "created": created, "role": part, "lookahead_ms": iso.lookahead_ms}).to_string();
        let voice = iso.voice.wav_float(&[("INAM", "the voice"), ("ICMT", &meta("voice"))]);
        let mut answer = None;
        if b["response_format"].as_str() != Some("wav") {
            let dir = self.out_dir.as_ref().ok_or_else(|| bad("response_format url: this server keeps no files (response_format wav)".into()))?;
            let stem = format!("{created}-{}-{}", self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_"), t0.elapsed().subsec_nanos() % 100_000);
            let rest = iso.background.wav_float(&[("INAM", "the rest"), ("ICMT", &meta("background"))]);
            // nextsycl's answer: each file in data with its role, the voice first (the background unless background: false)
            let parts: Vec<(&str, &Vec<u8>, u32)> = if keep_background { vec![("voice", &voice, iso.voice.rate), ("background", &rest, iso.background.rate)] }
                                                     else { vec![("voice", &voice, iso.voice.rate)] };
            let mut items = Vec::new();
            for (part, bytes, r) in parts {
                let name = format!("{stem}-{part}.wav");
                let path = dir.join(&name);
                std::fs::write(&path, bytes).map_err(|x| (500u16, format!("{}: {x}", dir.display())))?;
                let mut v = entry(&path, created).unwrap_or_default();
                v["url"] = json!(format!("{base}/v1/audio/files/{name}"));
                v["role"] = json!(part);
                v["rate"] = json!(r);
                v["format"] = json!("wav, 32-bit float, mono");
                items.push(v);
            }
            if let Some(e) = entry(&dir.join(format!("{stem}-voice.wav")), created) {
                let mut h = self.history.lock().unwrap();
                h.push_front(e);
                h.truncate(200);
            }
            let seconds = iso.voice.seconds();
            answer = Some(json!({"created": created, "data": items,
                                 "nextsycl": {"took": took, "seconds": seconds, "rate": iso.voice.rate, "lookahead_ms": iso.lookahead_ms,
                                              "realtime_factor": if took > 0.0 { seconds / took } else { 0.0 }}}));
        }
        Ok((answer, voice))
    }

    /// Runs a request: (JSON for response_format url, else none) and the WAV's bytes
    /// A recording written down: the engine's transcript as JSON
    fn transcribe(&self, b: &Value) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model && !m.starts_with("openai/whisper") && *m != "whisper-1") {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let a = b["audio"].as_str().or_else(|| b["file"].as_str()).filter(|x| !x.trim().is_empty())
            .ok_or_else(|| bad("audio (the recording: base64 or a data URL): required".into()))?;
        let bytes = http::unbase64(a).map_err(|e| bad(format!("audio: {e}")))?;
        let (samples, rate) = nextcuda_audio::decode_audio(&bytes).map_err(|e| bad(format!("audio: {e}")))?;
        let text = |k: &str| b[k].as_str().filter(|x| !x.trim().is_empty()).map(str::to_string);
        // OpenAI's timestamp_granularities ["word"] asks for the words too
        let words = b["words"].as_bool().unwrap_or(true)
            || b["timestamp_granularities"].as_array().is_some_and(|g| g.iter().any(|x| x == "word"));
        let given: nextcuda_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.lock().unwrap_or_else(|p| p.into_inner());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        if engine.recogniser().is_none() {
            return Err(bad(format!("{} makes sound; it does not transcribe (audio.transcribe needs a recogniser: whisper-large-v3-turbo)", self.model)));
        }
        let mut req = nextcuda_audio::TranscribeRequest { samples, rate, language: text("language"), translate: b["translate"] == true || b["task"] == "translate",
                                                          words, prompt: text("prompt"), extra: Default::default() };
        if !given.is_empty() {
            nextcuda_core::options::resolve(&given, engine.options(), nextcuda_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextcuda_core::options::by_name(&given, engine.options());
        }
        let secs = req.samples.len() as f64 / req.rate.max(1) as f64;
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let p = &self.progress;
        let what = format!("{secs:.1} s of recording");
        *p.lock().unwrap() = json!({"busy": true, "prompt": what, "phase": "listen", "at": 0, "of": 1, "seconds": 0});
        let out = engine.transcribe(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": what, "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        drop(engine);
        if let Err(e) = &out {
            if gpu_failed(&e.0) {
                eprintln!("nextcuda audio: a GPU error ({}) - ending after this answer", e.0);
                self.retire.store(true, Ordering::Relaxed);
            }
        }
        let t = out.map_err(|e| (if e.0 == "cancelled" { 499 } else { 400 }, e.0))?;
        let took = t0.elapsed().as_secs_f64();
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let r = |x: f64| (x * 100.0).round() / 100.0;
        let timed = |v: &[nextcuda_audio::Timed]| -> Vec<Value> {
            v.iter().map(|x| {
                let mut o = json!({"start": r(x.start), "end": r(x.end), "text": x.text});
                if let Some(pr) = x.probability {
                    o["probability"] = json!((pr as f64 * 1000.0).round() / 1000.0);
                }
                o
            }).collect()
        };
        let mut out = json!({"model": self.model, "text": t.text, "language": t.language, "duration": r(t.duration), "segments": timed(&t.segments), "words": timed(&t.words),
                             "created": now(), "nextsycl": {"took": took, "wh": wh, "seconds": r(t.duration)}});
        if let Some(gap) = b["gap_s"].as_f64().filter(|g| *g > 0.0) {
            out["spoken"] = json!(spoken_spans(&t.words, gap).iter().map(|(a, z)| json!({"start": r(*a), "end": r(*z)})).collect::<Vec<_>>());
        }
        Ok(out)
    }

    /// /v1/audio/speech in one of OpenAI's formats, streamed (`stream`): speech in any of them (mp3 when none is named,
    /// as OpenAI's default), a song in any but wav (its whole file, as before) and url. False: not a streamed request
    /// (the caller answers it as before); true: answered
    fn speech_streamed(&self, cx: &mut Cx, b: &Value) -> bool {
        let speech = self.speech_voices.is_some();
        // input as a list of texts: said in turn as one stream (speech only; a stream, so not url)
        let list = match &b["input"] {
            Value::Array(a) => {
                let texts: Option<Vec<String>> = a.iter().map(|t| t.as_str().map(str::trim).filter(|t| !t.is_empty()).map(String::from)).collect();
                match texts {
                    Some(t) if !t.is_empty() && speech => Some(t),
                    _ => {
                        cx.json(400, &err("input: a text, or a list of texts (each not empty; speech only)"));
                        return true;
                    }
                }
            }
            _ => None,
        };
        let gap = match &b["gap"] {
            Value::Null => 0.3,
            v => match v.as_f64().filter(|g| (0.0..=5.0).contains(g)) {
                Some(g) => g,
                None => {
                    cx.json(400, &err("gap: seconds from 0 to 5"));
                    return true;
                }
            },
        };
        let out_rate = match &b["sample_rate"] {
            Value::Null => stream::RATE,
            v => match v.as_u64().filter(|r| (8000..=96000).contains(r)) {
                Some(r) => r as u32,
                None => {
                    cx.json(400, &err("sample_rate: Hz from 8000 to 96000"));
                    return true;
                }
            },
        };
        let asked = b["response_format"].as_str().map(|f| f.trim().to_ascii_lowercase()).filter(|f| !f.is_empty());
        let name = match asked.as_deref() {
            Some("url") if list.is_some() => {
                cx.json(400, &err("response_format url: one text (a list is a stream: mp3, opus, aac, flac, wav or pcm)"));
                return true;
            }
            Some("url") => return false,
            None if speech => "mp3",
            None => return false,
            Some("wav") if !speech && b["stream"].as_bool() != Some(true) => return false,
            Some(f) => f,
        };
        let Some(w) = stream::wire(name) else {
            cx.json(400, &err(format!("response_format {name}: mp3, opus, aac, flac, wav, pcm (streamed) or url")));
            return true;
        };
        // what the encoders take (ffmpeg would fail after the first sound otherwise)
        if (w.name == "opus" && ![8000, 12000, 16000, 24000, 48000].contains(&out_rate)) || (w.name == "mp3" && out_rate > 48000) {
            cx.json(400, &err(format!("sample_rate {out_rate}: {} takes {}", w.name, if w.name == "opus" { "8000, 12000, 16000, 24000 or 48000" } else { "8000 to 48000" })));
            return true;
        }
        match b["stream_format"].as_str().map(str::trim) {
            None | Some("") | Some("audio") => {}
            Some("sse") => {
                cx.json(400, &err("stream_format sse: not served here; audio (the default) streams the audio bytes as they are made"));
                return true;
            }
            Some(o) => {
                cx.json(400, &err(format!("stream_format {o}: audio")));
                return true;
            }
        }
        let speed = match &b["speed"] {
            Value::Null => 1.0,
            v => match v.as_f64().filter(|x| x.is_finite() && *x > 0.0) {
                Some(x) => x.clamp(0.25, 4.0),
                None => {
                    cx.json(400, &err("speed: a number from 0.25 to 4.0"));
                    return true;
                }
            },
        };
        let base = cx.base();
        // the stretches: speech's text in whole sentences (one seed for all, so a voice made up from instructions
        // stays the same voice); a script of several speakers, and a song, whole
        let mut whole = b.clone();
        whole["response_format"] = json!("wav");
        // each stretch is made whole and sent on as it comes: the stretch's own request is not a stream (stream: true
        // reached generate_as, which refuses it - OpenAI's clients send it)
        if let Some(o) = whole.as_object_mut() {
            o.remove("stream");
            o.remove("stream_format");
        }
        let texts: Vec<String> = match &list {
            Some(t) => t.clone(),
            None => vec![["input", "text"].iter().find_map(|k| b[*k].as_str()).unwrap_or("").to_string()],
        };
        let text = texts.join(" ");
        let many = b["speakers"].as_array().is_some_and(|a| !a.is_empty());
        if list.is_some() && many {
            cx.json(400, &err("input as a list: not with speakers (a script says its own parts)"));
            return true;
        }
        // None: the pause between two texts of a list
        let pieces: Vec<Option<Value>> = if speech && !many && !text.trim().is_empty() {
            let seed = b["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 % 1_000_000).unwrap_or(7));
            let mut v = Vec::new();
            for (i, t) in texts.iter().enumerate() {
                if i > 0 && gap > 0.0 {
                    v.push(None);
                }
                for c in stream::chunks(t, 160, 400) {
                    let mut x = whole.clone();
                    if let Some(o) = x.as_object_mut() {
                        o.remove("text");
                    }
                    x["input"] = json!(c);
                    x["seed"] = json!(seed);
                    v.push(Some(x));
                }
            }
            v
        } else {
            vec![Some(whole)]
        };
        let gone = AtomicBool::new(false);
        let label = format!("{}, {} stretches, {} characters", w.name, pieces.len(), text.chars().count());
        // the stretches spoken in turn on a thread of their own, their sound handed over in pieces as the engine makes
        // it (an engine that streams: as its rows are decoded; any other: each stretch whole); speech's stretches are not
        // kept (they are not the whole of anything), a song is, as before
        std::thread::scope(|sc| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<stream::Pcm, (u16, String)>>(256);
            let (gone_p, base_p, pieces_p) = (&gone, &base, &pieces);
            sc.spawn(move || {
                let mut rate = 0u32;
                for x in pieces_p {
                    if gone_p.load(Ordering::Relaxed) {
                        return;
                    }
                    match x {
                        None => {
                            if tx.send(Ok(stream::Pcm { samples: vec![0.0; (gap * rate.max(1) as f64) as usize], rate: rate.max(1) })).is_err() {
                                return;
                            }
                        }
                        Some(x) => {
                            let mut sink = |a: &nextcuda_audio::Audio| -> nextcuda_audio::Result<()> {
                                rate = a.rate;
                                let ch = a.channels.max(1) as usize;
                                let samples: Vec<f32> = if ch == 1 { a.samples.clone() } else { a.samples.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect() };
                                tx.send(Ok(stream::Pcm { samples, rate: a.rate })).map_err(|_| nextcuda_audio::Error("the listener went away".into()))
                            };
                            if let Err(e) = self.generate_as(x, base_p, !speech, Some(gone_p), Some(&mut sink)) {
                                let _ = tx.send(Err(e));
                                return;
                            }
                        }
                    }
                }
            });
            // the first piece decides: its sound starts the answer, its error is the answer
            let first = match rx.recv() {
                Ok(Ok(p)) => p,
                Ok(Err((code, m))) => {
                    cx.json(code, &err(m));
                    return;
                }
                Err(_) => {
                    cx.json(500, &err("no sound was made"));
                    return;
                }
            };
            let mut next = || rx.recv().ok().map(|r| r.map_err(|(_, m)| m));
            let cors = cx.cors.clone();
            if let Err(e) = stream::send(&mut cx.s, w, speed, out_rate, &cors, first, &mut next, &gone) {
                // the answer has begun: it ends without its closing chunk, and why is said here
                eprintln!("nextcuda audio: a streamed answer stopped early ({label}): {e}");
            }
            gone.store(true, Ordering::Relaxed);
            drop(rx);
        });
        true
    }

    fn generate(&self, b: &Value, base: &str) -> Result<(Option<Value>, Vec<u8>), (u16, String)> {
        self.generate_as(b, base, true, None, None)
    }

    /// `generate`; `keep` false: nothing saved to the output directory (a streamed answer's stretches), `stop` set:
    /// the request stops at its next step (the client of a streamed answer went away)
    #[allow(clippy::type_complexity)]
    fn generate_as(&self, b: &Value, base: &str, keep: bool, stop: Option<&AtomicBool>, sink: Option<&mut dyn FnMut(&nextcuda_audio::Audio) -> nextcuda_audio::Result<()>>)
                   -> Result<(Option<Value>, Vec<u8>), (u16, String)> {
        let bad = |m: String| (400u16, m);
        // OpenAI's model names (tts-1, gpt-4o-mini-tts ...) mean the model served here
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model && *m != "MiniMaxAI/MiniMax-Music3" && !m.starts_with("Qwen/Qwen3-TTS")
                                                     && !stream::openai_model(m)) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let text = |k: &[&str]| k.iter().find_map(|k| b[*k].as_str()).filter(|p| !p.trim().is_empty()).map(str::to_string);
        let format = b["response_format"].as_str().unwrap_or("wav");
        if !["wav", "url"].contains(&format) {
            return Err(bad(format!("response_format {format}: mp3, opus, aac, flac, wav, pcm or url")));
        }
        if format == "url" && self.out_dir.is_none() {
            return Err(bad("response_format url: this server keeps no files (start it with an output directory)".into()));
        }
        if b.get("stream").and_then(Value::as_bool) == Some(true) {
            return Err(bad("stream: not served (the sound is made whole)".into()));
        }
        let num = |k: &[&str]| k.iter().find_map(|k| b[*k].as_f64());
        let seed = match &b["seed"] {
            Value::Number(x) => x.as_u64().ok_or_else(|| bad("seed: a whole number".into()))?,
            _ => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 % 1_000_000).unwrap_or(7),
        };
        let given: nextcuda_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        // a recording to clone: base64 WAV or a data URL
        let reference = match text(&["ref_audio", "reference_audio"]) {
            Some(a) => {
                let wav = http::unbase64(&a).map_err(|e| bad(format!("ref_audio: {e}")))?;
                let (samples, rate) = nextcuda_audio::decode_wav(&wav).map_err(|e| bad(format!("ref_audio: {e}")))?;
                Some(nextcuda_audio::Reference { samples, rate, text: text(&["ref_text", "reference_text"]) })
            }
            None => None,
        };
        // several speakers (a script of "Speaker N:" lines): a saved voice's name or a recording (base64 WAV or a data
        // URL) each, Speaker 1's first
        let mut speakers = Vec::new();
        for (i, v) in b["speakers"].as_array().into_iter().flatten().enumerate() {
            let s = v.as_str().or_else(|| v["ref_audio"].as_str()).or_else(|| v["voice"].as_str()).filter(|x| !x.trim().is_empty())
                .ok_or_else(|| bad(format!("speakers[{i}]: a saved voice's name or a recording")))?;
            let saved = self.voices().and_then(|l| l.get(s).map(|_| l.reference(s)));
            let r = match saved {
                Some(r) => r.map_err(bad)?,
                None => {
                    let wav = http::unbase64(s).map_err(|e| bad(format!("speakers[{i}]: not a saved voice, nor a recording ({e})")))?;
                    let (samples, rate) = nextcuda_audio::decode_audio(&wav).map_err(|e| bad(format!("speakers[{i}]: {e}")))?;
                    nextcuda_audio::Reference { samples, rate, text: v["ref_text"].as_str().map(str::to_string) }
                }
            };
            speakers.push(r);
        }
        // a song made from a recording (a cover, a repaint, an extension): base64 (WAV, MP3, FLAC, Ogg, M4A) or a data
        // URL, its channels kept
        let source = match text(&["audio", "src_audio", "source_audio"]) {
            Some(a) => {
                let bytes = http::unbase64(&a).map_err(|e| bad(format!("audio: {e}")))?;
                Some(nextcuda_audio::read_audio(&bytes).map_err(|e| bad(format!("audio: {e}")))?)
            }
            None => None,
        };
        // one request at a time
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.lock().unwrap_or_else(|p| p.into_inner());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        if source.is_some() && !engine.sources() {
            return Err(bad(format!("audio: {} makes no song from a recording (acestep-1.5 does: task cover, repaint, edit; yue2-3b-q8 with its sheetsage file: a cover)", self.model)));
        }
        // a song's request option may come as a field of its own (bpm, key, time_signature, task, repaint_start ...):
        // the engine's option of that name, underscores for its dashes (`options` says it first)
        let mut given = given;
        if engine.speech().is_none() {
            for o in engine.options().iter().filter(|o| o.at != nextcuda_core::At::Load) {
                let v = &b[o.name.replace('-', "_").as_str()];
                if !v.is_null() && !given.contains_key(o.name) {
                    given.insert(o.name.to_string(), v.as_str().map_or_else(|| v.to_string(), str::to_string));
                }
            }
        }
        let speech = engine.speech().is_some();
        // speech: input is the text to say, instructions its style or voice; a song: input the lyrics, instructions
        // the music
        let (prompt, lyrics, instructions) = if speech {
            (text(&["input", "text"]).ok_or_else(|| bad("input (the text to say): required".into()))?, None, text(&["instructions"]))
        } else {
            // from a recording the description may be left out (the engine keeps the recording's sound)
            let p = match text(&["instructions", "prompt", "description"]) {
                Some(p) => p,
                None if source.is_some() => String::new(),
                None => return Err(bad("instructions (the music's description): required".into())),
            };
            (p, text(&["input", "lyrics"]), None)
        };
        // speech: the text as it is said (symbols as words, no markdown) unless normalize: false / NS_SPEECH_NORMALIZE=0
        let prompt = if speech && b["normalize"] != false && !std::env::var("NS_SPEECH_NORMALIZE").is_ok_and(|v| v == "0") { speakable_keeping(&prompt, &self.keep) } else { prompt };
        let frames_per_s = if speech { 12.5 } else { 25.0 };
        let seconds = num(&["seconds", "duration", "audio_duration"]).or_else(|| num(&["max_new_tokens"]).map(|f| f / frames_per_s)).map(|v| v as f32);
        let mut saved: Option<String> = None;
        // a saved voice's enrolment for this model's architecture (its fitted voice), handed to the engine as an option
        let mut enrolled: Option<String> = None;
        let mut req = AudioRequest {
            prompt: prompt.clone(),
            lyrics: lyrics.clone(),
            seconds,
            steps: num(&["steps", "num_inference_steps"]).map(|v| v as u32),
            cfg: num(&["cfg", "guidance_scale"]).map(|v| v as f32),
            seed,
            extra: Default::default(),
            voice: text(&["voice", "speaker"]),
            language: text(&["language"]),
            instructions: instructions.clone(),
            reference,
            speakers,
            source,
        };
        let carried = text(&["continue_from"]);
        // carrying on: a voice that is not a saved one (a built-in voice of the chunk before) is in that chunk already
        if carried.is_some() && req.voice.as_ref().is_some_and(|v| !self.voices().is_some_and(|l| l.get(v).is_some())) {
            req.voice = None;
        }
        // one of OpenAI's voice names, not a built-in or saved voice here: the built-in voice it maps to (none: the
        // engine's own voice)
        if let (Some(sp), Some(v)) = (engine.speech(), req.voice.clone()) {
            if !sp.voices.iter().any(|x| x.eq_ignore_ascii_case(&v)) && !self.voices().is_some_and(|l| l.get(&v).is_some()) {
                if let Some(m) = stream::openai_voice(&v, &sp.voices) {
                    req.voice = m;
                }
            }
        }
        // a saved voice: its recording and transcript as the reference, for a model that clones
        if let (Some(sp), Some(v)) = (engine.speech(), req.voice.clone()) {
            if !sp.voices.iter().any(|x| x.eq_ignore_ascii_case(&v)) {
                let lib = self.voices().ok_or_else(|| bad(format!("voice {v}: not a built-in one, and this server keeps no saved voices")))?;
                if lib.get(&v).is_none() {
                    let mut known = sp.voices.clone();
                    known.extend(lib.list().iter().filter_map(|x| x["name"].as_str().map(str::to_string)));
                    return Err(bad(format!("voice {v}: none such ({})", known.join(", "))));
                }
                // a model that speaks enrolled voices (Libra-TTS) takes the enrolment when there is one
                let enrolled_file = if sp.enrolled { lib.enrolled_path(&v, engine.arch()) } else { None };
                if !sp.clone && enrolled_file.is_none() {
                    return Err(bad(match sp.enrolled {
                        true => format!("voice {v} is a saved voice not enrolled for {}: nextcuda audio voice enroll {v} --arch {}, or a model that \
                                         clones (qwen3-tts-base)", engine.arch(), engine.arch()),
                        false => format!("voice {v} is a saved voice: speak it with a model that clones (qwen3-tts-base)"),
                    }));
                }
                if let Some(f) = enrolled_file {
                    enrolled = Some(f.to_string_lossy().into_owned());
                    // and its recording with its transcript, for a model that reads it too (Libra-TTS: in context)
                    if sp.clone_takes_text && req.reference.is_none() {
                        req.reference = Some(lib.reference(&v).map_err(bad)?);
                    }
                } else if req.reference.is_none() {
                    req.reference = Some(lib.reference(&v).map_err(bad)?);
                }
                req.voice = None;
                saved = Some(v);
            }
        }
        // carry on from speech made here: the end of that file (its last sentences) after the voice's reference
        if let Some(name) = &carried {
            let sp = engine.speech().ok_or_else(|| bad("continue_from: speech's (this is a song model)".into()))?;
            if !sp.clone {
                return Err(bad("continue_from: speak it with a model that clones (qwen3-tts-base, voxcpm2)".into()));
            }
            let name = name.rsplit('/').next().unwrap_or(name);
            let ok = name.ends_with(".wav") && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
            let path = self.out_dir.as_ref().filter(|_| ok).map(|d| d.join(name)).filter(|p| p.is_file())
                .ok_or_else(|| (404u16, format!("continue_from {name}: no speech file of that name here")))?;
            let (info, _) = nextcuda_audio::wav_info(&path).map_err(bad)?;
            let said = info.iter().find(|(k, _)| k == "INAM").map(|(_, v)| v.clone()).filter(|t| !t.trim().is_empty())
                .ok_or_else(|| bad(format!("continue_from {name}: the file does not say what it says (not speech made here)")))?;
            let bytes = std::fs::read(&path).map_err(|e| (500u16, format!("{name}: {e}")))?;
            let (samples, rate) = nextcuda_audio::decode_wav(&bytes).map_err(bad)?;
            let (end, end_text) = crate::carry::tail(&samples, rate, &said, crate::carry::KEEP_S);
            let before = nextcuda_audio::Reference { samples: end, rate, text: Some(end_text) };
            req.reference = Some(match req.reference.take() {
                Some(voice) if voice.text.is_some() => crate::carry::join(voice, before),
                _ => before,
            });
            req.voice = None;
        }
        if !given.is_empty() {
            // a file path the server reads: only a saved voice's enrolment names it (a request names the voice)
            if given.keys().any(|k| k == "enrolled" || k.ends_with("_ENROLLED")) {
                return Err(bad("options.enrolled: not a request's (name the enrolled saved voice in voice)".into()));
            }
            nextcuda_core::options::resolve(&given, engine.options(), nextcuda_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextcuda_core::options::by_name(&given, engine.options());
        }
        if let Some(f) = enrolled {
            req.extra.insert("enrolled".into(), f);
        }
        let d = engine.defaults();
        let (steps, cfg) = (req.steps.unwrap_or(d.steps), req.cfg.unwrap_or(d.cfg));
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let p = &self.progress;
        let want = req.seconds.unwrap_or(d.seconds);
        *p.lock().unwrap() = json!({"busy": true, "prompt": prompt, "phase": "prompt", "at": 0, "of": 1, "seconds": 0, "want": want});
        let mut tick = |st: nextcuda_audio::Step| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": prompt, "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds, "want": want});
            if self.cancel.stopping() || stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                return Err(nextcuda_core::Error("cancelled".into()));
            }
            Ok(())
        };
        let out = match sink {
            Some(sink) => engine.generate_stream(&req, &mut tick, sink),
            None => engine.generate(&req, &mut tick),
        };
        *p.lock().unwrap() = json!({"busy": false});
        // the score the song was sung over (an engine that writes one: YuE2) - given back with the same seed, style and
        // new words, the melody stays
        let score = out.as_ref().ok().and_then(|_| engine.score());
        let truncated = out.as_ref().ok().and_then(|_| engine.truncated());
        drop(engine);
        if let Err(e) = &out {
            // the device failed (out of resources, lost): this process's GPU state is not to be trusted again
            if gpu_failed(&e.0) {
                eprintln!("nextcuda audio: a GPU error ({}) - ending after this answer", e.0);
                self.retire.store(true, Ordering::Relaxed);
            }
        }
        let audio = out.map_err(|e| (if e.0 == "cancelled" { 499 } else { 400 }, e.0))?;
        let took = t0.elapsed().as_secs_f64();
        // the card's energy over the request (its counter's rise), watt-hours
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let created = now();
        let meta = json!({"model": self.model, "seed": seed, "steps": steps, "cfg": f(cfg), "took": took, "wh": wh, "created": created}).to_string();
        let mut meta: Value = serde_json::from_str(&meta).unwrap_or_default();
        if let Some(sc) = &score {
            meta["score"] = json!(sc);
        }
        if let Some((sc, se)) = truncated {
            meta["truncated"] = json!({"score": sc, "semantic": se});
        }
        if speech {
            meta["voice"] = json!(req.voice.clone().or(saved));
            meta["language"] = json!(req.language);
            meta["instructions"] = json!(instructions);
            meta["cloned"] = json!(req.reference.is_some());
            meta["continued"] = json!(carried);
        }
        let meta = meta.to_string();
        let wav = audio.wav(&[("INAM", &prompt), ("ILYR", lyrics.as_deref().unwrap_or("")), ("ICMT", &meta)]);
        let mut answer = None;
        if let Some(dir) = self.out_dir.as_ref().filter(|_| keep) {
            let name = format!("{created}-{}-{seed}.wav", self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_"));
            let path = dir.join(&name);
            std::fs::write(&path, &wav).map_err(|e| (500u16, format!("{}: {e}", dir.display())))?;
            if let Some(e) = entry(&path, created) {
                let mut h = self.history.lock().unwrap();
                h.push_front(e.clone());
                h.truncate(200);
                if format == "url" {
                    let mut v = e;
                    v["url"] = json!(format!("{base}/v1/audio/files/{name}"));
                    answer = Some(json!({"created": created, "data": [v], "nextsycl": {"took": took, "seconds": audio.seconds(), "seed": seed, "steps": steps,
                                                                                     "cfg": f(cfg), "wh": wh, "score": score,
                                                                                     "truncated": truncated.map(|(sc, se)| json!({"score": sc, "semantic": se}))}}));
                }
            }
        }
        Ok((answer, wav))
    }
}

/// How far a server's card memory may grow past the loaded model's before it ends (MiB; or half the model's)
const RETIRE_GROWTH_MB: u64 = 4096;

/// Whether an engine error is the device failing (not a bad request)
fn gpu_failed(m: &str) -> bool {
    ["UR_RESULT_ERROR", "level_zero backend failed", "DEVICE_LOST", "out of device memory"].iter().any(|k| m.contains(k))
}

/// This process's memory on the cards (MiB): its DRM clients' resident VRAM (/proc/self/fdinfo); 0 when unreadable
pub fn own_vram_mb() -> u64 {
    let Ok(fds) = std::fs::read_dir("/proc/self/fd") else { return 0 };
    let mut seen = std::collections::HashSet::new();
    let mut kb = 0;
    for fd in fds.flatten() {
        if !std::fs::read_link(fd.path()).is_ok_and(|t| t.starts_with("/dev/dri/")) {
            continue;
        }
        let Ok(info) = std::fs::read_to_string(std::path::Path::new("/proc/self/fdinfo").join(fd.file_name())) else { continue };
        let field = |k: &str| info.lines().find_map(|l| l.strip_prefix(k)).map(|v| v.trim().to_string());
        // one client can be open on several descriptors: count it once
        if field("drm-client-id:").is_some_and(|id| seen.insert(id)) {
            kb += field("drm-resident-vram0:").and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok()).unwrap_or(0);
        }
    }
    kb / 1024
}

/// The `keep` patterns of a registry entry's annotations (a bad pattern is skipped, and said so)
pub fn keep_patterns(entry: &Value) -> Vec<fancy_regex::Regex> {
    entry["annotations"].as_array().into_iter().flatten().filter_map(|a| a["keep"].as_str()).filter(|k| !k.is_empty())
        .filter_map(|k| fancy_regex::Regex::new(k).map_err(|e| eprintln!("annotation pattern {k:?}: {e}")).ok()).collect()
}

/// `speakable` with the model's own markup left as it is: each span a `keep` pattern matches stands aside (a
/// private-use placeholder) while the rest is made speakable, then comes back
pub fn speakable_keeping(text: &str, keep: &[fancy_regex::Regex]) -> String {
    if keep.is_empty() {
        return speakable(text);
    }
    let mut kept: Vec<String> = Vec::new();
    let mut t = text.to_string();
    for re in keep {
        let mut out = String::new();
        let mut at = 0;
        for m in re.find_iter(&t.clone()).flatten() {
            out.push_str(&t[at..m.start()]);
            out.push(' ');
            out.push(char::from_u32(0xF0000 + kept.len() as u32).unwrap_or(' '));
            out.push(' ');
            kept.push(m.as_str().to_string());
            at = m.end();
        }
        out.push_str(&t[at..]);
        t = out;
    }
    let mut said = speakable(&t);
    for (i, k) in kept.iter().enumerate() {
        said = said.replace(char::from_u32(0xF0000 + i as u32).unwrap_or(' '), k);
    }
    said
}

/// A text as it is to be said: math and code symbols as words (a model reads "Q·K^T / √d_k" as noise - a voice
/// looped on one such line), markdown's marks out, dashes and brackets as pauses
pub fn speakable(text: &str) -> String {
    // a script of "Speaker N:" lines (VibeVoice): each line its own, the breaks kept - joined, the speakers'
    // lines read as one (the model said "Speaker" aloud)
    let speaker_line = |l: &str| {
        let l = l.trim_start().to_ascii_lowercase();
        l.strip_prefix("speaker").is_some_and(|r| r.starts_with(char::is_whitespace) && r.trim_start().starts_with(|c: char| c.is_ascii_digit()))
    };
    if text.lines().any(speaker_line) {
        return text.lines().map(speakable_line).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n");
    }
    speakable_line(text)
}

fn speakable_line(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let word = |ch: char| ch.is_alphanumeric();
    let mut out = String::with_capacity(text.len() + 16);
    for (i, &ch) in c.iter().enumerate() {
        let prev = if i > 0 { c[i - 1] } else { ' ' };
        let next = c.get(i + 1).copied().unwrap_or(' ');
        let say: Option<&str> = match ch {
            '*' | '#' | '`' => Some(" "),
            '√' => Some(" square root of "),
            '·' | '⋅' | '∙' => Some(" dot "),
            '×' => Some(" times "),
            '÷' => Some(" divided by "),
            '=' => Some(" equals "),
            '≈' => Some(" approximately "),
            '≠' => Some(" not equal to "),
            '≤' => Some(" less than or equal to "),
            '≥' => Some(" greater than or equal to "),
            '<' if prev == ' ' || next == ' ' => Some(" less than "),
            '>' if prev == ' ' || next == ' ' => Some(" greater than "),
            '+' => Some(" plus "),
            '±' => Some(" plus or minus "),
            '∑' => Some(" the sum of "),
            '∏' => Some(" the product of "),
            '∞' => Some(" infinity "),
            '→' | '⟶' => Some(" to "),
            '⇒' => Some(" implies "),
            '∈' => Some(" in "),
            '∀' => Some(" for all "),
            '∂' => Some(" partial "),
            '%' => Some(" percent "),
            '&' => Some(" and "),
            '^' => Some(" to the "),
            '°' => Some(" degrees "),
            'π' => Some(" pi "),
            'θ' => Some(" theta "),
            'α' => Some(" alpha "),
            'β' => Some(" beta "),
            'γ' => Some(" gamma "),
            'Δ' | 'δ' => Some(" delta "),
            'ε' => Some(" epsilon "),
            'λ' => Some(" lambda "),
            'μ' => Some(" mu "),
            'σ' => Some(" sigma "),
            'ω' => Some(" omega "),
            // d_k: "d sub k"; snake_case and the rest: a space
            '_' if word(prev) && word(next) => Some(" sub "),
            '_' | '~' | '|' => Some(" "),
            // a / b spaced: divided; a/b between short terms: over; TCP/IP: slash
            '/' if prev == ' ' && next == ' ' => Some(" divided by "),
            '/' => Some(" slash "),
            '(' | ')' | '[' | ']' | '{' | '}' => Some(", "),
            '—' | '–' => Some(", "),
            '-' if prev == ' ' && next == ' ' => Some(", "),
            _ => None,
        };
        match say {
            Some(s) => out.push_str(s),
            None => out.push(ch),
        }
    }
    // spaces and pauses tidied: one space, no space before a comma or a stop, no pause twice
    let mut t = out.split_whitespace().collect::<Vec<_>>().join(" ");
    for (a, b) in [(" ,", ","), (" .", "."), (",,", ","), (", ,", ","), (". ,", "."), (",.", "."), (" :", ":"), (" ;", ";"), (" ?", "?"), (" !", "!")] {
        while t.contains(a) {
            t = t.replace(a, b);
        }
    }
    t.trim_matches(|ch: char| ch == ',' || ch == ' ').to_string()
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_models_markup_is_kept_through_the_speech_text_pass() {
        let keep = vec![fancy_regex::Regex::new(r"\[(?:pause(?: [0-9.]+s?)?|start|ipa [^\]]*|steer [^\]]*|/steer)\]").unwrap(),
                        fancy_regex::Regex::new(r"\((?:laugh|sigh)\)").unwrap()];
        let s = super::speakable_keeping("[start]It is 5% done.[pause 2] (laugh) [steer mood.valence=2]Good[/steer] (aside) a*b", &keep);
        assert!(s.starts_with("[start]"), "{s}");
        assert!(s.contains("[pause 2]") && s.contains("(laugh)") && s.contains("[steer mood.valence=2]") && s.contains("[/steer]"), "{s}");
        assert!(s.contains("5 percent") && !s.contains("(aside)") && !s.contains('*'), "{s}");
        assert_eq!(super::speakable_keeping("(aside)", &[]), super::speakable("(aside)"));
    }

    #[test]
    fn speakable_says_symbols() {
        let s = super::speakable;
        assert_eq!(s("Computes attention: Q·K^T, scaled by √d_k."), "Computes attention: Q dot K to the T, scaled by square root of d sub k.");
        assert_eq!(s("Attention(Q, K, V) = softmax(QK^T / √d_k) V"), "Attention, Q, K, V, equals softmax, QK to the T divided by square root of d sub k, V");
        assert_eq!(s("**Bold** and `code` - done"), "Bold and code, done");
        assert_eq!(s("TCP/IP, 3-4 heads, snake_case"), "TCP slash IP, 3-4 heads, snake sub case");
        assert_eq!(s("Plain words stay plain."), "Plain words stay plain.");
        // a speakers' script keeps its lines
        assert_eq!(s("Speaker 1: a = b\n\nSpeaker 2: *yes*"), "Speaker 1: a equals b\nSpeaker 2: yes");
        assert_eq!(s("one\ntwo"), "one two", "plain text is one line, as before");
    }

    use super::{gpu_failed, own_vram_mb, range};

    #[test]
    fn a_device_failure_retires_the_server_a_bad_request_does_not() {
        assert!(gpu_failed("conv1d: sycl: level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)"));
        assert!(!gpu_failed("ref_text: the recording's exact transcript"));
        assert!(!gpu_failed("cancelled"));
        // no card open here: nothing to count
        assert_eq!(own_vram_mb(), 0);
    }

    #[test]
    fn byte_ranges() {
        let h = b"GET /x HTTP/1.1\r\nHost: a\r\nRange: bytes=10-19\r\n\r\n";
        assert_eq!(range(h, 100), Some((10, 19)));
        assert_eq!(range(b"Range: bytes=90-\r\n", 100), Some((90, 99)));
        assert_eq!(range(b"Range: bytes=-5\r\n", 100), Some((95, 99)));
        assert_eq!(range(b"Range: bytes=200-\r\n", 100), None);
        assert_eq!(range(b"Host: a\r\n", 100), None);
    }
}


/// /v1/audio/speech streamed, end to end: the server on a socket, a fake speech engine behind it
#[cfg(test)]
mod streamed {
    use super::stream::tests::{decoded_secs, dechunk};
    use super::*;
    use std::io::{Read, Write};
    use std::time::Duration;

    /// Speaks each request as a second of sound at 12 kHz (resampled to OpenAI's 24) after `delay`, noting the text and
    /// voice it was given
    /// what the fake was asked: the text, the voice, the seed
    type Said = Arc<Mutex<Vec<(String, Option<String>, u64)>>>;

    struct Fake {
        delay: Duration,
        said: Said,
        /// when each request was done being spoken: the fake's own clock, to set the first byte against
        made: Arc<Mutex<Vec<Instant>>>,
    }

    impl AudioEngine for Fake {
        fn arch(&self) -> &'static str {
            "fake"
        }
        fn defaults(&self) -> nextcuda_audio::Defaults {
            nextcuda_audio::Defaults { seconds: 10.0, max_seconds: 60.0, steps: 1, cfg: 1.0, rate: 12_000 }
        }
        fn speech(&self) -> Option<nextcuda_audio::Speech> {
            Some(nextcuda_audio::Speech { voices: vec!["vivian".into(), "ryan".into(), "aiden".into(), "serena".into()], instructions: true, ..Default::default() })
        }
        fn load_seconds(&self) -> f64 {
            0.0
        }
        fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(nextcuda_audio::Step) -> nextcuda_core::Result<()>)
                    -> nextcuda_core::Result<nextcuda_audio::Audio> {
            self.said.lock().unwrap().push((req.prompt.clone(), req.voice.clone(), req.seed));
            for at in 0..10 {
                std::thread::sleep(self.delay / 10);
                progress(nextcuda_audio::Step { phase: "tokens", at, of: 10, seconds: 0.0 })?;
            }
            if req.prompt.contains("FAIL") {
                return Err(nextcuda_core::Error("the engine refused it".into()));
            }
            self.made.lock().unwrap().push(Instant::now());
            Ok(nextcuda_audio::Audio { rate: 12_000, channels: 1, samples: (0..12_000).map(|i| 0.2 * (i as f32 * 0.2).sin()).collect() })
        }
    }

    fn serve(delay: Duration) -> (String, Said) {
        let (addr, said, _) = serve_stamped(delay);
        (addr, said)
    }

    fn serve_stamped(delay: Duration) -> (String, Said, Arc<Mutex<Vec<Instant>>>) {
        let said = Arc::new(Mutex::new(Vec::new()));
        let made = Arc::new(Mutex::new(Vec::new()));
        let srv = AudioServer::new("qwen3-tts-custom".into(), Gpu::detached("none"), Box::new(Fake { delay, said: said.clone(), made: made.clone() }), None, None, vec![]).unwrap();
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        drop(l);
        let a = addr.clone();
        std::thread::spawn(move || Arc::new(srv).run(&a));
        for _ in 0..100 {
            if std::net::TcpStream::connect(&addr).is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        (addr, said, made)
    }

    /// POST it as curl does: (the raw answer, when its first body bytes came, when it ended); `stop_after` bytes of
    /// body: hang up there
    fn post(addr: &str, body: &str, stop_after: Option<usize>) -> (Vec<u8>, Duration, Duration) {
        let (raw, _, first, total) = post_from(addr, body, stop_after);
        (raw, first, total)
    }

    /// `post`, and the instant it started, to set against the fake engine's own clock
    fn post_from(addr: &str, body: &str, stop_after: Option<usize>) -> (Vec<u8>, Instant, Duration, Duration) {
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let t0 = Instant::now();
        write!(c, "POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer sk-test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let (mut raw, mut buf, mut first) = (Vec::new(), vec![0u8; 65536], None);
        loop {
            let n = c.read(&mut buf).unwrap_or(0);
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
            if let Some(h) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                if raw.len() > h + 4 && first.is_none() {
                    first = Some(t0.elapsed());
                }
                if stop_after.is_some_and(|s| raw.len() > h + 4 + s) {
                    break;
                }
            }
        }
        (raw, t0, first.unwrap_or_default(), t0.elapsed())
    }

    const TEXT: &str = "Streaming raw audio chunks directly to standard output. It is said a sentence or so at a time, and each stretch \
                        goes out as soon as it is made. This third sentence is here to make the text long enough for three stretches.";

    /// The user's own client: model tts-1, voice alloy, pcm - raw 24 kHz mono s16le, chunked, the first sound out
    /// long before the last stretch is spoken
    #[test]
    fn an_openai_client_gets_pcm_streamed() {
        let (addr, said, made) = serve_stamped(Duration::from_millis(800));
        let body = json!({"model": "tts-1", "input": TEXT, "voice": "alloy", "response_format": "pcm"}).to_string();
        let (raw, t0, first, total) = post_from(&addr, &body, None);
        let (head, pcm, closed) = dechunk(&raw);
        assert!(head.starts_with("HTTP/1.1 200") && head.contains("Transfer-Encoding: chunked") && head.contains("Content-Type: audio/L16"), "{head}");
        assert!(closed);
        let s = said.lock().unwrap().clone();
        assert!(s.len() >= 2, "{} stretches", s.len());
        assert!(s.iter().all(|(_, v, _)| v.as_deref() == Some("vivian")), "alloy is vivian: {s:?}");
        assert!(s.windows(2).all(|w| w[0].2 == w[1].2), "one seed for every stretch");
        assert!((pcm.len() as i64 - s.len() as i64 * 48_000).abs() < 400, "{} bytes for {} s", pcm.len(), s.len());
        // the first sound reached the client before the engine had made the last stretch (its own clock, not a margin on
        // the wall clock: how long ffmpeg takes to start is up to the machine, but it cannot take the stretches between)
        let made = made.lock().unwrap().clone();
        assert_eq!(made.len(), s.len());
        let last = made.last().unwrap().duration_since(t0);
        assert!(first < last, "first {first:?}, the last stretch made at {last:?}, total {total:?}");
        eprintln!("pcm over HTTP: {} stretches of 0.8 s, first byte {first:?}, total {total:?}", s.len());
    }

    /// stream: true (OpenAI's clients send it) is the same stream, not a 400 from the stretch's own request
    #[test]
    fn stream_true_streams() {
        let (addr, said, _) = serve_stamped(Duration::from_millis(10));
        let body = json!({"model": "tts-1", "input": TEXT, "voice": "alloy", "response_format": "pcm", "stream": true}).to_string();
        let (raw, _, _, _) = post_from(&addr, &body, None);
        let (head, pcm, closed) = dechunk(&raw);
        assert!(head.starts_with("HTTP/1.1 200") && closed, "{head}");
        assert!(!pcm.is_empty() && said.lock().unwrap().len() >= 2);
    }

    #[test]
    fn every_openai_format_and_speed() {
        let (addr, said) = serve(Duration::from_millis(20));
        for (fmt, speed) in [("mp3", 1.0), ("opus", 1.0), ("aac", 1.0), ("flac", 1.0), ("wav", 2.0)] {
            let n0 = said.lock().unwrap().len();
            let body = json!({"model": "gpt-4o-mini-tts", "input": TEXT, "voice": "onyx", "response_format": fmt, "speed": speed}).to_string();
            let (raw, _, _) = post(&addr, &body, None);
            let (head, b, closed) = dechunk(&raw);
            assert!(closed && head.contains("200"), "{fmt}: {head}");
            let n = (said.lock().unwrap().len() - n0) as f64;
            let secs = decoded_secs(&b, fmt);
            assert!((secs - n / speed).abs() < 0.15, "{fmt}: {secs} s of {n} stretches at {speed}");
        }
        // no response_format: mp3, as OpenAI's default
        let (raw, _, _) = post(&addr, &json!({"input": "Hello.", "voice": "nova"}).to_string(), None);
        assert!(dechunk(&raw).0.contains("Content-Type: audio/mpeg"));
        assert_eq!(said.lock().unwrap().last().unwrap().1.as_deref(), Some("serena"));
    }

    /// input as a list: one stream, one voice and seed, `gap` seconds between; sample_rate; the refusals
    #[test]
    fn a_list_of_texts_is_one_stream_with_a_gap_and_a_rate() {
        let (addr, said) = serve(Duration::from_millis(10));
        let body = json!({"input": ["One.", "Two."], "voice": "alloy", "response_format": "pcm", "gap": 1.0}).to_string();
        let (raw, _, _) = post(&addr, &body, None);
        let (_, pcm, closed) = dechunk(&raw);
        assert!(closed);
        let s = said.lock().unwrap().clone();
        assert_eq!(s.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), ["One.", "Two."]);
        assert!(s[0].2 == s[1].2 && s[0].1 == s[1].1, "one voice and seed: {s:?}");
        // two seconds of speech and one of silence, at 24 kHz
        assert!((pcm.len() as i64 - 3 * 48_000).abs() < 400, "{} bytes", pcm.len());
        // no gap given: 0.3 s
        let body = json!({"input": ["One.", "Two."], "voice": "alloy", "response_format": "pcm"}).to_string();
        let (raw, _, _) = post(&addr, &body, None);
        assert!((dechunk(&raw).1.len() as i64 - (2.3 * 48_000.0) as i64).abs() < 400);
        // a rate of its own
        let body = json!({"input": "One.", "voice": "alloy", "response_format": "pcm", "sample_rate": 16000}).to_string();
        let (raw, _, _) = post(&addr, &body, None);
        let (head, pcm, _) = dechunk(&raw);
        assert!(head.contains("X-Sample-Rate: 16000") && (pcm.len() as i64 - 32_000).abs() < 400, "{head} {}", pcm.len());
        for (body, want) in [
            (json!({"input": ["a", ""], "voice": "alloy"}), "input"),
            (json!({"input": [], "voice": "alloy"}), "input"),
            (json!({"input": ["a", "b"], "response_format": "url"}), "url"),
            (json!({"input": "a", "gap": 9}), "gap"),
            (json!({"input": "a", "sample_rate": 100}), "sample_rate"),
            (json!({"input": "a", "sample_rate": 44100, "response_format": "opus"}), "opus"),
        ] {
            let (raw, _, _) = post(&addr, &body.to_string(), None);
            let s = String::from_utf8_lossy(&raw);
            let v: Value = serde_json::from_str(s.split_once("\r\n\r\n").unwrap().1).unwrap();
            assert!(v["error"]["message"].as_str().unwrap().contains(want), "{v}");
        }
    }

    #[test]
    fn errors_before_the_sound_are_json_and_a_hang_up_stops_the_rest() {
        let (addr, said) = serve(Duration::from_millis(200));
        for (body, want) in [
            (json!({"input": "FAIL now.", "voice": "alloy", "response_format": "mp3"}), "refused"),
            (json!({"input": "hi", "voice": "alloy", "response_format": "ogg"}), "response_format"),
            (json!({"input": "hi", "voice": "alloy", "stream_format": "sse"}), "sse"),
            (json!({"input": "hi", "voice": "nobody", "response_format": "pcm"}), "voice nobody"),
        ] {
            let (raw, _, _) = post(&addr, &body.to_string(), None);
            let s = String::from_utf8_lossy(&raw);
            let (head, b) = s.split_once("\r\n\r\n").unwrap();
            assert!(head.contains("Content-Type: application/json"), "{head}");
            let v: Value = serde_json::from_str(b).unwrap();
            assert!(v["error"]["message"].as_str().unwrap().contains(want), "{v}");
        }
        let n0 = said.lock().unwrap().len();
        let long = TEXT.repeat(4);
        post(&addr, &json!({"input": long, "voice": "alloy", "response_format": "mp3"}).to_string(), Some(100));
        std::thread::sleep(Duration::from_millis(1200));
        let n = said.lock().unwrap().len() - n0;
        assert!(n <= 3, "{n} stretches spoken after the hang-up (of {})", stream::chunks(&long, 160, 400).len());
    }
}

/// The stretches of a recording that have words in them: consecutive words joined unless `gap` seconds or more of
/// nothing lie between one's end and the next's start.
pub fn spoken_spans(words: &[nextcuda_audio::Timed], gap: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for w in words.iter().filter(|w| w.end > w.start && !w.text.trim().is_empty()) {
        match out.last_mut() {
            Some(last) if w.start - last.1 < gap => last.1 = last.1.max(w.end),
            _ => out.push((w.start, w.end)),
        }
    }
    out
}

#[cfg(test)]
mod spoken_tests {
    use super::*;

    #[test]
    fn a_long_pause_between_words_ends_a_spoken_stretch() {
        let w = |a: f64, b: f64, t: &str| nextcuda_audio::Timed { start: a, end: b, text: t.into(), probability: None };
        let words = [w(11.7, 12.4, "93"), w(12.5, 13.0, "percent"), w(46.0, 46.8, "skin"), w(50.7, 51.2, "again"), w(60.0, 60.0, "x"), w(61.0, 62.0, " ")];
        assert_eq!(spoken_spans(&words, 3.0), vec![(11.7, 13.0), (46.0, 46.8), (50.7, 51.2)]);
        assert_eq!(spoken_spans(&words, 5.0), vec![(11.7, 13.0), (46.0, 51.2)]);
    }
}
