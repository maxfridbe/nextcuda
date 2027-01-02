//! What the enabled models do: their state, the memory they are vouched for, enabling and disabling, loading on
//! demand and unloading.
//!
//! - chat (llm): the video studio's llm.mode loads one at a time (it knows when a render holds the card); the switcher
//!   loads on Open WebUI's request and unloads after the idle time; enabled = listed by the switcher. A box with
//!   neither (the front door alone): this page starts the chat server itself (`nextcuda llm start ID`) for the model
//!   a request names, stopping the one before it.
//! - image, audio, model3d: a server each (`nextcuda image|audio|model3d start ID --gpu N --idle-exit S`), started on the first
//!   request for an enabled model on the first of its cards with room, swapped when a request names another (after the
//!   one running), ending itself when idle. A second (`--slot 1`, NS_IMAGE_PORT2 / NS_AUDIO_PORT2) holds another model,
//!   or a second copy of a model enabled on two cards: started when a request finds its copy with work and its other
//!   card with room; requests go to the copy without work, else the one with fewer. A start waits for the card to have the model's memory free (1.5 GiB to spare: past that the xe driver
//!   spills into host memory and the box can hang), and answers 503 no_room when it does not come free.
//! - video: the daemon (`nextcuda video start`) with the enabled video models as its engines, on their GPUs; its
//!   workers load per clip and let the card go when idle. No video model enabled: the daemon is stopped. A video
//!   model enabled and the daemon not running (or running without its engine): the next video request through the
//!   front door, `video.engines.list` included, applies the daemon first and waits for it (`video_ensure`), and a
//!   watcher brings back one that crashed (`keeper`).
//! - concurrency profile (the model card's `concurrency` / `coexistence`, crates/core profile.rs): never more copies of a
//!   model on a card than `max_copies_per_card`, extra copies (when requests wait) only up to `recommended_copies`;
//!   an `exclusive` model has its card to itself - idle residents are stopped for it, nothing else is placed there
//!   while it is loaded, and a busy, pinned or held resident makes it wait / answer no_room naming it; `shared_with`
//!   limits what may be a resident beside a model. Unmeasured models: one copy, shared with anything that fits.
//! - pinned (the page's pin / unpin; `pinned` in the registry entry beside `enabled`): a model loaded now and kept
//!   there - its server starts without `--idle-exit`, the keeper loads it again after a restart and keeps a running
//!   server touched, the video daemon runs with no worker idle unload, the switcher does not unload it, and no room
//!   plan stops it for another model (that model then answers 503 no_room, naming the pin). Unpinning only clears
//!   the flag: the model stays loaded until the idle rules take it. Disabling a model unpins it. There is no start
//!   button: an enabled model is loaded by its first request; `load` / `unload` stay as RPC actions for tools.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{ages, now, Home};
use backplane_scheduler::profile::Profile;
use crate::http::{call_for, Target};
use super::registry;

use backplane_scheduler::host::{Guard, Host};
use backplane_scheduler::place::{self as splace, Outcome, PlaceReq};
use backplane_scheduler::room::{self, Card, Idleness, ModelInfo, Proc, Server, Snapshot, JOB_ROOM_WAIT_S, MARGIN_MB, ROOM_WAIT_S};
use backplane_scheduler::{eta, rsvp as sr};

/// The video daemon's engines (model ids), and per loaded worker its engine, card and clocks
type VideoDaemon = (Vec<String>, Vec<VideoWorker>);

/// A video worker holding an engine on a card: its idle clock (the daemon's `idle_seconds`, 0 while a clip runs) and
/// its idle unload countdown (`unload_in_seconds`)
#[derive(Clone)]
struct VideoWorker {
    engine: String,
    gpu: usize,
    idle_s: Option<f64>,
    running: bool,
    unload_in: Option<u64>,
}

/// How long a video request waits for the daemon to come up before 503
const VIDEO_WAIT_S: u64 = 120;

/// The ids of the pinned models
fn pinned_ids(all: &[Value]) -> BTreeSet<String> {
    all.iter().filter(|m| registry::pinned(m)).map(|m| s(m, "id")).collect()
}

/// Whether the chat model's idle unload is due: `idle_minutes` gone without a request (else since it loaded), idle unload
/// on, no request on it (its pins, holds and keeps are `chat_idle`'s)
fn chat_unload_due(age: &ages::Age, now: f64, idle_minutes: u64, active: bool) -> bool {
    ages::unload_in(age, now, idle_minutes, false, active) == Some(0)
}

/// The arguments that end a server after `idle_minutes` idle: none for a pinned model (or when idle exit is off)
fn idle_exit_args(idle_minutes: u64, pinned: bool) -> Vec<String> {
    if idle_minutes > 0 && !pinned {
        vec!["--idle-exit".into(), (idle_minutes * 60).to_string()]
    } else {
        Vec::new()
    }
}

/// The enabled video models' ids, the registry's `enabled` (missing: on)
fn video_enabled(all: &[Value]) -> Vec<String> {
    all.iter().filter(|m| registry::kind_of(m) == "video" && m["enabled"] != false).map(|m| s(m, "id")).collect()
}

/// The daemon's first model and the others (`--engine`), from the enabled ones: minimax-h3 first if enabled
fn video_engines(enabled: &[String]) -> (String, Vec<String>) {
    let first = enabled.iter().find(|i| *i == "minimax-h3").or(enabled.first()).cloned().unwrap_or_default();
    let rest = enabled.iter().filter(|i| **i != first).cloned().collect();
    (first, rest)
}

/// Whether a video request has to apply the daemon first: an enabled model's engine is not there (the daemon not
/// running: `running` none)
fn video_missing(enabled: &[String], running: Option<&[String]>) -> bool {
    !enabled.is_empty() && running.is_none_or(|r| enabled.iter().any(|e| !r.contains(e)))
}

/// `more`'s fields added to the object `row`
fn extend(row: &mut Value, more: Value) {
    if let (Some(o), Value::Object(m)) = (row.as_object_mut(), more) {
        o.extend(m);
    }
}

/// Whether something listens on 127.0.0.1:`port`
fn listening(port: u16) -> bool {
    std::net::TcpStream::connect_timeout(&std::net::SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_millis(300)).is_ok()
}

/// An image, audio or 3D model: it loads whole on one card (the first of its cards with room)
/// The key a split model's ask on its other cards is learned under (beside its own id's, for the card it starts on)
fn rest_key(id: &str) -> String {
    format!("{id}@rest")
}

fn one_card(m: &Value) -> bool {
    matches!(registry::kind_of(m), "image" | "audio" | "model3d")
}

/// Each card's memory in all, MiB, as the box reports it (`cards`: the named cards, a card's place its index): what the
/// plans below size against - never a card's name or an assumed size
pub(super) fn totals_of(cards: &Value) -> Vec<(usize, u64)> {
    cards.as_array().into_iter().flatten().enumerate().filter_map(|(i, c)| c["vram_total_mb"].as_u64().filter(|t| *t > 0).map(|t| (i, t))).collect()
}

/// Card `g`'s memory in all, MiB: its own as reported; a card the list does not have yet, the largest the box reports
/// (a cap no lower than any card here: it can only vouch more, which waits for more room, never less); None when no
/// card is known (nothing is capped then, and nothing places until the cards are read)
pub(super) fn card_total(totals: &[(usize, u64)], g: usize) -> Option<u64> {
    totals.iter().find(|(i, _)| *i == g).map(|(_, t)| *t).or_else(|| totals.iter().map(|(_, t)| *t).max())
}

/// The most a model may be vouched for on a card of `total` MiB: the card less the 1.5 GiB always kept free
/// (MARGIN_MB) and 512 MiB the driver takes; no cap on a card not known
pub(super) fn vouch_cap(total: Option<u64>) -> u64 {
    total.map_or(u64::MAX, |t| t.saturating_sub(MARGIN_MB + 512))
}

/// A model's files, MiB (those that are there)
fn files_mb(m: &Value) -> u64 {
    registry::paths(m).iter().filter(|p| p.is_file()).filter_map(|p| std::fs::metadata(p).ok()).map(|x| x.len() >> 20).sum()
}

/// A model's memory on each of its cards, MiB, from what is known of it (no I/O; `Home::vouched_mb` gathers it):
/// `seen` what it took on each card while it ran here, else its entry's `vram_gib` (as measured where it runs), else
/// its files' (`files_mb`) share by kind - each never more than its card holds beside the spare (`vouch_cap` of its own
/// `total`). An image or audio model loads whole on one of its cards: what it takes there, for each. Whether it was
/// seen comes with it.
pub(super) fn vouch(m: &Value, gpus: &[usize], seen: Option<&BTreeMap<usize, u64>>, files_mb: u64, total: &dyn Fn(usize) -> Option<u64>) -> (BTreeMap<usize, u64>, bool) {
    let single = one_card(m);
    let cap = |g: usize| vouch_cap(total(g));
    // a model that ran fits the card: a peak seen above what a card may be asked for (an edit's, with its vision tower,
    // touching the card's whole memory) would otherwise refuse the model from then on, its margin never free
    if let Some(seen) = seen {
        if single && !seen.is_empty() {
            let mb = seen.values().copied().max().unwrap_or(0);
            return (gpus.iter().map(|g| (*g, mb.min(cap(*g)))).collect(), true);
        }
        if !single && gpus.iter().all(|i| seen.contains_key(i)) {
            return (gpus.iter().map(|g| (*g, seen[g].min(cap(*g)))).collect(), true);
        }
    }
    if let Some(gib) = m["vram_gib"].as_f64().filter(|g| *g > 0.0) {
        return (gpus.iter().map(|g| (*g, ((gib * 1024.0) as u64).min(cap(*g)))).collect(), false);
    }
    let per = |g: usize| match registry::kind_of(m) {
        // a video model takes its card, less 4 GiB (on a card not known: its files and 4 GiB)
        "video" => total(g).map_or(files_mb + 4096, |t| t.saturating_sub(4096)),
        "image" => files_mb * 105 / 100 + 4096,
        "audio" => files_mb * 110 / 100 + 2048,
        "model3d" => files_mb * 110 / 100 + 6144,
        _ => files_mb / gpus.len().max(1) as u64 + 2048,
    };
    (gpus.iter().map(|g| (*g, per(*g).min(cap(*g)))).collect(), false)
}

/// The cards of `asked` a machine with `there` cards has: a model card written for two cards ("0,1") runs on the one
/// there is, and one for a card that is missing on those there are - started on a card that is not there, its server
/// fails at every request. `there` 0: the cards are not known yet, taken as asked.
pub(super) fn on_hand(asked: &[usize], there: usize) -> Vec<usize> {
    if there == 0 {
        return asked.to_vec();
    }
    let v: Vec<usize> = asked.iter().copied().filter(|g| *g < there).collect();
    if v.is_empty() { (0..there).collect() } else { v }
}

/// The cards of `gpus` a picture, sound or 3D model can load on at all: its figure - its entry's `vram_gib` (a split
/// model's first card's), else its files' estimate (a split model's files shared over its cards), never capped - within
/// the card's whole memory. (nextsycl also keeps its 1.5 GiB spare out of the card here; nextcuda's figures are peaks
/// measured on these very cards, the 3060 running ACE-Step at 11.3 of its 12 GiB, so the spare stays the room plan's
/// affair.) A model that streams its weights (`streams`) sizes itself to its card: every card. A card not known passes
/// (the room plan then waits for it). Err, saying what it needs and what each card holds, when no card is left - or,
/// for a split model, when any one is short: it is refused, not tried.
pub(super) fn cards_it_fits(m: &Value, gpus: &[usize], files_mb: u64, total: &dyn Fn(usize) -> Option<u64>) -> Result<Vec<usize>, String> {
    if m["streams"] == true || !matches!(registry::kind_of(m), "image" | "audio" | "model3d") {
        return Ok(gpus.to_vec());
    }
    let split = m["split"] == true && gpus.len() > 1;
    let files = if split { files_mb / gpus.len() as u64 } else { files_mb };
    let (need, _) = vouch(m, gpus, None, files, &|_| None);
    let short: Vec<(usize, u64, u64)> = gpus.iter().filter_map(|g| {
        let (n, t) = (need.get(g).copied().unwrap_or(0), total(*g)?);
        (n > t).then_some((*g, n, t))
    }).collect();
    let fits: Vec<usize> = gpus.iter().copied().filter(|g| !short.iter().any(|s| s.0 == *g)).collect();
    if short.is_empty() || (!split && !fits.is_empty()) {
        return Ok(fits);
    }
    let gib = |mb: u64| mb as f64 / 1024.0;
    let each: Vec<String> = short.iter().map(|(g, n, t)| format!("{:.1} GiB on GPU {g}, which holds {:.1} GiB", gib(*n), gib(*t))).collect();
    Err(format!("{} cannot load on its cards: it needs {} - a model larger than its cards is refused, not tried", s(m, "id"), each.join("; ")))
}

/// A chat model whose model card spreads one copy over every card (`gpus: all`; its title says "both GPUs"): it
/// does not fit on fewer, so its cards are not a choice (an image or audio model's `all` is where its copies may go)
pub(crate) fn spans_all(m: &Value, model_cards: &[Value]) -> bool {
    registry::kind_of(m) == "llm"
        && model_cards.iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|id| !id.is_empty() && c["id"] == id.as_str()))
            .is_some_and(|c| s(c, "gpus") == "all")
}

/// The cards processes of model `id` hold memory on, in the named cards
fn held_on(cards: &Value, id: &str) -> Vec<usize> {
    cards.as_array().into_iter().flatten().filter(|c| c["procs"].as_array().into_iter().flatten().any(|p| p["model_id"] == id))
        .filter_map(|c| c["index"].as_u64()).map(|g| g as usize).collect()
}

/// The card the server listening on `port` is on (its process's --port), in the named cards
fn card_of_port(cards: &Value, port: u16) -> Option<usize> {
    let port = port.to_string();
    cards.as_array()?.iter().find(|c| c["procs"].as_array().into_iter().flatten().any(|p| p["port"].as_str() == Some(port.as_str())))
        .and_then(|c| c["index"].as_u64()).map(|g| g as usize)
}

/// One of the kind's servers: its slot (`--slot`), port, model (when one answers), and whether it loads or has work
pub(crate) struct Slot {
    slot: usize,
    port: u16,
    model: Option<String>,
    loading: bool,
    busy: bool,
    /// the card this box started it on (None: not started from here, or nothing answers there)
    gpu: Option<usize>,
}

/// A request's server, chosen by `ensure`: counted as having work until dropped (after the answer)
pub(crate) struct Lease<'a> {
    target: Target,
    pub(crate) port: u16,
    home: &'a Home,
    /// the model served and the keep-alive granted the request (rsvp_s): its hold starts when this is dropped, at
    /// the end of the request's work - answered, failed or cancelled
    hold: Option<(String, f64)>,
}

impl std::ops::Deref for Lease<'_> {
    type Target = Target;
    fn deref(&self) -> &Target {
        &self.target
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Some(n) = self.home.inflight.lock().unwrap().get_mut(&self.port) {
            *n = n.saturating_sub(1);
        }
        self.home.ages.end(&ages::port_key(self.port), now());
        if let Some((id, secs)) = self.hold.take() {
            self.home.hold_after(&id, secs);
        }
    }
}

/// What a model can do, in neutral words (a client picks a model by them, on any box): its tags, and the /rpc
/// methods that take it
pub(crate) fn capabilities(m: &Value) -> (Vec<&'static str>, Vec<&'static str>) {
    let arch = s(m, "arch");
    let speech = |c: &str| m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == c));
    match registry::kind_of(m) {
        "llm" => {
            let mut c = vec!["chat", "stream"];
            if m["tools"] == true {
                c.push("tools");
            }
            // a vision tower beside it: it reads pictures, and image.describe writes prompts with it
            if super::describe::reads_pictures(m) {
                c.extend(["vision", "describe"]);
                return (c, vec!["llm.chat", "image.describe"]);
            }
            (c, vec!["llm.chat"])
        }
        "image" if arch.contains("ocr") => (vec!["ocr", "read_pages", "pdf"], vec!["image.ocr"]),
        "image" if arch == "realesrgan" || arch == "waifu2x" => (vec!["upscale", "upscale_video", "tiles"], vec!["image.upscale", "video.upscale"]),
        // video super-resolution: the clip as a whole (temporal), pictures as still clips
        "image" if arch == "flashvsr" || arch == "seedvr2" => (vec!["upscale", "upscale_video", "video_sr", "temporal"], vec!["image.upscale", "video.upscale"]),
        // video inpainting: a clip and its masks, what they cover filled from the rest of the clip
        "image" if arch == "propainter" => (vec!["inpaint_video", "temporal"], vec!["video.inpaint"]),
        "image" if arch == "unlimited-svg" => (vec!["vectorize", "svg"], vec!["image.vectorize", "image.svg"]),
        "image" if arch == "starvector" => (vec!["vectorize", "svg"], vec!["image.vectorize"]),
        "image" if arch == "svgrender" => (vec!["svg_fit", "svg", "svg_generate"], vec!["image.svg_fit", "image.svg_generate"]),
        "image" if arch == "birefnet" || arch == "isnet" || arch == "rmbg3" => (vec!["remove_background", "mask", "rgba"], vec!["image.remove_background"]),
        // a model that takes a picture apart into RGBA layers (image.layers): it does not draw from a prompt
        "image" if arch == "qwen-image-layered" => (vec!["layers", "rgba"], vec!["image.layers"]),
        // a depth estimator: video.control's depth control video
        "image" if arch == "depth-anything-v2" => (vec!["depth"], vec!["video.control"]),
        // text to image alone: no edits, references or starting picture (MOSS merges LoRAs at load; a turbo entry's
        // is a few-step distillation)
        "image" if arch == "ming-image" => (vec!["generate"], vec!["image.generate"]),
        // Z-Image-Turbo draws from text alone (the engine refuses pictures; its load drops LoRAs)
        "image" if arch == "z-image" => (vec!["generate", "few_step"], vec!["image.generate"]),
        // Jeveration: text to a 512 x 512 picture in one forward pass (no edits, LoRAs or guidance)
        "image" if arch == "jeveration" => (vec!["generate", "few_step"], vec!["image.generate"]),
        // Cosmos3-Edge's picture mode: text to image alone (one latent frame of the video model)
        "image" if arch == "cosmos3-image" => (vec!["generate"], vec!["image.generate"]),
        "image" if arch == "moss-image" => {
            let mut c = vec!["generate", "loras"];
            if m["files"]["turbo-lora"].is_string() {
                c.push("few_step");
            }
            (c, vec!["image.generate"])
        }
        "image" => {
            // P-H3-Image's load drops per-request LoRAs: it does not list them
            let mut c = if arch == "p-h3-image" { vec!["generate", "edit", "compose", "img2img"] } else { vec!["generate", "edit", "compose", "img2img", "loras"] };
            if m["env"]["NS_QI_SIGMAS"].is_string() || m["files"]["turbo-lora"].is_string() {
                c.push("few_step");
            }
            // transparent pictures (background "transparent"): Qwen-Image 2.1's VAE decodes an alpha channel (2512's
            // does not)
            if arch == "qwen-image-2.1" {
                c.push("rgba");
            }
            // its text encoder reads pictures: image.describe's describer "native" (describe.rs NATIVES)
            if super::describe::native_of(m).is_some() {
                c.push("describe_native");
                return (c, vec!["image.generate", "image.edit", "image.describe"]);
            }
            (c, vec!["image.generate", "image.edit"])
        }
        "audio" if arch == "whisper" => (vec!["transcribe", "speech_to_text", "word_timestamps", "language_detection", "translate_to_english"], vec!["audio.transcribe"]),
        // a recording's voice and background (Inworld's Voice Isolator): nothing spoken; the causal one renders it as its
        // live stream would (nextsycl's capabilities)
        "audio" if arch == "voiceisolator" => {
            let mut c = vec!["isolate", "voice_isolation", "background", "48khz"];
            if m["id"].as_str().is_some_and(|id| id.contains("realtime")) {
                c.extend(["causal", "lookahead"]);
            }
            (c, vec!["audio.isolate"])
        }
        // a live conversation only (Haru-4B): /v1/realtime, nothing read aloud - no audio.speak; `lockstep` a frame in, a
        // frame out (after nextsycl's life.rs)
        "audio" if speech("realtime") && m["speech"].as_array().is_some_and(|a| a.iter().all(|x| x == "realtime" || x == "lockstep")) => {
            let mut c = vec!["realtime"];
            if speech("lockstep") {
                c.push("lockstep");
            }
            (c, vec![])
        }
        "audio" if m["speech"].is_array() => {
            let mut c = vec!["speech"];
            // a live conversation as well (a speech model that also converses): /v1/realtime
            if speech("realtime") {
                c.push("realtime");
            }
            if speech("voices") {
                c.push("builtin_voices");
            }
            if speech("clone") {
                c.extend(["clone", "saved_voices", "continue_from"]);
            }
            if speech("design") {
                c.push("voice_design");
            }
            // a cloned voice steered by an instruction (a recording and instructions together)
            if speech("direction") {
                c.push("voice_direction");
            }
            // several speakers, a recording each (a script of "Speaker N:" lines: VibeVoice)
            if speech("speakers") {
                c.push("multi_speaker");
            }
            // vocal events inline in the text ("(laugh)", "[笑]")
            if speech("events") {
                c.push("vocal_events");
            }
            let mut methods = vec!["audio.speak"];
            // its words changed in a recording, the rest kept (speech editing: ZONOS3-Mini)
            if speech("edit") {
                c.push("speech_edit");
                methods.push("audio.edit");
            }
            if speech("design") {
                methods.push("audio.voices.design");
            }
            (c, methods)
        }
        // sound effects from a description (MOSS-SoundEffect): audio.generate without lyrics, no music (nextsycl's names)
        "audio" if arch == "mosssfx" => (vec!["sound_effects", "48khz"], vec!["audio.generate"]),
        "audio" => (vec!["song", "lyrics", "instrumental"], vec!["audio.generate"]),
        "model3d" => {
            // what its card says it does (`does`): generate (meshes from pictures), texture, views (several), rig, animate
            let does = |c: &str| m["does"].as_array().is_some_and(|a| a.iter().any(|x| x == c));
            let mut c = Vec::new();
            let mut methods = Vec::new();
            if does("generate") {
                c.extend(["mesh", "image_to_3d", "glb"]);
                if does("texture") {
                    c.push("texture");
                }
                if does("views") {
                    c.push("multi_view");
                }
                methods.push("model3d.generate");
            } else if does("texture") {
                // a paint-only model: model3d.generate with a mesh (or file) paints it
                c.push("texture");
                methods.push("model3d.generate");
            }
            if does("rig") {
                c.extend(["rig", "skeleton", "skin_weights"]);
            }
            if does("animate") {
                c.extend(["animate", "text_to_motion"]);
            }
            if does("skeletal") {
                // it animates a rigged mesh's skeleton (UniMate): the mesh it is given must carry a skin
                c.extend(["skeletal_animation", "needs_rig"]);
            }
            if does("rig") || does("animate") {
                methods.push("model3d.rig");
            }
            (c, methods)
        }
        "video" => {
            let mut c = vec!["text_to_video", "image_to_video", "sound", "chain", "first_last_frame", "voice_reference"];
            if s(m, "id").contains("ref2va") {
                c.extend(["reference_images", "reference_videos"]);
            } else {
                c.extend(["controlnet", "inpaint"]);
            }
            (c, vec!["video.generate"])
        }
        _ => (Vec::new(), Vec::new()),
    }
}

pub(crate) fn s(m: &Value, k: &str) -> String {
    m.get(k).and_then(Value::as_str).unwrap_or("").to_string()
}

/// A job's `title`: free text for people (trimmed, 120 characters), never matched on; null when absent or blank
pub(crate) fn clean_title(m: &Value) -> Value {
    let t: String = m.get("title").and_then(Value::as_str).unwrap_or("").trim().chars().take(120).collect();
    let t = t.trim();
    if t.is_empty() { Value::Null } else { json!(t) }
}

impl Home {
    /// A GPU run holding the lock (crate::gpulock, NS_GPU_LOCK): its sentence and the cards it takes
    fn gpu_run(&self) -> Option<(String, crate::gpulock::Taken)> {
        let f = crate::gpulock::path(self.o.cfg.get("NS_GPU_LOCK"))?;
        crate::gpulock::taken(&f).map(|t| (crate::gpulock::message(&f, &t), t))
    }

    /// A GPU run holding any card (crate::gpulock): the sentence (the video queue pauses for it)
    pub(crate) fn cards_taken(&self) -> Option<String> {
        self.gpu_run().map(|(m, _)| m)
    }

    /// A GPU run holding every card: the sentence - nothing loads on this box (system.busy's `cards_taken`)
    pub(crate) fn box_taken(&self) -> Option<String> {
        let all: Vec<usize> = (0..self.ncards().max(1)).collect();
        self.gpu_run().filter(|(_, t)| t.among(&all).len() == all.len()).map(|(m, _)| m)
    }

    /// The cards a GPU run holds (system.busy's `cards_taken_gpus`; every card when it named none)
    pub(crate) fn taken_gpus(&self) -> Vec<usize> {
        self.gpu_run().map(|(_, t)| t.among(&(0..self.ncards().max(1)).collect::<Vec<_>>())).unwrap_or_default()
    }

    /// A GPU run holding card `g`: the sentence
    pub(crate) fn card_taken(&self, g: usize) -> Option<String> {
        self.gpu_run().filter(|(_, t)| t.takes(g)).map(|(m, _)| m)
    }

    pub(crate) fn ncards(&self) -> usize {
        self.cards.lock().unwrap().as_array().map_or(0, Vec::len).max(1)
    }

    /// An entry's cards: its `gpus` ("all", "1", "0,1"), those this machine has (`on_hand`)
    pub(crate) fn gpus_of(&self, m: &Value) -> Vec<usize> {
        let g = s(m, "gpus");
        if g.is_empty() || g == "all" {
            if registry::kind_of(m) == "llm" && g.is_empty() { return vec![0] }
            return (0..self.ncards()).collect();
        }
        let v: Vec<usize> = g.split([',', ' ']).filter_map(|x| x.trim().parse().ok()).collect();
        let there = self.cards.lock().unwrap().as_array().map_or(0, Vec::len);
        if v.is_empty() { vec![0] } else { on_hand(&v, there) }
    }

    fn port_of(&self, kind: &str) -> u16 {
        match kind {
            "image" => self.o.ports.image,
            "audio" => self.o.ports.audio,
            "model3d" => self.o.ports.model3d,
            "video" => self.o.ports.video,
            _ => self.o.ports.switch,
        }
    }

    pub(crate) fn target(&self, kind: &str) -> Target {
        Target::Tcp(format!("127.0.0.1:{}", self.port_of(kind)))
    }

    /// Where a chat request goes: the switcher when one runs (it loads the model the request names), else the chat
    /// server, `model` (or the one loaded, or the first enabled) loaded first
    pub(crate) fn chat_target(&self, model: Option<&str>) -> Result<Target, (u16, String)> {
        // a card's chat model not downloaded: refused (409 model_not_downloaded), or with NS_AUTO_PULL fetched first
        if let Some(id) = model {
            self.need_downloaded(id, None, true)?;
            // a resident chat model (small and quick: SmolLM2 for a song's title as you type) has its own server
            // beside the chat model, never swapped for it
            if let Some(i) = self.resident_index(id) {
                return self.resident_target(id, i);
            }
        }
        if listening(self.o.ports.switch) {
            // the switcher loads the model named: the room for it first, as any load
            // (no model named: the one the switcher would load - the one loaded, else the first enabled)
            let all = self.models();
            let id = model.map(str::to_string).or_else(|| self.chat_loaded(&all))
                .or_else(|| all.iter().find(|m| registry::kind_of(m) == "llm" && m["enabled"] != false && m["resident"] != true).map(|m| s(m, "id")));
            if let Some(id) = id {
                self.chat_room(&id)?;
            }
            return Ok(self.target("llm"));
        }
        let all = self.models();
        let chat = |m: &&Value| registry::kind_of(m) == "llm" && m["enabled"] != false && m["resident"] != true;
        let id = model.filter(|id| all.iter().filter(chat).any(|m| m["id"] == *id)).map(str::to_string)
            .or_else(|| self.chat_loaded(&all))
            .or_else(|| all.iter().find(chat).map(|m| s(m, "id")))
            .ok_or((409, "no chat model is enabled (system.enable)".to_string()))?;
        self.load(&id)?;
        Ok(Target::Tcp(format!("127.0.0.1:{}", self.o.ports.llm)))
    }

    /// Which resident chat model `id` is (its place among the enabled ones: its server's port and name); None when it
    /// is not one
    fn resident_index(&self, id: &str) -> Option<usize> {
        self.models().iter().filter(|m| registry::kind_of(m) == "llm" && m["resident"] == true && m["enabled"] != false)
            .position(|m| m["id"] == id)
    }

    /// A resident chat model's server (`llm start ID --instance rN` on the chat port + 10 + N): up already and serving
    /// it, else started now (a second or two for a small model) and kept - never unloaded for idleness, never the
    /// switch's
    fn resident_target(&self, id: &str, i: usize) -> Result<Target, (u16, String)> {
        let port = self.o.ports.llm + 10 + i as u16;
        let t = Target::Tcp(format!("127.0.0.1:{port}"));
        let serving = |t: &Target| call_for(t, "GET", "/v1/models", None, 5).ok()
            .is_some_and(|v| v["data"].as_array().is_some_and(|a| a.iter().any(|m| m["id"] == id)));
        if serving(&t) {
            return Ok(t);
        }
        let _g = self.resident_lock.lock().unwrap_or_else(|p| p.into_inner());
        if serving(&t) {
            return Ok(t);
        }
        let inst = format!("r{i}");
        if listening(port) {
            // another model's (the list of resident models changed): stopped first
            let _ = self.exec(format!("llm stop --instance {inst}"), &["llm".into(), "stop".into(), "--instance".into(), inst.clone()]);
        }
        self.exec(format!("llm start {id} (resident)"),
                  &["llm".into(), "start".into(), id.into(), "--port".into(), port.to_string(), "--instance".into(), inst, "--prompt-cache-mib".into(), "64".into()])
            .map_err(|e| (503, format!("{id}: its server did not start: {e}")))?;
        if serving(&t) { Ok(t) } else { Err((503, format!("{id}: its server started but does not answer on port {port}"))) }
    }

    /// The chat server for `id` started by this page (no studio to ask): the one running stopped first
    fn chat_start(&self, id: &str) -> Result<(), (u16, String)> {
        let _g = self.kind_lock["llm"].lock().unwrap();
        if self.chat_loaded(&self.models()).as_deref() == Some(id) {
            return Ok(());
        }
        if listening(self.o.ports.llm) {
            self.exec("llm stop (another model)".into(), &["llm".into(), "stop".into()]).map_err(|e| (500, e))?;
        }
        let port = self.o.ports.llm.to_string();
        self.exec(format!("llm start {id}"), &["llm".into(), "start".into(), id.into(), "--port".into(), port]).map_err(|e| (500, e))?;
        Ok(())
    }

    /// The memory a model takes on each of its cards, MiB (`vouch`): as seen while it ran, else its entry's `vram_gib`,
    /// else from its files' sizes - never more than its card holds beside the spare, each card's own total as the box
    /// reports it (`totals`: `totals_of` the named cards)
    fn vouched_mb(&self, m: &Value, totals: &[(usize, u64)]) -> (BTreeMap<usize, u64>, bool) {
        let seen = self.seen.lock().unwrap().get(&s(m, "id")).cloned();
        let files = if m["vram_gib"].as_f64().is_some_and(|g| g > 0.0) && seen.is_none() { 0 } else { files_mb(m) };
        vouch(m, &self.gpus_of(m), seen.as_ref(), files, &|g| card_total(totals, g))
    }

    /// Of what a model is vouched for on each card, MiB: the part that is not its weights - the working memory it
    /// needs to run without running out (KV for its context, arenas, an image's or a song's activations). Its entry's
    /// or its model card's `headroom_gib` (as measured: steady vs peak), else what is vouched less its files' share of
    /// the card (an llm's files split over its cards; an image, audio or video model's whole on each). None known (0):
    /// files at least what is vouched - weights partly off the card (host-mirrored or streamed experts).
    /// Whether it was given (else derived from the files) comes with it.
    fn headroom_mb(m: &Value, cards: &[Value], vouch: &BTreeMap<usize, u64>) -> (BTreeMap<usize, u64>, bool) {
        let card = cards.iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|id| !id.is_empty() && c["id"] == id.as_str()));
        let given = m["headroom_gib"].as_f64().or_else(|| card.and_then(|c| c["headroom_gib"].as_f64())).filter(|g| *g >= 0.0);
        if let Some(g) = given {
            return (vouch.iter().map(|(i, mb)| (*i, ((g * 1024.0) as u64).min(*mb))).collect(), true);
        }
        let paths: std::collections::BTreeSet<_> = registry::paths(m).into_iter().filter(|p| p.is_file()).collect();
        let files: u64 = paths.iter().filter_map(|p| std::fs::metadata(p).ok()).map(|x| x.len() >> 20).sum();
        let weights = match registry::kind_of(m) {
            "llm" => files / vouch.len().max(1) as u64,
            _ => files,
        };
        (vouch.iter().map(|(i, mb)| (*i, if files > 0 { mb.saturating_sub(weights) } else { 0 })).collect(), false)
    }

    /// What the studio says of the chat card: (selected mode, the mode starting)
    fn chat_mode(&self) -> (Option<String>, Option<String>) {
        let v = call_for(&self.target("video"), "POST", "/rpc/llm.mode", Some(&json!({})), 4).ok().map(|v| v.get("result").cloned().unwrap_or(v));
        let g = |k: &str| v.as_ref().and_then(|v| v[k].as_str()).map(str::to_string);
        (g("mode"), g("starting"))
    }

    /// Whether the studio runs the chat card and `id` is one of its modes (its llm modes file names it): then it
    /// switches models (it knows when a render holds the card); else this page starts the chat server itself
    fn studio_chat(&self, id: &str) -> bool {
        listening(self.o.ports.video)
            && call_for(&self.target("video"), "POST", "/rpc/llm.mode", Some(&json!({})), 4).ok()
                .map(|v| v.get("result").cloned().unwrap_or(v))
                .is_some_and(|v| v["choices"].as_object().is_some_and(|c| c.contains_key(id)))
    }

    /// The registered chat model the chat server answers as now
    pub(crate) fn chat_loaded(&self, all: &[Value]) -> Option<String> {
        let v = call_for(&Target::Tcp(format!("127.0.0.1:{}", self.o.ports.llm)), "GET", "/v1/models", None, 3).ok()?;
        let m = v["data"].get(0)?;
        if m["status"]["value"].as_str().unwrap_or("loaded") != "loaded" {
            return None;
        }
        let cur = m["id"].as_str()?;
        all.iter().filter(|x| registry::kind_of(x) == "llm" && cur.ends_with(&s(x, "id"))).max_by_key(|x| s(x, "id").len()).map(|x| s(x, "id"))
    }

    /// The kind's servers' ports, the first's first (image, audio and model3d have a second when its port is set)
    pub(crate) fn slots(&self, kind: &str) -> Vec<u16> {
        let p = &self.o.ports;
        match kind {
            "image" => [p.image, p.image2].into_iter().filter(|x| *x != 0).collect(),
            "audio" => [p.audio, p.audio2].into_iter().filter(|x| *x != 0).collect(),
            "model3d" => [p.model3d, p.model3d2].into_iter().filter(|x| *x != 0).collect(),
            _ => vec![self.port_of(kind)],
        }
    }

    /// Each of the kind's servers: what it holds (the ones that answer), and whether it has work - its own or requests
    /// sent on from here
    /// Model `id`'s server of `kind`: whether one has it (loading or not), and whether one answers with it loaded
    pub(crate) fn served(&self, kind: &str, id: &str) -> (bool, bool) {
        let sv = self.servers(kind);
        let mine = sv.iter().filter(|x| x.model.as_deref() == Some(id));
        mine.clone().next().map_or((false, false), |_| (true, mine.clone().any(|x| !x.loading)))
    }

    fn servers(&self, kind: &str) -> Vec<Slot> {
        self.slots(kind).into_iter().enumerate().map(|(slot, port)| {
            let sent = self.inflight.lock().unwrap().get(&port).copied().unwrap_or(0);
            // a server with a request from here is working on it and may not answer until it is done: an image
            // server mid-picture held system.state and system.busy for 6 s a server, past the platform's 8 s, and
            // the box went "offline" for the start of every picture (2026-10-22) - what it said last, busy
            let last = (sent > 0).then(|| self.answers.lock().unwrap().get(&port).cloned()).flatten();
            let st = last.map(|(m, l, _)| (m, l, true)).or_else(|| self.server_at(port));
            let gpu = st.is_some().then(|| self.started_on.lock().unwrap().get(&port).copied()).flatten();
            Slot { slot, port, model: st.as_ref().map(|x| x.0.clone()), loading: st.as_ref().is_some_and(|x| x.1),
                   busy: st.as_ref().is_some_and(|x| x.2) || sent > 0, gpu }
        }).collect()
    }

    /// Every place work runs, and on which card: the image and audio servers (two each when the second port is set),
    /// the video daemon's GPUs, the chat server's cards
    pub(crate) fn work_slots(&self, all: &[Value], cards: &Value) -> Vec<Value> {
        let mut v = Vec::new();
        for kind in ["image", "audio", "model3d"] {
            if !all.iter().any(|m| registry::kind_of(m) == kind && m["enabled"] != false) {
                continue;
            }
            for x in self.servers(kind) {
                let mut row = json!({"kind": kind, "slot": x.slot, "port": x.port, "gpu": card_of_port(cards, x.port).or(x.gpu),
                                     "model": x.model, "loading": x.loading, "busy": x.busy && !x.loading, "up": x.model.is_some()});
                let age = self.ages.get(&ages::port_key(x.port)).filter(|a| !x.loading && x.model.as_deref() == Some(a.model.as_str()));
                extend(&mut row, age.map_or_else(ages::unknown, |a| a.view(now(), x.busy && !x.loading)));
                v.push(row);
            }
        }
        if all.iter().any(|m| registry::kind_of(m) == "video" && m["enabled"] != false) {
            if let Ok(st) = call_for(&self.target("video"), "GET", "/internal_api/engine/status", None, 4) {
                for g in st["gpus"].as_array().into_iter().flatten() {
                    let mut row = json!({"kind": "video", "slot": g["gpu"], "gpu": g["gpu"], "model": g["denoiser"],
                                         "loading": false, "busy": !g["running"].is_null(), "up": g["engine"].as_str().is_some_and(|e| e != "unloaded")});
                    let age = g["gpu"].as_u64().and_then(|n| self.ages.get(&ages::video_key(n as usize))).filter(|a| row["up"] == true && g["denoiser"] == a.model.as_str());
                    extend(&mut row, age.map_or_else(ages::unknown, |a| a.view(now(), !g["running"].is_null())));
                    v.push(row);
                }
            }
        }
        if let Some(id) = all.iter().any(|m| registry::kind_of(m) == "llm").then(|| self.chat_loaded(all)).flatten() {
            let gpus = all.iter().find(|m| m["id"] == id.as_str()).map(|m| self.gpus_of(m)).unwrap_or_default();
            let mut row = json!({"kind": "llm", "slot": 0, "gpu": gpus.first(), "gpus": gpus, "model": id, "loading": false, "busy": false, "up": true});
            let age = self.ages.get(ages::CHAT).filter(|a| a.model == id);
            extend(&mut row, age.map_or_else(ages::unknown, |a| a.view(now(), false)));
            v.push(row);
        }
        v
    }

    /// The models the kind's servers hold
    pub(crate) fn loaded_of(&self, kind: &str) -> Vec<String> {
        self.slots(kind).into_iter().filter_map(|p| self.server_at(p).map(|x| x.0)).collect()
    }

    /// Where to fetch a file the kind's servers made (they share the output directory): a server that answers
    pub(crate) fn file_target(&self, kind: &str) -> Target {
        let p = self.slots(kind).into_iter().find(|p| listening(*p)).unwrap_or(self.port_of(kind));
        Target::Tcp(format!("127.0.0.1:{p}"))
    }

    /// The image or audio server on `port`: its model, whether it is loading, whether it is busy - when one answers
    fn server_at(&self, port: u16) -> Option<(String, bool, bool)> {
        let t = Target::Tcp(format!("127.0.0.1:{port}"));
        let info = call_for(&t, "GET", "/internal_api/info", None, 3).ok()?;
        let p = call_for(&t, "GET", "/internal_api/progress", None, 3).unwrap_or(json!({}));
        let st = (s(&info, "model"), info["loading"] == true, p["busy"] == true || p["waiting"].as_u64().unwrap_or(0) > 0);
        self.answers.lock().unwrap().insert(port, st.clone());
        Some(st)
    }

    /// The video daemon's engines (their model ids) and the ones loaded on a GPU, when it runs
    fn video_daemon(&self) -> Option<VideoDaemon> {
        let v = call_for(&self.target("video"), "GET", "/internal_api/engine/status", None, 4).ok()?;
        let names = v["engines"].as_array()?.iter().filter_map(|e| e["name"].as_str().map(str::to_string)).collect();
        // a slot's engine is "unloaded" or holds a denoiser (by its model id)
        let loaded = v["gpus"].as_array().into_iter().flatten()
            .filter(|g| g["engine"].as_str().is_some_and(|e| e != "unloaded"))
            .filter_map(|g| Some(VideoWorker { engine: g["denoiser"].as_str()?.to_string(), gpu: g["gpu"].as_u64()? as usize,
                                               idle_s: g["idle_seconds"].as_f64(), running: !g["running"].is_null(), unload_in: g["unload_in_seconds"].as_u64() }))
            .collect();
        Some((names, loaded))
    }

    /// Every registered model (LoRAs aside): kind, enabled, cards, state, memory vouched for
    pub(crate) fn model_states(&self, all: &[Value], cards: &Value) -> Vec<Value> {
        let totals = totals_of(cards);
        let loading = self.loading.lock().unwrap().clone();
        let need = |k: &str| all.iter().any(|m| registry::kind_of(m) == k);
        let chat = if need("llm") { (self.chat_loaded(all), self.chat_mode()) } else { (None, (None, None)) };
        let image = if need("image") { self.servers("image") } else { Vec::new() };
        let audio = if need("audio") { self.servers("audio") } else { Vec::new() };
        let m3d = if need("model3d") { self.servers("model3d") } else { Vec::new() };
        let slots_of = |k: &str| -> &Vec<Slot> { match k { "image" => &image, "audio" => &audio, _ => &m3d } };
        let video = if need("video") { self.video_daemon() } else { None };
        let t = now();
        // each loaded copy's clocks (ages.rs): the servers by port, the chat server, the video workers by card
        let mut copies: BTreeMap<String, (Vec<Value>, Option<u64>)> = BTreeMap::new();
        let kept = self.kept_ids(all);
        for slots in [&image, &audio, &m3d] {
            for x in slots.iter() {
                let key = ages::port_key(x.port);
                let Some(model) = x.model.as_deref().filter(|m| !m.is_empty()) else {
                    self.ages.gone(&key);
                    continue;
                };
                if x.loading {
                    continue;
                }
                let age = self.ages.seen(&key, model, t, || None);
                let mut v = age.view(t, x.busy);
                let unload = ages::unload_in(&age, t, self.o.idle_minutes, kept.contains(model), x.busy);
                v["gpu"] = json!(card_of_port(cards, x.port).or(x.gpu));
                v["port"] = json!(x.port);
                v["busy"] = json!(x.busy);
                v["unload_in_s"] = json!(unload);
                let e = copies.entry(model.to_string()).or_default();
                e.0.push(v);
                e.1 = match (e.1, unload) { (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
            }
        }
        if let Some(id) = chat.0.as_deref() {
            let (active, last) = self.chat_requests();
            let age = self.ages.seen(ages::CHAT, id, t, || self.chat_uptime().map(|u| t - u));
            self.ages.last_was(ages::CHAT, last);
            let age = self.ages.get(ages::CHAT).unwrap_or(age);
            let mut v = age.view(t, active);
            let g = all.iter().find(|m| m["id"] == id).map(|m| self.gpus_of(m)).unwrap_or_default();
            v["gpu"] = json!(g.first());
            v["gpus"] = json!(g);
            v["port"] = json!(self.o.ports.llm);
            v["busy"] = json!(active);
            // its idle unload (chat_idle_unload, every 30 s): none while pinned, held (rsvp_s), kept by a request
            // (keep_up_s) or answering
            let held = kept.contains(id) || self.chat_keep.lock().unwrap().get(id).is_some_and(|until| *until > t);
            let unload = ages::unload_in(&age, t, self.o.idle_minutes, held, active);
            v["unload_in_s"] = json!(unload);
            let e = copies.entry(id.to_string()).or_default();
            e.0.push(v);
            e.1 = match (e.1, unload) { (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
        } else if need("llm") {
            self.ages.gone(ages::CHAT);
        }
        if let Some((_, workers)) = &video {
            for g in 0..cards.as_array().map_or(0, Vec::len) {
                if !workers.iter().any(|w| w.gpu == g) {
                    self.ages.gone(&ages::video_key(g));
                }
            }
            for w in workers {
                let key = ages::video_key(w.gpu);
                self.ages.seen(&key, &w.engine, t, || None);
                self.ages.last_was(&key, if w.running { Some(t) } else { w.idle_s.map(|i| t - i) });
                let Some(age) = self.ages.get(&key) else { continue };
                let mut v = age.view(t, w.running);
                v["gpu"] = json!(w.gpu);
                v["port"] = Value::Null;
                v["busy"] = json!(w.running);
                v["unload_in_s"] = json!(w.unload_in.filter(|_| !kept.contains(&w.engine)));
                let e = copies.entry(w.engine.clone()).or_default();
                e.0.push(v);
                e.1 = match (e.1, w.unload_in) { (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
            }
        }
        // the model cards, read once: for the headroom of entries registered before cards carried it
        // and whether a chat model spans every card
        let mc = if all.iter().all(|m| m.get("headroom_gib").is_some() && m.get("license").is_some()) && !need("llm") { Vec::new() } else { self.o.cfg.cards() };
        all.iter().filter(|m| registry::kind_of(m) != "lora").map(|m| {
            let (id, kind) = (s(m, "id"), registry::kind_of(m).to_string());
            let enabled = m["enabled"] != false;
            let gpus = self.gpus_of(m);
            let (mut vouch, measured) = self.vouched_mb(m, &totals);
            // an image or audio model allowed several cards counts on the ones its copies are on, else the first it tries
            if one_card(m) && vouch.len() > 1 {
                let on: Vec<usize> = held_on(cards, &id).into_iter().filter(|g| vouch.contains_key(g)).collect();
                let on = if on.is_empty() { vec![gpus[0]] } else { on };
                vouch.retain(|g, _| on.contains(g));
            }
            let (headroom, headroom_given) = Self::headroom_mb(m, &mc, &vouch);
            let mut state = match kind.as_str() {
                "llm" if chat.0.as_deref() == Some(id.as_str()) => "loaded",
                "llm" if chat.1 .1.as_deref() == Some(id.as_str()) => "loading",
                "image" | "audio" | "model3d" => {
                    let mine: Vec<&Slot> = slots_of(&kind).iter().filter(|x| x.model.as_deref() == Some(id.as_str())).collect();
                    if mine.iter().any(|x| x.busy && !x.loading) {
                        "busy"
                    } else if mine.iter().any(|x| !x.loading) {
                        "loaded"
                    } else if !mine.is_empty() {
                        "loading"
                    } else {
                        "unloaded"
                    }
                }
                "video" => match &video {
                    Some((_, loaded)) if loaded.iter().any(|w| w.engine == id) => "loaded",
                    Some((names, _)) if names.contains(&id) => "ready",
                    _ => "unloaded",
                },
                _ => "unloaded",
            };
            if loading.contains_key(&id) && state == "unloaded" {
                state = "loading";
            }
            if !enabled && state == "unloaded" {
                state = "disabled";
            }
            let (caps, methods) = capabilities(m);
            // its licence: the entry's own, else its card's (an entry registered before cards carried it)
            let card = mc.iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|i| !i.is_empty() && c["id"] == i.as_str()));
            let licence = registry::licence(if m.get("license").is_some() { m } else { card.unwrap_or(m) });
            let mut row = json!({"stats_runs": self.stats.count(&id), "speed": self.stats.speed(&id, &kind), "id": id, "kind": kind, "title": m["title"], "summary": m.get("summary").or_else(|| card.and_then(|c| c.get("summary"))).cloned().unwrap_or(Value::Null), "arch": m["arch"], "enabled": enabled, "pinned": enabled && registry::pinned(m), "held_s": self.held_s(&id).round(), "gpus": gpus, "state": state,
                   "spans": spans_all(m, &mc),
                   // an audio model's longest request (its entry's, else its card's max_seconds), as nextsycl answers it
                   "max_seconds": if kind == "audio" { m.get("max_seconds").or_else(|| card.and_then(|c| c.get("max_seconds"))).cloned().unwrap_or(Value::Null) } else { Value::Null },
                   "capabilities": caps, "methods": methods,
                   "lockstep": m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == "lockstep")),
                   "vouch_mb": vouch.iter().map(|(g, mb)| (g.to_string(), json!(mb))).collect::<serde_json::Map<String, Value>>(),
                   "measured": measured,
                   "headroom_mb": headroom.iter().map(|(g, mb)| (g.to_string(), json!(mb))).collect::<serde_json::Map<String, Value>>(),
                   "headroom_given": headroom_given,
                   "page": match kind.as_str() { "image" | "audio" | "model3d" => json!(slots_of(&kind).iter()
                                                      .find(|x| x.model.as_deref() == Some(id.as_str())).map_or(self.port_of(&kind), |x| x.port)),
                                                  "video" => json!(self.o.ports.video), _ => json!(self.o.ports.chat_ui) }});
            row.as_object_mut().unwrap().extend(licence);
            // its family and the day its original model was published (its entry's, else its card's), its functionality
            // tags: the page's sort and filter (its measured speed, `speed`, is statistics.db's)
            for k in ["family", "released", "trained_resolution"] {
                row[k] = m.get(k).filter(|v| !v.is_null()).or_else(|| card.and_then(|c| c.get(k))).cloned().unwrap_or(Value::Null);
            }
            row["tags"] = json!(super::tags::tags(m, card));
            // what its text may carry inline (model-cards/annotations.yml): the platform's legend where text is written
            // an image model's request rules (model-cards/image/*.yml `controls`, schema 1): what the platform's image
            // control offers and its request builder refuses beyond (docs/models.md "Image controls")
            for k in ["annotations", "annotations_note", "controls"] {
                if let Some(v) = m.get(k).or_else(|| card.and_then(|c| c.get(k))) {
                    row[k] = v.clone();
                }
            }
            // its concurrency profile (the card's; "unmeasured" until a bench says otherwise) and the copies running now
            let prof = if m.get("concurrency").is_some() || m.get("coexistence").is_some() { Profile::of_entry(m) }
                       else { card.map_or_else(Profile::default, Profile::of_entry) };
            let (pc, px) = prof.to_json();
            let copies_now = match kind.as_str() {
                "image" | "audio" | "model3d" => slots_of(&kind).iter().filter(|x| x.model.as_deref() == Some(id.as_str())).count(),
                _ => usize::from(matches!(state, "loaded" | "busy")),
            };
            row["recommended_copies"] = pc["recommended_copies"].clone();
            row["max_copies_per_card"] = pc["max_copies_per_card"].clone();
            row["copies_now"] = json!(copies_now);
            row["concurrency"] = pc;
            row["coexistence"] = px;
            // since it loaded and since its last request, a copy each (instances) and the model's (ages.rs)
            let (inst, unload) = copies.remove(&id).unwrap_or_default();
            let unload = if kept.contains(&id) { None } else { unload };
            row.as_object_mut().unwrap().extend(ages::model_view(&inst, unload).as_object().cloned().unwrap_or_default());
            row
        }).collect()
    }

    /// Each card's vouched memory: the enabled models on it (chat models count once - the largest, or the loaded one:
    /// one runs at a time), and whether that passes the card
    pub(crate) fn vouch(&self, cards: &mut Value, models: &[Value]) {
        Self::vouch_cards(cards, models)
    }

    /// `vouch`, without the box: what the cards and the models say, nothing else
    fn vouch_cards(cards: &mut Value, models: &[Value]) {
        for c in cards.as_array_mut().into_iter().flatten() {
            let gi = c["index"].as_u64().unwrap_or(0).to_string();
            let total = c["vram_total_mb"].as_u64().unwrap_or(0);
            let on: Vec<&Value> = models.iter().filter(|m| m["enabled"] == true && m["vouch_mb"].get(&gi).is_some()).collect();
            let mb = |m: &Value| m["vouch_mb"][&gi].as_u64().unwrap_or(0);
            let hr = |m: &Value| m["headroom_mb"][&gi].as_u64().unwrap_or(0);
            // chat models and video engines count once a card: one of each runs there at a time (the loaded one, else
            // the largest)
            let mut list: Vec<Value> = on.iter().filter(|m| !matches!(m["kind"].as_str(), Some("llm" | "video")))
                .map(|m| json!({"model": m["id"], "kind": m["kind"], "mb": mb(m), "headroom_mb": hr(m), "headroom_given": m["headroom_given"],
                                "measured": m["measured"], "state": m["state"], "counted": true})).collect();
            for kind in ["llm", "video"] {
                let group: Vec<&&Value> = on.iter().filter(|m| m["kind"] == kind).collect();
                if let Some(c) = group.iter().find(|m| m["state"] == "loaded").or_else(|| group.iter().max_by_key(|m| mb(m))) {
                    list.push(json!({"model": c["id"], "kind": kind, "mb": mb(c), "headroom_mb": hr(c), "headroom_given": c["headroom_given"],
                                     "measured": c["measured"], "state": c["state"], "of": group.len(), "counted": true}));
                    // the others of the group are on the card too: listed, not counted (a card showed one video engine
                    // and the tie between two was broken arbitrarily, so each card hid a different one)
                    for o in group.iter().filter(|o| o["id"] != c["id"]) {
                        list.push(json!({"model": o["id"], "kind": kind, "mb": mb(o), "headroom_mb": hr(o), "headroom_given": o["headroom_given"],
                                         "measured": o["measured"], "state": o["state"], "of": group.len(), "counted": false}));
                    }
                }
            }
            // the clocks of the model's copy on this card (a chat model spread over the cards: its one copy)
            for v in list.iter_mut() {
                let m = models.iter().find(|m| m["id"] == v["model"]);
                let inst = m.and_then(|m| m["instances"].as_array()).and_then(|a| {
                    a.iter().find(|i| i["gpu"].as_u64().map(|g| g.to_string()) == Some(gi.clone()))
                        .or_else(|| a.iter().find(|i| i["gpus"].as_array().is_some_and(|g| g.iter().any(|x| x.as_u64().map(|g| g.to_string()) == Some(gi.clone())))))
                });
                for k in ["loaded_at", "last_request_at", "loaded_s_ago", "idle_s"] {
                    v[k] = inst.map_or(Value::Null, |i| i[k].clone());
                }
            }
            let counted = |v: &&Value| v["counted"] == true;
            let sum: u64 = list.iter().filter(counted).map(|v| v["mb"].as_u64().unwrap_or(0)).sum();
            c["vouched"] = json!(list);
            c["vouched_mb"] = json!(sum);
            // of it, the models' headroom (their working memory beyond the weights)
            c["vouched_headroom_mb"] = json!(list.iter().filter(counted).map(|v| v["headroom_mb"].as_u64().unwrap_or(0)).sum::<u64>());
            c["overbooked"] = json!(sum > total);
        }
    }

    pub(crate) fn entry(&self, id: &str) -> Result<Value, (u16, String)> {
        let m = registry::find(&self.o.cfg, id).map_err(|e| (500, e))?.ok_or_else(|| (404, format!("no model {id} (nextcuda models list)")))?;
        if registry::kind_of(&m) == "lora" {
            return Err((400, format!("{id} is a LoRA: it is enabled with the model that uses it")));
        }
        Ok(m)
    }

    /// Enable `id` on cards `gpus` (a list; none: as it was)
    pub(crate) fn enable(self: &Arc<Self>, id: &str, gpus: Option<&Value>) -> Result<String, (u16, String)> {
        let m = self.entry(id)?;
        if let Some(why) = self.moving_why(id) {
            return Err((409, why));
        }
        let n = self.ncards();
        let gpus: Option<Vec<usize>> = gpus.and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|g| g as usize).collect());
        if let Some(g) = &gpus {
            if g.is_empty() || g.iter().any(|x| *x >= n) {
                return Err((400, format!("gpus {g:?}: one or more of 0..{}", n - 1)));
            }
        }
        registry::update(&self.o.cfg, id, |e| {
            e["enabled"] = json!(true);
            if let Some(g) = &gpus {
                e["gpus"] = json!(g.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
            }
        }).map_err(|e| (500, e))?;
        if registry::kind_of(&m) == "video" {
            let me = self.clone();
            std::thread::spawn(move || {
                if let Err(e) = me.video_apply(false) {
                    let (rid, log) = me.new_run("video: apply the enabled models".into());
                    let _ = std::fs::write(log, e);
                    me.finish(rid, 1);
                }
            });
        }
        Ok(s(&m, "title"))
    }

    /// The cards an enabled (or disabled) model may use, changed in place - more than fit is allowed (the card is
    /// shown overbooked: the first model to load holds it). A loaded model whose card is taken away unloads (after
    /// the requests it is answering): its next request loads it on the new cards.
    pub(crate) fn set_gpus(self: &Arc<Self>, id: &str, gpus: Option<&Value>) -> Result<Value, (u16, String)> {
        let m = self.entry(id)?;
        let n = self.ncards();
        let g: Vec<usize> = gpus.and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|g| g as usize).collect()).unwrap_or_default();
        if g.is_empty() || g.iter().any(|x| *x >= n) {
            return Err((400, format!("gpus {g:?}: one or more of 0..{}", n - 1)));
        }
        let kind = registry::kind_of(&m).to_string();
        let mut g = g;
        g.sort();
        g.dedup();
        if g.len() < n && spans_all(&m, &self.o.cfg.cards()) {
            return Err((400, format!("{id} is spread over every card (its model card: gpus all): it does not run on fewer")));
        }
        let old = self.gpus_of(&m);
        if old == g {
            return Ok(json!({"model": id, "gpus": g, "changed": false}));
        }
        // a loaded model leaves the cards it was on (it reloads on the new ones at its next request)
        let state = self.model_states(std::slice::from_ref(&m), &json!([])).first().map(|x| s(x, "state")).unwrap_or_default();
        // (an image or audio model only when its card is the one taken away)
        let on = held_on(&self.named_cards(&self.models()), id);
        let kept = one_card(&m) && !on.is_empty() && on.iter().all(|c| g.contains(c));
        if m["enabled"] != false && matches!(state.as_str(), "loaded" | "busy" | "loading") && kind != "video" && !kept {
            self.unload(id)?;
        }
        registry::update(&self.o.cfg, id, |e| e["gpus"] = json!(g.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))).map_err(|e| (500, e))?;
        if kind == "video" && m["enabled"] != false {
            let me = self.clone();
            std::thread::spawn(move || {
                if let Err(e) = me.video_apply(false) {
                    let (rid, log) = me.new_run("video: apply the enabled models' cards".into());
                    let _ = std::fs::write(log, e);
                    me.finish(rid, 1);
                }
            });
        }
        Ok(json!({"model": id, "gpus": g, "changed": true, "was": old}))
    }

    /// Disable `id`: unloaded first (after the requests it is answering); a video model while a clip renders only
    /// with `force` (the clip stops at its next step)
    pub(crate) fn disable(self: &Arc<Self>, id: &str, force: bool) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        if registry::kind_of(&m) == "video" && !force && self.rendering() {
            return Err((409, "a clip is rendering: pause the studio's queue and wait, or force (the clip stops at its next step)".into()));
        }
        self.unload(id)?;
        registry::update(&self.o.cfg, id, |e| {
            e["enabled"] = json!(false);
            e["pinned"] = json!(false);
        }).map_err(|e| (500, e))?;
        if registry::kind_of(&m) == "video" {
            self.video_apply(force).map_err(|e| (500, e))?;
        }
        Ok(())
    }

    fn rendering(&self) -> bool {
        call_for(&self.target("video"), "POST", "/rpc/status", Some(&json!({})), 4).ok()
            .map(|v| v.get("result").cloned().unwrap_or(v)).is_some_and(|r| r["idle"] == false)
    }

    /// Pin `id`: kept in the registry beside `enabled`, then loaded now in the background (the page's pin button: it
    /// spins while the state says loading). A load that fails (no room) leaves the pin set: the keeper tries again and
    /// the failure is a run, like any load's
    pub(crate) fn pin(self: &Arc<Self>, id: &str) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        if m["enabled"] == false {
            return Err((409, format!("{id} is disabled: enable it first")));
        }
        registry::update(&self.o.cfg, id, |e| e["pinned"] = json!(true)).map_err(|e| (500, e))?;
        self.load_async(id)
    }

    /// Unpin `id`: the flag only. The model stays loaded until the idle rules take it
    pub(crate) fn unpin(&self, id: &str) -> Result<(), (u16, String)> {
        self.entry(id)?;
        registry::update(&self.o.cfg, id, |e| e["pinned"] = json!(false)).map_err(|e| (500, e))?;
        Ok(())
    }

    /// Load `id` now, in the background (`load` for tools, and the pin): it spins while the state says loading)
    pub(crate) fn load_async(self: &Arc<Self>, id: &str) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        if m["enabled"] == false {
            return Err((409, format!("{id} is disabled: enable it first")));
        }
        if let Some(why) = self.moving_why(id) {
            return Err((409, why));
        }
        if self.loading.lock().unwrap().insert(id.to_string(), now()).is_some() {
            return Ok(());
        }
        self.load_failed.lock().unwrap().remove(id);
        let (me, id) = (self.clone(), id.to_string());
        std::thread::spawn(move || {
            if let Err((_, e)) = me.load(&id) {
                let (rid, log) = me.new_run(format!("load {id}"));
                let _ = std::fs::write(log, &e);
                me.finish(rid, 1);
                me.load_failed.lock().unwrap().insert(id.clone(), (now(), e));
            }
            me.loading.lock().unwrap().remove(&id);
        });
        Ok(())
    }

    /// Load `id` and return when it answers
    pub(crate) fn load(&self, id: &str) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        if let Some(why) = self.moving_why(id) {
            return Err((409, why));
        }
        match registry::kind_of(&m) {
            "image" | "audio" | "model3d" => self.ensure(id).map(|_| ()),
            "video" => self.video_apply(false).map_err(|e| (500, e)),
            _ => {
                let all = self.models();
                if self.chat_loaded(&all).as_deref() == Some(id) {
                    return Ok(());
                }
                self.chat_room(id)?;
                if !self.studio_chat(id) {
                    return self.chat_start(id);
                }
                call_for(&self.target("video"), "POST", "/rpc/llm.mode", Some(&json!({"mode": id})), 600).map_err(|e| (502, format!("the studio's llm.mode: {e}")))?;
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_secs(900) {
                    if self.chat_loaded(&all).as_deref() == Some(id) {
                        return Ok(());
                    }
                    std::thread::sleep(Duration::from_secs(3));
                }
                Err((504, format!("{id} did not come up in 15 minutes (a render may hold the card)")))
            }
        }
    }

    /// Unload `id` if it is loaded (after the requests it is answering)
    pub(crate) fn unload(&self, id: &str) -> Result<(), (u16, String)> {
        self.unload_on(id, None)
    }

    /// End model `id`'s hold (rsvp_s or keep): true when it had one
    pub(crate) fn end_hold(&self, id: &str) -> bool {
        let had = self.held_s(id) > 0.0;
        self.holds.lock().unwrap().remove(id);
        self.save_holds();
        had
    }

    /// `unload`, or (`only`: a card and the ports of its copies) only that card's copies of an image, audio or 3D
    /// model (a video model: every engine - the video daemon unloads them together)
    pub(crate) fn unload_on(&self, id: &str, only: Option<(usize, &[u16])>) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        // an explicit unload ends the model's hold too (rsvp_s or keep): else the hold outlives the unload and other
        // work keeps waiting on it (nextsycl's rule)
        if self.end_hold(id) {
            eprintln!("unload {id}: its hold ended");
        }
        let kind = registry::kind_of(&m);
        match kind {
            "image" | "audio" | "model3d" => {
                let _g = self.kind_lock[kind].lock().unwrap();
                for x in self.servers(kind).iter().filter(|x| x.model.as_deref() == Some(id) && only.is_none_or(|(_, ports)| ports.contains(&x.port))) {
                    self.exec(format!("{kind} stop ({id})"), &[kind.into(), "stop".into(), "--slot".into(), x.slot.to_string()]).map_err(|e| (500, e))?;
                }
                Ok(())
            }
            "video" => self.exec("video: unload the engines".into(), &["video".into(), "unload".into()]).map(|_| ()).map_err(|e| (500, e)),
            _ => {
                if self.chat_loaded(&self.models()).as_deref() == Some(id) && !self.studio_chat(id) {
                    return self.exec(format!("llm stop ({id})"), &["llm".into(), "stop".into()]).map(|_| ()).map_err(|e| (500, e));
                }
                if self.chat_loaded(&self.models()).as_deref() == Some(id) {
                    call_for(&self.target("video"), "POST", "/rpc/llm.mode", Some(&json!({"mode": "none"})), 120)
                        .map_err(|e| (502, format!("the studio's llm.mode: {e}")))?;
                }
                Ok(())
            }
        }
    }

    /// The image, audio or 3D server holding `id`, started (or swapped to it) when it does not: where to send its requests
    pub(crate) fn ensure(&self, id: &str) -> Result<Lease<'_>, (u16, String)> {
        self.ensure_for(id, None)
    }

    /// `ensure` for a job (`job`: its id): what it waits for is noted for <kind>.status (stage, waiting_for), it waits
    /// for room up to JOB_ROOM_WAIT_S (a request without a job ROOM_WAIT_S), and a cancel ends the wait
    pub(crate) fn ensure_for(&self, id: &str, job: Option<&str>) -> Result<Lease<'_>, (u16, String)> {
        let m = self.entry(id)?;
        let kind = registry::kind_of(&m);
        if !matches!(kind, "image" | "audio" | "model3d") {
            return Err((400, format!("{id} is a {kind} model")));
        }
        if m["enabled"] == false {
            return Err((409, format!("{id} is disabled (enable it on :8000 or nextcuda models enable {id})")));
        }
        // a model larger than every card it may use is refused here (409 conflict), not started to run out of memory
        {
            let totals = totals_of(&self.cards.lock().unwrap());
            cards_it_fits(&m, &self.gpus_of(&m), files_mb(&m), &|g| card_total(&totals, g)).map_err(|e| (409, e))?;
        }
        let default = Duration::from_secs(if job.is_some() { JOB_ROOM_WAIT_S } else { ROOM_WAIT_S });
        // the caller's max_willing_to_wait_s bounds the wait for the request to start (and never lengthens the default)
        let max_wait = super::rsvp::max_wait();
        let limit = sr::wait_limit(default, max_wait);
        let mut t0 = Instant::now();
        loop {
            if job.is_some_and(|j| self.job_cancelled(j)) {
                return Err((499, format!("cancelled while it waited for {id}")));
            }
            // its files moving to another drive: it waits for the move like for room
            if let Some(why) = self.moving_why(id) {
                self.note(job, "waiting", &why);
                if t0.elapsed() > limit {
                    return Err((409, why));
                }
                std::thread::sleep(Duration::from_secs(3));
                continue;
            }
            let why = match self.place(&m, id, kind, job)? {
                Ok(lease) => {
                    super::rsvp::note_start(id, t0.elapsed().as_secs_f64());
                    return Ok(lease);
                }
                Err(Wait::Room(why)) => why,
                // a GPU run holds the cards: the job waits for it, its room wait starting over when it ends
                Err(Wait::Taken(why)) => {
                    self.note(job, "cards_taken", &why);
                    std::thread::sleep(Duration::from_secs(3));
                    t0 = Instant::now();
                    continue;
                }
            };
            self.note(job, "waiting", &why);
            if max_wait.is_some_and(|mw| t0.elapsed().as_secs_f64() > mw) {
                // not started in time (the ETA was unknown): withdrawn - nothing was started for it past this point
                return Err(self.wait_expired(&format!("{kind}.request"), &json!({"model": id}), max_wait.unwrap_or(0.0), t0.elapsed().as_secs_f64()));
            }
            if t0.elapsed() > limit {
                return Err((503, format!("{why}; {id} loads once one of them idles out or is stopped")));
            }
            std::thread::sleep(Duration::from_secs(3));
        }
    }

    /// One try at a server for `id` (the kind's lock held while it lasts): a lease, or why there is none yet (no card
    /// of its has the room, even with the idle models there stopped). The decision is the scheduler crate's.
    pub(crate) fn place(&self, m: &Value, id: &str, kind: &str, job: Option<&str>) -> Result<Result<Lease<'_>, Wait>, (u16, String)> {
        let info = self.model_info(m);
        let _g = self.kind_lock[kind].lock().unwrap();
        let totals = totals_of(&self.cards.lock().unwrap());
        let (need, _) = self.vouched_mb(m, &totals);
        let rest = self.split_rest_mb(m, &info);
        let (asked, asked_rest) = {
            let a = self.asked.lock().unwrap();
            (a.get(id).copied().unwrap_or(0), a.get(&rest_key(id)).copied().unwrap_or(0))
        };
        let req = PlaceReq { model: &info, job, need_mb: &need, rest_mb: &rest, asked_mb: asked, asked_rest_mb: asked_rest };
        Ok(match splace::place(&Sched(self), &req)? {
            Outcome::Placed { port, .. } => Ok(self.lease(port)),
            Outcome::NotYet(why) => Err(Wait::Room(why)),
            // a GPU run holds its cards: a request is refused now (503 cards_taken, retryable), a job waits for the run
            Outcome::Barred(why) if job.is_none() => return Err((503, why)),
            Outcome::Barred(why) => Err(Wait::Taken(why)),
        })
    }

    /// The scheduler's view of a registry entry
    pub(crate) fn model_info(&self, m: &Value) -> ModelInfo {
        let gpus = self.gpus_of(m);
        let split = m["split"] == true && gpus.len() > 1;
        ModelInfo { id: s(m, "id"), kind: registry::kind_of(m).to_string(), enabled: m["enabled"] != false, gpus, profile: self.profile_of(m), split }
    }

    /// A split model's memory on each of its cards but the one its server starts on, MiB: its entry's or its model card's
    /// `split_vram_gib` (MiniMax Music 3's flow stage and decoder: 7.2 GiB). None given: empty - planned as on the first.
    fn split_rest_mb(&self, m: &Value, info: &ModelInfo) -> BTreeMap<usize, u64> {
        if !info.split {
            return BTreeMap::new();
        }
        let gib = m["split_vram_gib"].as_f64().or_else(|| {
            self.card_cache().iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|i| !i.is_empty() && c["id"] == i.as_str()))
                .and_then(|c| c["split_vram_gib"].as_f64())
        });
        // never more than the card may be asked for beside the margin (as `vouched_mb`): a share that fills a card (Moss
        // Image's text encoder, ~10.5 GiB) needs that card empty, not more than it has
        let cards = self.cards.lock().unwrap().clone();
        let cap = |i: usize| cards.get(i).and_then(|c| c["vram_total_mb"].as_u64()).map_or(u64::MAX, |t| t.saturating_sub(MARGIN_MB + 512));
        gib.filter(|g| *g > 0.0).map(|g| info.gpus.iter().map(|i| (*i, ((g * 1024.0) as u64).min(cap(*i)))).collect()).unwrap_or_default()
    }

    /// The box as the scheduler sees it, now: the cards and their processes, the servers, the models, pins and holds
    pub(crate) fn snapshot(&self) -> Snapshot {
        let all = self.models();
        let cards_v = self.named_cards(&all);
        let cards: Vec<Card> = cards_v.as_array().into_iter().flatten().map(|c| Card {
            index: c["index"].as_u64().unwrap_or(0) as usize,
            name: s(c, "name"),
            total_mb: c["vram_total_mb"].as_u64().unwrap_or(0),
            used_mb: c["vram_used_mb"].as_u64().unwrap_or(0),
            procs: c["procs"].as_array().into_iter().flatten().map(|p| Proc {
                kind: p["kind"].as_str().map(str::to_string),
                model: p["model_id"].as_str().or(p["model"].as_str()).or(p["program"].as_str()).unwrap_or("?").to_string(),
                port: p["port"].as_str().and_then(|x| x.parse().ok()),
                mb: p["vram_mb"].as_u64().unwrap_or(0),
            }).collect(),
        }).collect();
        let inflight = self.inflight.lock().unwrap().clone();
        let mut servers = BTreeMap::new();
        for kind in ["image", "audio", "model3d"] {
            servers.insert(kind.to_string(), self.servers(kind).into_iter().map(|x| Server {
                slot: x.slot, port: x.port, model: x.model, loading: x.loading, busy: x.busy, inflight: inflight.get(&x.port).copied().unwrap_or(0), gpu: x.gpu,
            }).collect());
        }
        let now_s = now();
        let holds = self.holds.lock().unwrap().clone();
        Snapshot {
            cards, servers,
            models: all.iter().filter(|m| registry::kind_of(m) != "lora").map(|m| (s(m, "id"), self.model_info(m))).collect(),
            pinned: pinned_ids(&all),
            kept: sr::kept_from(&pinned_ids(&all), &holds, now_s),
            held_left: holds.iter().map(|(k, h)| (k.clone(), sr::left(Some(h), now_s))).filter(|(_, l)| *l > 0.0).collect(),
        }
    }

    /// A model's profile: its entry's, else its model card's (cards read at most once a minute), else the defaults
    pub(crate) fn profile_of(&self, m: &Value) -> Profile {
        if m.get("concurrency").is_some() || m.get("coexistence").is_some() {
            return Profile::of_entry(m);
        }
        let cards = self.card_cache();
        cards.iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|i| !i.is_empty() && c["id"] == i.as_str()))
            .map_or_else(Profile::default, Profile::of_entry)
    }

    fn card_cache(&self) -> Vec<Value> {
        let mut c = self.cards_cache.lock().unwrap();
        if c.0.is_none_or(|t| t.elapsed() > Duration::from_secs(60)) {
            *c = (Some(Instant::now()), self.o.cfg.cards());
        }
        c.1.clone()
    }


    /// A server's refusal to load for want of memory (its "needs about X GiB ...; Y GiB are free", in `e`) on card
    /// `gpu`, planned for `want` MiB: what it asks, as the front door counts free memory, kept for `id`. Whether that
    /// is more than was planned (another try may then succeed).
    fn learn_ask(&self, id: &str, e: &str, gpu: usize, want: u64, rest: bool) -> bool {
        let Some((need, had)) = splace::asked_mb(e) else { return false };
        let cards = self.snapshot().cards;
        let total = cards.iter().find(|c| c.index == gpu).map_or(u64::MAX, |c| c.total_mb);
        let ask = splace::ask_mb(need, had, room::card_free(&cards, gpu), total);
        eprintln!("{id}: its server asked {need} MiB with {had} MiB free on GPU {gpu}{}; planned {want} MiB, from now {ask}",
                  if rest { " (its split's other card)" } else { "" });
        let mut a = self.asked.lock().unwrap();
        let key = if rest { rest_key(id) } else { id.to_string() };
        let more = ask > want && a.get(&key).is_none_or(|x| ask > *x);
        if more {
            a.insert(key, ask);
        }
        more
    }

    /// Whether the studio has nothing to make: no clip running, none runnable in the queue
    fn video_idle(&self) -> bool {
        call_for(&self.target("video"), "POST", "/rpc/status", Some(&json!({})), 4).ok().map(|v| v.get("result").cloned().unwrap_or(v))
            .is_some_and(|st| st["idle"] == true && st["queue_items"].as_array().is_none_or(|a| a.iter().all(|i| i["held"] == true)))
    }

    /// The chat model loaded, when it may be preempted: answering nothing, not changing, and not kept - a request
    /// that sent X-Keep-Up-S (Open WebUI's connection does: 300 s) keeps it that long after it ended, here or through
    /// the switcher (its GET /internal_api/keep); a request without the header keeps nothing
    pub(crate) fn chat_idle(&self) -> Option<String> {
        let all = self.models();
        let id = self.chat_loaded(&all)?;
        if self.kept_ids(&all).contains(&id) {
            return None;
        }
        let v = call_for(&Target::Unix(self.chat_socket()), "GET", "/internal_api/server/requests", None, 3).ok()?;
        if v["active"].as_array().is_some_and(|a| !a.is_empty()) || self.chat_mode().1.is_some() {
            return None;
        }
        if self.chat_keep.lock().unwrap().get(&id).is_some_and(|until| *until > now()) {
            return None;
        }
        if listening(self.o.ports.switch) {
            // the switcher not answering: kept, to be safe
            let k = call_for(&Target::Tcp(format!("127.0.0.1:{}", self.o.ports.switch)), "GET", "/internal_api/keep", None, 3).ok()?;
            if k["kept"][id.as_str()].as_f64().is_some_and(|s| s > 0.0) {
                return None;
            }
        }
        Some(id)
    }

    /// A chat request's keep (X-Keep-Up-S / keep_up_s): `id` kept that long from now
    pub(crate) fn keep_chat(&self, id: &str, secs: u64) {
        self.chat_keep.lock().unwrap().insert(id.to_string(), now() + secs as f64);
        self.save_holds();
    }

    /// The chat server's control socket (its /server routes are not on its port)
    /// The chat server's requests: whether one runs now, and when the last one ended (its own list, whatever way
    /// it came: the front door, the switcher, its page)
    fn chat_requests(&self) -> (bool, Option<f64>) {
        let Ok(v) = call_for(&Target::Unix(self.chat_socket()), "GET", "/internal_api/server/requests", None, 3) else { return (false, None) };
        let active = v["active"].as_array().is_some_and(|a| !a.is_empty());
        let last = v["done"].as_array().into_iter().flatten().filter_map(|r| r["ended"].as_f64().or_else(|| r["started"].as_f64())).reduce(f64::max);
        (active, last)
    }

    /// How long the chat server has been up (its /server/status), for a chat model loaded before this front door
    fn chat_uptime(&self) -> Option<f64> {
        call_for(&Target::Unix(self.chat_socket()), "GET", "/internal_api/server/status", None, 3).ok()?["uptime_seconds"].as_f64()
    }

    pub(crate) fn chat_socket(&self) -> std::path::PathBuf {
        self.o.cfg.get("NS_SOCKET_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| {
            std::path::PathBuf::from(std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into())).join("nextcuda")
        }).join("nextcuda.sock")
    }

    /// Room for chat model `id` before it loads (it is not loaded): the chat model loaded now counts as free (it goes
    /// when this one comes); idle picture, sound and video work on its cards stops for it; else, after ROOM_WAIT_S, 503
    /// no_room - the answer the other kinds give
    pub(crate) fn chat_room(&self, id: &str) -> Result<(), (u16, String)> {
        let all = self.models();
        let Some(m) = all.iter().find(|m| m["id"] == id && registry::kind_of(m) == "llm") else { return Ok(()) };
        let cur = self.chat_loaded(&all);
        if cur.as_deref() == Some(id) {
            return Ok(());
        }
        // the chat server holds one model at a time: a pinned or held one is not swapped out for this one
        if let Some(c) = cur.filter(|c| self.kept_ids(&all).contains(c)) {
            let why = if pinned_ids(&all).contains(&c) { "pinned: ".to_string() + &c + " (unpin to free the room)" }
                      else { format!("held by rsvp_s: {c} ({:.0} s more)", self.held_s(&c)) };
            return Err((503, format!("the chat server holds one model at a time and {why}; {id} loads once it is released")));
        }
        let gpus = self.gpus_of(m);
        let t0 = Instant::now();
        loop {
            let cards = self.named_cards(&all);
            let totals = totals_of(&cards);
            let card_mb = |g: usize| card_total(&totals, g).unwrap_or(0);
            let (need, _) = self.vouched_mb(m, &totals);
            let snap = self.snapshot();
            let info = self.model_info(m);
            // what the chat model loaded now holds on a card (it leaves)
            // (a pinned chat model does not leave: it is not counted as free)
            let leaving = !self.chat_loaded(&all).is_some_and(|c| self.kept_ids(&all).contains(&c));
            let chat_on = |g: usize| cards.get(g).and_then(|c| c["procs"].as_array()).into_iter().flatten()
                .filter(|p| p["kind"] == "llm" && leaving).map(|p| p["vram_mb"].as_u64().unwrap_or(0)).sum::<u64>();
            let want = |g: usize| (need.get(&g).copied().unwrap_or(0) + MARGIN_MB).saturating_sub(chat_on(g));
            let free = |g: usize| cards.get(g).map_or(0, |c| card_mb(g).saturating_sub(c["vram_used_mb"].as_u64().unwrap_or(0)));
            let short: Vec<usize> = gpus.iter().copied().filter(|g| free(*g) < want(*g)).collect();
            if short.is_empty() {
                return Ok(());
            }
            let mut freed = false;
            for g in &short {
                if let Some(plan) = room::room_plan(&snap, &Sched(self), *g, want(*g), "llm", false, Some(&info)) {
                    if splace::free_plan(&Sched(self), &plan, "llm", id).is_ok() {
                        splace::wait_room(&Sched(self), *g, want(*g));
                        freed = true;
                    }
                }
            }
            if t0.elapsed() > Duration::from_secs(ROOM_WAIT_S) {
                let lack = short.iter().map(|g| room::no_room(&snap, &[*g], &info, want(*g))).collect::<Vec<_>>().join(" / ");
                return Err((503, format!("{lack}; {id} loads once one of them idles out or is stopped")));
            }
            if !freed {
                std::thread::sleep(Duration::from_secs(3));
            }
        }
    }

    /// A request relayed to `id`'s running server that is refused for card memory the work needs beyond the weights
    /// (`nextcuda_image::no_room_error`, a flashvsr clip too big for what is free): the idle servers on that card (a picture,
    /// sound or 3D worker without work, an idle video worker, an unkept chat model - the plan every model load uses) are
    /// stopped for the MiB it lacked, and the request is sent once more. Still short (the holders are busy, pinned or
    /// held, or the work is bigger than the card): 503 no_room naming the holders - the code a platform client waits on
    /// and resubmits for - with the tag taken off the words.
    pub(crate) fn relay_with_room(&self, id: &str, send: &dyn Fn() -> Result<Value, (u16, String)>) -> Result<Value, (u16, String)> {
        let mut freed_for = None;
        loop {
            let (st, m) = match send() {
                Err(e) => e,
                ok => return ok,
            };
            let Some((gpu, short_mb, words)) = nextcuda_image::untag_no_room(&m).filter(|_| st == 503) else { return Err((st, m)) };
            if freed_for.is_some() {
                return Err((503, words));
            }
            let Ok(entry) = self.entry(id) else { return Err((503, words)) };
            let snap = self.snapshot();
            let want = room::card_free(&snap.cards, gpu) + short_mb + 256;
            let info = self.model_info(&entry);
            // `send` holds no lease between attempts, so the server this request went to shows idle when it has no work of its
            // own - and it holds what earlier runs cached beyond its weights (flashvsr frees its own buffers first; one
            // that could not is restarted here). Stopping it gives back its memory but the weights, which it loads again.
            let cards = self.card_cache();
            let mut plan_snap = snap.clone();
            for c in &mut plan_snap.cards {
                let g = c.index;
                for p in c.procs.iter_mut().filter(|p| p.kind.is_some() && p.port.is_some() && p.model == id) {
                    let vouch = BTreeMap::from([(g, p.mb)]);
                    p.mb = Self::headroom_mb(&entry, &cards, &vouch).0.get(&g).copied().unwrap_or(0);
                }
            }
            match room::room_plan(&plan_snap, &Sched(self), gpu, want, "image", false, Some(&info)) {
                Some(plan) if !plan.is_empty() && splace::free_plan(&Sched(self), &plan, "image", id).is_ok() && splace::wait_room(&Sched(self), gpu, want) => {
                    eprintln!("{id}: short {short_mb} MiB on GPU {gpu}; stopped {} for it, sending the request again",
                              plan.iter().map(|h| h.model.clone()).collect::<Vec<_>>().join(", "));
                    freed_for = Some(gpu);
                }
                _ => return Err((503, format!("{words}; {}", room::no_room(&snap, &[gpu], &info, want)))),
            }
        }
    }

    /// `id` started in slot `x` on card `gpu`, answering
    fn start_at(&self, kind: &str, id: &str, slot: usize, port: u16, gpu: usize) -> Result<(), (u16, String)> {
        // never more copies of a model on one card than its profile allows (max_copies_per_card)
        if let Ok(m) = self.entry(id) {
            let max = self.profile_of(&m).concurrency.max_copies_per_card as usize;
            let cards = self.cards.lock().unwrap().clone();
            let there = self.servers(kind).iter().filter(|o| o.slot != slot && o.model.as_deref() == Some(id) && card_of_port(&cards, o.port).or(o.gpu) == Some(gpu)).count();
            if there >= max {
                return Err((503, format!("{id} already has {there} cop{} on GPU {gpu}: its card's max_copies_per_card is {max}", if there == 1 { "y" } else { "ies" })));
            }
        }
        // a model whose engine splits its stages over its cards (its card's split: true - MiniMax Music 3's language
        // model on one, its flow stage on the other) gets them all, `gpu` first
        let on = match self.entry(id) {
            Ok(m) if m["split"] == true => {
                let mut v = vec![gpu];
                v.extend(self.gpus_of(&m).into_iter().filter(|g| *g != gpu));
                v.iter().map(|g| g.to_string()).collect::<Vec<_>>().join(",")
            }
            _ => gpu.to_string(),
        };
        // (the log names every card the server takes: a split model's failure on its second card is not "GPU 0"'s)
        let on_label = on.clone();
        let mut args = vec![kind.to_string(), "start".into(), id.into(), "--gpu".into(), on, "--port".into(), port.to_string(),
                            "--host".into(), self.o.serve_host.clone(), "--wfe".into(), "--slot".into(), slot.to_string()];
        // a server started for a describe loads the text encoder only, its pipeline when a picture is drawn
        if self.describe_first.lock().unwrap().get(id).is_some_and(|n| *n > 0) {
            args.push("--describe-first".into());
        }
        // (a pinned model's server does not end itself when idle)
        args.extend(idle_exit_args(self.o.idle_minutes, self.entry(id).is_ok_and(|m| registry::pinned(&m))));
        self.loading.lock().unwrap().insert(id.to_string(), now());
        self.started_on.lock().unwrap().insert(port, gpu);
        // a new server there: the clock of whatever held the port before is done with
        self.ages.gone(&ages::port_key(port));
        let r = self.exec(format!("{kind} start {id} on GPU {on_label}{}", if slot > 0 { format!(" (server {})", slot + 1) } else { String::new() }), &args);
        self.loading.lock().unwrap().remove(id);
        r.map_err(|e| (502, e))?;
        self.wait_up(port, id)
    }

    /// The longest keep-alive this box grants: NS_MAX_RSVP_S (unset or 0: a day)
    pub(crate) fn max_rsvp(&self) -> f64 {
        super::rsvp::cap_of(self.o.cfg.get("NS_MAX_RSVP_S"))
    }

    /// A request for model `id` has ended (answered, failed or cancelled): its hold runs `granted` seconds from now
    /// (never shortened by a later, shorter one); 0 releases it. The clock starts here, not when the request came.
    pub(crate) fn hold_after(&self, id: &str, granted: f64) {
        let mut h = self.holds.lock().unwrap();
        let next = sr::extend(h.get(id).copied(), now(), granted);
        h.insert(id.to_string(), next);
        drop(h);
        self.save_holds();
    }

    /// Seconds model `id` is held for from now (0: not held)
    pub(crate) fn held_s(&self, id: &str) -> f64 {
        super::rsvp::left(self.holds.lock().unwrap().get(id), now())
    }

    /// The models kept out of room planning and idle unloading: the pinned and the held
    pub(crate) fn kept_ids(&self, all: &[Value]) -> BTreeSet<String> {
        sr::kept_from(&pinned_ids(all), &self.holds.lock().unwrap(), now())
    }


    /// A request on its way to the server on `port` (counted until the lease is dropped)
    fn lease(&self, port: u16) -> Lease<'_> {
        *self.inflight.lock().unwrap().entry(port).or_insert(0) += 1;
        let model = self.answers.lock().unwrap().get(&port).map(|a| a.0.clone()).filter(|m| !m.is_empty());
        if let Some(m) = &model {
            self.ages.begin(&ages::port_key(port), m, now());
        }
        let hold = model.zip(super::rsvp::granted(super::rsvp::asked(), self.max_rsvp()));
        Lease { target: Target::Tcp(format!("127.0.0.1:{port}")), port, home: self, hold }
    }

    fn wait_up(&self, port: u16, id: &str) -> Result<(), (u16, String)> {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(600) {
            if self.server_at(port).is_some_and(|(m, l, _)| m == id && !l) {
                // loaded now: its clock starts (no request yet - the one that asked for it comes next); a second
                // waiter for the same load keeps the clock the first started
                self.ages.seen(&ages::port_key(port), id, now(), || None);
                return Ok(());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        Err((504, format!("{id} did not answer in 10 minutes")))
    }

    /// The video daemon as the enabled video models say: their engines on their cards, or stopped when none is
    /// enabled; restarted only when that changes (and not while a clip renders, unless `force`). A pin or hold on a
    /// video model never restarts it: the keeper asks the daemon to keep its workers (`/internal_api/engine/keep`) for as long as
    /// one lasts, and an unpin or the end of a hold simply stops the asking - the daemon's idle unload is back
    pub(crate) fn video_apply(&self, force: bool) -> Result<(), String> {
        let all = self.models();
        let enabled: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "video" && m["enabled"] != false).collect();
        if all.iter().all(|m| registry::kind_of(m) != "video") {
            return Ok(());
        }
        let _g = self.kind_lock["video"].lock().unwrap();
        let running = self.video_daemon();
        let marker = std::path::PathBuf::from(self.o.cfg.get("NS_SOCKET_DIR").unwrap_or_else(|| "/tmp".into())).join("video.disabled");
        if enabled.is_empty() {
            let _ = std::fs::write(&marker, "no video model is enabled (nextcuda serve)\n");
            if running.is_some() {
                if !force && self.rendering() {
                    return Err("a clip is rendering; the daemon stops when the queue is idle (or force)".into());
                }
                self.exec("video stop (no video model enabled)".into(), &["video".into(), "stop".into()])?;
            }
            return Ok(());
        }
        let _ = std::fs::remove_file(&marker);
        // the studio (the queue, the page, what video.* reaches): a plain process on this box, started with the daemon
        if !listening(self.o.ports.video) {
            self.exec("video serve (the studio)".into(), &["video".into(), "serve".into(), "--port".into(), self.o.ports.video.to_string()])?;
        }
        // (the first model is minimax-h3 when it is enabled, the others are `--engine`; tooling/deploy.sh brings the
        // daemon back with the same ones)
        let (first, others) = video_engines(&video_enabled(&all));
        let mut want: Vec<String> = vec![first.clone()];
        want.extend(others);
        let mut gpus: Vec<usize> = enabled.iter().flat_map(|m| self.gpus_of(m)).collect();
        gpus.sort();
        gpus.dedup();
        if let Some((names, loaded)) = &running {
            let (mut a, mut b) = (names.clone(), want.clone());
            a.sort();
            b.sort();
            let _ = &loaded;
            if a == b {
                return Ok(());
            }
            if !force && self.rendering() {
                return Err("a clip is rendering; the engines change when the queue is idle (or force)".into());
            }
            self.exec("video stop (the enabled models changed)".into(), &["video".into(), "stop".into()])?;
        }
        let mut args = vec!["video".to_string(), "start".into(), "--model".into(), first];
        for o in &want[1..] {
            args.extend(["--engine".into(), o.clone()]);
        }
        for g in gpus {
            args.extend(["--gpu".into(), g.to_string()]);
        }
        self.exec(format!("video start ({})", want.join(", ")), &args).map(|_| ())
    }

    /// A video request's first step: an enabled video model whose engine the daemon lacks (not running, crashed, or
    /// started before the model was enabled) has the daemon applied now (`video_apply`), and the request waits for
    /// it - VIDEO_WAIT_S at most, then 503. Nothing enabled: nothing to do (the request answers that no video model is
    /// enabled). A clip rendering keeps the daemon it has (the engines change when the queue is idle). A stop for a
    /// model change is video_apply's, under the same lock: this never starts what it is stopping.
    pub(crate) fn video_ensure(&self) -> Result<(), (u16, String)> {
        self.video_ensure_within(Duration::from_secs(VIDEO_WAIT_S))
    }

    pub(crate) fn video_ensure_within(&self, limit: Duration) -> Result<(), (u16, String)> {
        let enabled = video_enabled(&self.models());
        let running = self.video_daemon().map(|d| d.0);
        if !video_missing(&enabled, running.as_deref()) {
            return Ok(());
        }
        if let Err(e) = self.video_apply(false) {
            // a daemon that runs and cannot change now (a clip renders) answers with the engines it has
            return if running.is_some() { Ok(()) } else { Err((502, format!("the video engine is not running and did not start: {e}"))) };
        }
        let t0 = Instant::now();
        while t0.elapsed() < limit {
            if !video_missing(&enabled, self.video_daemon().map(|d| d.0).as_deref()) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        Err((504, format!("the video engine did not come up in {} s (nextcuda video start; the runs on this page have its log)", limit.as_secs())))
    }

    /// Room for a video clip before it goes to the studio (the scheduler's `room_for_video`): the idle picture, sound and
    /// 3D servers on its card stop, and a clip that cannot fit its cards even without them is refused here, 409, with
    /// nothing started (2026-11-04: a 768x576 H3 film clip was accepted beside two idle Qwen-Image servers and failed
    /// 45 s in for want of 927 MiB). The model is the one the request names (`engine`, else `model`), else the first
    /// enabled video model. What the clip needs is the model's `vouched_mb` - what the model takes, not what THIS clip
    /// (its frames and canvas) adds: the studio has no estimate of that yet, so the size refusal only fires for a model
    /// that cannot fit its card at all; a peak seen while a clip ran is a clip's, not this one's, and is not used to refuse.
    pub(crate) fn video_room(&self, b: &Value) -> Result<(), (u16, String)> {
        let all = self.models();
        let named = ["engine", "model"].iter().filter_map(|k| b[*k].as_str()).find(|id| all.iter().any(|m| m["id"] == *id && registry::kind_of(m) == "video"));
        let Some(m) = all.iter().find(|m| registry::kind_of(m) == "video" && m["enabled"] != false && named.is_none_or(|id| m["id"] == id)) else { return Ok(()) };
        let info = self.model_info(m);
        if info.gpus.is_empty() {
            return Ok(());
        }
        let totals = totals_of(&self.cards.lock().unwrap());
        let (need, seen) = self.vouched_mb(m, &totals);
        let need = if seen { BTreeMap::new() } else { need };
        splace::room_for_video(&Sched(self), &splace::VideoReq { model: &info, gpu: b["gpu"].as_u64().map(|g| g as usize), need_mb: &need }).map(|_| ())
    }

    /// A queued video clip watched to its end (it leaves the studio's queue when it finishes, fails or is cancelled): the
    /// hold of its rsvp_s starts then. `every`: seconds between looks. Runs on its own thread.
    pub(crate) fn watch_clip(&self, label: String, model: String, granted: f64, every: f64) {
        let Some(me) = self.me.get().and_then(std::sync::Weak::upgrade) else { return };
        std::thread::spawn(move || {
            let q: String = label.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c.to_string() } else { format!("%{:02X}", c as u32 & 0xff) }).collect();
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(7 * 86400) {
                // 200 while the clip is running, held or queued; 404 once it is not
                match crate::http::call_status(&me.target("video"), "GET", &format!("/internal_api/clip?label={q}"), None, 5) {
                    Ok((200, _)) | Err(_) => {}
                    Ok(_) => break,
                }
                std::thread::sleep(Duration::from_secs_f64(every));
            }
            me.hold_after(&model, granted);
        });
    }

    /// The pinned, enabled models (not video: its daemon is video_apply's) loaded in the background: at serve start
    pub(crate) fn load_pinned(self: &Arc<Self>) {
        for m in self.models().iter().filter(|m| registry::pinned(m) && m["enabled"] != false && registry::kind_of(m) != "video") {
            let _ = self.load_async(m["id"].as_str().unwrap_or(""));
        }
    }

    /// Every 10 s the models that are kept (pinned, or held by an rsvp_s) are touched - a running server's `--idle-exit`
    /// clock is the server's own, and GET / is what a page load is, work to it - and a model whose last rsvp_s was 0
    /// goes when it is idle. Every 30 s: the video daemon back when it is gone (twice in a row: a deploy stops and
    /// starts it within seconds), and a pinned model loaded again when unloaded (every 5 min at most; a failed load
    /// is a run)
    pub(crate) fn keeper(self: &Arc<Self>) {
        let mut gone = 0;
        let mut tick = 0u32;
        let mut tried: BTreeMap<String, Instant> = BTreeMap::new();
        loop {
            std::thread::sleep(Duration::from_secs(10));
            self.keep_tick();
            tick += 1;
            if tick % 3 != 0 {
                continue;
            }
            // the runs that ended since: chats from the chat server's log, clips from the studio's records (stats.rs)
            self.ingest_chat();
            self.ingest_clips();
            // the chat model idle `idle_minutes`: unloaded (the image and audio servers end themselves: --idle-exit)
            if let Some(id) = self.chat_idle_unload() {
                eprintln!("{id}: idle for {} min - unloaded (the next request loads it again)", self.o.idle_minutes);
            }
            let all = self.models();
            let enabled = video_enabled(&all);
            gone = if video_missing(&enabled, self.video_daemon().map(|d| d.0).as_deref()) { gone + 1 } else { 0 };
            if gone >= 2 {
                if let Err(e) = self.video_apply(false) {
                    eprintln!("video: {e}");
                }
                gone = 0;
            }
            for m in all.iter().filter(|m| registry::pinned(m) && m["enabled"] != false && registry::kind_of(m) != "video") {
                let id = s(m, "id");
                let state = self.model_states(std::slice::from_ref(m), &json!([])).first().map(|x| s(x, "state")).unwrap_or_default();
                if state == "unloaded" && tried.get(&id).is_none_or(|t| t.elapsed() > Duration::from_secs(300)) {
                    tried.insert(id.clone(), Instant::now());
                    let _ = self.load_async(&id);
                }
            }
        }
    }

    /// The chat model's idle unload (the keeper's, every 30 s): the loaded chat model unloaded once it has gone
    /// `idle_minutes` without a request - unless pinned or held (rsvp_s), kept by a request (keep_up_s, the switcher's
    /// X-Keep-Up-S), answering, or its mode starting (`chat_idle`). Through `unload`: the studio's llm.mode none when the
    /// studio runs the chat card (so its idle watchdog does not bring it back), else `llm stop`. The image and audio
    /// servers end themselves (--idle-exit), the video daemon's workers let their card go; nothing else unloaded the
    /// chat model (the switcher's own timer runs only in a `nextcuda switch --idle-minutes` process). The id unloaded.
    pub(crate) fn chat_idle_unload(&self) -> Option<String> {
        if self.o.idle_minutes == 0 {
            return None;
        }
        let id = self.chat_idle()?;
        let t = now();
        let (active, last) = self.chat_requests();
        self.ages.seen(ages::CHAT, &id, t, || self.chat_uptime().map(|u| t - u));
        self.ages.last_was(ages::CHAT, last);
        let age = self.ages.get(ages::CHAT)?;
        if !chat_unload_due(&age, t, self.o.idle_minutes, active) {
            return None;
        }
        match self.unload(&id) {
            Ok(()) => {
                self.ages.gone(ages::CHAT);
                Some(id)
            }
            Err((_, e)) => {
                eprintln!("{id}: the idle unload failed: {e}");
                None
            }
        }
    }

    /// One pass of the keeper's 10 s work: touch what is kept, release what asked to go
    pub(crate) fn keep_tick(&self) {
        let all = self.models();
        let kept = self.kept_ids(&all);
        let releasing: Vec<String> = self.holds.lock().unwrap().iter().filter(|(id, h)| h.release && !kept.contains(*id)).map(|(id, _)| id.clone()).collect();
        for m in all.iter().filter(|m| matches!(registry::kind_of(m), "image" | "audio" | "model3d")) {
            let (id, kind) = (s(m, "id"), registry::kind_of(m));
            let Some(x) = self.servers(kind).into_iter().find(|x| x.model.as_deref() == Some(id.as_str())) else { continue };
            if kept.contains(&id) {
                let _ = call_for(&Target::Tcp(format!("127.0.0.1:{}", x.port)), "GET", "/", None, 3);
            } else if releasing.contains(&id) && !x.busy && !x.loading && self.inflight.lock().unwrap().get(&x.port).copied().unwrap_or(0) == 0 {
                // (rsvp_s 0: gone as soon as idle)
                self.holds.lock().unwrap().remove(&id);
                self.save_holds();
                let _ = self.unload(&id);
            }
        }
        self.withdraw_waiting();
        // a pinned or held video model: the daemon keeps its workers loaded 60 s from this tick (asked again every tick)
        if all.iter().any(|m| registry::kind_of(m) == "video" && m["enabled"] != false && kept.contains(&s(m, "id"))) {
            let _ = call_for(&self.target("video"), "POST", "/internal_api/engine/keep", Some(&json!({"seconds": 60})), 3);
        }
        for id in releasing {
            if self.chat_idle().as_deref() == Some(id.as_str()) {
                self.holds.lock().unwrap().remove(&id);
                self.save_holds();
                let _ = self.unload(&id);
            }
        }
    }
}

// ---- ETAs (history.rs), max_willing_to_wait_s ----

impl Home {
    /// The model a request is for: the one it names, else the kind's pick
    pub(crate) fn eta_model(&self, method: &str, b: &Value, all: &[Value]) -> String {
        let kind = super::jobs::kind_of_method(method);
        // image.describe's model is the describer (a chat model, or the image model whose text encoder describes)
        if method == "image.describe" {
            let Ok(ask) = super::describe::ask_of(b, all) else { return String::new() };
            return match self.pick_describer(b, all, &ask, false) {
                Ok(super::describe::Pick::Chat(id)) => id,
                Ok(super::describe::Pick::Native { host, .. }) => host,
                Err(_) => String::new(),
            };
        }
        // video.control's depth: the depth model
        if super::control::by_model(method, b) {
            return self.depth_model(b, all).unwrap_or_default();
        }
        match b["model"].as_str().filter(|m| !m.is_empty()) {
            Some(m) => m.to_string(),
            None => self.pick(kind, b, all).unwrap_or_default(),
        }
    }

    /// The ETA of a request of `method` with body `b`, now: `exclude` is its own job when it is already queued (only the
    /// jobs ahead of it count). The wait is 0 when its model is loaded with a server free; else the work ahead of it on
    /// the kind's servers plus the model's spin-up from history; unknown when any part has no history. Nothing is
    /// started or changed. The arithmetic is the scheduler crate's (eta.rs, history.rs).
    pub(crate) fn eta_for(&self, method: &str, b: &Value, exclude: Option<&str>) -> Value {
        let all = self.models();
        let model = self.eta_model(method, b, &all);
        let kind = super::jobs::kind_of_method(method);
        let (hot, ahead) = match kind {
            "image" | "audio" | "model3d" => {
                let sv = self.servers(kind);
                let inflight = |p: u16| self.inflight.lock().unwrap().get(&p).copied().unwrap_or(0);
                let hot = sv.iter().any(|x| x.model.as_deref() == Some(model.as_str()) && !x.loading && !x.busy && inflight(x.port) == 0);
                let views: Vec<eta::JobView> = self.jobs.list.lock().unwrap().iter().filter(|j| j["kind"] == kind && matches!(j["state"].as_str(), Some("running" | "queued"))).map(|j| eta::JobView {
                    id: s(j, "id"), kind: kind.to_string(), method: s(j, "method"), model: self.eta_model(&s(j, "method"), &j["body"], &all), body: j["body"].clone(),
                    state: s(j, "state"), started: j["started"].as_f64(), order: j["order"].as_f64().or_else(|| j["created"].as_f64()).unwrap_or(0.0),
                }).collect();
                (hot, eta::ahead_s(&self.history, now(), &views, kind, exclude, sv.len()))
            }
            "llm" => {
                let hot = self.chat_loaded(&all).as_deref() == Some(model.as_str());
                (hot, if hot { Some(0.0) } else { None })
            }
            // the studio's queue is its own
            _ => {
                let up = self.video_daemon().is_some_and(|d| d.0.contains(&model));
                let hot = up && self.video_idle();
                (hot, if hot { Some(0.0) } else { None })
            }
        };
        self.history.eta(method, &model, b, hot, ahead)
    }

    /// `max_willing_to_wait_s` against the ETA, before anything is queued, loaded or evicted
    pub(crate) fn check_wait(&self, method: &str, b: &Value, max: f64) -> Result<(), (u16, String)> {
        eta::check_wait(&self.eta_for(method, b, None), max)
    }

    /// The error for a request withdrawn after `waited` s without starting (the ETA was unknown)
    pub(crate) fn wait_expired(&self, method: &str, b: &Value, max: f64, waited: f64) -> (u16, String) {
        eta::wait_expired(&self.eta_for(method, b, None), max, waited)
    }

    /// A finished work request into the history (a model is needed: none, nothing is recorded), and a run that
    /// answered (`result`) into the statistics (stats.rs: handed to the recorder, never waited for)
    pub(crate) fn record_work(&self, method: &str, b: &Value, model: &str, wait_s: f64, run_s: f64, outcome: &str, result: Option<&Value>) {
        self.history.record_work(method, b, model, wait_s, run_s, outcome);
        if outcome == "ok" && !model.is_empty() {
            let end = now();
            self.stats.door_run(model, method, b, result, (end - run_s, end, wait_s));
        }
    }

    /// The chat server's requests that ended since the last look, into the statistics (every chat, whichever way it
    /// came: llm.chat, /v1/chat/completions, the switcher, a describer's)
    pub(crate) fn ingest_chat(&self) {
        let Ok(req) = call_for(&Target::Unix(self.chat_socket()), "GET", "/internal_api/server/requests", None, 3) else { return };
        let all = self.models();
        let loaded = self.chat_loaded(&all);
        let model_of = |m: &str| if all.iter().any(|x| x["id"] == m) { Some(m.to_string()) } else { loaded.clone() };
        self.stats.chat_runs(&req, &model_of);
    }

    /// The clips the studio made (its records) into the statistics, each once (`statistics.clips.seen` beside the
    /// file: the ones already read); a clip's model the enabled video model of its engine
    pub(crate) fn ingest_clips(&self) {
        if !super::listening(self.o.ports.video) {
            return;
        }
        let Ok((200, v)) = crate::http::call_status(&self.target("video"), "POST", "/rpc/jobs.list", Some(&json!({"limit": 100})), 15) else { return };
        let all = self.models();
        let file = self.state_file.with_file_name("statistics.clips.seen");
        let mut seen: std::collections::BTreeSet<String> = std::fs::read_to_string(&file).unwrap_or_default().lines().map(str::to_string).collect();
        let mut rows: Vec<Value> = v["result"]["jobs"].as_array().cloned().unwrap_or_default();
        rows.reverse();
        let mut changed = false;
        for row in rows {
            let (Some(total), Some(name)) = (row["total"].as_f64(), row["file"].as_str()) else { continue };
            if !seen.insert(name.to_string()) {
                continue;
            }
            changed = true;
            let Some(id) = clip_model(&row, &all) else { continue };
            // ended when its file was written
            let at = row["mtime"].as_f64().unwrap_or_else(now);
            self.stats.record(super::stats::Run { model: id, kind: "video".into(), method: "video.generate".into(), started: Some(at - total), at,
                                                  metrics: super::stats::clip_metrics(&row) });
        }
        if changed {
            let _ = std::fs::write(&file, seen.into_iter().collect::<Vec<_>>().join("\n"));
        }
    }

    /// Queued jobs that will not start in time for their `max_willing_to_wait_s` are withdrawn: failed with
    /// wait_too_long - by the clock (waited past it), or by an updated ETA (the queue moved, a holder got busier)
    pub(crate) fn withdraw_waiting(&self) {
        let queued: Vec<Value> = self.jobs.list.lock().unwrap().iter().filter(|j| j["state"] == "queued" && j["body"]["max_willing_to_wait_s"].is_number()).cloned().collect();
        for j in queued {
            let (id, method, body) = (s(&j, "id"), s(&j, "method"), j["body"].clone());
            let max = body["max_willing_to_wait_s"].as_f64().unwrap_or(0.0);
            let waited = now() - j["created"].as_f64().unwrap_or_else(now);
            let e = self.eta_for(&method, &body, Some(&id));
            if !eta::late(&e, max, waited) {
                continue;
            }
            self.jobs.fail_queued(&id, &method, eta::withdrawn(&e, max, waited));
        }
    }
}

// ---- the scheduler's host: this box ----

/// The box as the scheduler crate's `Host`: the sampler, the servers, the clock
struct Sched<'a>(&'a Home);

impl Idleness for Sched<'_> {
    fn video_idle(&self) -> bool {
        self.0.video_idle()
    }
    fn chat_idle(&self) -> Option<String> {
        self.0.chat_idle()
    }
}

impl Host for Sched<'_> {
    fn now(&self) -> f64 {
        now()
    }
    fn sleep(&self, secs: f64) {
        std::thread::sleep(Duration::from_secs_f64(secs));
    }
    fn snapshot(&self) -> Snapshot {
        self.0.snapshot()
    }
    fn server(&self, kind: &str, port: u16) -> Option<Server> {
        let slot = self.0.slots(kind).iter().position(|p| *p == port)?;
        let (model, loading, busy) = self.0.server_at(port)?;
        let inflight = self.0.inflight.lock().unwrap().get(&port).copied().unwrap_or(0);
        let gpu = self.0.started_on.lock().unwrap().get(&port).copied();
        Some(Server { slot, port, model: Some(model).filter(|m| !m.is_empty()), loading, busy: busy || inflight > 0, inflight, gpu })
    }
    fn start(&self, kind: &str, id: &str, slot: usize, port: u16, gpu: usize) -> Result<(), (u16, String)> {
        self.0.start_at(kind, id, slot, port, gpu)
    }
    fn stop(&self, kind: &str, slot: usize, _port: u16, label: &str) -> Result<(), (u16, String)> {
        self.0.exec(label.to_string(), &[kind.into(), "stop".into(), "--slot".into(), slot.to_string()]).map(|_| ()).map_err(|e| (500, e))
    }
    fn free_video(&self, gpu: usize, for_id: &str) -> Result<(), (u16, String)> {
        call_for(&self.0.target("video"), "POST", "/internal_api/engine/unload", Some(&json!({"gpu": gpu})), 30).map_err(|e| (502, format!("the video daemon: {e}")))?;
        let (rid, log) = self.0.new_run(format!("video: GPU {gpu}'s idle worker let go, for {for_id}"));
        let _ = std::fs::write(log, "");
        self.0.finish(rid, 0);
        Ok(())
    }
    fn free_chat(&self, chat: &str) -> Result<(), (u16, String)> {
        self.0.unload(chat)
    }
    fn try_lock_kind<'a>(&'a self, kind: &str) -> Option<Box<dyn Guard + 'a>> {
        self.0.kind_lock.get(kind)?.try_lock().ok().map(|g| Box::new(g) as Box<dyn Guard + 'a>)
    }
    fn wait_loaded(&self, port: u16, id: &str) -> Result<(), (u16, String)> {
        self.0.wait_up(port, id)
    }
    fn note(&self, job: Option<&str>, stage: &str, why: &str) {
        self.0.note(job, stage, why);
    }
    fn cancelled(&self, job: &str) -> bool {
        self.0.job_cancelled(job)
    }
    fn learn_ask(&self, id: &str, err: &str, gpu: usize, want: u64, rest: bool) -> bool {
        self.0.learn_ask(id, err, gpu, want, rest)
    }
    fn barred(&self) -> Option<String> {
        self.0.box_taken()
    }
    fn barred_on(&self, g: usize) -> Option<String> {
        self.0.card_taken(g)
    }
}


/// A card's process (or a piece of work) that belongs to a job says whose: `job_title` and `job_label` (the names hardac1's
/// box uses). Nothing is added when the job is not known.
pub(crate) fn tag_job(p: &mut Value, job: Option<&(Value, Value)>) {
    if let (Some((title, label)), Some(o)) = (job, p.as_object_mut()) {
        o.insert("job_title".into(), title.clone());
        o.insert("job_label".into(), label.clone());
    }
}

/// The job a card's process is making: an image/audio/3D server by its `--port`, a video process by its card
pub(crate) fn job_of_proc(p: &Value, by_port: &std::collections::HashMap<String, (Value, Value)>, video: Option<&(Value, Value, Value)>) -> Option<(Value, Value)> {
    if let Some(j) = p["port"].as_str().and_then(|port| by_port.get(port)) {
        return Some(j.clone());
    }
    let (gpu, title, label) = video?;
    let on = p["gpus"].as_array()?.iter().any(|g| g.as_str().map(str::to_string) == Some(gpu.to_string().trim_matches('"').to_string()));
    (p["kind"] == "video" && on).then(|| (title.clone(), label.clone()))
}


/// A clip's model (its studio record's `engine`: INT8, Q8_0, COSMOS3, LTX ...): the enabled video model whose engine
/// name that is (crate::video::studio::queue::quant_of), else none - a clip of a model since removed is not recorded
fn clip_model(row: &Value, all: &[Value]) -> Option<String> {
    let engine = row["engine"].as_str().map(|e| e.trim().to_uppercase()).filter(|e| !e.is_empty()).unwrap_or_else(|| "INT8".into());
    all.iter().filter(|m| registry::kind_of(m) == "video" && m["enabled"] != false)
        .find(|m| crate::video::studio::queue::quant_of(&s(m, "id")).eq_ignore_ascii_case(&engine)).map(|m| s(m, "id"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_written_for_two_gpus_runs_on_the_one_there_is() {
        assert_eq!(on_hand(&[0, 1], 1), [0]);
        assert_eq!(on_hand(&[1], 1), [0], "its card is missing: the one there is");
        assert_eq!(on_hand(&[1], 2), [1]);
        assert_eq!(on_hand(&[0, 1], 2), [0, 1]);
        assert_eq!(on_hand(&[0, 1], 0), [0, 1], "the cards not known yet: as asked");
    }


    #[test]
    fn the_chat_model_unloads_after_idle_minutes_without_a_request() {
        let age = ages::Age { model: "q".into(), loaded_at: 1000.0, last_request_at: Some(1100.0), active: 0 };
        // 10 minutes after its last request, not before; none while it answers or with the idle unload off
        assert!(!chat_unload_due(&age, 1100.0 + 599.0, 10, false));
        assert!(chat_unload_due(&age, 1100.0 + 600.0, 10, false));
        assert!(chat_unload_due(&age, 1100.0 + 10351.0, 10, false), "idle for hours: due (it stayed up 10351 s)");
        assert!(!chat_unload_due(&age, 1100.0 + 10351.0, 10, true));
        assert!(!chat_unload_due(&age, 1100.0 + 10351.0, 0, false));
        // no request since it loaded: from when it loaded
        let fresh = ages::Age { last_request_at: None, ..age };
        assert!(!chat_unload_due(&fresh, 1000.0 + 599.0, 10, false) && chat_unload_due(&fresh, 1000.0 + 600.0, 10, false));
    }

    /// Card sizes as their drivers report them, MiB: an RTX 5070 and an RTX 3060 (12 GB), and the fake ones below
    const C5070: u64 = 12227;
    const C3060: u64 = 12288;

    #[test]
    fn a_card_memory_is_what_the_box_reports_never_a_guess() {
        let cards = json!([{"index": 0, "vram_total_mb": C5070}, {"index": 1, "vram_total_mb": C3060}, {"index": 2}]);
        let totals = totals_of(&cards);
        assert_eq!(totals, vec![(0, C5070), (1, C3060)]);
        assert_eq!(card_total(&totals, 1), Some(C3060));
        // a card not reported yet: the largest the box has, never an assumed size; none known: no cap at all
        assert_eq!(card_total(&totals, 2), Some(C3060));
        assert_eq!(card_total(&[], 0), None);
        assert_eq!(vouch_cap(None), u64::MAX);
        assert_eq!(vouch_cap(Some(C3060)), C3060 - MARGIN_MB - 512);
    }

    #[test]
    fn a_vouch_is_capped_by_each_cards_own_memory() {
        let img = json!({"id": "p", "kind": "image", "gpus": "0,1", "vram_gib": 11.9});
        let (two, _) = (vouch(&img, &[0, 1], None, 0, &|g| Some(if g == 0 { C5070 } else { C3060 })), ());
        assert_eq!(two.0[&0], C5070 - MARGIN_MB - 512);
        assert_eq!(two.0[&1], C3060 - MARGIN_MB - 512);
        // a video model takes its card less 4 GiB: an 8 GB card gets a smaller vouch than a 24 GB one, no fork
        let vid = json!({"id": "v", "kind": "video", "gpus": "0"});
        assert_eq!(vouch(&vid, &[0], None, 20_000, &|_| Some(8192)).0[&0], 8192 - 4096);
        assert_eq!(vouch(&vid, &[0], None, 20_000, &|_| Some(24576)).0[&0], 24576 - 4096);
        // a card not known: the files and 4 GiB
        assert_eq!(vouch(&vid, &[0], None, 20_000, &|_| None).0[&0], 24096);
        // what it was seen to take wins, still capped
        let seen: BTreeMap<usize, u64> = [(0, 99_999)].into();
        let (v, measured) = vouch(&img, &[0, 1], Some(&seen), 0, &|_| Some(C5070));
        assert!(measured && v[&1] == C5070 - MARGIN_MB - 512);
    }

    #[test]
    fn a_model_larger_than_its_cards_is_refused_not_tried() {
        let one = |gib: f64, gpus: &str| json!({"id": "m", "kind": "image", "gpus": gpus, "vram_gib": gib});
        let c = |t: u64| move |_: usize| Some(t);
        // 11.3 GiB (ACE-Step's peak) fits the 12 GB 3060, not an 8 GB card
        assert_eq!(cards_it_fits(&one(11.3, "1"), &[1], 0, &c(C3060)).unwrap(), vec![1]);
        let e = cards_it_fits(&one(11.3, "0"), &[0], 0, &c(8192)).unwrap_err();
        assert!(e.contains("cannot load on its cards") && e.contains("11.3 GiB on GPU 0, which holds 8.0 GiB"), "{e}");
        // a mixed pair: an image model loads whole on one of its cards - the one it fits
        let mixed = |g: usize| Some(if g == 0 { 8192 } else { 24576 });
        assert_eq!(cards_it_fits(&one(11.3, "0,1"), &[0, 1], 0, &mixed).unwrap(), vec![1]);
        // a split model spans its cards: one short card refuses it
        let mut split = one(11.3, "0,1");
        split["split"] = json!(true);
        assert!(cards_it_fits(&split, &[0, 1], 0, &mixed).is_err());
        // olmOCR-2's entry as pulled from the catalog (2026-12-22): its weights named as `file` and again as `files.model`;
        // counted once, 7.5 + 1.3 GiB over the two 12 GB cards fits (twice, it was refused as 12.6 GiB a card)
        let dir = std::env::temp_dir().join(format!("ns-olmocr-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (w, mm) = (dir.join("olmOCR-2-7B-1025-Q8_0.gguf"), dir.join("mmproj.gguf"));
        std::fs::File::create(&w).unwrap().set_len(8_098_523_680).unwrap();
        std::fs::File::create(&mm).unwrap().set_len(1_354_162_944).unwrap();
        let olm = json!({"id": "olmocr-2-7b-q8", "kind": "image", "gpus": "0,1", "split": true, "file": w,
                         "files": {"model": w, "mmproj": mm}});
        assert_eq!(files_mb(&olm), 7723 + 1291, "each file once");
        let twelve = |g: usize| Some(if g == 0 { 11_926 } else { 12_288 });
        assert_eq!(cards_it_fits(&olm, &[0, 1], files_mb(&olm), &twelve).unwrap(), vec![0, 1]);
        std::fs::remove_dir_all(&dir).unwrap();
        // its files are shared over its cards when no figure is given
        let files = json!({"id": "f", "kind": "image", "gpus": "0,1", "split": true});
        assert!(cards_it_fits(&files, &[0, 1], 2 * 7000, &c(C5070)).is_ok());
        assert!(cards_it_fits(&json!({"id": "f", "kind": "image", "gpus": "0"}), &[0], 14_000, &c(C5070)).is_err());
        // a card not known passes; a chat or video model, or one that streams its weights, sizes itself
        assert!(cards_it_fits(&one(40.0, "0"), &[0], 0, &|_| None).is_ok());
        assert!(cards_it_fits(&json!({"id": "x", "kind": "llm", "vram_gib": 40.0}), &[0], 0, &c(8192)).is_ok());
        let mut streams = one(40.0, "0");
        streams["streams"] = json!(true);
        assert!(cards_it_fits(&streams, &[0], 0, &c(8192)).is_ok());
    }

    #[test]
    fn every_model_card_that_runs_here_fits_the_5070_and_the_3060() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("model-cards");
        // the cards docs/models.md says are too big for these 12 GB cards ("won't run here"): refused, every other fits
        let models_md = std::fs::read_to_string(root.join("docs/models.md")).unwrap();
        let too_big = |id: &str| models_md.lines().any(|l| l.contains(&format!("`{id}`")) && l.contains("too big"));
        let totals = [(0usize, C5070), (1usize, C3060)];
        let mut n = 0;
        for kind in ["image", "audio", "model3d"] {
            for f in std::fs::read_dir(dir.join(kind)).unwrap().flatten() {
                let text = std::fs::read_to_string(f.path()).unwrap_or_default();
                // the card's top-level keys this needs, a line each (`key: value  # comment`)
                let top = |k: &str| text.lines().find_map(|l| l.strip_prefix(&format!("{k}:")))
                    .map(|v| v.split(" #").next().unwrap_or("").trim().trim_matches(|c| c == '\'' || c == '"').to_string());
                let (Some(gib), Some(gpus)) = (top("vram_gib").and_then(|v| v.parse::<f64>().ok()), top("gpus")) else { continue };
                let gs: Vec<usize> = gpus.split([',', '|']).filter_map(|g| g.trim().parse().ok()).collect();
                if gs.is_empty() {
                    continue;
                }
                let id = f.path().file_stem().unwrap().to_string_lossy().to_string();
                let m = json!({"id": id, "kind": kind, "vram_gib": gib, "split": top("split").as_deref() == Some("true"),
                               "streams": top("streams").as_deref() == Some("true")});
                n += 1;
                let fits = cards_it_fits(&m, &gs, 0, &|g| card_total(&totals, g));
                if too_big(&id) {
                    assert!(fits.is_err(), "{id}: docs/models.md says it is too big, but it would be tried");
                } else {
                    assert_eq!(fits.unwrap(), gs, "{id}");
                }
            }
        }
        assert!(n > 20, "only {n} cards checked: is the scan broken?");
    }

    /// A live conversation only (Haru-4B's card: speech [realtime, lockstep]): capabilities realtime and lockstep, no
    /// method (it is /v1/realtime, a WebSocket); a speech model that also converses keeps audio.speak
    #[test]
    fn a_lockstep_model_converses_and_speaks_nothing() {
        let (caps, methods) = capabilities(&json!({"id": "haru-4b", "kind": "audio", "arch": "haru", "speech": ["realtime", "lockstep"]}));
        assert_eq!((caps, methods), (vec!["realtime", "lockstep"], vec![]), "a live conversation only: no audio.speak");
        let (caps, methods) = capabilities(&json!({"id": "sophon", "kind": "audio", "arch": "sophon-realtime", "speech": ["clone", "realtime"]}));
        assert!(caps.contains(&"realtime") && caps.contains(&"speech") && methods.contains(&"audio.speak"), "{caps:?} {methods:?}");
        let (caps, _) = capabilities(&json!({"id": "voxcpm2", "kind": "audio", "arch": "voxcpm2", "speech": ["clone"]}));
        assert!(!caps.contains(&"realtime") && !caps.contains(&"lockstep"));
    }

    #[test]
    fn a_speech_model_whose_card_says_edit_edits() {
        let (caps, methods) = capabilities(&json!({"id": "zonos3-mini", "kind": "audio", "arch": "zonos3", "speech": ["voices", "clone", "edit"]}));
        assert!(caps.contains(&"speech_edit") && methods.contains(&"audio.edit") && methods.contains(&"audio.speak"));
        let (caps, methods) = capabilities(&json!({"id": "voxcpm2", "kind": "audio", "arch": "voxcpm2", "speech": ["clone"]}));
        assert!(!caps.contains(&"speech_edit") && !methods.contains(&"audio.edit"));
    }

    #[test]
    fn a_voice_isolator_isolates_and_speaks_nothing() {
        let (caps, methods) = capabilities(&json!({"id": "voice-isolator", "kind": "audio", "arch": "voiceisolator"}));
        assert_eq!(caps, vec!["isolate", "voice_isolation", "background", "48khz"]);
        assert_eq!(methods, vec!["audio.isolate"]);
        let (caps, _) = capabilities(&json!({"id": "voice-isolator-realtime", "kind": "audio", "arch": "voiceisolator"}));
        assert_eq!(caps, vec!["isolate", "voice_isolation", "background", "48khz", "causal", "lookahead"]);
    }

    #[test]
    fn a_recogniser_transcribes_and_speaks_nothing() {
        let (caps, methods) = capabilities(&json!({"id": "whisper-large-v3-turbo", "kind": "audio", "arch": "whisper"}));
        assert_eq!(methods, vec!["audio.transcribe"]);
        assert!(caps.contains(&"word_timestamps") && !caps.contains(&"speech"));
        let (_, methods) = capabilities(&json!({"id": "voxcpm2", "kind": "audio", "arch": "voxcpm2", "speech": ["clone"]}));
        assert!(methods.contains(&"audio.speak") && !methods.contains(&"audio.transcribe"));
    }

    #[test]
    fn qwen_image_2_1_makes_transparent_pictures_and_2512_does_not() {
        let (caps, _) = capabilities(&json!({"id": "qwen-image-2.1-q8", "kind": "image", "arch": "qwen-image-2.1"}));
        assert!(caps.contains(&"rgba") && caps.contains(&"generate"));
        let (caps, _) = capabilities(&json!({"id": "qwen-image-2512-q4km", "kind": "image", "arch": "qwen-image-2512"}));
        assert!(!caps.contains(&"rgba"));
    }

    #[test]
    fn a_clone_that_takes_a_style_is_voice_direction() {
        let (caps, _) = capabilities(&json!({"id": "voxcpm2", "kind": "audio", "arch": "voxcpm2", "speech": ["design", "clone", "direction"]}));
        assert!(caps.contains(&"voice_direction") && caps.contains(&"clone"));
        let (caps, _) = capabilities(&json!({"id": "qwen3-tts-base", "kind": "audio", "arch": "qwen3-tts", "speech": ["clone"]}));
        assert!(!caps.contains(&"voice_direction"));
    }

    #[test]
    fn a_card_lists_every_video_engine_and_chat_model_it_may_run_and_counts_one_of_each() {
        // 2026-11-02: the card showed the one that counted, the tie between two equal engines was broken differently on each
        // card, and the user looking at the second GPU could not see LTX at all
        let m = |id: &str, kind: &str, a: u64, b: u64, state: &str| json!({"id": id, "kind": kind, "enabled": true, "state": state,
            "vouch_mb": {"0": a, "1": b}, "headroom_mb": {"0": 0, "1": 0}, "headroom_given": false, "measured": false});
        let models = vec![
            m("minimax-h3-q4km", "video", 10179, 10179, "ready"),
            m("ltx-2.5-dev", "video", 10179, 9960, "ready"),
            m("qwen-chat", "llm", 10240, 10240, "unloaded"),
            m("qwen-chat-long", "llm", 10240, 6882, "unloaded"),
            m("voxcpm2-int8", "audio", 4228, 4228, "unloaded"),
        ];
        let mut cards = json!([{"index": 0, "vram_total_mb": 12227}, {"index": 1, "vram_total_mb": 12288}]);
        Home::vouch_cards(&mut cards, &models);
        for c in cards.as_array().unwrap() {
            let list = c["vouched"].as_array().unwrap();
            let ids = |counted: bool| list.iter().filter(|v| v["counted"] == counted).map(|v| v["model"].as_str().unwrap().to_string()).collect::<Vec<_>>();
            for id in ["minimax-h3-q4km", "ltx-2.5-dev", "qwen-chat", "qwen-chat-long", "voxcpm2-int8"] {
                assert!(list.iter().any(|v| v["model"] == id), "card {} lists {id}", c["index"]);
            }
            assert_eq!(ids(true).len(), 3, "the voice model, one video engine and one chat model are counted: {:?}", ids(true));
            assert_eq!(ids(false).len(), 2, "the other engine and the other chat model are listed, not counted");
            let counted: u64 = list.iter().filter(|v| v["counted"] == true).map(|v| v["mb"].as_u64().unwrap()).sum();
            assert_eq!(c["vouched_mb"].as_u64().unwrap(), counted, "the total is what is counted");
        }
        // the second card: H3 is the larger there, so it counts and LTX is the alternative, still on the list
        let second = cards[1]["vouched"].as_array().unwrap();
        let ltx = second.iter().find(|v| v["model"] == "ltx-2.5-dev").unwrap();
        assert_eq!((ltx["counted"].clone(), ltx["of"].clone()), (json!(false), json!(2)));
    }

    #[test]
    fn a_chat_model_split_over_every_card_has_no_choice_of_cards() {
        let cards = vec![
            json!({"id": "glm-5.3-flash-uncensored", "kind": "llm", "gpus": "all"}),
            json!({"id": "qwen3.8-27b-q8", "kind": "llm", "gpus": "0"}),
            json!({"id": "breeze-tts-2", "kind": "audio", "gpus": "all"}),
        ];
        // the registry entry may say one card (set before): the model card decides
        assert!(spans_all(&json!({"id": "glm-5.3-flash-uncensored", "kind": "llm", "gpus": "0"}), &cards));
        // a variant registered under its own id, its card named by `catalog`
        assert!(spans_all(&json!({"id": "glm-128k", "catalog": "glm-5.3-flash-uncensored", "kind": "llm"}), &cards));
        assert!(!spans_all(&json!({"id": "qwen3.8-27b-q8", "kind": "llm"}), &cards), "a one-card chat model");
        assert!(!spans_all(&json!({"id": "breeze-tts-2", "kind": "audio"}), &cards), "an audio model's all is where its copies may go");
        assert!(!spans_all(&json!({"id": "my-own", "kind": "llm", "gpus": "all"}), &cards), "no model card: a choice");
    }

    #[test]
    fn a_pinned_model_is_started_without_the_idle_exit() {
        assert_eq!(idle_exit_args(10, false), vec!["--idle-exit", "600"]);
        assert!(idle_exit_args(10, true).is_empty());
        assert!(idle_exit_args(0, false).is_empty());
    }

    #[test]
    fn the_pin_is_in_the_entry_and_out_of_the_lora_free_ids() {
        assert!(registry::pinned(&json!({"id": "a", "pinned": true})));
        assert!(!registry::pinned(&json!({"id": "a", "pinned": false})));
        assert!(!registry::pinned(&json!({"id": "a"})), "an entry from before pins is not pinned");
        assert!(!registry::pinned(&json!({"id": "a", "pinned": "yes"})));
    }

    fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn the_daemon_is_applied_first_when_an_enabled_engine_is_missing() {
        let all = vec![json!({"id": "minimax-h3", "kind": "video"}), json!({"id": "ltx2", "kind": "video", "enabled": true}),
                       json!({"id": "old", "kind": "video", "enabled": false}), json!({"id": "x", "kind": "image"})];
        let want = video_enabled(&all);
        assert_eq!(want, ids(&["minimax-h3", "ltx2"]));
        // not running
        assert!(video_missing(&want, None));
        // running without ltx2 (it was enabled after the daemon started)
        assert!(video_missing(&want, Some(&ids(&["minimax-h3"]))));
        // running with them (an extra one is video_apply's business, not a request's)
        assert!(!video_missing(&want, Some(&ids(&["ltx2", "minimax-h3", "old"]))));
        // no video model enabled: nothing to apply, the request is refused as it was
        assert!(!video_missing(&[], None));
    }

    #[test]
    fn the_daemons_first_model_is_h3_when_enabled() {
        assert_eq!(video_engines(&ids(&["ltx2", "minimax-h3"])), ("minimax-h3".to_string(), ids(&["ltx2"])));
        assert_eq!(video_engines(&ids(&["ltx2"])), ("ltx2".to_string(), vec![]));
        assert_eq!(video_engines(&[]), (String::new(), vec![]));
    }

}

/// Why a model is not placed yet: no room (waited for up to the room wait), or a GPU run holding its cards (a job
/// waits for it as long as it lasts)
pub(crate) enum Wait {
    Room(String),
    Taken(String),
}
