//! The API on :8000.
//!
//! - `POST /rpc/<kind>.<method>`: H3's rules - POST only, one fixed route a method, every variable in the JSON body (no
//!   path variables, no query strings); the answer `{"ok": true, "result": ...}` or `{"ok": false, "error": {"code",
//!   "message", "retryable", "status", "method", "field"}}` - the body says it all: every /rpc answer is HTTP 200,
//!   errors too (error.status carries the number by convention), so another transport can carry the same envelope;
//!   only the file routes (/v1/.../files/...) use HTTP statuses. Kinds: `system` (the box: models, enabling, loading), `llm`, `image`, `audio`,
//!   `video` (the studio's methods, `video.generate` ...). Every kind but system has `describePromptGuideMD {model}`.
//! - The OpenAI-compatible routes (`/v1/models`, `/v1/chat/completions`, `/v1/images/generations`, `/v1/images/edits`,
//!   `/v1/audio/speech` and the files they link) - passed to the switcher or the kind's server, which is started for
//!   the model the request names first.
//! - Both want `Authorization: Bearer <token>`. `GET /openapi.yml` (open) describes the methods of the kinds that have
//!   an enabled model.

use std::sync::Arc;

use serde_json::{json, Map, Value};

use super::life::s;
use super::{now, Home};
use crate::http::{self, call_for, Conn, Request};
use super::registry;
use super::spec;

// The methods are declared in methods.rs: each its #[rpc] handler with its typed request (rpcgen); the table,
// the document's operations and the wfe client are made from them.
use super::methods::{self as table, Method};

pub(crate) mod openai;

/// system.version's api: raised when an answer changes in a way an old client misreads
const API_VERSION: u32 = 3;

/// What this build does, by names a client can test for (system.version); names are added, never reused
const FEATURES: &[&str] = &[
    "system.busy", "system.busy.cards", "system.busy.slots", "system.ping", "system.version", "system.files.stat", "system.files.delete", "system.files.get", "system.unload.force_when_idle", "image.svg", "audio.speak.voices",
    "jobs.image", "jobs.audio", "jobs.cancel.label", "reentrant_id",
    "video.frames", "video.chain", "video.soundtrack", "video.priority", "video.cancel.label", "video.queue.move", "video.queue.remove", "video.engines.inputs",
    "video.negative_prompt.ignored", "image.canvases", "image.cancel", "spec.open",
    "image.edit.strength", "audio.speak.continue_from", "video.preview", "system.busy.parallel",
    "errors.retryable", "errors.no_room", "jobs.precheck", "image.info.steps", "image.generate.init_image", "image.edit.reference",
    "video.failure", "video.gpu", "video.engines.ignored", "audio.speak.precheck.voice", "jobs.cancel.reentrant_id", "rpc.errors.body", "audio.transcribe", "image.upscale", "video.upscale", "image.vectorize", "image.svg_fit", "image.svg_generate", "image.remove_background", "image.layers", "jobs.result_gone",
    "rpc.http200", "result.run", "models.capabilities", "system.cards", "jobs.list", "jobs.status.one", "jobs.queue", "jobs.priority", "jobs.held",
    "jobs.stage", "uploads", "voices.owner", "voices.ready", "room.free_idle", "room.wait", "llm.no_room", "llm.keep_up_s",
    "system.maintenance", "system.restart_when_idle", "system.drain_and_shutdown", "errors.draining", "errors.maintenance", "jobs.model3d", "model3d.generate", "model3d.rig", "model3d.upload.mesh",
    "system.drives", "system.move",
    // 2026-11-02: H3's `speed` (pika-flex); a job's `title`; YuE2: a plan-only run, `truncated` on the answer's run, seconds to 900
    "video.speed", "video.multi_guide", "jobs.title", "audio.yue2.plan_only", "audio.truncated",
    // 2026-11-23: a recording's voice isolated (Inworld's Voice Isolator: the voice and the rest)
    "audio.isolate",
    // 2026-11-11: video.control - a clip turned into a ControlNet control video (canny edges, gray), for control_video
    "video.control", "video.control.canny", "video.control.gray",
    // 2026-11-11: video.control's depth - a depth model's job in the image queue (Depth Anything V2 Small)
    "video.control.depth",
    // 2026-11-11: a picture to the prompt that draws it (a chat model's vision tower); think_budget 0 on the chat routes
    "image.describe", "llm.think_budget",
    // 2026-11-11: image.describe's describer (best, native or an id) and image.describers: the image models' own text
    // encoders that read pictures (Qwen3-VL-8B from Qwen-Image 2.1's files, Qwen3-VL-4B from P-H3-Image's)
    "image.describe.describer", "image.describers",
    // 2026-11-11: YuE2's instrumental covers (the `instrumental` option: a recording's lead played, not sung)
    "audio.yue2.instrumental",
];

/// Qwen-Image's sizes: its training buckets (multiples of 16) and the guide's defaults
const IMAGE_CANVASES: &[(u32, u32, &str, &str)] = &[
    (1024, 1024, "1:1", "the default"), (1328, 1328, "1:1", "the model's own square, the largest trained"),
    (1344, 768, "16:9", ""), (768, 1344, "9:16", ""), (1664, 928, "16:9", "the model's own wide"), (928, 1664, "9:16", "the model's own tall"),
    (1152, 864, "4:3", ""), (864, 1152, "3:4", ""), (1472, 1104, "4:3", "the model's own 4:3 (1472 x 1140 there, 1104 here: multiples of 16)"),
    (1104, 1472, "3:4", ""), (1248, 832, "3:2", ""), (832, 1248, "2:3", ""), (1584, 1056, "3:2", "the model's own 3:2"), (1056, 1584, "2:3", ""),
    (512, 512, "1:1", "a quick draft"),
];

/// The methods nextsycl answers that are declared here (their fields, answers and errors as nextsycl's, in the spec)
/// but not ported to CUDA yet: why, for the caller (501 not_implemented, not retryable). A method leaves this list
/// when its port lands; system.version names only the kinds that are on, so a client sees none of them there.
fn not_ported(m: &Method) -> Option<&'static str> {
    // none now: the 3D engines and the drives landed (2026-10-17)
    let _ = m;
    None
}

pub(crate) fn code_of(status: u16) -> &'static str {
    match status {
        400 => "invalid_params",
        401 => "unauthorized",
        404 => "not_found",
        499 => "cancelled",
        501 => "not_implemented",
        409 => "conflict",
        502 => "unavailable",
        503 => "no_room",
        504 => "timeout",
        _ => "internal",
    }
}

/// Whether the same call may succeed later unchanged: the box was busy or a server did not answer (not a bad value,
/// a missing or disabled model, a cancel)
pub(crate) fn retryable(status: u16, code: &str) -> bool {
    matches!(status, 502..=504) || code == "busy" || code == "maintenance" || code == "draining" || code == "cards_taken"
}

/// An error's body: code, message, whether to retry, and the status as a number (the same as the HTTP one, so a
/// client - or another transport - needs only the body)
pub(crate) fn error_of(status: u16, m: &str) -> Value {
    let code = code_of(status);
    json!({"code": code, "message": m, "retryable": retryable(status, code), "status": status})
}

/// An /rpc error in full: error_of with the method, the request key at fault when the message starts with one
/// ("steps 8: ...", "images[0]: ...", "voice bogus: ..."), and a code of its own where the status's is too broad
pub(crate) fn rpc_error(method: &str, status: u16, code: Option<&str>, m: &str) -> Value {
    // a request that would not start in the time the caller will wait (history.rs): its own code and the ETA
    if let Some((fields, words)) = super::rsvp::wait_untag(m) {
        let mut e = rpc_error(method, status, Some("wait_too_long"), &words);
        e["retryable"] = json!(true);
        if let (Some(o), Some(f)) = (e.as_object_mut(), fields.as_object()) {
            o.extend(f.clone());
        }
        return e;
    }
    // a model a card offers that is not downloaded (pulls.rs): its own code and what fetches it
    if let Some((fields, words)) = super::pulls::untag(m) {
        let mut e = rpc_error(method, status, Some("model_not_downloaded"), &words);
        if let (Some(o), Some(f)) = (e.as_object_mut(), fields.as_object()) {
            o.extend(f.clone());
        }
        return e;
    }
    // a message that names its field whatever its first word (describe.rs: describer native's refusal starts "target ...")
    if let Some((field, words)) = super::describe::field_untag(m) {
        let mut e = rpc_error(method, status, code, words);
        e["field"] = json!(field);
        return e;
    }
    let mut e = error_of(status, m);
    // a job refused with queue: false says "busy: ..." (as video's busy)
    let code = code.or_else(|| (status == 409 && m.starts_with("busy:")).then_some("busy"))
        .or_else(|| m.starts_with("cards taken:").then_some("cards_taken"));
    if let Some(c) = code {
        e["code"] = json!(c);
        e["retryable"] = json!(retryable(status, c));
    }
    // a GPU run holds the cards (crate::gpulock): when to try again
    if e["code"] == "cards_taken" {
        e["retry_after_s"] = json!(crate::gpulock::RETRY_AFTER_S);
    }
    e["method"] = if method.is_empty() { Value::Null } else { json!(method) };
    e["field"] = field_of(method, m).map_or(Value::Null, |f| json!(f));
    e
}

/// The request key a message names first, when it is one of the method's fields
fn field_of(method: &str, m: &str) -> Option<String> {
    let (kind, name) = method.split_once('.')?;
    let me = table::methods().iter().find(|x| x.kind == kind && x.name == name)?;
    let first: String = m.trim_start_matches('"').chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
    let names = || me.fields.iter().map(|f| f.name.as_str()).chain(["strength", "image", "reference", "continue_from"]);
    // a field the message says is needed wins over its first word ("image.generate needs \"prompt\"" starts with
    // image, a field too): the fields' order is no longer what decided it
    names().find(|f| m.contains(&format!("needs \"{f}\""))).or_else(|| names().find(|f| first == *f)).map(str::to_string)
}

type Fail = (u16, String);

/// A call to a kind's server whose failure keeps that server's status (a 400 stays a 400); 502 when it does not answer
pub(crate) fn relay(t: &crate::http::Target, method: &str, path: &str, body: Option<&Value>, secs: u64) -> Result<Value, Fail> {
    match http::call_status(t, method, path, body, secs) {
        Ok((200, v)) => Ok(v),
        Ok((st, v)) => Err((st, v["error"]["message"].as_str().or_else(|| v["error"].as_str()).unwrap_or("request failed").to_string())),
        Err(e) => Err((502, e)),
    }
}

impl Home {
    fn authorized(&self, req: &Request) -> bool {
        http::header(&req.head, "authorization").is_some_and(|h| h.trim().strip_prefix("Bearer ").is_some_and(|t| t.trim() == self.token))
            // a browser's WebSocket cannot set headers: the token as a sub-protocol (OpenAI Realtime's convention)
            || (http::is_upgrade(&req.head) && http::header(&req.head, "sec-websocket-protocol")
                .is_some_and(|p| p.split(',').any(|x| x.trim().strip_prefix("openai-insecure-api-key.").is_some_and(|t| t == self.token))))
    }

    pub(crate) fn api(self: &Arc<Self>, mut s: Conn, req: Request) {
        let rpc = req.path.starts_with("/rpc/");
        let method = req.path.strip_prefix("/rpc/").unwrap_or("").to_string();
        // an OpenAI-style error; a model not downloaded says so (code model_not_downloaded, its size, the call)
        let openai_error = |st: u16, m: &str| match super::pulls::untag(m) {
            Some((f, words)) => {
                let mut e = json!({"message": words, "type": "model_not_downloaded", "code": "model_not_downloaded"});
                if let (Some(o), Some(f)) = (e.as_object_mut(), f.as_object()) {
                    o.extend(f.clone());
                }
                json!({"error": e})
            }
            None => json!({"error": {"message": m, "type": if st == 401 { "invalid_api_key" } else { "invalid_request_error" }}}),
        };
        let fail_as = |s: &mut Conn, st: u16, code: Option<&str>, m: String| {
            if rpc {
                // HTTP 200: the envelope is the answer, error.status keeps the number
                http::respond(s, 200, &json!({"ok": false, "error": rpc_error(&method, st, code, &m)}));
            } else {
                http::respond(s, st, &openai_error(st, &m));
            }
        };
        let fail = |s: &mut Conn, st: u16, m: String| {
            if rpc {
                fail_as(s, st, None, m);
            } else {
                http::respond(s, st, &openai_error(st, &m));
            }
        };
        if !self.authorized(&req) {
            return fail(&mut s, 401, "Authorization: Bearer <token> (the token is on the page's API tab)".into());
        }
        // the two non-JSON methods: raw bytes in (blob.upload) or out (blob.download), POST like every method, errors the envelope (blob.rs)
        if rpc && req.method == "POST" && !req.target.contains('?') {
            let asked = &req.path["/rpc/".len()..];
            let done = if asked.eq_ignore_ascii_case("blob.upload") {
                Some(self.blob_upload(&mut s, &req))
            } else if asked.eq_ignore_ascii_case("blob.download") {
                Some(self.blob_download(&mut s, &req))
            } else {
                None
            };
            match done {
                Some(Ok(())) => return,
                Some(Err((st, code, m))) => return fail_as(&mut s, st, Some(code), m),
                None => {}
            }
        }
        // maintenance: what would start work refused with the notice (maint.rs)
        if self.maintenance_refused(&mut s, &req) {
            return;
        }
        // a drain for a restart: the same, 503 draining (restart.rs)
        if self.drain_refused(&mut s, &req) {
            return;
        }
        if rpc {
            if req.method != "POST" || req.target.contains('?') {
                return fail_as(&mut s, 400, Some("invalid_request"), "POST only, every variable in the JSON body (no query strings)".into());
            }
            let body: Value = if req.body.is_empty() { json!({}) } else {
                match serde_json::from_slice(&req.body) {
                    Ok(v @ Value::Object(_)) => v,
                    _ => return fail_as(&mut s, 400, Some("invalid_request"), "the body must be a JSON object".into()),
                }
            };
            // a method's name in any case: the one the table declares (image.generate for IMAGE.Generate)
            let asked = &req.path["/rpc/".len()..];
            let name = table::find(asked).map(|m| m.full()).unwrap_or(asked);
            // a video method's pictures, clips and sounds sent as blobs: put in the clips directory under a name (blob.rs)
            let resolved = match self.video_inputs(name, &body) {
                Ok(r) => r,
                Err((st, m)) => return fail(&mut s, st, m),
            };
            let body = resolved.unwrap_or(body);
            if let Some((_, v)) = self.studio_rpc(name, &body, req.host.as_deref().unwrap_or("localhost:8000")) {
                return http::respond(&mut s, 200, &v);
            }
            match self.rpc(name, &body) {
                Ok(v) => {
                    // the files an answer links, as the caller reaches them (through here: /v1/.../files/...)
                    let host = req.host.clone().unwrap_or_else(|| "localhost:8000".into());
                    let v: Value = serde_json::from_str(&v.to_string().replace("http://nextcuda/", &format!("http://{host}/"))).unwrap_or(v);
                    http::respond(&mut s, 200, &json!({"ok": true, "result": v}))
                }
                Err((st, m)) => fail(&mut s, st, m),
            }
            return;
        }
        // the OpenAI-compatible routes: openai.rs's table
        let mut cx = crate::page::Cx { s, req, cors: String::new() };
        if let Err((st, m)) = openai::serve(self, &mut cx) {
            fail(&mut cx.s, st, m);
        }
    }

    /// The kinds with an enabled model (system always)
    pub(super) fn kinds_on(&self, all: &[Value]) -> Vec<&'static str> {
        let mut v = vec!["system", "blob"];
        for k in ["llm", "image", "audio", "video", "model3d"] {
            if all.iter().any(|m| registry::kind_of(m) == k && m["enabled"] != false) {
                v.push(k);
            }
        }
        v
    }

    /// A kind's model for a request: the one it names (enabled, of the kind), else the loaded one, else the first
    /// enabled
    pub(super) fn pick(&self, kind: &str, body: &Value, all: &[Value]) -> Result<String, Fail> {
        let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == kind && m["enabled"] != false).collect();
        if let Some(id) = body["model"].as_str().filter(|x| !x.is_empty()) {
            return match all.iter().find(|m| m["id"] == id) {
                Some(m) if registry::kind_of(m) != kind => Err((400, format!("{id} is a {} model, not {kind}", registry::kind_of(m)))),
                Some(m) if m["enabled"] == false => Err((409, format!("{id} is disabled (system.enable)"))),
                Some(_) => Ok(id.to_string()),
                // a card's model not here yet: refused (409 model_not_downloaded), or with NS_AUTO_PULL fetched first -
                // a job's request id lets it say so while it waits
                None if self.not_downloaded(id).is_some() => self.need_downloaded(id, body["request_id"].as_str(), true).map(|_| id.to_string()),
                None => Err((404, format!("no model {id} (system.models)"))),
            };
        }
        let loaded = self.loaded_of(kind);
        loaded.into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
            .ok_or_else(|| (409, format!("no {kind} model is enabled (system.enable)")))
    }

    /// The saved voices (beside the audio server's output: NS_AUDIO_OUT)
    pub(crate) fn voices(&self) -> crate::voices::Library {
        let out = self.o.cfg.get("NS_AUDIO_OUT").unwrap_or_else(|| format!("{}/.local/share/nextcuda/audio", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())));
        crate::voices::Library::of(std::path::Path::new(&out))
    }

    /// The upscaler for image.upscale / video.upscale: the one named (it must upscale), else - by the variant asked
    /// (waifu2x's are models-*) - the loaded or first enabled one of that family, else any
    pub(super) fn upscaler_for(&self, b: &Value, all: &[Value]) -> Result<String, Fail> {
        if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
            let id = self.pick("image", b, all)?;
            if all.iter().any(|m| m["id"] == id.as_str() && !upscales(m)) {
                return Err((400, format!("{id} draws pictures; upscaling needs an upscaler (real-esrgan, waifu2x, flashvsr)")));
            }
            return Ok(id);
        }
        let want = match b["variant"].as_str() {
            Some(v) if v.starts_with("models-") => Some("waifu2x"),
            // the video super-resolution models' variants name their model
            Some(v) if v.starts_with("flashvsr") => Some("flashvsr"),
            Some(v) if v.starts_with("seedvr2") => Some("seedvr2"),
            Some(v) if !v.is_empty() => Some("realesrgan"),
            _ => None,
        };
        let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "image" && m["enabled"] != false && upscales(m)
            && want.is_none_or(|a| s(m, "arch") == a)).collect();
        self.loaded_of("image").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
            .ok_or_else(|| (409, format!("no upscaler{} is enabled (system.enable real-esrgan / waifu2x)", want.map(|a| format!(" ({a})")).unwrap_or_default())))
    }

    /// The voice isolator for audio.isolate: the one named (it must isolate), else the loaded or first enabled one
    pub(super) fn isolator(&self, b: &Value, all: &[Value]) -> Result<String, Fail> {
        let isolates = |m: &Value| s(m, "arch") == "voiceisolator";
        if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
            let id = self.pick("audio", b, all)?;
            if all.iter().any(|m| m["id"] == id.as_str() && !isolates(m)) {
                return Err((400, format!("{id} does not isolate voices; audio.isolate needs a voice isolator (voice-isolator)")));
            }
            return Ok(id);
        }
        let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "audio" && m["enabled"] != false && isolates(m)).collect();
        self.loaded_of("audio").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
            .ok_or_else(|| (409, "no voice isolator is enabled (nextcuda models pull voice-isolator; system.enable voice-isolator)".to_string()))
    }

    /// The recogniser for audio.transcribe: the one named (it must listen), else the loaded or first enabled one
    pub(super) fn recogniser(&self, b: &Value, all: &[Value]) -> Result<String, Fail> {
        let listens = |m: &Value| s(m, "arch") == "whisper";
        if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
            let id = self.pick("audio", b, all)?;
            if all.iter().any(|m| m["id"] == id.as_str() && !listens(m)) {
                return Err((400, format!("{id} makes sound; audio.transcribe needs a recogniser (whisper-large-v3-turbo)")));
            }
            return Ok(id);
        }
        let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "audio" && m["enabled"] != false && listens(m)).collect();
        self.loaded_of("audio").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
            .ok_or_else(|| (409, "no recogniser is enabled (system.enable whisper-large-v3-turbo)".to_string()))
    }

    /// The speech model for a request that names none (or names one not registered): one that clones for a saved
    /// voice or a recording, the built-in voices' for a voice, the voice-design one for instructions alone; the
    /// loaded one first
    pub(super) fn speech_model(&self, b: &Value, all: &[Value]) -> Result<String, Fail> {
        // one named that is here, or a card's not downloaded yet (pick refuses or fetches it)
        if b["model"].as_str().is_some_and(|m| all.iter().any(|x| x["id"] == m) || self.not_downloaded(m).is_some()) {
            return self.pick("audio", b, all);
        }
        let voice = s(b, "voice");
        let cloned = !s(b, "ref_audio").is_empty() || !s(b, "continue_from").is_empty() || (!voice.is_empty() && self.voices().get(&voice).is_some());
        // several speakers' recordings (a "Speaker N:" script): a model that takes them (VibeVoice)
        let need = if b["speakers"].as_array().is_some_and(|a| !a.is_empty()) {
            "speakers"
        } else if cloned && !s(b, "instructions").is_empty() {
            "direction"
        } else if cloned {
            "clone"
        } else if !voice.is_empty() {
            "voices"
        } else if !s(b, "instructions").is_empty() {
            "design"
        } else {
            ""
        };
        // a saved voice without its transcript: not a model that clones only with one
        let untold = !voice.is_empty() && self.voices().get(&voice).is_some_and(|v| v["text"].as_str().is_none_or(|t| t.trim().is_empty()));
        let able = |need: &str| -> Vec<String> {
            all.iter()
                .filter(|m| registry::kind_of(m) == "audio" && m["enabled"] != false)
                .filter(|m| m["speech"].as_array().is_some_and(|a| need.is_empty() || a.iter().any(|x| x == need)))
                .filter(|m| !(untold && needs_text(all, &m["id"])))
                .map(|m| s(m, "id")).collect()
        };
        let mut can = able(need);
        // one of OpenAI's voice names (alloy, nova ...): a model with built-in voices speaks it as one of them, and
        // without one any speech model speaks it in its own voice
        if can.is_empty() && need == "voices" && crate::audio::stream::openai_voice(&voice, &[]).is_some() {
            can = able("");
        }
        let loaded = self.loaded_of("audio");
        loaded.into_iter().find(|l| can.contains(l)).or_else(|| can.first().cloned()).ok_or_else(|| {
            (409, match need {
                "clone" => "no enabled speech model clones a voice (system.enable qwen3-tts-base)".to_string(),
                "direction" => "no enabled speech model directs a cloned voice by instructions (system.enable breeze-tts-2 or voxcpm2)".to_string(),
                "design" => "no enabled speech model designs a voice (system.enable qwen3-tts-design)".to_string(),
                "voices" => "no enabled speech model has built-in voices (system.enable qwen3-tts-custom)".to_string(),
                _ => "no speech model is enabled (system.enable qwen3-tts-custom ...)".to_string(),
            })
        })
    }

    /// audio.voices.design: the voice-design model reads a sample in the voice described, which is saved
    fn design_voice(self: &Arc<Self>, b: &Value, all: &[Value]) -> Result<Value, Fail> {
        let name = s(b, "name");
        crate::voices::check_name(&name).map_err(|e| (400, e))?;
        let lib = self.voices();
        if lib.get(&name).is_some() && b["replace"] != true {
            return Err((409, format!("a voice {name:?} exists already (replace: true)")));
        }
        self.owned(&name, b)?;
        let lang = b["language"].as_str().filter(|l| !l.is_empty());
        let text = b["text"].as_str().filter(|t| !t.trim().is_empty()).map(str::to_string)
            .or_else(|| crate::voices::design_text(lang).map(str::to_string))
            .ok_or_else(|| (400, format!("text: what the sample says (no default line in {})", lang.unwrap_or("that language"))))?;
        let id = self.speech_model(&json!({"model": b["model"], "instructions": s(b, "instructions")}), all)?;
        let t = self.ensure(&id)?;
        let mut q = json!({"model": id, "input": text, "instructions": s(b, "instructions"), "response_format": "url"});
        for k in ["language", "seed", "options"] {
            if b.get(k).is_some_and(|v| !v.is_null()) {
                q[k] = b[k].clone();
            }
        }
        let r = relay(&t, "POST", "/v1/audio/speech", Some(&q), 600)?;
        let url = r["data"][0]["url"].as_str().ok_or_else(|| (502, format!("the speech server answered {r}")))?;
        let file = lib.dir.parent().map(|d| d.join(url.rsplit('/').next().unwrap_or(""))).unwrap_or_default();
        let bytes = std::fs::read(&file).map_err(|e| (500, format!("{}: {e}", file.display())))?;
        let seed = r["nextsycl"]["seed"].clone();
        let mut v = lib.add(&name, &bytes, Some(&text), Some(&s(b, "instructions")), lang, "design", &format!("designed by {id}, seed {seed}"), b["replace"] == true)
            .map_err(|e| (400, e))?;
        if let Some(owner) = b["owner"].as_str().filter(|o| !o.trim().is_empty()) {
            v = lib.tag(&name, "owner", json!(owner.trim())).map_err(|e| (500, e))?;
        }
        Ok(json!({"voice": v, "sample": format!("http://nextcuda/v1/audio/voices/{name}.wav"), "seed": seed}))
    }

    /// The method a name calls, its body's required fields there, its kind enabled
    fn checked(&self, name: &str, b: &Value, all: &[Value]) -> Result<&'static Method, Fail> {
        let Some(m) = table::find(name) else {
            return Err((404, format!("no method {name} (GET /openapi.yml)")));
        };
        for f in m.fields.iter().filter(|f| !f.optional) {
            if b.get(&f.name).is_none_or(Value::is_null) {
                return Err((400, format!("{name} needs \"{}\"", f.name)));
            }
        }
        if b.get("rsvp_s").is_some_and(|v| !v.is_null() && !v.as_f64().is_some_and(|x| x >= 0.0)) {
            return Err((400, "rsvp_s: seconds, 0 or more".into()));
        }
        // the known fields' types (a string where a number goes ...): the request struct's own check
        (m.check)(b).map_err(|e| (400, format!("{name}: {}", e.0)))?;
        if let Some(why) = not_ported(m) {
            return Err((501, format!("{name}: {why}")));
        }
        // a model named that a card offers and is not downloaded: refused now (409 model_not_downloaded), or with
        // NS_AUTO_PULL its download started and the request let through (its kind is on once it lands; pick waits)
        if !matches!(m.kind, "system" | "blob") {
            if let Some(id) = b["model"].as_str().filter(|id| !all.iter().any(|x| x["id"] == *id) && self.not_downloaded(id).is_some()) {
                self.need_downloaded(id, None, false)?;
                return Ok(m);
            }
        }
        if !self.kinds_on(all).contains(&m.kind) {
            return Err((409, format!("no {} model is enabled (system.enable)", m.kind)));
        }
        Ok(m)
    }

    /// A studio method (video.*, but upload and the guide): the studio's answer as it gave it - its status and error
    /// code (busy, not_running ...) - with the files it names as URLs through here
    fn studio_rpc(&self, name: &str, b: &Value, host: &str) -> Option<(u16, Value)> {
        // video.upscale and video.inpaint are the image servers' (an upscaler's, an inpainting model's job), not the studio's;
        // so is video.control's depth
        let method = name.strip_prefix("video.").filter(|m| !matches!(*m, "upload" | "describePromptGuideMD" | "upscale" | "inpaint"))?;
        if super::control::by_model(name, b) {
            return None;
        }
        let all = self.models();
        let envelope = |st: u16, m: String| (st, json!({"ok": false, "error": rpc_error(name, st, None, &m)}));
        if let Err((st, m)) = self.checked(name, b, &all) {
            return Some(envelope(st, m));
        }
        // an enabled video model and no daemon (or one without its engine): the daemon comes first, and this waits for it
        let _rsvp = super::rsvp::scope(b);
        if let Err((st, m)) = self.video_ensure() {
            return Some(envelope(st, m));
        }
        // a clip: its card cleared of idle picture and sound servers, or refused now when it cannot fit (life.rs video_room)
        if method == "generate" {
            if let Err((st, m)) = self.video_room(b) {
                return Some(envelope(st, m));
            }
        }
        let (st, mut v) = match http::call_status(&self.target("video"), "POST", &format!("/rpc/{method}"), Some(b), 120) {
            Ok(r) => r,
            Err(e) => return Some(envelope(502, format!("the video studio does not answer: {e}"))),
        };
        if v["ok"] == false {
            // one spelling for both servers
            if v["error"]["code"] == "invalid_param" {
                v["error"]["code"] = json!("invalid_params");
            }
            // the studio's own code kept; the rest as every /rpc error has it
            let code = v["error"]["code"].as_str().unwrap_or("").to_string();
            let m = v["error"]["message"].as_str().unwrap_or("").to_string();
            let mut e = rpc_error(name, st, Some(&code).filter(|c| !c.is_empty()).map(String::as_str), &m);
            if let Some(o) = v["error"].as_object() {
                for (k, x) in o.iter().filter(|(k, _)| !["code", "message"].contains(&k.as_str())) {
                    e[k.as_str()] = x.clone();
                }
            }
            v["error"] = e;
            return Some((st, v));
        }
        // rsvp_s on a clip: the hold starts when the clip ends, not now (the studio's queue is its own)
        if method == "generate" {
            if let (Some(g), Some(label)) = (super::rsvp::granted(super::rsvp::asked(), self.max_rsvp()), v["result"]["label"].as_str()) {
                let model = self.eta_model(name, b, &all);
                self.watch_clip(label.to_string(), model, g, 3.0);
            }
        }
        let url = |kind: &str, n: &str| format!("http://{host}/v1/video/{kind}/{n}");
        let r = &mut v["result"];
        for k in ["file", "preview"] {
            if let Some(f) = r[k].as_str().and_then(|f| f.strip_prefix("/internal_api/out/").or_else(|| f.strip_prefix("/out/"))).map(str::to_string) {
                r[k] = json!(url("files", &f));
            }
        }
        // a finished clip's file as a blob (its file_id: POST /rpc/blob.download)
        self.video_ids(r);
        for c in r.get_mut("clips").and_then(Value::as_array_mut).into_iter().flatten() {
            if c["state"] == "done" {
                if let Some(n) = c["name"].as_str().map(str::to_string) {
                    c["file"] = json!(url("files", &format!("{n}.mp4")));
                    c["thumb"] = json!(url("thumbs", &format!("{n}.webp")));
                }
            }
        }
        Some((st, v))
    }

    /// Whether anything is working: models loading or answering, chat requests, image and audio jobs, the clip being
    /// made and the queue; where work runs (slots) and each card's share of it
    pub(super) fn busy(&self, all: &[Value]) -> Value {
        let cards = self.named_cards(all);
        let states = self.model_states(all, &cards);
        let with = |st: &str| states.iter().filter(|m| m["state"] == st).collect::<Vec<_>>();
        let loading: Vec<Value> = with("loading").iter().map(|m| m["id"].clone()).collect();
        let working: Vec<Value> = with("busy").iter().map(|m| json!({"id": m["id"], "kind": m["kind"]})).collect();
        let mut reasons: Vec<String> = loading.iter().map(|m| format!("{} loading", m.as_str().unwrap_or(""))).collect();
        if let Some(run) = self.cards_taken() {
            reasons.push(run);
        }
        reasons.extend(working.iter().map(|m| format!("{} answering", m["id"].as_str().unwrap_or(""))));
        let active = if self.kinds_on(all).contains(&"llm") {
            let dir = self.o.cfg.get("NS_SOCKET_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into())).join("nextcuda")
            });
            call_for(&crate::http::Target::Unix(dir.join("nextcuda.sock")), "GET", "/internal_api/server/requests", None, 3).ok()
                .and_then(|v| v["active"].as_array().map(|a| a.len())).unwrap_or(0)
        } else {
            0
        };
        if active > 0 {
            reasons.push(format!("{active} chat request(s)"));
        }
        let jobs = self.jobs_open();
        // held jobs wait for a release, not for the box: they are listed, not reasons
        let live = jobs.iter().filter(|j| j["held"] != true).count();
        if live > 0 {
            reasons.push(format!("{live} image/audio/3D job(s)"));
        }
        let mut slots = self.work_slots(all, &cards);
        let by_port = self.running_by_port();
        let vid_job = self.running_video();
        let video = if self.kinds_on(all).contains(&"video") {
            let st = call_for(&self.target("video"), "POST", "/rpc/status", Some(&json!({})), 10).ok().map(|v| v["result"].clone()).unwrap_or(Value::Null);
            let items = st["queue_items"].as_array().cloned().unwrap_or_default();
            let held = items.iter().filter(|i| i["held"] == true).count();
            let running = !st.is_null() && st["idle"] != true;
            let runnable = items.len() - held;
            if running {
                reasons.push(format!("clip {} {}", st["job"]["label"].as_str().unwrap_or(""), st["stage"].as_str().unwrap_or("")));
            }
            if runnable > 0 {
                reasons.push(format!("{runnable} clip(s) queued"));
            }
            // the studio's job as the engine reports it, else the card the daemon shows busy
            let gpu = Some(st["gpu"].clone()).filter(|g| running && !g.is_null())
                .or_else(|| slots.iter().find(|x| x["kind"] == "video" && x["busy"] == true).map(|x| x["gpu"].clone())).unwrap_or(Value::Null);
            let on = |k: &str| if running { st[k].clone() } else { Value::Null };
            json!({"running": running, "label": if running { st["job"]["label"].clone() } else { Value::Null }, "title": if running { st["job"]["title"].clone() } else { Value::Null }, "name": if running { st["job"]["name"].clone() } else { Value::Null },
                   "stage": on("stage"), "pct": on("pct"), "eta_s": on("eta"), "elapsed_s": on("elapsed"), "gpu": gpu,
                   "energy_wh": if running { st["job"]["energy_wh"].clone() } else { Value::Null },
                   "queued": items.len(), "runnable": runnable, "held": held,
                   "accepts": !st.is_null() && !running && runnable == 0, "reachable": !st.is_null(),
                   "slots": 1, "cards": slots.iter().filter(|x| x["kind"] == "video").count()})
        } else {
            Value::Null
        };
        // a chat server answering marks its slot busy
        for x in slots.iter_mut().filter(|x| x["kind"] == "llm") {
            x["busy"] = json!(active > 0);
        }
        // each enabled model's copies now against its profile, for a dispatcher: {id, kind, copies_now, recommended_copies,
        // max_copies_per_card, mode, status}; and nextsycl's backplane counts: max_copies (a card's copies times the cards
        // it is enabled on) and at_once (= recommended_copies), so a dispatcher reads either box alike
        let engines: Vec<Value> = states.iter().filter(|m| m["enabled"] == true).map(|m| {
            let cards = m["gpus"].as_array().map(|g| g.len().max(1)).unwrap_or(1) as u64;
            let per = m["max_copies_per_card"].as_u64().unwrap_or(1);
            json!({"id": m["id"], "kind": m["kind"], "copies_now": m["copies_now"], "recommended_copies": m["recommended_copies"],
                   "at_once": m["recommended_copies"], "max_copies_per_card": per, "max_copies": per * cards,
                   "mode": m["coexistence"]["mode"], "status": m["concurrency"]["status"]})
        }).collect();
        let per_card: Vec<Value> = cards.as_array().into_iter().flatten().map(|c| {
            let g = c["index"].clone();
            let here: Vec<&Value> = slots.iter().filter(|x| x["gpu"] == g || x["gpus"].as_array().is_some_and(|a| a.contains(&g))).collect();
            let models: Vec<Value> = c["procs"].as_array().into_iter().flatten().filter_map(|p| p["model_id"].as_str().map(|m| json!(m))).collect();
            json!({"gpu": g, "name": c["name"], "vram_total_mb": c["vram_total_mb"], "vram_used_mb": c["vram_used_mb"], "busy_pct": c["busy_pct"],
                   "taken": g.as_u64().and_then(|g| self.card_taken(g as usize)),
                   "power_w": c["power_w"], "models": models, "busy": here.iter().any(|x| x["busy"] == true),
                   "work": here.iter().filter(|x| x["busy"] == true).map(|x| {
                       let mut w = json!({"kind": x["kind"], "model": x["model"]});
                       let job = x["port"].as_u64().and_then(|p| by_port.get(&p.to_string())).cloned()
                           .or_else(|| vid_job.as_ref().filter(|v| x["kind"] == "video" && v.0 == x["gpu"]).map(|v| (v.1.clone(), v.2.clone())));
                       super::life::tag_job(&mut w, job.as_ref());
                       w
                   }).collect::<Vec<_>>()})
        }).collect();
        let maintenance = self.maintenance().map(|n| super::maint::public(&n));
        json!({"busy": !reasons.is_empty(), "reasons": reasons, "loading": loading, "working": working, "llm": {"active": active},
               "maintenance": maintenance, "restart_pending": self.restart_flags().0, "draining": self.restart_flags().1, "cards_taken": self.box_taken(), "cards_taken_gpus": self.taken_gpus(),
               "jobs": jobs, "video": video, "cards": per_card, "slots": slots, "parallel": self.parallel(all), "engines": engines})
    }

    /// How many requests of each image and audio model run at once: a copy a card it is enabled on, as many as the
    /// kind has servers (a second copy starts when the first has work and its card has the room then)
    fn parallel(&self, all: &[Value]) -> Value {
        let mut out = serde_json::Map::new();
        for kind in super::jobs::KINDS {
            let servers = self.slots(kind).len();
            let models: serde_json::Map<String, Value> = all.iter().filter(|m| registry::kind_of(m) == kind && m["enabled"] != false)
                .map(|m| (s(m, "id"), json!(self.gpus_of(m).len().min(servers)))).collect();
            out.insert(kind.into(), json!({"servers": servers, "models": models}));
        }
        Value::Object(out)
    }

    /// A method by its name (any case): its #[rpc] handler (methods.rs), which decodes the request into its type
    pub(super) fn rpc(self: &Arc<Self>, name: &str, b: &Value) -> Result<Value, Fail> {
        let Some(m) = table::find(name) else {
            return Err((404, format!("no method {name} (GET /openapi.yml)")));
        };
        // the required fields first, in the words callers know ("image.generate needs \"prompt\"")
        self.checked(m.full(), b, &self.models())?;
        (m.handler)(self, b.clone()).map_err(|e| e.0)
    }

    /// A method's work, its request checked (what the handlers in methods.rs call)
    pub(super) fn rpc_inner(self: &Arc<Self>, name: &str, b: &Value) -> Result<Value, Fail> {
        // nextsycl's multi-speaker lists (voices, ref_audios) as speakers: one request speaks on either box
        let folded = if name == "audio.speak" { fold_speaker_lists(b)? } else { None };
        let b = folded.as_ref().unwrap_or(b);
        // pictures and recordings sent before (upload:<name>) read in
        let resolved = self.uploads_in(name, b)?;
        let b = resolved.as_ref().unwrap_or(b);
        // pictures, songs and speech run as jobs (jobs.rs), which call work
        if super::jobs::runs_as_job(name, b) {
            let all = self.models();
            self.checked(name, b, &all)?;
            // what the server would refuse, refused now (wait: false would answer OK, then fail)
            self.precheck(name, b, &all)?;
            // the wait the caller will accept, against the ETA: refused now, nothing queued
            if let Some(max) = b["max_willing_to_wait_s"].as_f64().filter(|x| *x >= 0.0) {
                self.check_wait(name, b, max)?;
            }
            return self.submit(name, b);
        }
        self.work(name, b)
    }

    /// A method's work (a job's too): the files its answer links registered as blobs (each `data[]` item gets its `id`).
    /// response_format "blob" is asked of the kind's server as "url" (the files are kept there; the answer's `id` is
    /// what it is for)
    pub(super) fn work(self: &Arc<Self>, name: &str, b: &Value) -> Result<Value, Fail> {
        if b["response_format"] == "blob" {
            let mut c = b.clone();
            c["response_format"] = json!("url");
            return self.work_plain(name, &c).map(|v| self.with_blob_ids(v));
        }
        self.work_plain(name, b).map(|v| self.with_blob_ids(v))
    }

    fn work_plain(self: &Arc<Self>, name: &str, b: &Value) -> Result<Value, Fail> {
        let _rsvp = super::rsvp::scope(b);
        // a request that is not a job: its wait against the ETA first (jobs were checked on arrival), its end in the history
        let runs_model = super::rsvp::takes(name) && !super::jobs::runs_as_job(name, b);
        if runs_model {
            if let Some(max) = super::rsvp::max_wait() {
                self.check_wait(name, b, max)?;
            }
        }
        let t0 = std::time::Instant::now();
        let out = self.work_inner(name, b);
        if runs_model {
            let (model, waited) = super::rsvp::take_start().unwrap_or_else(|| (s(b, "model"), 0.0));
            let outcome = match &out {
                Ok(_) => "ok",
                Err((499, _)) => "cancelled",
                Err(_) => "failed",
            };
            self.record_work(name, b, &model, waited, (t0.elapsed().as_secs_f64() - waited).max(0.0), outcome, out.as_ref().ok());
        }
        let mut r = out?;
        // what the keep-alive was granted (clamped to NS_MAX_RSVP_S), in an object result
        if let (Some(g), Some(o)) = (super::rsvp::granted(super::rsvp::asked(), self.max_rsvp()), r.as_object_mut()) {
            o.insert("rsvp_granted_s".into(), json!(g));
        }
        Ok(r)
    }

    fn work_inner(self: &Arc<Self>, name: &str, b: &Value) -> Result<Value, Fail> {
        let all = self.models();
        let m = self.checked(name, b, &all)?;
        let model = || s(b, "model");
        let t = self.target(m.kind);
        match (m.kind, m.name) {
            ("system", "state") => Ok(self.state()),
            ("system", "busy") => Ok(self.busy(&all)),
            ("system", "ping") => {
                let n = self.maintenance().map(|n| super::maint::public(&n));
                Ok(json!({"available": true, "maintenance": n.is_some(),
                          "reason": n.as_ref().and_then(|n| n["message"].as_str()).filter(|m| !m.trim().is_empty()).map(str::to_string)
                                      .or_else(|| n.as_ref().map(|_| "maintenance".to_string())),
                          "retry_after_s": n.as_ref().and_then(|n| n["retry_after_s"].as_u64()),
                          "version": crate::VERSION, "api": API_VERSION, "at": now()}))
            }
            ("system", "version") => {
                let on = self.kinds_on(&all);
                let methods: Vec<String> = table::methods().iter().filter(|m| on.contains(&m.kind) && not_ported(m).is_none()).map(|m| m.full().to_string()).collect();
                let depth = all.iter().any(|m| registry::kind_of(m) == "image" && m["enabled"] != false && super::control::estimates_depth(m));
                Ok(json!({"version": crate::VERSION, "api": API_VERSION, "kinds": on, "features": features_now(depth), "methods": methods,
                          "maintenance": self.maintenance().map(|n| super::maint::public(&n))}))
            }
            ("system", "files.stat" | "files.delete") => self.file_op(m.name, b),
            ("blob", "stat") => self.blob_stat(&s(b, "id")),
            ("blob", "delete") => self.blob_delete(&s(b, "id")),
            ("system", "files.get") => self.file_get(b).map(|f| f.as_value()),
            ("system", "models") => {
                let cards = self.named_cards(&all);
                // the registered ones (downloaded), then the cards' that are not downloaded (added: no field renamed)
                let mut models = self.model_states(&all, &cards);
                for m in models.iter_mut() {
                    m["downloaded"] = json!(true);
                }
                for mut nd in self.not_downloaded_all() {
                    nd["state"] = json!("not_downloaded");
                    nd["enabled"] = json!(false);
                    models.push(nd);
                }
                Ok(json!({"models": models}))
            }
            ("system", "models.pull") => self.pull_start(&model()).map(|p| json!({"pull": p.view()})),
            ("system", "models.pulls") => Ok(json!({"pulls": self.pulls_view(), "auto_pull": self.auto_pull()})),
            ("system", "models.pull.cancel") => self.pull_cancel(&model()),
            ("system", "cards") => Ok(self.cards_view(&all)),
            ("system", "enable") => self.enable(&model(), b.get("gpus")).map(|t| json!({"model": model(), "title": t, "enabled": true})),
            ("system", "gpus") => self.set_gpus(&model(), b.get("gpus")),
            ("system", "disable") => self.disable(&model(), b["force"] == true).map(|_| json!({"model": model(), "enabled": false})),
            ("system", "load") if b["wait"] == true => self.load(&model()).map(|_| json!({"model": model(), "loaded": true})),
            ("system", "load") => self.load_async(&model()).map(|_| json!({"model": model(), "loading": true})),
            ("system", "unload") => self.unload(&model()).map(|_| json!({"model": model(), "loaded": false})),
            ("system", "pin") => self.pin(&model()).map(|_| json!({"model": model(), "pinned": true, "loading": true})),
            ("system", "eta") => {
                // a real request's ETA, no work done and nothing loaded
                let method = s(b, "method");
                if !super::rsvp::takes(&method) {
                    return Err((400, format!("method {method}: a method that runs a model (image.generate, llm.chat ...)")));
                }
                let mut params = b["params"].clone();
                if !params.is_object() {
                    params = json!({});
                }
                if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty()) {
                    params["model"] = json!(m);
                }
                let eta = self.eta_for(&method, &params, None);
                let max = b["max_willing_to_wait_s"].as_f64();
                let would = backplane_scheduler::eta::would_accept(&eta, max);
                Ok(json!({"method": method, "eta": eta, "max_willing_to_wait_s": max, "would_accept": would}))
            }
            ("system", "unpin") => self.unpin(&model()).map(|_| json!({"model": model(), "pinned": false})),
            ("system", "config") => Ok(self.config()),
            ("system", "configSet") => self.config_set(b),
            ("system", "restart") => self.restart(&s(b, "service")),
            ("system", "maintenance") => self.maintenance_set(b),
            ("system", "restart_when_idle") => self.restart_ask(super::restart::Mode::WhenIdle, b),
            ("system", "drain_and_shutdown") => self.restart_ask(super::restart::Mode::Drain, b),
            ("system", "drives") => {
                let cards = self.named_cards(&all);
                Ok(self.drives_view(&all, &self.model_states(&all, &cards)))
            }
            ("system", "drive.measure") => self.drive_measure(&s(b, "drive")),
            ("system", "move") => self.model_move(&model(), &s(b, "drive")),
            ("system", "move.cancel") => self.move_cancel(),
            (k, "describePromptGuideMD") => {
                let e = all.iter().find(|x| x["id"] == model().as_str()).ok_or_else(|| (404, format!("no model {}", model())))?;
                if registry::kind_of(e) != k {
                    return Err((400, format!("{} is a {} model", model(), registry::kind_of(e))));
                }
                // the model card's guide (model-cards/), else its architecture's or its kind's
                let md = self.o.cfg.guide(e).ok_or_else(|| (404, format!("no prompt guide for {} (its model card's `guide`)", model())))?;
                Ok(json!({"model": model(), "arch": e["arch"], "kind": k, "markdown": md}))
            }
            ("llm", "chat") => {
                let t = self.chat_target(b["model"].as_str())?;
                let mut body = b.clone();
                body["stream"] = json!(false);
                let keep = body.as_object_mut().and_then(|o| o.remove("keep_up_s"));
                let r = relay(&t, "POST", "/v1/chat/completions", Some(&body), 1800);
                // rsvp_s: the chat model stays loaded that long from now, the end of the answer (the switcher reads the
                // registry's hold_until; room planning, the hold)
                if let (Some(g), Some(id)) = (super::rsvp::granted(super::rsvp::asked(), self.max_rsvp()), self.chat_loaded(&self.models())) {
                    self.hold_after(&id, g);
                    if g > 0.0 {
                        let until = self.held_s(&id) + now();
                        let _ = registry::update(&self.o.cfg, &id, |e| e["hold_until"] = json!(until));
                    }
                }
                // rsvp_s: the chat model stays loaded that long from now, the end of the answer (the switcher reads the
                // registry's hold_until; room planning, the hold)
                if let (Some(g), Some(id)) = (super::rsvp::granted(super::rsvp::asked(), self.max_rsvp()), self.chat_loaded(&self.models())) {
                    self.hold_after(&id, g);
                    if g > 0.0 {
                        let until = self.held_s(&id) + now();
                        let _ = registry::update(&self.o.cfg, &id, |e| e["hold_until"] = json!(until));
                    }
                }
                // kept from the end of the answer (the model that answered)
                if let Some(k) = keep.filter(|k| !k.is_null()) {
                    let secs = k.as_f64().filter(|x| *x >= 0.0).map_or(crate::switch::KEEP_UP_S, |x| (x as u64).min(86400));
                    if let Some(id) = self.chat_loaded(&self.models()) {
                        self.keep_chat(&id, secs);
                    }
                }
                r
            }
            ("llm", "requests") => {
                // the chat server's control socket (its /server routes are not on its port)
                let dir = self.o.cfg.get("NS_SOCKET_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| {
                    std::path::PathBuf::from(std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into())).join("nextcuda")
                });
                let v = call_for(&crate::http::Target::Unix(dir.join("nextcuda.sock")), "GET", "/internal_api/server/requests", None, 5)
                    .map_err(|e| (502, format!("the chat server does not answer: {e}")))?;
                let keep = ["id", "model", "state", "via", "started", "ended", "finish", "prompt_tokens", "reused", "source", "read", "read_tok_s", "read_seconds",
                            "generated", "max_tokens", "tok_s", "generate_seconds", "drafts", "energy_j", "avg_watts"];
                let slim = |r: &Value| Value::from(keep.iter().filter_map(|k| r.get(*k).map(|x| (k.to_string(), x.clone()))).collect::<serde_json::Map<_, _>>());
                let list = |k: &str| v[k].as_array().into_iter().flatten().map(slim).collect::<Vec<_>>();
                Ok(json!({"active": list("active"), "done": list("done").into_iter().take(10).collect::<Vec<_>>()}))
            }
            ("llm", "models") => {
                let loaded = self.chat_loaded(&all);
                let list: Vec<Value> = all.iter().filter(|m| registry::kind_of(m) == "llm" && m["enabled"] != false)
                    .map(|m| {
                        let mut row = json!({"id": m["id"], "title": m["title"], "gpus": m["gpus"], "loaded": loaded.as_deref() == m["id"].as_str()});
                        row.as_object_mut().unwrap().extend(registry::licence(m));
                        row
                    }).collect();
                Ok(json!({"models": list}))
            }
            ("image", "ocr") => {
                // a reading model: the one named, else the loaded or first enabled one whose architecture reads
                let reads = |m: &Value| s(m, "arch").contains("ocr");
                let id = match b["model"].as_str().filter(|x| !x.is_empty()) {
                    Some(_) => self.pick("image", b, &all)?,
                    None => {
                        let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "image" && m["enabled"] != false && reads(m)).collect();
                        self.loaded_of("image").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
                            .ok_or_else(|| (409, "no OCR model is enabled (system.enable unlimited-ocr-q8)".to_string()))?
                    }
                };
                if !all.iter().any(|m| m["id"] == id.as_str() && reads(m)) {
                    return Err((400, format!("{id} makes pictures; image.ocr needs a model that reads them")));
                }
                let t = self.ensure(&id)?;
                let mut body = b.clone();
                body["model"] = json!(id);
                relay(&t, "POST", "/internal_api/ocr", Some(&body), 3600)
            }
            ("image", "generate") | ("image", "edit") => {
                let id = if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
                    self.pick("image", b, &all)?
                } else {
                    // no model named: the loaded or first enabled one that draws (not a reader, not an upscaler)
                    let draws = |m: &Value| !s(m, "arch").contains("ocr") && !upscales(m) && !vectorizes(m) && !removes_background(m) && !decomposes(m) && !fits_svg(m)
                        && !super::control::estimates_depth(m);
                    let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "image" && m["enabled"] != false && draws(m)).collect();
                    self.loaded_of("image").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
                        .ok_or_else(|| (409, "no image model that draws is enabled (system.enable qwen-image-2.1-q8)".to_string()))?
                };
                if all.iter().any(|m| m["id"] == id.as_str() && upscales(m)) {
                    return Err((400, format!("{id} upscales pictures; image.{} needs a model that draws (image.upscale for {id})", m.name)));
                }
                if all.iter().any(|m| m["id"] == id.as_str() && vectorizes(m)) {
                    return Err((400, format!("{id} writes pictures as SVG; image.{} needs a model that draws (image.vectorize for {id})", m.name)));
                }
                if all.iter().any(|m| m["id"] == id.as_str() && fits_svg(m)) {
                    return Err((400, format!("{id} fits pictures with SVG paths; image.{} needs a model that draws (image.svg_fit for {id})", m.name)));
                }
                let job = b["request_id"].as_str();
                let t = self.ensure_for(&id, job)?;
                self.sent(job);
                let mut body = b.clone();
                body["model"] = json!(id);
                if body.get("response_format").is_none() {
                    body["response_format"] = json!("url");
                }
                let path = if m.name == "edit" { "/v1/images/edits" } else { "/v1/images/generations" };
                relay(&t, "POST", path, Some(&body), 3600)
            }
            ("image", "vectorize") => {
                let id = if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
                    let id = self.pick("image", b, &all)?;
                    if all.iter().any(|m| m["id"] == id.as_str() && !vectorizes(m)) {
                        return Err((400, format!("{id} does not write SVG; image.vectorize needs a vectorizer (starvector-1b-im2svg)")));
                    }
                    id
                } else {
                    let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "image" && m["enabled"] != false && vectorizes(m)).collect();
                    self.loaded_of("image").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
                        .ok_or_else(|| (409, "no vectorizer is enabled (system.enable starvector-1b-im2svg)".to_string()))?
                };
                let job = b["request_id"].as_str();
                let t = self.ensure_for(&id, job)?;
                self.sent(job);
                let mut body = b.clone();
                body["model"] = json!(id);
                relay(&t, "POST", "/internal_api/images/vectorize", Some(&body), 3600)
            }
            ("image", "svg_fit") => {
                let id = self.svg_fitter(b, &all)?;
                let job = b["request_id"].as_str();
                let mut body = b.clone();
                body["model"] = json!(id);
                self.relay_with_room(&id, &|| {
                    let t = self.ensure_for(&id, job)?;
                    self.sent(job);
                    relay(&t, "POST", "/internal_api/images/svg-fit", Some(&body), 3600)
                })
            }
            ("image", "svg_generate") => {
                // VectorFusion's first stages: the prompt (with its style's words) drawn by a picture model, then the
                // picture fitted with paths by the fitter - two servers, one after the other, under the one job
                let fitter = self.svg_fitter(b, &all)?;
                let draws = |m: &Value| registry::kind_of(m) == "image" && !s(m, "arch").contains("ocr") && !upscales(m) && !vectorizes(m)
                    && !removes_background(m) && !decomposes(m) && !fits_svg(m) && !super::control::estimates_depth(m);
                let draw = match b["draw_model"].as_str().filter(|x| !x.is_empty()) {
                    Some(d) => {
                        let m = all.iter().find(|m| m["id"] == d).ok_or_else(|| (404, format!("draw_model {d}: no such model")))?;
                        if !draws(m) {
                            return Err((400, format!("draw_model {d}: it does not draw pictures from a prompt")));
                        }
                        if m["enabled"] == false {
                            return Err((409, format!("draw_model {d} is disabled (system.enable {d})")));
                        }
                        d.to_string()
                    }
                    None => {
                        let on: Vec<&Value> = all.iter().filter(|m| m["enabled"] != false && draws(m)).collect();
                        on.iter().find(|m| m["id"] == "z-image-turbo").or(on.first()).map(|m| s(m, "id"))
                            .ok_or_else(|| (409, "no image model that draws is enabled (system.enable z-image-turbo)".to_string()))?
                    }
                };
                let style = b["style"].as_str().unwrap_or("iconography");
                let suffix = match b["prompt_suffix"].as_str() {
                    Some(x) => x.to_string(),
                    None => svg_style_words(style).to_string(),
                };
                let prompt = s(b, "prompt");
                let prompt = if suffix.trim().is_empty() { prompt } else { format!("{}. {suffix}", prompt.trim_end_matches(['.', ' '])) };
                let job = b["request_id"].as_str();
                let mut gb = json!({"model": draw, "prompt": prompt, "n": 1, "response_format": "b64_json", "size": b["draw_size"].as_str().unwrap_or("1024x1024")});
                for (k, to) in [("draw_steps", "steps"), ("seed", "seed")] {
                    if !b[k].is_null() {
                        gb[to] = b[k].clone();
                    }
                }
                if let Some(j) = job {
                    gb["request_id"] = json!(j);
                }
                let pics = self.relay_with_room(&draw, &|| {
                    let t = self.ensure_for(&draw, job)?;
                    self.sent(job);
                    relay(&t, "POST", "/v1/images/generations", Some(&gb), 3600)
                })?;
                let pic = pics["data"][0]["b64_json"].as_str().filter(|x| !x.is_empty())
                    .ok_or_else(|| (502, format!("{draw} answered no picture")))?.to_string();
                let mut fb = b.clone();
                if let Some(o) = fb.as_object_mut() {
                    for k in ["prompt", "prompt_suffix", "draw_model", "draw_size", "draw_steps"] {
                        o.remove(k);
                    }
                }
                fb["image"] = json!(pic);
                fb["model"] = json!(fitter);
                let mut out = self.relay_with_room(&fitter, &|| {
                    let t = self.ensure_for(&fitter, job)?;
                    self.sent(job);
                    relay(&t, "POST", "/internal_api/images/svg-fit", Some(&fb), 3600)
                })?;
                out["drawing"] = json!({"model": draw, "prompt": prompt, "b64_json": pic, "seed": pics["nextsycl"]["seed"],
                                        "seconds": pics["nextsycl"]["seconds"]});
                Ok(out)
            }
            ("image", "describe") => self.describe(b),
            ("image", "describers") => Ok(self.describers_view(&all)),
            ("image", "layers") => {
                let id = if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
                    let id = self.pick("image", b, &all)?;
                    if all.iter().any(|m| m["id"] == id.as_str() && !decomposes(m)) {
                        return Err((400, format!("{id} does not decompose pictures into layers (qwen-image-layered-q4km does)")));
                    }
                    id
                } else {
                    let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "image" && m["enabled"] != false && decomposes(m)).collect();
                    self.loaded_of("image").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
                        .ok_or_else(|| (409, "no model that decomposes pictures into layers is enabled (system.enable qwen-image-layered-q4km)".to_string()))?
                };
                let job = b["request_id"].as_str();
                let mut body = b.clone();
                body["model"] = json!(id);
                if body.get("response_format").is_none() {
                    body["response_format"] = json!("url");
                }
                // no caption: a describer that reads pictures writes one first (the model's own captioner, Qwen2.5-VL, does not
                // fit beside its transformer on these cards), as image.describe for the Qwen-Image family
                let captioned = body["prompt"].as_str().is_none_or(|p| p.trim().is_empty());
                if captioned {
                    let d = self.describe(&json!({"image": b["image"], "target": "qwen-image", "detail": "long", "request_id": b["request_id"]}))?;
                    let p = d["prompt"].as_str().filter(|p| !p.trim().is_empty())
                        .ok_or_else(|| (500, "the describer wrote no caption for the picture".to_string()))?;
                    body["prompt"] = json!(p);
                }
                let mut out = self.relay_with_room(&id, &|| {
                    let t = self.ensure_for(&id, job)?;
                    self.sent(job);
                    relay(&t, "POST", "/internal_api/images/layers", Some(&body), 7200)
                })?;
                out["captioned"] = json!(captioned);
                Ok(out)
            }
            ("image", "remove_background") => {
                let id = self.remover_for(b, &all)?;
                let job = b["request_id"].as_str();
                let t = self.ensure_for(&id, job)?;
                self.sent(job);
                let mut body = b.clone();
                body["model"] = json!(id);
                relay(&t, "POST", "/internal_api/images/remove-background", Some(&body), 3600)
            }
            ("image", "upscale") | ("video", "upscale") => {
                let id = self.upscaler_for(b, &all)?;
                let job = b["request_id"].as_str();
                let mut body = b.clone();
                body["model"] = json!(id);
                if m.kind == "image" {
                    if body.get("response_format").is_none() {
                        body["response_format"] = json!("url");
                    }
                    // each attempt takes its own lease: while the request waits on one, its server counts as having work,
                    // and the room plan could not stop it (a server short of room because of its own cached buffers)
                    return self.relay_with_room(&id, &|| {
                        let t = self.ensure_for(&id, job)?;
                        self.sent(job);
                        relay(&t, "POST", "/internal_api/images/upscale", Some(&body), 3600)
                    });
                }
                // a clip made here: its path (the same machine), not its bytes
                if let Some(f) = b["file"].as_str().filter(|f| !f.is_empty()) {
                    let plain = crate::files::plain(f.rsplit('/').next().unwrap_or(f)).ok_or_else(|| (400, format!("file {f}: a clip's name")))?;
                    let name = if plain.ends_with(".mp4") { plain.to_string() } else { format!("{plain}.mp4") };
                    let path = self.clips_dir().join(&name);
                    if !path.is_file() {
                        return Err((404, format!("file {f}: no clip {name} here (video.list)")));
                    }
                    body["path"] = json!(path.to_string_lossy());
                }
                self.relay_with_room(&id, &|| {
                    let t = self.ensure_for(&id, job)?;
                    self.sent(job);
                    relay(&t, "POST", "/internal_api/videos/upscale", Some(&body), 86400)
                })
            }
            ("video", "inpaint") => {
                // the model named (it must inpaint clips), else the loaded or first enabled one that does
                let inpaints = |m: &Value| s(m, "arch") == "propainter";
                let id = if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
                    let id = self.pick("image", b, &all)?;
                    if all.iter().any(|m| m["id"] == id.as_str() && !inpaints(m)) {
                        return Err((400, format!("{id} does not inpaint clips (propainter does)")));
                    }
                    id
                } else {
                    let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "image" && m["enabled"] != false && inpaints(m)).collect();
                    self.loaded_of("image").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
                        .ok_or_else(|| (409, "no video inpainting model is enabled (system.models.pull propainter, system.enable propainter)".to_string()))?
                };
                let job = b["request_id"].as_str();
                let mut body = b.clone();
                body["model"] = json!(id);
                // a clip made here: its path (the same machine), not its bytes
                if let Some(f) = b["file"].as_str().filter(|f| !f.is_empty()) {
                    let plain = crate::files::plain(f.rsplit('/').next().unwrap_or(f)).ok_or_else(|| (400, format!("file {f}: a clip's name")))?;
                    let name = if plain.ends_with(".mp4") { plain.to_string() } else { format!("{plain}.mp4") };
                    let path = self.clips_dir().join(&name);
                    if !path.is_file() {
                        return Err((404, format!("file {f}: no clip {name} here (video.list)")));
                    }
                    body["path"] = json!(path.to_string_lossy());
                }
                self.relay_with_room(&id, &|| {
                    let t = self.ensure_for(&id, job)?;
                    self.sent(job);
                    relay(&t, "POST", "/internal_api/videos/inpaint", Some(&body), 86400)
                })
            }
            ("audio", "transcribe") => {
                let id = self.recogniser(b, &all)?;
                let job = b["request_id"].as_str();
                let t = self.ensure_for(&id, job)?;
                self.sent(job);
                let mut body = b.clone();
                body["model"] = json!(id);
                relay(&t, "POST", "/v1/audio/transcriptions", Some(&body), 7200)
            }
            ("audio", "isolate") => {
                let id = self.isolator(b, &all)?;
                let job = b["request_id"].as_str();
                let t = self.ensure_for(&id, job)?;
                self.sent(job);
                let mut body = b.clone();
                body["model"] = json!(id);
                relay(&t, "POST", "/internal_api/audio/isolate", Some(&body), 7200)
            }
            ("audio", "edit") => {
                // a speech model that edits (its card's speech: edit): the one named, else the first enabled
                let id = match b["model"].as_str().filter(|x| !x.is_empty()) {
                    Some(x) => x.to_string(),
                    None => all.iter().find(|m| registry::kind_of(m) == "audio" && m["enabled"] != false
                                 && m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == "edit"))).map(|m| s(m, "id"))
                        .ok_or_else(|| (400u16, "audio.edit: no enabled speech model edits speech (zonos3-mini does)".to_string()))?,
                };
                let job = b["request_id"].as_str();
                let t = self.ensure_for(&id, job)?;
                self.sent(job);
                let mut body = b.clone();
                body["model"] = json!(id);
                relay(&t, "POST", "/internal_api/audio/edit", Some(&body), 3600)
            }
            ("audio", "generate" | "speak") => {
                let mut b = b.clone();
                if m.name == "speak" {
                    b["model"] = json!(self.speech_model(&b, &all)?);
                } else if b["model"].as_str().is_none_or(|x| x.is_empty()) {
                    // a song: the loaded or first enabled audio model that makes songs (not a speech model, not a recogniser)
                    let songs: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "audio" && m["enabled"] != false && !m["speech"].is_array()
                        && s(m, "arch") != "whisper").collect();
                    if let Some(id) = self.loaded_of("audio").into_iter().find(|l| songs.iter().any(|m| m["id"] == l.as_str())).or_else(|| songs.first().map(|m| s(m, "id"))) {
                        b["model"] = json!(id);
                    }
                }
                let b = &b;
                let id = self.pick("audio", b, &all)?;
                let job = b["request_id"].as_str();
                let t = self.ensure_for(&id, job)?;
                self.sent(job);
                let mut body = b.clone();
                body["model"] = json!(id);
                body["response_format"] = json!("url");
                relay(&t, "POST", "/v1/audio/speech", Some(&body), 3600)
            }
            ("model3d", "tool") => self.mesh_tool(b),
            ("model3d", "generate" | "rig") => {
                // a model that does it: the one named, else the loaded or first enabled one whose card says so (rig: a
                // rigger or an animator)
                // (a mesh given to model3d.generate is painted: a model that textures, the paint-only ones too)
                let painting = m.name == "generate" && ["mesh", "file"].iter().any(|k| b[*k].as_str().is_some_and(|v| !v.is_empty()));
                let want = if m.name == "rig" { "rig" } else if painting { "texture" } else { "generate" };
                let able = |m: &Value| m["does"].as_array().is_none_or(|a| a.iter().any(|x| x == want || (want == "rig" && x == "animate")));
                let id = match b["model"].as_str().filter(|x| !x.is_empty()) {
                    Some(_) => self.pick("model3d", b, &all)?,
                    None => {
                        let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "model3d" && m["enabled"] != false && able(m)).collect();
                        self.loaded_of("model3d").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
                            .ok_or_else(|| (409, format!("no enabled 3D model does {want} (system.models: capabilities)")))?
                    }
                };
                if !all.iter().any(|m| m["id"] == id.as_str() && able(m)) {
                    return Err((400, format!("{id} does not {want} (model3d.{})", if want == "rig" { "generate" } else { "rig" })));
                }
                let job = b["request_id"].as_str();
                let mut body = b.clone();
                self.cut_out_first(&mut body, job, &all)?;
                let t = self.ensure_for(&id, job)?;
                self.sent(job);
                body["model"] = json!(id);
                body["response_format"] = json!("url");
                relay(&t, "POST", &format!("/internal_api/model3d/{}", m.name), Some(&body), 7200)
            }
            ("image" | "audio" | "model3d", "info") => {
                let id = self.pick(m.kind, b, &all)?;
                let e = all.iter().find(|x| x["id"] == id.as_str()).cloned().unwrap_or(Value::Null);
                // what a request may send, known without the model loaded
                let limits = if m.kind == "image" {
                    json!({"steps": super::precheck::steps_of(&e), "max_pictures": 8, "max_picture_pixels": crate::image::MAX_PICTURE_PIXELS,
                           "max_request_bytes": 256u64 << 20, "size_multiple": 16,
                           "min_side": super::precheck::size_range(&e).0, "max_side": super::precheck::size_range(&e).1,
                           "max_pixels": super::precheck::max_pixels(&e)})
                } else {
                    json!({"max_request_bytes": 256u64 << 20})
                };
                let mut v = match call_for(&t, "GET", "/internal_api/info", None, 5) {
                    Ok(i) if s(&i, "model") == id => json!({"loaded": true, "model": id, "info": i}),
                    _ => json!({"loaded": false, "model": id, "title": e["title"], "defaults": e["defaults"],
                                "note": "not loaded: the server's own details (info) come once it is (system.load); steps and the limits are known now"}),
                };
                if let (Some(o), Some(l)) = (v.as_object_mut(), limits.as_object()) {
                    o.extend(l.clone());
                }
                Ok(v)
            }
            ("image" | "audio" | "model3d", "progress") => Ok(call_for(&t, "GET", "/internal_api/progress", None, 5).unwrap_or(json!({"busy": false, "loaded": false}))),
            ("image" | "audio" | "model3d", "history") => Ok(call_for(&t, "GET", "/internal_api/history", None, 10).unwrap_or(json!({"data": []}))),
            ("image" | "audio" | "model3d", "status") => self.job_status(m.kind, b),
            ("image" | "audio" | "model3d", "jobs") => self.job_list(m.kind, b),
            ("image" | "audio" | "model3d", "queue.list") => Ok(self.queue_list(m.kind)),
            ("image" | "audio" | "model3d", "queue.move") => self.queue_move(m.kind, b),
            ("image" | "audio" | "model3d", "queue.pause") => self.queue_hold(m.kind, b, true),
            ("image" | "audio" | "model3d", "queue.resume") => self.queue_hold(m.kind, b, false),
            ("image" | "audio" | "model3d", "upload") => self.upload(m.kind, b),
            ("image", "canvases.list") => self.image_canvases(b, &all),
            ("image" | "audio" | "model3d", "cancel") => self.job_cancel(m.kind, b),
            ("audio", "voices.list") => {
                // the enabled models that speak a saved voice: the ones that clone
                let speakers: Vec<Value> = all.iter().filter(|m| registry::kind_of(m) == "audio" && m["enabled"] != false)
                    .filter(|m| m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == "clone"))).map(|m| m["id"].clone()).collect();
                let lib = self.voices();
                let owner = s(b, "owner");
                let list: Vec<Value> = lib.list().into_iter().filter(|v| owner.is_empty() || v["owner"] == owner.as_str()).map(|mut v| {
                    let name = s(&v, "name");
                    v["sample"] = json!(format!("http://nextcuda/v1/audio/voices/{name}.wav"));
                    // the architectures it was enrolled for (nextcuda audio voice enroll: Libra-TTS's fitted row)
                    v["enrolled"] = json!(lib.enrolled(&name));
                    // ready: its sample is there and reads, and an enabled model can speak it now
                    let reads = lib.sample_path(&name).is_some_and(|f| nextcuda_audio::wav_info(&f).is_ok_and(|(_, secs)| secs > 0.0));
                    // a voice that does not say what its sample says: not the models that clone only with the transcript
                    let said = v["text"].as_str().is_some_and(|t| !t.trim().is_empty());
                    let speakers: Vec<Value> = speakers.iter().filter(|id| said || !needs_text(&all, id)).cloned().collect();
                    v["ready"] = json!(reads && !speakers.is_empty());
                    v["models"] = json!(speakers);
                    if !reads {
                        v["problem"] = json!("its sample is missing or does not read: add it again");
                    } else if speakers.is_empty() {
                        v["problem"] = json!("no enabled speech model clones a voice (system.enable qwen3-tts-base or voxcpm2)");
                    }
                    v
                }).collect();
                Ok(json!({"voices": list}))
            }
            ("audio", "voices.remove") => {
                self.owned(&s(b, "name"), b)?;
                self.voices().remove(&s(b, "name")).map(|_| json!({"removed": s(b, "name")})).map_err(|e| (404, e))
            }
            ("audio", "voices.add") => {
                let bytes = http::unbase64(&s(b, "sample")).map_err(|e| (400, format!("sample: {e}")))?;
                let o = |k: &str| b[k].as_str().filter(|x| !x.trim().is_empty());
                if b["replace"] == true {
                    self.owned(&s(b, "name"), b)?;
                }
                let mut v = self.voices().add(&s(b, "name"), &bytes, o("text"), o("description"), o("language"), "clone", "a recording", b["replace"] == true)
                    .map_err(|e| (400, e))?;
                if let Some(owner) = o("owner") {
                    v = self.voices().tag(&s(b, "name"), "owner", json!(owner)).map_err(|e| (500, e))?;
                }
                // what it says, and when each word is said, heard now when it needs it (transcribe.rs)
                if crate::voices::needs_transcript(&v) {
                    self.hear_voices_soon();
                }
                Ok(json!({"voice": v, "sample": format!("http://nextcuda/v1/audio/voices/{}.wav", s(b, "name"))}))
            }
            ("audio", "voices.design") => self.design_voice(b, &all),
            ("video", "upload") => {
                let data = http::unbase64(&s(b, "data")).map_err(|e| (400, format!("data: {e}")))?;
                let r = self.studio_upload(&s(b, "name"), &data)?;
                Ok(r)
            }
            ("video", "control") if super::control::by_model(name, b) => self.control_by_model(b, &all),
            ("video", method) => {
                self.video_ensure()?;
                let v = call_for(&t, "POST", &format!("/rpc/{method}"), Some(b), 120).map_err(|e| (502, e))?;
                Ok(v.get("result").cloned().unwrap_or(v))
            }
            _ => Err((404, format!("no method {name}"))),
        }
    }

    /// `model3d.tool`: a CPU mesh tool run here, its result saved beside the meshes the 3D servers make
    fn mesh_tool(&self, b: &Value) -> Result<Value, Fail> {
        use nextcuda_model3d::mesh::tools;
        let dir = self.out_dir("model3d");
        let bytes = match (b["mesh"].as_str().filter(|x| !x.is_empty()), b["file"].as_str().filter(|x| !x.is_empty())) {
            (Some(m), _) => http::unbase64(m).map_err(|e| (400, format!("mesh: {e}")))?,
            (None, Some(f)) => {
                let f = f.rsplit('/').next().unwrap_or(f);
                let plain = crate::files::plain(f).filter(|x| x.ends_with(".glb")).ok_or_else(|| (400, format!("file {f}: a GLB's name")))?;
                std::fs::read(dir.join(plain)).map_err(|_| (404, format!("file {f}: no GLB of that name here")))?
            }
            _ => return Err((400, "mesh (GLB or OBJ, base64 / a data: URL / upload:<name>) or file (a GLB made here): required".into())),
        };
        let m = nextcuda_model3d::read_mesh(&bytes).map_err(|e| (400, format!("mesh: {e}")))?;
        let op = s(b, "op");
        let before = m.triangles();
        let t0 = std::time::Instant::now();
        let num = |k: &str| b[k].as_f64();
        let out = match op.as_str() {
            "decimate" => {
                let faces = num("faces").ok_or((400, "faces: required by decimate".to_string()))? as usize;
                let mat = m.material.clone();
                let mut d = tools::decimate(&m, faces.max(4));
                d.material = mat;
                d.compute_normals();
                d
            }
            "remesh" => {
                let mut r = tools::remesh(&m, num("edge").map(|x| x as f32), num("passes").map_or(5, |x| x.clamp(1.0, 20.0) as usize));
                r.compute_normals();
                r
            }
            "uv" => {
                let size = num("size").map_or(2048, |x| x.clamp(64.0, 8192.0) as u32);
                let mut u = tools::unwrap(&m, size, 4);
                if m.material.as_ref().is_some_and(|x| x.base_color.is_some()) || !m.colors.is_empty() {
                    u.material = Some(tools::bake(&u, &m, size).map_err(|e| (400, e))?);
                }
                if u.normals.is_empty() {
                    u.compute_normals();
                }
                u
            }
            "convert" => m,
            other => return Err((400, format!("op {other:?}: decimate, remesh, uv or convert"))),
        };
        let glb = nextcuda_model3d::mesh::glb::write(&out).map_err(|e| (500, e))?;
        std::fs::create_dir_all(&dir).map_err(|e| (500, format!("{}: {e}", dir.display())))?;
        let created = now() as u64;
        let name = format!("{created}-tool-{op}-{}.glb", self.next.lock().map(|mut n| { *n += 1; *n }).unwrap_or(0));
        let path = dir.join(&name);
        std::fs::write(&path, &glb).map_err(|e| (500, format!("{name}: {e}")))?;
        let took = t0.elapsed().as_secs_f64();
        let meta = json!({"model": "tool", "arch": format!("tool:{op}"), "prompt": op, "triangles": out.triangles(), "before": before, "took": took, "created": created,
                          "textured": out.material.as_ref().is_some_and(|x| x.base_color.is_some()), "rigged": out.skin.as_ref().map(|s| s.joints.len()),
                          "animated": nextcuda_model3d::frames(&out)});
        let _ = std::fs::write(path.with_extension("json"), serde_json::to_vec_pretty(&meta).unwrap_or_default());
        let mut e = crate::model3d::entry(&path).unwrap_or(meta);
        e["url"] = json!(format!("http://nextcuda/v1/model3d/files/{name}"));
        Ok(json!({"created": created, "data": [e]}))
    }

    /// A kind's output directory (the servers' NS_IMAGE_OUT / NS_AUDIO_OUT / NS_MODEL3D_OUT)
    pub(super) fn out_dir(&self, kind: &str) -> std::path::PathBuf {
        let (key, def) = match kind {
            "image" => ("NS_IMAGE_OUT", "images"),
            "model3d" => ("NS_MODEL3D_OUT", "model3d"),
            _ => ("NS_AUDIO_OUT", "audio"),
        };
        std::path::PathBuf::from(self.o.cfg.get(key).unwrap_or_else(|| format!("{}/.local/share/nextcuda/{def}", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))))
    }

    /// `<kind>.upload {name, data}`: a picture (checked, kept as sent) or a recording (any format voices take, kept as
    /// WAV) under <output>/uploads, named up_<unix>_<name>
    fn upload(&self, kind: &str, b: &Value) -> Result<Value, Fail> {
        let data = http::unbase64(&s(b, "data")).map_err(|e| (400, format!("data: {e}")))?;
        if data.is_empty() {
            return Err((400, "data: empty".into()));
        }
        let raw = s(b, "name");
        let clean: String = raw.rsplit('/').next().unwrap_or("").chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).take(60).collect();
        let ext = clean.rsplit_once('.').map(|(_, e)| e.to_lowercase()).unwrap_or_default();
        let (stem, bytes) = if kind == "image" {
            if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp") {
                return Err((400, format!("name {raw:?}: a picture's name (png, jpg, jpeg, webp)")));
            }
            crate::image::picture(&data, "data").map_err(|e| (400, e))?;
            (clean.clone(), data)
        } else if kind == "model3d" {
            match ext.as_str() {
                "png" | "jpg" | "jpeg" | "webp" => {
                    nextcuda_model3d::read_picture(&data).map_err(|e| (400, format!("data: {e}")))?;
                }
                "glb" | "obj" => {
                    nextcuda_model3d::read_mesh(&data).map_err(|e| (400, format!("data: {e}")))?;
                }
                _ => return Err((400, format!("name {raw:?}: a picture's or a mesh's name (png, jpg, jpeg, webp, glb, obj)"))),
            }
            (clean.clone(), data)
        } else {
            if !matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg" | "m4a") {
                return Err((400, format!("name {raw:?}: a recording's name (wav, mp3, flac, ogg, m4a)")));
            }
            // kept as WAV, its channels kept (a song's source is stereo; a voice or a transcript mixes them when read)
            let a = nextcuda_audio::read_audio(&data).map_err(|e| (400, format!("data: {e}")))?;
            (format!("{}.wav", clean.rsplit_once('.').map_or(clean.as_str(), |x| x.0)), a.wav(&[]))
        };
        let dir = self.out_dir(kind).join("uploads");
        std::fs::create_dir_all(&dir).map_err(|e| (500, format!("{}: {e}", dir.display())))?;
        let name = format!("up_{}_{stem}", now() as u64);
        std::fs::write(dir.join(&name), &bytes).map_err(|e| (500, format!("{name}: {e}")))?;
        let mut r = crate::files::stat(&dir.join(&name)).map_err(|e| (500, e))?;
        r["name"] = json!(name);
        r["ref"] = json!(format!("upload:{name}"));
        Ok(r)
    }

    /// The fields of a request that may name an upload, by method: (field, is a list)
    fn upload_fields(name: &str) -> (&'static str, &'static [(&'static str, bool)]) {
        match name {
            "image.generate" => ("image", &[("image", false), ("init_image", false)]),
            "image.edit" => ("image", &[("images", true), ("image", false)]),
            "image.ocr" => ("image", &[("images", true)]),
            "audio.speak" => ("audio", &[("ref_audio", false), ("speakers", true)]),
            "audio.transcribe" => ("audio", &[("audio", false)]),
            "audio.edit" => ("audio", &[("audio", false)]),
            "audio.isolate" => ("audio", &[("audio", false)]),
            "audio.generate" => ("audio", &[("audio", false)]),
            "audio.voices.add" => ("audio", &[("sample", false)]),
            "model3d.generate" => ("model3d", &[("image", false), ("images", true)]),
            "image.upscale" | "image.vectorize" | "image.remove_background" | "image.layers" | "image.svg_fit" | "image.describe" => ("image", &[("image", false)]),
            "model3d.rig" | "model3d.tool" => ("model3d", &[("mesh", false)]),
            _ => ("", &[]),
        }
    }

    /// The request with every "upload:<name>" and "blob:<id>" (or a bare blob id) read in as base64 (none named: None);
    /// an upload or blob not here is 404, a blob of another family than its field takes 400 (blob.rs)
    fn uploads_in(&self, method: &str, b: &Value) -> Result<Option<Value>, Fail> {
        use super::blob::{self, Ref};
        let (kind, fields) = Self::upload_fields(method);
        let dir = self.out_dir(kind).join("uploads");
        let store = self.blobs();
        blob::resolve(b, fields, &|what: String, field: &str, r: Ref| match r {
            Ref::Blob(id) => blob::read_for(&store, &what, field, &id),
            Ref::Upload(n) => {
                let plain = crate::files::plain(&n).filter(|x| x.starts_with("up_")).ok_or_else(|| (400, format!("{what}: upload:{n} is not an upload's name ({kind}.upload answers it)")))?;
                let bytes = std::fs::read(dir.join(plain)).map_err(|_| (404, format!("{what}: no upload {plain} here ({kind}.upload it, or it was deleted)")))?;
                Ok(json!(http::base64(&bytes)))
            }
        })
    }

    /// A saved voice that has an owner may be replaced or removed only by a request naming that owner
    fn owned(&self, name: &str, b: &Value) -> Result<(), Fail> {
        let Some(v) = self.voices().get(name) else { return Ok(()) };
        match v["owner"].as_str() {
            Some(o) if o != s(b, "owner").trim() => Err((409, format!("owner: voice {name} belongs to {o:?} - name that owner to replace or remove it"))),
            _ => Ok(()),
        }
    }

    /// system.cards: each GPU in one neutral shape - what any engine on any box can report
    fn cards_view(&self, all: &[Value]) -> Value {
        let mut cards = self.named_cards(all);
        let models = self.model_states(all, &cards);
        self.vouch(&mut cards, &models);
        let by_port = self.running_by_port();
        let vid = self.running_video();
        let list: Vec<Value> = cards.as_array().into_iter().flatten().map(|c| {
            let total = c["vram_total_mb"].as_u64().unwrap_or(0);
            let used = c["vram_used_mb"].as_u64().unwrap_or(0);
            let procs: Vec<Value> = c["procs"].as_array().into_iter().flatten().map(|p| {
                let mut v = json!({"pid": p["pid"], "program": p["program"], "kind": p["kind"],
                "model": p["model_id"].as_str().or(p["model"].as_str()), "vram_mb": p["vram_mb"]});
                super::life::tag_job(&mut v, super::life::job_of_proc(p, &by_port, vid.as_ref()).as_ref());
                v
            }).collect();
            let models: Vec<Value> = c["procs"].as_array().into_iter().flatten().filter_map(|p| p["model_id"].as_str().map(|m| json!(m))).collect();
            json!({"gpu": c["index"], "name": c["name"], "bus": c["pci"], "vram_total_mb": total, "vram_used_mb": used, "vram_free_mb": total.saturating_sub(used),
                   "busy_pct": c["busy_pct"], "power_w": c["power_w"], "power_cap_w": c["power_cap_w"], "temp_c": c["temp_pkg"], "temp_vram_c": c["temp_vram"],
                   "models": models, "processes": procs, "vouched_mb": c["vouched_mb"], "overbooked": c["overbooked"],
                   "enabled_models": c["vouched"].as_array().into_iter().flatten().filter(|v| v["counted"] == true).map(|v| v["model"].clone()).collect::<Vec<_>>()})
        }).collect();
        json!({"cards": list})
    }

    /// system.files.stat / files.delete: a picture or sound in its kind's output directory, or through the studio
    /// a clip or upload
    fn file_op(&self, op: &str, b: &Value) -> Result<Value, Fail> {
        let kind = s(b, "kind");
        // a blob: its id (system.files.delete removes it - a made file's blob removes the file)
        if kind == "blob" {
            let id = s(b, "name");
            if op == "files.stat" {
                let m = self.blob_meta(&id)?;
                let mut r = crate::files::stat(&m.path).map_err(|e| (404, e))?;
                r["name"] = json!(m.id);
                r["id"] = json!(m.id);
                r["type"] = json!(m.ctype);
                r["ref"] = json!(format!("blob:{}", m.id));
                return Ok(r);
            }
            return match self.blobs().delete(&id)? {
                true => Ok(json!({"deleted": [id]})),
                false => Err((404, format!("no blob {id}"))),
            };
        }
        let name = crate::files::plain(&s(b, "name")).map(str::to_string).ok_or_else(|| (400, "name: a plain file name (the last part of its URL)".to_string()))?;
        if kind == "video" {
            let (st, v) = http::call_status(&self.target("video"), "POST", &format!("/rpc/{op}"), Some(&json!({"name": name})), 120)
                .map_err(|e| (502, format!("the video studio does not answer: {e}")))?;
            if v["ok"] != true {
                return Err((st, s(&v["error"], "message")));
            }
            let mut r = v["result"].clone();
            if op == "files.stat" {
                r["url"] = json!(format!("http://nextcuda/v1/video/files/{name}"));
            }
            return Ok(r);
        }
        let sub = match kind.as_str() {
            "image" => "images",
            "audio" => "audio",
            "model3d" => "model3d",
            _ => return Err((400, "kind: image, audio, video or model3d".into())),
        };
        // an upload (up_...) is kept under uploads/
        let upload = name.starts_with("up_");
        let dir = if upload { self.out_dir(&kind).join("uploads") } else { self.out_dir(&kind) };
        let path = dir.join(&name);
        // what the servers make, not the saved voices or anything else kept there
        let ext = name.rsplit('.').next().unwrap_or("").to_lowercase();
        let ok = match kind.as_str() {
            "image" => matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp"),
            // a mesh and the picture and settings beside it; an upload (a picture or a mesh)
            "model3d" => matches!(ext.as_str(), "glb" | "obj" | "png" | "jpg" | "jpeg" | "webp" | "json"),
            _ => ext == "wav",
        };
        if !ok || !path.is_file() {
            return Err((404, format!("no {kind} file {name}")));
        }
        if op == "files.stat" {
            let mut r = crate::files::stat(&path).map_err(|e| (404, e))?;
            r["url"] = if upload { Value::Null } else { json!(format!("http://nextcuda/v1/{sub}/files/{name}")) };
            if upload {
                r["ref"] = json!(format!("upload:{name}"));
            }
            return Ok(r);
        }
        std::fs::remove_file(&path).map_err(|e| (500, format!("{name}: {e}")))?;
        Ok(json!({"deleted": [name]}))
    }

    /// system.files.get: where a file is - a path here (pictures, sound, meshes, uploads, a voice's sample), or the
    /// studio's route for a clip's files (its mp4, stills and thumbnail) - and its type (nextsycl's, on nextcuda's paths)
    fn file_source(&self, kind: &str, name: &str) -> Result<(FileSource, &'static str), Fail> {
        let missing = || (404, format!("no {kind} file {name}"));
        if kind == "blob" {
            let m = self.blob_meta(name)?;
            return Ok((FileSource::Path(m.path), m.ctype));
        }
        let plain = crate::files::plain(name).ok_or_else(|| (400, "name: a plain file name (the last part of its URL)".to_string()))?;
        let ext = plain.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
        let local = |dir: std::path::PathBuf, t: &'static str| {
            let p = if plain.starts_with("up_") { dir.join("uploads").join(plain) } else { dir.join(plain) };
            if p.is_file() { Ok((FileSource::Path(p), t)) } else { Err(missing()) }
        };
        match kind {
            "image" => {
                let t = match ext.as_str() {
                    "png" => "image/png",
                    "jpg" | "jpeg" => "image/jpeg",
                    "webp" => "image/webp",
                    "mp4" => "video/mp4",
                    _ => return Err(missing()),
                };
                local(self.out_dir("image"), t)
            }
            "audio" if ext == "wav" => local(self.out_dir("audio"), "audio/wav"),
            "audio" => Err(missing()),
            "model3d" => {
                // a settings .json beside a mesh goes out as bytes: application/json is the envelope's alone
                let t = match ext.as_str() {
                    "glb" => "model/gltf-binary",
                    "png" => "image/png",
                    "jpg" | "jpeg" => "image/jpeg",
                    "webp" => "image/webp",
                    "ply" | "obj" | "json" => "application/octet-stream",
                    _ => return Err(missing()),
                };
                local(self.out_dir("model3d"), t)
            }
            "voice" => {
                let v = plain.trim_end_matches(".wav");
                self.voices().sample_path(v).map(|p| (FileSource::Path(p), "audio/wav")).ok_or_else(|| (404, format!("no saved voice {v}")))
            }
            "video" => {
                if ext == "webp" {
                    return Ok((FileSource::Studio(format!("/internal_api/thumb/{plain}")), "image/webp"));
                }
                let t = if plain.ends_with(".preview.png") || plain.ends_with(".last.png") {
                    "image/png"
                } else if ext == "mp4" {
                    "video/mp4"
                } else {
                    return Err(missing());
                };
                Ok((FileSource::Studio(format!("/internal_api/out/{plain}")), t))
            }
            _ => Err((400, "kind: image, audio, video, model3d or voice".into())),
        }
    }

    /// system.files.get: one chunk of a file (at most crate::files::CHUNK bytes from offset), with the whole file's size;
    /// its SHA-256 with the first chunk (offset 0: hashing a clip of hundreds of MB again for each chunk would cost
    /// seconds each), null after - and null for a clip's still, which the studio does not hash
    fn file_get(&self, b: &Value) -> Result<FileBytes, Fail> {
        let kind = s(b, "kind");
        let name = s(b, "name");
        let offset = b["offset"].as_u64().unwrap_or(0);
        let length = b["length"].as_u64().unwrap_or(crate::files::CHUNK).clamp(1, crate::files::CHUNK);
        let (src, ctype) = self.file_source(&kind, &name)?;
        let past = |size: u64| (400u16, format!("offset {offset}: past the end ({size} bytes)"));
        match src {
            FileSource::Path(p) => {
                use std::io::{Read, Seek, SeekFrom};
                let size = std::fs::metadata(&p).map_err(|e| (404, format!("{name}: {e}")))?.len();
                if offset > size {
                    return Err(past(size));
                }
                let sha = if offset == 0 { crate::files::stat(&p).ok().and_then(|st| st["sha256"].as_str().map(str::to_string)) } else { None };
                let mut f = std::fs::File::open(&p).map_err(|e| (404, format!("{name}: {e}")))?;
                f.seek(SeekFrom::Start(offset)).map_err(|e| (500, e.to_string()))?;
                let mut bytes = Vec::new();
                f.take(length).read_to_end(&mut bytes).map_err(|e| (500, e.to_string()))?;
                Ok(FileBytes { name, kind, content_type: ctype, bytes, size, sha256: sha, offset })
            }
            FileSource::Studio(path) => {
                if !self.kinds_on(&self.models()).contains(&"video") {
                    return Err((409, "no video model is enabled".into()));
                }
                let range = format!("bytes={offset}-{}", offset + length - 1);
                let (st, head, body) = studio_get(&self.target("video"), &path, Some(&range)).map_err(|e| (502, format!("the video studio does not answer: {e}")))?;
                let sha = |f: &FileBytes| if f.offset == 0 && f.content_type == "video/mp4" { self.studio_sha(&f.name) } else { None };
                match st {
                    // the part asked for: its place in the whole from Content-Range
                    206 => {
                        let size = String::from_utf8_lossy(&head).lines().find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim().eq_ignore_ascii_case("content-range").then(|| v.rsplit('/').next().and_then(|t| t.trim().parse().ok())).flatten()
                        }).unwrap_or(0);
                        let mut f = FileBytes { name, kind, content_type: ctype, bytes: body, size, sha256: None, offset };
                        f.sha256 = sha(&f);
                        Ok(f)
                    }
                    // the whole file (a still: no ranges there), cut here
                    200 => {
                        let size = body.len() as u64;
                        if offset > size {
                            return Err(past(size));
                        }
                        let end = (offset + length).min(size);
                        let mut f = FileBytes { name, kind, content_type: ctype, bytes: body[offset as usize..end as usize].to_vec(), size, sha256: None, offset };
                        f.sha256 = sha(&f);
                        Ok(f)
                    }
                    416 => Err((400, format!("offset {offset}: past the end of {name}"))),
                    _ => Err((404, format!("no video file {name}"))),
                }
            }
        }
    }

    /// A finished clip's SHA-256 as the studio's files.stat gives it
    fn studio_sha(&self, name: &str) -> Option<String> {
        let (_, v) = http::call_status(&self.target("video"), "POST", "/rpc/files.stat", Some(&json!({"name": name})), 120).ok()?;
        v["result"]["sha256"].as_str().map(str::to_string)
    }

    /// image.canvases.list: the model's tested sizes, with the time measured on the pictures kept
    fn image_canvases(&self, b: &Value, all: &[Value]) -> Result<Value, Fail> {
        let id = self.pick("image", b, all)?;
        let hist = call_for(&self.file_target("image"), "GET", "/internal_api/history", None, 10).unwrap_or(json!({"data": []}));
        let def = all.iter().find(|m| m["id"] == id.as_str()).and_then(|m| m["defaults"]["size"].as_str().map(str::to_string)).unwrap_or_else(|| "1024x1024".into());
        let model = all.iter().find(|m| m["id"] == id.as_str()).cloned().unwrap_or(Value::Null);
        let (lo, hi) = super::precheck::size_range(&model);
        let qwen = model["arch"].as_str().is_some_and(|a| a.starts_with("qwen-image"));
        let most = super::precheck::max_pixels(&model);
        let list: Vec<Value> = IMAGE_CANVASES.iter().filter(|(w, h, _, _)| (lo..=hi).contains(w) && (lo..=hi).contains(h) && most.is_none_or(|p| w * h <= p)).map(|(w, h, a, note)| {
            // the notes on "the model's own" sizes are Qwen-Image's
            let note = if qwen || *note == "the default" || note.is_empty() { *note } else { "" };
            // seconds per step of the pictures of this size (several to a request: its time over them)
            let made: Vec<f64> = hist["data"].as_array().into_iter().flatten()
                .filter(|e| e["width"] == *w && e["height"] == *h && e["kind"] != "ocr")
                .filter_map(|e| Some(e["seconds"].as_f64()? / e["steps"].as_f64().filter(|s| *s > 0.0)?)).collect();
            let size = format!("{w}x{h}");
            json!({"size": size, "width": w, "height": h, "aspect": a, "note": note, "mpx": ((w * h) as f64 / 1e4).round() / 100.0, "default": size == def,
                   "seconds": if made.is_empty() { Value::Null } else { json!((made.iter().sum::<f64>() / made.len() as f64 * 100.0).round() / 100.0) },
                   "made": made.len()})
        }).collect();
        let rule = match model["arch"].as_str() {
            Some("moss-image") => "any width and height that are multiples of 16, 64 to 4096, up to about 4 megapixels (2048 x 2048, 2512 x 1680, 4096 x 1024); 1024 x 1024 is the default, the larger ones several times the time".to_string(),
            Some("ming-image") => "any width and height from 64 to 4096; the model draws at the 1024 or 2048 bucket nearest the size and its ratio".to_string(),
            Some("jeveration") => "512 x 512 only: the picture is one forward pass's 128 codes, decoded at 512".to_string(),
            _ => "any width and height that are multiples of 16; the model was trained up to about 1.8 megapixels (1328 x 1328) - larger works, slower and less sure".to_string(),
        };
        Ok(json!({"model": id, "rule": rule, "canvases": list}))
    }

    /// A file into the studio's output (its upload route takes the raw bytes)
    fn studio_upload(&self, name: &str, data: &[u8]) -> Result<Value, Fail> {
        use std::io::{Read, Write};
        let mut c = Conn::connect(&self.target("video")).map_err(|e| (502, format!("the studio does not answer: {e}")))?;
        let q: String = name.chars().map(|ch| if ch.is_ascii_alphanumeric() || "._-".contains(ch) { ch.to_string() } else { format!("%{:02X}", ch as u32 & 0xff) }).collect();
        write!(c, "POST /internal_api/upload?name={q} HTTP/1.1\r\nHost: studio\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", data.len())
            .and_then(|_| c.write_all(data)).map_err(|e| (502, e.to_string()))?;
        let mut out = Vec::new();
        c.read_to_end(&mut out).map_err(|e| (502, e.to_string()))?;
        let text = String::from_utf8_lossy(&out);
        let v: Value = text.split_once("\r\n\r\n").and_then(|(_, b)| serde_json::from_str(b).ok()).unwrap_or(Value::Null);
        if v["ok"] == true { Ok(json!({"name": v["name"]})) } else { Err((400, v["error"].as_str().unwrap_or("the upload failed").to_string())) }
    }

    /// The OpenAPI document of what the enabled kinds offer. Open (GET /openapi.yml needs no token), so it carries
    /// none: `<token>` in the examples; the page's own copy (`token`) has it filled in
    pub(crate) fn openapi(&self, req: &Request, token: bool) -> Value {
        let tok = if token { self.token.as_str() } else { "<token>" };
        let all = self.models();
        let on = self.kinds_on(&all);
        let host = req.host.clone().unwrap_or_else(|| "localhost:8000".into());
        let ids = |k: &str| -> Vec<Value> { all.iter().filter(|m| registry::kind_of(m) == k && m["enabled"] != false).map(|m| m["id"].clone()).collect() };
        let envelope = json!({"type": "object", "properties": {
            "ok": {"type": "boolean"}, "result": {"description": "the method's answer"},
            "error": {"type": "object", "required": ["code", "message", "retryable", "status"], "description": "ok false: everything about the failure (the HTTP status is 200 all the same)", "properties": {
                "code": {"type": "string", "description": "the convention to branch on (the list in the description above): invalid_request, invalid_params, unauthorized, not_found, conflict, busy, not_running, model_not_downloaded, no_room, wait_too_long, cancelled, unavailable, timeout, request_too_large, internal"},
                "message": {"type": "string", "description": "what was wrong, in words: the value, the limit or the nearest legal one, what to do"},
                "retryable": {"type": "boolean", "description": "true: the same call may work later unchanged (no_room, unavailable, timeout, busy); false: change the request"},
                "status": {"type": "integer", "description": "the code's number by convention (400, 404, 409, 499, 502, 503 ...): in the body, not the HTTP status, so another transport carries it"},
                "method": {"type": "string", "nullable": true, "description": "the method called"},
                "field": {"type": "string", "nullable": true, "description": "the request key at fault, when the message names one (steps, voice, images, size ...)"}}}}});
        let engines: Vec<String> = if on.contains(&"video") {
            call_for(&self.target("video"), "POST", "/rpc/engines.list", Some(&json!({})), 3).ok()
                .and_then(|v| v["result"]["engines"].as_array().map(|a| a.iter().filter_map(|e| e["quant"].as_str().map(str::to_string)).collect()))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut paths = Map::new();
        for m in table::methods().iter().filter(|m| on.contains(&m.kind)) {
            let mut props = Map::new();
            let mut required = Vec::new();
            for fd in &m.fields {
                // the field as its request struct declares it (type, #[schema] limits, its doc comment)
                let f = &fd.name.as_str();
                let req = &!fd.optional;
                // an optional field may be left out: its schema is the value's, not "or null"
                let mut bare = fd.clone();
                if let rpcgen::Shape::Nullable(inner) = &fd.shape {
                    bare.shape = (**inner).clone();
                }
                let mut p = rpcgen::field_schema(&bare);
                if !fd.doc.is_empty() {
                    p["description"] = json!(fd.doc);
                }
                if *f == "model" && !matches!(m.kind, "system" | "blob") {
                    p["enum"] = Value::Array(ids(m.kind));
                }
                // the names the studio takes now: the daemon's denoisers, ComfyUI's samplers and schedules
                if m.kind == "video" && m.name == "generate" {
                    match *f {
                        "engine" if !engines.is_empty() => p["enum"] = json!(engines),
                        "sampler" => p["enum"] = json!(nextcuda_diffusion::samplers::NAMES),
                        "schedule" => p["enum"] = json!(nextcuda_diffusion::Schedule::ALL.iter().map(|s| s.name()).collect::<Vec<_>>()),
                        _ => {}
                    }
                }
                props.insert(f.to_string(), p);
                if *req {
                    required.push(json!(f));
                }
            }
            let mut schema = json!({"type": "object", "properties": props});
            if !required.is_empty() {
                schema["required"] = Value::Array(required);
            }
            let example: Value = m.example.clone();
            let route = format!("/rpc/{}.{}", m.kind, m.name);
            let op = format!("{}.{}", m.kind, m.name);
            let mut ok = envelope.clone();
            if let Some(r) = spec::result(&op) {
                ok["properties"]["result"] = serde_json::from_str(&r).unwrap_or_else(|e| panic!("{op} result: {e}"));
                add_blob_ids(&mut ok["properties"]["result"]);
            }
            // every answer is HTTP 200 with the envelope; the errors it can carry are listed (x-errors, and in words)
            let mut errors = vec![json!({"status": 400, "code": "invalid_request", "when": "not POST, a query string, the body not a JSON object"}),
                                  json!({"status": 400, "code": "invalid_params", "when": "a value refused (error.message and error.field say which)"}),
                                  json!({"status": 401, "code": "unauthorized", "when": "no or a wrong token"})];
            let mut add = |st: u16, code: &str, when: String| match errors.iter_mut().find(|e| e["code"] == code && e["status"] == st) {
                // one entry a code: the method's own case first
                Some(e) => e["when"] = json!(format!("{when}; {}", e["when"].as_str().unwrap_or(""))),
                None => errors.push(json!({"status": st, "code": code, "when": when})),
            };
            for (st, code, when) in spec::errors(&op) {
                add(*st, code, when.to_string());
            }
            if !matches!(m.kind, "system" | "blob") {
                add(409, "conflict", format!("no {} model is enabled", m.kind));
            }
            if super::maint::starts_work(&op) {
                add(spec::MAINTENANCE.0, spec::MAINTENANCE.1, spec::MAINTENANCE.2.to_string());
                add(spec::DRAINING.0, spec::DRAINING.1, spec::DRAINING.2.to_string());
            }
            let words: Vec<String> = errors.iter().map(|e| format!("{} {}: {}", e["code"].as_str().unwrap_or(""), e["status"], e["when"].as_str().unwrap_or(""))).collect();
            let responses = json!({"200": {"description": format!("{{\"ok\": true, \"result\": ...}}, or {{\"ok\": false, \"error\": ...}} - errors are HTTP 200 too. Its errors: {}", words.join("; ")),
                                           "content": {"application/json": {"schema": ok}}}});
            let curl = format!("curl -s http://{host}{route} -H 'Authorization: Bearer {}' -H 'Content-Type: application/json' -d '{}'",
                               tok, example.to_string().replace('\'', "'\\''"));
            paths.insert(route, json!({"post": {
                "tags": [m.kind], "operationId": format!("{}.{}", m.kind, m.name), "summary": m.summary,
                "requestBody": {"required": true, "content": {"application/json": {"schema": schema, "example": example}}},
                "responses": responses,
                "x-errors": errors,
                "x-curl": curl,
            }}));
        }
        // the two non-JSON methods: raw bytes in and out (blob.rs)
        for (route, item) in spec::blob_paths(tok, &host, false) {
            paths.insert(route, item);
        }
        // the OpenAI-compatible routes and the files (openai.rs's table), of the kinds enabled; an example names the
        // kind's first enabled model, as a caller would
        let infos: Vec<rpcgen::RouteInfo> = openai::infos().into_iter().filter(|r| openai::kind_of(r.path).is_none_or(|k| on.contains(&k))).collect();
        for (path, mut ops) in rpcgen::route_paths(&infos).unwrap_or_else(|e| panic!("the /v1 routes: {e}")) {
            let kind = openai::kind_of(&path);
            for op in ops.as_object_mut().into_iter().flat_map(|o| o.values_mut()) {
                if let (Some(k), Some(e)) = (kind, op.pointer_mut("/requestBody/content/application~1json/example").and_then(|e| e.as_object_mut())) {
                    if let Some(first) = ids(k).first() {
                        e.insert("model".into(), first.clone());
                    }
                }
                op["responses"]["default"] = json!({"description": "OpenAI's error: {\"error\": {\"message\", \"type\"}} (HTTP 4xx / 5xx; 401 without the token)"});
                // a live conversation answers with the WebSocket, not a file (rpcgen's routes have no 101 of their own)
                if path == "/v1/realtime" {
                    if let Some(r) = op["responses"].as_object_mut() {
                        r.remove("200");
                        r.insert("101".into(), json!({"description": "Switching Protocols: the conversation's WebSocket (docs/api/realtime.md)"}));
                    }
                }
            }
            paths.insert(path, ops);
        }
        let mut schemas = rpcgen::components(&table::infos()).unwrap_or_default();
        // the /v1 routes' types beside the methods'
        for (k, v) in rpcgen::route_components(&openai::infos()).unwrap_or_default() {
            schemas.entry(k).or_insert(v);
        }
        json!({
            "openapi": "3.0.3",
            "info": {"title": "nextcuda", "version": crate::VERSION, "description": format!(
                "The box's API (nextcuda serve). Rules: POST /rpc/<kind>.<method>, every variable in the JSON body - no path variables, no query \
                 strings; answers {{\"ok\": true, \"result\": ...}} or {{\"ok\": false, \"error\": {{\"code\", \"message\", ...}}}}, always HTTP 200. The \
                 OpenAI-compatible /v1 routes and the files are the exception (HTTP statuses). Send Authorization: Bearer <token> with every /rpc and /v1 call (the token is on the page's API tab; \
                 this document needs none). Kinds here: {}. Generated {:.0}.\n\n{}\n\n{}",
                on.join(", "), now(), spec::CODES, spec::LABELS)},
            "servers": [{"url": format!("http://{host}")}],
            "security": [{"bearer": []}],
            // the named types the methods' requests refer to (their enums: ChainMode, FileKind ...), from methods.rs
            "components": {"securitySchemes": {"bearer": {"type": "http", "scheme": "bearer", "description": "the token on the page's API tab (NS_API_TOKEN, or serve.json)"}},
                           "schemas": schemas},
            "paths": paths,
        })
    }
}

/// Whether a speech model clones only with what the recording says (its card's `speech` lists `transcript`)
pub(super) fn needs_text(all: &[Value], id: &Value) -> bool {
    all.iter().find(|m| &m["id"] == id).is_some_and(|m| m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == "transcript")))
}

/// The features as system.version states them now: FEATURES, less what this box cannot do with the models it has
/// enabled - video.control.depth needs a depth model (a client offers depth control videos only where they are made)
pub(super) fn features_now(depth: bool) -> Vec<&'static str> {
    FEATURES.iter().copied().filter(|f| depth || *f != "video.control.depth").collect()
}

/// Every answer item that links a file (`url`) also carries its blob `id`: the document says so
fn add_blob_ids(schema: &mut Value) {
    match schema {
        Value::Object(o) => {
            if let Some(p) = o.get_mut("properties").and_then(|p| p.as_object_mut()) {
                if p.contains_key("url") && !p.contains_key("id") {
                    p.insert("id".into(), json!({"type": "string", "description": "the file's blob id (32 hex digits): POST /rpc/blob.download {id} is its raw bytes; blob:<id> in a request field names it"}));
                }
            }
            for v in o.values_mut() {
                add_blob_ids(v);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(add_blob_ids),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::{code_of, features_now, not_ported, removers_unasked, rpc_error, table, FEATURES};

    #[test]
    fn a_3d_requests_pictures_are_found_where_they_stand() {
        use serde_json::json;
        let mut b = json!({"image": "", "images": ["a", {"image": "b", "side": "back"}, {"side": "left"}], "seed": 1});
        for p in super::pictures_of(&mut b) {
            *p = json!(format!("{}-cut", p.as_str().unwrap()));
        }
        assert_eq!(b, json!({"image": "", "images": ["a-cut", {"image": "b-cut", "side": "back"}, {"side": "left"}], "seed": 1}));
        let mut b = json!({"image": {"image": "a", "side": "front"}});
        assert_eq!(super::pictures_of(&mut b).len(), 1);
        let all = vec![json!({"id": "rmbg-3.0", "kind": "image", "arch": "rmbg3"}), json!({"id": "zt", "kind": "image", "arch": "z-image"})];
        assert!(super::not_a_remover("rmbg-3.0", &all).is_none() && super::not_a_remover("zt", &all).is_some());
    }

    #[test]
    fn the_slow_remover_is_taken_unasked_only_when_it_is_the_only_one() {
        let m = |id: &str, arch: &str, on: bool| serde_json::json!({"id": id, "kind": "image", "arch": arch, "enabled": on});
        let ids = |all: &[serde_json::Value]| removers_unasked(all).iter().map(|m| m["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        let (slow, quick, draws) = (m("rmbg-3.0", "rmbg3", true), m("isnet-general-use", "isnet", true), m("z-image", "zimage", true));
        assert_eq!(ids(&[slow.clone(), draws.clone(), quick]), ["isnet-general-use"]);
        assert_eq!(ids(&[slow, draws, m("isnet-general-use", "isnet", false)]), ["rmbg-3.0"]);
    }

    #[test]
    fn depth_control_is_a_feature_only_with_a_depth_model() {
        assert!(features_now(true).contains(&"video.control.depth"));
        let without = features_now(false);
        assert!(!without.contains(&"video.control.depth"));
        assert!(without.contains(&"video.control") && without.contains(&"video.control.canny") && without.contains(&"video.control.gray"));
        assert_eq!(without.len() + 1, FEATURES.len());
    }

    #[test]
    fn nextsycls_methods_are_all_declared_and_the_unported_ones_say_so() {
        let has = |n: &str| table::methods().iter().any(|m| m.full() == n);
        for n in ["model3d.generate", "model3d.rig", "model3d.tool", "model3d.upload", "model3d.describePromptGuideMD", "system.drives",
                  "system.drive.measure", "system.move", "system.move.cancel", "audio.speak"] {
            assert!(has(n), "{n} is declared");
        }
        let m = |k: &str, n: &str| table::methods().iter().find(|m| m.kind == k && m.name == n).unwrap();
        // every one of them ported now
        assert!(table::methods().iter().all(|x| not_ported(x).is_none()));
        assert!(FEATURES.contains(&"model3d.generate") && FEATURES.contains(&"system.drives"));
        assert_eq!(code_of(501), "not_implemented");
        assert_eq!(rpc_error("model3d.generate", 501, None, "x")["retryable"], false);
        // Breeze TTS 2's fields are in audio.speak's contract
        assert!(m("audio", "speak").fields.iter().any(|f| f.name == "cfg"));
    }

    /// The document puts the /v1 routes' types beside the methods': a name both use is one type
    #[test]
    fn the_routes_and_the_methods_name_one_type_one_way() {
        let methods = rpcgen::components(&table::infos()).unwrap();
        let routes = rpcgen::route_components(&super::openai::infos()).unwrap();
        for (k, v) in &routes {
            if let Some(m) = methods.get(k) {
                assert_eq!(m, v, "{k} is two types: a method's and a /v1 route's");
            }
        }
        rpcgen::check_routes(&super::openai::infos()).unwrap();
        rpcgen::route_parity(&super::openai::infos()).unwrap();
    }

    #[test]
    fn an_rpc_error_says_everything_in_its_body() {
        let e = rpc_error("image.generate", 400, None, "steps 8: qwen-image-2.1-turbo-q8 runs its own 6 sigmas");
        assert_eq!((e["code"].as_str(), e["status"].as_u64(), e["retryable"].as_bool()), (Some("invalid_params"), Some(400), Some(false)));
        assert_eq!((e["method"].as_str(), e["field"].as_str()), (Some("image.generate"), Some("steps")));
        // a missing field, named in quotes
        assert_eq!(rpc_error("image.generate", 400, None, "image.generate needs \"prompt\"")["field"], "prompt");
        // a key that is not the method's is no field
        assert!(rpc_error("image.generate", 400, None, "qwen-image is busy")["field"].is_null());
        // no method (an unreadable request): null, not ""
        assert!(rpc_error("", 400, Some("request_too_large"), "over 256 MiB")["method"].is_null());
    }

    #[test]
    fn retry_follows_the_code_not_the_status_alone() {
        assert_eq!(rpc_error("system.load", 503, None, "its cards are busy")["code"], "no_room");
        assert_eq!(rpc_error("system.load", 503, None, "x")["retryable"], true);
        assert_eq!(rpc_error("video.generate", 409, Some("busy"), "a clip is being made")["retryable"], true);
        assert_eq!(rpc_error("video.cancel", 409, Some("not_running"), "no job is running")["retryable"], false);
        assert_eq!(rpc_error("image.enable", 409, None, "disabled")["retryable"], false);
        assert_eq!(rpc_error("audio.speak", 499, None, "cancelled")["code"], "cancelled");
        for (st, c) in [(400, "invalid_params"), (401, "unauthorized"), (404, "not_found"), (502, "unavailable"), (504, "timeout"), (500, "internal")] {
            assert_eq!(code_of(st), c);
        }
    }
}

/// A registry entry that upscales (an upscaler's architecture) rather than draws or reads
pub(super) fn upscales(m: &Value) -> bool {
    matches!(s(m, "arch").as_str(), "realesrgan" | "waifu2x" | "flashvsr" | "seedvr2")
}

/// A registry entry that writes pictures as SVG (StarVector) rather than draws them
/// A model that takes a picture apart into RGBA layers (image.layers: Qwen-Image-Layered)
pub(super) fn decomposes(m: &Value) -> bool {
    s(m, "arch") == "qwen-image-layered"
}

/// The enabled removers a call that names none may get: the slow one (RMBG-3.0: seconds a picture, both cards) only when
/// it is all there is
fn removers_unasked(all: &[Value]) -> Vec<&Value> {
    let mut on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "image" && m["enabled"] != false && removes_background(m)).collect();
    if on.iter().any(|m| s(m, "arch") != "rmbg3") {
        on.retain(|m| s(m, "arch") != "rmbg3");
    }
    on
}

/// A background remover (image.remove_background)
pub(super) fn removes_background(m: &Value) -> bool {
    matches!(s(m, "arch").as_str(), "birefnet" | "isnet" | "rmbg3")
}

pub(super) fn vectorizes(m: &Value) -> bool {
    matches!(s(m, "arch").as_str(), "starvector" | "unlimited-svg")
}

/// A registry entry that fits pictures with SVG paths (svgrender: image.svg_fit)
pub(super) fn fits_svg(m: &Value) -> bool {
    s(m, "arch") == "svgrender"
}

/// The words VectorFusion puts after a prompt for each style's drawing (its README's prompts; "on a white background"
/// because the paths are fitted over white)
pub(super) fn svg_style_words(style: &str) -> &'static str {
    match style {
        "pixelart" => "pixel art. trending on artstation",
        "sketch" => "minimal 2d line drawing, black lines on a white background. trending on artstation",
        "painting" => "a painting with visible brush strokes. trending on artstation",
        _ => "minimal flat 2d vector icon. lineal color. on a white background. trending on artstation",
    }
}

/// Why `id`, a registered model, cannot remove backgrounds; None when it can or is not registered (that is pick's to say)
pub(super) fn not_a_remover(id: &str, all: &[Value]) -> Option<String> {
    all.iter().any(|m| m["id"] == id && !removes_background(m)).then(|| format!("{id} does not remove backgrounds (birefnet, isnet-general-use, rmbg-3.0 do)"))
}

/// The pictures of a model3d.generate request, each where it stands in the body (a view is the picture, or {image, side})
fn pictures_of(body: &mut Value) -> Vec<&mut Value> {
    let Some(o) = body.as_object_mut() else { return Vec::new() };
    let views = o.iter_mut().filter(|(k, _)| matches!(k.as_str(), "image" | "images")).flat_map(|(_, v)| match v {
        Value::Array(a) => a.iter_mut().collect::<Vec<_>>(),
        v => vec![v],
    });
    views.filter_map(|v| if v.is_object() { v.get_mut("image") } else { Some(v) }).filter(|p| p.as_str().is_some_and(|p| !p.is_empty())).collect()
}

impl Home {
    /// The background remover a request names (it must remove backgrounds), else the loaded or first enabled one of those a
    /// call that names none may get
    fn remover_for(&self, b: &Value, all: &[Value]) -> Result<String, Fail> {
        if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
            let id = self.pick("image", b, all)?;
            return match not_a_remover(&id, all) {
                Some(why) => Err((400, why)),
                None => Ok(id),
            };
        }
        let on = removers_unasked(all);
        self.loaded_of("image").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
            .ok_or_else(|| (409, "no background remover is enabled (system.enable birefnet)".to_string()))
    }

    /// model3d.generate's `remover`: the request's pictures cut out first by the background remover it names (RMBG-3.0's
    /// outline where the 3D engines' own is BiRefNet's), each replaced by its cut-out - the 3D model reads the object's
    /// outline from its alpha. None named: nothing is done
    fn cut_out_first(&self, body: &mut Value, job: Option<&str>, all: &[Value]) -> Result<(), Fail> {
        let Some(name) = body.as_object_mut().and_then(|o| o.remove("remover")).filter(|r| r.as_str().is_some_and(|r| !r.is_empty())) else { return Ok(()) };
        let id = self.remover_for(&json!({"model": name}), all)?;
        for p in pictures_of(body) {
            let t = self.ensure_for(&id, job)?;
            self.sent(job);
            let ask = json!({"image": p.clone(), "model": id, "response_format": "b64_json", "request_id": job});
            let mut r = relay(&t, "POST", "/internal_api/images/remove-background", Some(&ask), 3600)?;
            *p = r["data"][0]["b64_json"].take();
            if !p.is_string() {
                return Err((502, format!("{id} answered without a cut-out")));
            }
        }
        Ok(())
    }

    /// The fitter a request names (it must fit SVG), else the loaded or first enabled one
    fn svg_fitter(&self, b: &Value, all: &[Value]) -> Result<String, Fail> {
        if b["model"].as_str().is_some_and(|x| !x.is_empty()) {
            let id = self.pick("image", b, all)?;
            if all.iter().any(|m| m["id"] == id.as_str() && !fits_svg(m)) {
                return Err((400, format!("{id} does not fit pictures with SVG paths; image.svg_fit needs svgrender-live")));
            }
            return Ok(id);
        }
        let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "image" && m["enabled"] != false && fits_svg(m)).collect();
        self.loaded_of("image").into_iter().find(|l| on.iter().any(|m| m["id"] == l.as_str())).or_else(|| on.first().map(|m| s(m, "id")))
            .ok_or_else(|| (409, "no SVG fitter is enabled (system.enable svgrender-live)".to_string()))
    }
}

/// nextsycl's audio.speak takes a script's speakers as two lists, `voices` (saved voices) or `ref_audios` (recordings);
/// nextcuda's `speakers` holds either (and a transcript each). Either list becomes speakers, so a caller writes one body
/// for both boxes; with speakers given too they must say the same (the platform sends speakers and voices alike)
pub(super) fn fold_speaker_lists(b: &Value) -> Result<Option<Value>, Fail> {
    let list = |k: &str| b[k].as_array().filter(|a| !a.is_empty()).cloned();
    let (voices, refs) = (list("voices"), list("ref_audios"));
    if voices.is_none() && refs.is_none() {
        return Ok(None);
    }
    if voices.is_some() && refs.is_some() {
        return Err((400, "audio.speak: voices or ref_audios, not both (speakers takes saved voices and recordings together)".into()));
    }
    let named = voices.or(refs).unwrap_or_default();
    if let Some(sp) = list("speakers") {
        if sp != named {
            return Err((400, "audio.speak: speakers and voices / ref_audios say different speakers: send one".into()));
        }
    }
    let mut o = b.clone();
    if let Some(m) = o.as_object_mut() {
        m.remove("voices");
        m.remove("ref_audios");
        m.insert("speakers".into(), Value::Array(named));
    }
    Ok(Some(o))
}

#[cfg(test)]
mod speaker_list_tests {
    use super::fold_speaker_lists;
    use serde_json::json;

    #[test]
    fn nextsycls_lists_become_speakers() {
        let v = fold_speaker_lists(&json!({"input": "Speaker 1: hi", "voices": ["ann", "bo"]})).unwrap().unwrap();
        assert_eq!(v, json!({"input": "Speaker 1: hi", "speakers": ["ann", "bo"]}));
        let r = fold_speaker_lists(&json!({"ref_audios": ["upload:a.wav"]})).unwrap().unwrap();
        assert_eq!(r["speakers"], json!(["upload:a.wav"]));
        // the platform's body: both, the same
        let both = fold_speaker_lists(&json!({"speakers": ["ann"], "voices": ["ann"]})).unwrap().unwrap();
        assert_eq!(both, json!({"speakers": ["ann"]}));
        assert!(fold_speaker_lists(&json!({"speakers": ["ann"], "voices": ["bo"]})).is_err());
        assert!(fold_speaker_lists(&json!({"voices": ["ann"], "ref_audios": ["x"]})).is_err());
        assert!(fold_speaker_lists(&json!({"speakers": ["ann"]})).unwrap().is_none());
    }
}

/// Where system.files.get reads a file: a path here, or a GET route of the video studio
enum FileSource {
    Path(std::path::PathBuf),
    Studio(String),
}

/// A file (or the part asked for) as system.files.get answers it
struct FileBytes {
    name: String,
    kind: String,
    content_type: &'static str,
    bytes: Vec<u8>,
    /// the whole file's
    size: u64,
    sha256: Option<String>,
    offset: u64,
}

impl FileBytes {
    /// system.files.get's result: done once this chunk reaches the end
    fn as_value(&self) -> Value {
        let len = self.bytes.len() as u64;
        json!({"kind": self.kind, "name": self.name, "size": self.size, "sha256": self.sha256, "content_type": self.content_type,
               "offset": self.offset, "length": len, "data_base64": http::base64(&self.bytes), "done": self.offset + len >= self.size})
    }
}

/// A GET of the studio's (a clip's file), with a Range when asked: (status, the head, the body)
fn studio_get(t: &crate::http::Target, path: &str, range: Option<&str>) -> Result<(u16, Vec<u8>, Vec<u8>), String> {
    use std::io::{Read, Write};
    let mut c = Conn::connect(t).map_err(|e| e.to_string())?;
    write!(c, "GET {path} HTTP/1.1\r\nHost: studio\r\n{}Connection: close\r\n\r\n", range.map(|r| format!("Range: {r}\r\n")).unwrap_or_default())
        .map_err(|e| e.to_string())?;
    let mut all = Vec::new();
    c.read_to_end(&mut all).map_err(|e| e.to_string())?;
    let at = all.windows(4).position(|w| w == b"\r\n\r\n").ok_or("a malformed answer")?;
    let head = all[..at + 4].to_vec();
    let status = String::from_utf8_lossy(&head).split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or("a malformed status line")?;
    Ok((status, head, all[at + 4..].to_vec()))
}
