//! The front door's RPC methods (`POST /rpc/<kind>.<method>`), each its #[rpc] handler (rpcgen, vendored in
//! vendor/rpcgen from vibe-creative-platform). The method table, the OpenAPI document's operations and request
//! schemas (api.rs `openapi`, which adds the box's own model ids and engines to them), system.version's list and
//! the wfe pages' typed client (`nextcuda gen-api`: wfe/<page>/src/gen/nextcuda.ts) are all made from what is
//! declared here - a method's name, its doc comment (the summary), its request struct (fields, their limits
//! with #[schema], their descriptions) and its example. Nothing about a method is written a second time: a
//! method missing here is no method, two of one name or a request type without #[derive(Rpc)] do not compile,
//! and a wfe call with a wrong field does not type-check.
//!
//! Each request struct passes on what else a caller sent (`rest`), so a request reaches the work as it came, its
//! known fields now checked for their types. The work is still `Home::rpc_inner`'s (api.rs); a handler's body
//! takes it over as each method moves here. The answers are `Untyped` until their structs are written (spec.rs
//! still describes them).

#![allow(clippy::large_enum_variant)]

use std::sync::{Arc, OnceLock};

use rpcgen::{rpc, Rpc, Untyped};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::Home;

type Fail = (u16, String);

/// A method's failure: the status and the words the envelope carries (a body that does not fit is a 400).
pub struct RpcFail(pub Fail);

impl From<rpcgen::BadPayload> for RpcFail {
    fn from(b: rpcgen::BadPayload) -> Self {
        RpcFail((400, b.0))
    }
}

impl From<Fail> for RpcFail {
    fn from(f: Fail) -> Self {
        RpcFail(f)
    }
}

type Answer = Result<Untyped, RpcFail>;

impl Home {
    /// A method's work as api.rs does it, given the request as it was checked
    fn legacy<T: Serialize>(self: &Arc<Self>, name: &str, req: T) -> Answer {
        let b = serde_json::to_value(req).map_err(|e| RpcFail((500, format!("{name}: the request did not encode: {e}"))))?;
        self.rpc_inner(name, &b).map(Untyped).map_err(RpcFail)
    }
}

/// A method as the rest of the front door reads it: its kind and name (`image` and `generate`), what it says it
/// does, its body's fields and an example body - all from its #[rpc] declaration.
pub struct Method {
    pub kind: &'static str,
    pub name: &'static str,
    pub summary: &'static str,
    pub fields: Vec<rpcgen::Field>,
    pub example: Value,
    pub info: rpcgen::MethodInfo,
    pub handler: fn(&Arc<Home>, Value) -> Result<Value, RpcFail>,
    pub check: fn(&Value) -> Result<(), rpcgen::BadPayload>,
}

impl Method {
    /// `kind.name`
    pub fn full(&self) -> &'static str {
        self.info.name
    }
}

/// Every method, in the order declared (the document's).
pub fn methods() -> &'static [Method] {
    static M: OnceLock<Vec<Method>> = OnceLock::new();
    M.get_or_init(|| {
        rpc_methods()
            .into_iter()
            .map(|mut m| {
                // (every method that runs a model takes rsvp_s: rsvp.rs)
                m.info = super::rsvp::with_field(m.info);
                let (kind, name) = m.info.name.split_once('.').expect("a dotted name");
                Method {
                    kind,
                    name,
                    summary: m.info.summary,
                    fields: m.info.request_fields(),
                    example: m.info.example_body(),
                    info: m.info.clone(),
                    handler: m.handler,
                    check: m.check,
                }
            })
            .collect()
    })
}

/// The method of a name, in any case (`IMAGE.Generate` is image.generate).
pub fn find(name: &str) -> Option<&'static Method> {
    methods().iter().find(|m| m.full().eq_ignore_ascii_case(name))
}

/// The table's own descriptions, for the document and the wfe client.
pub fn infos() -> Vec<rpcgen::MethodInfo> {
    methods().iter().map(|m| m.info.clone()).collect()
}

// generated once from the published request schemas (2026-10-26); maintained by hand from here

// ---- the options: a field of a fixed set of values is an enum (its word on the wire, as before) ----

/// A file's kind (where it lives): image | audio | video | model3d | voice (a saved voice's sample: system.files.get) |
/// blob (name is the blob's id: system.files.stat, get and delete; a made file's blob removes the file)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum FileKind {
    #[serde(rename = "image")]
    Image,
    #[serde(rename = "audio")]
    Audio,
    #[serde(rename = "video")]
    Video,
    #[serde(rename = "model3d")]
    Model3d,
    /// a saved voice's sample (system.files.get)
    #[serde(rename = "voice")]
    Voice,
    /// a blob, by its id (blob.upload, or a made file's data[].id)
    #[serde(rename = "blob")]
    Blob,
}

/// How a picture comes back: a URL, the bytes as base64 (OpenAI's names), or its blob id only: url | b64_json | blob
/// (every answer's data[] items carry `id` whatever the format: POST /rpc/blob.download {id} is the file's bytes)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum ResponseFormat {
    #[serde(rename = "url")]
    Url,
    #[serde(rename = "b64_json")]
    B64Json,
    #[serde(rename = "blob")]
    Blob,
}

/// A repaint's balance: balanced | conservative | aggressive
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum RepaintMode {
    #[serde(rename = "balanced")]
    Balanced,
    #[serde(rename = "conservative")]
    Conservative,
    #[serde(rename = "aggressive")]
    Aggressive,
}

/// ACE-Step 1.5's task: text2music | cover | repaint | edit | lego
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum AudioTask {
    #[serde(rename = "text2music")]
    Text2music,
    #[serde(rename = "cover")]
    Cover,
    #[serde(rename = "repaint")]
    Repaint,
    #[serde(rename = "edit")]
    Edit,
    #[serde(rename = "lego")]
    Lego,
}

/// YuE2's plan before the music: full (a melody and chords score) | melody (a melody alone) | off (none)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum SongCot {
    #[serde(rename = "full")]
    Full,
    #[serde(rename = "melody")]
    Melody,
    #[serde(rename = "off")]
    Off,
}

/// A mesh tool's operation: decimate | remesh | uv | convert
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum MeshOp {
    #[serde(rename = "decimate")]
    Decimate,
    #[serde(rename = "remesh")]
    Remesh,
    #[serde(rename = "uv")]
    Uv,
    #[serde(rename = "convert")]
    Convert,
}

/// How a clip carries on from the last: video | png | latent | none
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum ChainMode {
    #[serde(rename = "video")]
    Video,
    #[serde(rename = "png")]
    Png,
    #[serde(rename = "latent")]
    Latent,
    #[serde(rename = "none")]
    None,
}

/// H3's pace: standard (the options as named) | pika-flex (the model's six-step mode in one word)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum H3Speed {
    #[serde(rename = "standard")]
    Standard,
    #[serde(rename = "pika-flex")]
    PikaFlex,
}

/// LTX-2.5's model: dev (the take: 30 guided steps) | distilled (a preview: 8 steps, unguided)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum LtxVariant {
    #[serde(rename = "dev")]
    Dev,
    #[serde(rename = "distilled")]
    Distilled,
}

/// A reference picture's size: match | max
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum RefImageSize {
    #[serde(rename = "match")]
    Match,
    #[serde(rename = "max")]
    Max,
}

/// The text encoder: teacher | student
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum TextEncoder {
    #[serde(rename = "teacher")]
    Teacher,
    #[serde(rename = "student")]
    Student,
}

/// The upscaler: esrgan-general | esrgan-anime | latent
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum Upscaler {
    #[serde(rename = "esrgan-general")]
    EsrganGeneral,
    #[serde(rename = "esrgan-anime")]
    EsrganAnime,
    #[serde(rename = "latent")]
    Latent,
}

/// What system.state takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemStateReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.busy takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemBusyReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.ping takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemPingReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.version takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemVersionReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.files.stat takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemFilesStatReq {
    pub kind: FileKind,
    /// the file's name (the last part of its URL)
    pub name: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.files.delete takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemFilesDeleteReq {
    pub kind: FileKind,
    /// the file's name; a clip: h3_... with or without .mp4
    pub name: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.models takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemModelsReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.models.pull takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemModelsPullReq {
    /// the card's id (system.models, downloaded false)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.models.pulls takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemModelsPullsReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.models.pull.cancel takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemModelsPullCancelReq {
    /// the model being downloaded
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.cards takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemCardsReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.enable takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemEnableReq {
    /// the cards (default: as registered); several for a model that spans cards
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_vec_int")]
    pub gpus: Option<Vec<i64>>,
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.gpus takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemGpusReq {
    /// the cards: one or more (an image or audio model loads on the first of them with room)
    #[serde(deserialize_with = "rpcgen::de::vec_int")]
    pub gpus: Vec<i64>,
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.disable takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemDisableReq {
    /// a video model while a clip renders: stop the clip at its next step
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force: Option<bool>,
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.load takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemLoadReq {
    /// the model's registry id (system.models)
    pub model: String,
    /// answer when it has loaded (default: at once, loading in the background)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait: Option<bool>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.unload takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemUnloadReq {
    /// true: unload now only if the model is idle - answering no request, running no job, not loading - else refused
    /// with 409 busy (retryable; nothing is stopped mid-work); idle, it goes at once, over its pin (unpinned: the
    /// answer says unpinned) and its hold (rsvp_s or keep: hold_ended). Default false: unloaded after the requests it
    /// is answering, a pin kept (it loads it again)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_when_idle: Option<bool>,
    /// with force_when_idle: only its copy on this card (system.cards' index; another card's copy at work still
    /// refuses); not loaded there: nothing to do. Default: every copy
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 15)]
    pub gpu: Option<i64>,
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.unloadIdle takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemUnloadIdleReq {
    /// only the copies on this card (system.cards' index); default every card
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 15)]
    pub gpu: Option<i64>,
}

/// What system.pin takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemPinReq {
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.unpin takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemUnpinReq {
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What blob.stat takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct BlobStatReq {
    /// the blob's id: the XXH3-128 hash of its bytes, 32 lowercase hex digits (a client may hash its file and ask before uploading)
    pub id: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What blob.delete takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct BlobDeleteReq {
    /// the blob's id: 32 lowercase hex digits
    pub id: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.stats takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemStatsReq {
    /// the model's registry id (system.models: a row with stats_runs above 0 has runs)
    pub model: String,
    /// at most this many runs, newest first (default 100: all that are kept)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 1, max = 100)]
    pub limit: Option<i64>,
    /// what else the caller sent: ignored
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.eta takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemEtaReq {
    /// the method the request would call (image.generate, llm.chat ...)
    pub method: String,
    /// the request's parameters as the method takes them (only the size-driving ones matter)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
    /// the model (default: the one the request would pick)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the longest you would wait for it to start: the answer says whether it would be accepted (would_accept)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_willing_to_wait_s: Option<f64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.config takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemConfigReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.configSet takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemConfigSetReq {
    /// {NAME: value | null}
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub set: Option<serde_json::Map<String, serde_json::Value>>,
    /// the whole file instead
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.restart_when_idle takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemRestartWhenIdleReq {
    /// true: withdraw the request (also lifts a drain)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel: Option<bool>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.drain_and_shutdown takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemDrainAndShutdownReq {
    /// true: lift the drain (and the request)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel: Option<bool>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.restart takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemRestartReq {
    /// serve | switch | studio | video | image | audio | llm
    pub service: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.maintenance takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemMaintenanceReq {
    /// about how long, in seconds: retry_after_s and the notice's end
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_s: Option<f64>,
    /// what callers are told (kernel work on the GPUs, say)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// true: on, false: off; absent: just the state
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<bool>,
    /// true: unload the loaded models not answering now (frees the cards)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unload: Option<bool>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.drives takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemDrivesReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.drive.measure takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemDriveMeasureReq {
    /// the drive's id (nvme1n1) or its mount point (system.drives)
    pub drive: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.move takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemMoveReq {
    /// the drive's id (nvme1n1) or its mount point (system.drives)
    pub drive: String,
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What system.move.cancel takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemMoveCancelReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What llm.chat takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct LlmChatReq {
    /// keep the model loaded this long after the answer: picture, sound and video work does not stop it for room meanwhile (as /v1/chat/completions' X-Keep-Up-S header, which Open WebUI sends: 300). Absent: nothing kept - once idle the model may be stopped for other work
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 86400)]
    pub keep_up_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub max_tokens: Option<i64>,
    /// [{role, content}]
    pub messages: Vec<serde_json::Map<String, serde_json::Value>>,
    /// a chat model's id
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// OpenAI tool definitions
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Map<String, serde_json::Value>>>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What llm.requests takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct LlmRequestsReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What llm.models takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct LlmModelsReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What llm.describePromptGuideMD takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct LlmDescribePromptGuideMdReq {
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// A job's options at the front door: how it is queued and named, and whether the call waits for it.
#[derive(Deserialize, Serialize, Rpc)]
pub struct JobOpts {
    /// a group inside the project
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 60)]
    pub batch: Option<String>,
    /// queue it held: it waits until <kind>.queue.resume names it (its label), its project or batch
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = false)]
    pub held: Option<bool>,
    /// names the job for <kind>.status and <kind>.cancel (default: its id)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 120)]
    pub label: Option<String>,
    /// what people call this job: free text, 120 characters, never matched on
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 120)]
    pub title: Option<String>,
    /// a waiting job goes ahead of every waiting job of a lower priority (same priority: first come first made)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = -9, max = 9, default = 0)]
    pub priority: Option<i64>,
    /// a group of jobs held or released together (<kind>.queue.pause / resume), listed with <kind>.jobs {project}
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 60)]
    pub project: Option<String>,
    /// false: refused at once (409 busy, retryable) when the job would not start now - a server free and no runnable job waiting before it; true (default): it waits its turn
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub queue: Option<bool>,
    /// idempotent submit: a job of this id queued, running or done is answered instead of a new one (failed / cancelled: made again)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 200)]
    pub reentrant_id: Option<String>,
    /// true: answer when it ends (the job goes on if the call drops); false: answer at once with the job
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub wait: Option<bool>,
}

/// What image.generate takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageGenerateReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageGenerateBody,
}

/// What image.generate makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageGenerateBody {
    /// the guidance scale, 0 to 30: above 1, true guidance against negative_prompt - an empty one when none is given (two passes a step); 1 or less, one pass
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    /// p-h3-image-pdmd2 and p-h3-image: the deblock filter after the decoder (default true) - takes out the 16-pixel grid the H3 decoder leaves (each latent token's 16 x 16 tile written on its own): the fixed pattern every tile shares, estimated from the picture and subtracted at each tile's own amplitude, then a flatness-gated pass over the tile boundaries (H.264's edge test: off across real edges and texture). No blur. false: the decoder's pixels as they are. Other models refuse it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deblock: Option<bool>,
    /// with deblock: how much of the correction is applied, 0 to 1 (default 1; 0 is off). Clamped
    #[serde(rename = "deblock_strength", default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 1)]
    pub deblock_strength: Option<f64>,
    /// p-h3-image-pdmd2 (and p-h3-image): the sampler's eta - how much of each step's noise is fresh. 1 (the pDMD model's default; sampler lcm): each step lands x0, then the next level starts from it under new noise from the seed, the sampler the distillation was trained for (ComfyUI's SamplerLCM); 0 (sampler euler; the base model's default): deterministic flow Euler; between: the two noises mixed. Above 1 is 1. Other models refuse it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 1)]
    pub eta: Option<f64>,
    /// an init picture (base64, a data: URL, or upload:<name> from image.upload; at most 40 MP): a plain img2img - the denoise starts from it at strength and the prompt guides it (it is no reference: for an edit that reads the picture use image.edit). Needs strength below 1
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// each "name:scale" (a registered LoRA's id or a file) or {"name", "scale"}; [] unloads them
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(json = r#"{"items": {"oneOf": [{"type": "string", "description": "name:scale"}, {"type": "object", "properties": {"name": {"type": "string"}, "scale": {"type": "number", "default": 1}}, "required": ["name"]}]}}"#)]
    pub loras: Option<Vec<Value>>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// pictures
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub n: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    pub prompt: String,
    /// url (default) or b64_json
    #[serde(rename = "response_format", default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// with eta: the fresh noise's scale (ComfyUI's s_noise; default 1, clamped to 0..2)
    #[serde(rename = "s_noise", default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 2)]
    pub s_noise: Option<f64>,
    /// ComfyUI's names (euler, euler_ancestral, dpmpp_2m ...)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    /// WxH, e.g. 1024x1024, both multiples of 16 (default: the model's, or the init picture's aspect)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// image.info's steps: a few-step model (turbo) runs only its own count (6)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub steps: Option<i64>,
    /// with image: how far from it (ComfyUI's denoise: the last steps of a round(steps / strength)-step schedule); 0.3-0.6 is the usual img2img range
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0.05, max = 1)]
    pub strength: Option<f64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.edit takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageEditReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageEditBody,
}

/// What image.edit makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageEditBody {
    /// LoRAs for this edit, as image.generate takes them: each "name:scale" (a registered LoRA's id or a file) or
    /// {"name", "scale"}; [] unloads them
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(json = r#"{"items": {"oneOf": [{"type": "string", "description": "name:scale"}, {"type": "object", "properties": {"name": {"type": "string"}, "scale": {"type": "number", "default": 1}}, "required": ["name"]}]}}"#)]
    pub loras: Option<Vec<Value>>,
    /// p-h3-image-pdmd2 and p-h3-image: the deblock filter after the decoder (default true) - takes out the 16-pixel grid the H3 decoder leaves (each latent token's 16 x 16 tile written on its own): the fixed pattern every tile shares, estimated from the picture and subtracted at each tile's own amplitude, then a flatness-gated pass over the tile boundaries (H.264's edge test: off across real edges and texture). No blur. false: the decoder's pixels as they are. Other models refuse it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deblock: Option<bool>,
    /// with deblock: how much of the correction is applied, 0 to 1 (default 1; 0 is off). Clamped
    #[serde(rename = "deblock_strength", default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 1)]
    pub deblock_strength: Option<f64>,
    /// p-h3-image-pdmd2 (and p-h3-image): the sampler's eta - how much of each step's noise is fresh. 1 (the pDMD model's default; sampler lcm): each step lands x0, then the next level starts from it under new noise from the seed, the sampler the distillation was trained for (ComfyUI's SamplerLCM); 0 (sampler euler; the base model's default): deterministic flow Euler; between: the two noises mixed. Above 1 is 1. Other models refuse it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 1)]
    pub eta: Option<f64>,
    /// up to 8, base64, data: URLs or upload:<name> (image.upload) - PNG, JPEG, WebP; each at most 40 MP, the request at most 256 MiB; each is resized to about 1 MP, so 2048 px on the long side is plenty
    pub images: Vec<String>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the instructions
    pub prompt: String,
    /// true (default): the pictures condition the model as an edit's references (its vision tower reads them) as well as being where strength starts; false: a plain img2img - the denoise starts from the first picture and the prompt alone guides it, comparable with other tools' img2img (needs strength below 1)
    #[serde(rename = "reference", default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub reference: Option<bool>,
    /// url (default) or b64_json
    #[serde(rename = "response_format", default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    /// with eta: the fresh noise's scale (ComfyUI's s_noise; default 1, clamped to 0..2)
    #[serde(rename = "s_noise", default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 2)]
    pub s_noise: Option<f64>,
    /// default: the last picture's aspect
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub steps: Option<i64>,
    /// how far from the first picture: 1 (default) makes a new picture guided by it; below 1 starts from the first picture, encoded and noised to the level strength reaches: the run is the last steps of a round(steps / strength)-step schedule, exactly ComfyUI's KSampler denoise (a few-step model such as turbo starts at strength itself, then takes its own levels below it). With reference true the picture also conditions the model, which holds it closer than a plain img2img at the same number: measured on Qwen-Image 2.1, 0.9 keeps the framing, face, hair and clothes and still makes the change asked; 0.75 and below give back nearly the same picture. With reference false it behaves as other tools' img2img. The first picture is resized to the output's size
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0.05, max = 1, default = 1)]
    pub strength: Option<f64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.upscale takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageUpscaleReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageUpscaleBody,
}

/// What image.upscale makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageUpscaleBody {
    /// the picture: PNG, JPEG or WebP as base64, a data: URL or upload:<name> (image.upload)
    pub image: String,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// waifu2x's denoise level (-1: none)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = -1, max = 3)]
    pub noise: Option<i64>,
    #[serde(rename = "response_format", default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// the factor: Real-ESRGAN 2, 3 (animevideov3) or 4; waifu2x 1 (denoise only), 2, 4 ... 32 (its 2x model again each time)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub scale: Option<i64>,
    /// the tile's side in input pixels (Real-ESRGAN 200, waifu2x 400 by default: as the ncnn programs)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 32)]
    pub tile: Option<i64>,
    /// the upscaler's model (image.info's upscale list): realesrgan-x4plus (default at 4x), realesr-animevideov3 (default at 2x / 3x), ..., models-cunet (waifu2x's default)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.layers takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageLayersReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageLayersBody,
}

/// What image.layers makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageLayersBody {
    /// the picture to take apart: PNG, JPEG or WebP as base64, a data: URL or upload:<name> (image.upload). Transparency is kept (RGBA)
    pub image: String,
    /// how many layers to make: 2 to 10 (default 4; the model was trained on 3 to 8)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 2, max = 10, default = 4)]
    pub layers: Option<i64>,
    /// the model's id: an image model that takes pictures apart (qwen-image-layered-q4km); none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// what the picture shows (the caption); empty or absent: a describer that reads pictures writes one (image.describe, target qwen-image; the answer's captioned true)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// what not to show (default: a single space, the model's own)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// the denoising steps (default 50; 10 to 100)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 10, max = 100, default = 50)]
    pub steps: Option<i64>,
    /// true guidance against the negative prompt (default 4; 1 = off: one pass a step), 1 to 20
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 1, max = 20, default = 4)]
    pub cfg: Option<f64>,
    /// true (default): the guided prediction is rescaled to the conditional one's norm (the pipeline's cfg_normalize)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub cfg_normalize: Option<bool>,
    /// the working size's bucket: the picture is scaled to about resolution x resolution pixels, 640 (default) or 1024
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(default = 640)]
    pub resolution: Option<i64>,
    /// the noise's seed (default 0: the same picture and settings give the same layers)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0)]
    pub seed: Option<i64>,
    /// url (default): the server keeps the PNGs and links them; b64_json: the PNGs as base64
    #[serde(rename = "response_format", default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.remove_background takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageRemoveBackgroundReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageRemoveBackgroundBody,
}

/// What image.remove_background makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageRemoveBackgroundBody {
    /// the picture: PNG, JPEG or WebP as base64, a data: URL or upload:<name> (image.upload)
    pub image: String,
    /// true: the mask on its own too (an 8-bit grey PNG: mask_b64_json or mask_url)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = false)]
    pub mask: Option<bool>,
    /// the model's id (birefnet, isnet-general-use; rmbg-3.0: slower and finer, hair, fur, thin parts and holes); none: the loaded one, else the first enabled (rmbg-3.0 only when it is the only one)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// rembg's post_process_mask: an opening, a blur and a threshold at 127 - a hard 0 / 255 mask (what the platform asked rembg for)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = false)]
    pub post_process_mask: Option<bool>,
    /// b64_json (default): the PNGs as base64; url: the server keeps them and links them
    #[serde(rename = "response_format", default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// How long image.describe's prompt is: short | medium | long (~35 / ~90 / ~170 words; the tags family 12 / 25 / 45 tags)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum DescribeDetail {
    #[serde(rename = "short")]
    Short,
    #[serde(rename = "medium")]
    Medium,
    #[serde(rename = "long")]
    Long,
}

/// What image.describe takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageDescribeReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageDescribeBody,
}

/// What image.describe reads: the picture, the image model (or family) the prompt is for, how long and in what language.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageDescribeBody {
    /// the picture: PNG, JPEG or WebP as base64, a data: URL or upload:<name> (image.upload); at most 40 MP; transparency on white
    pub image: String,
    /// the family the prompt is written for - natural, qwen-image, z-image, h3, hunyuanimage, moss-image, ming-image, tags - or an image model's id (z-image-turbo, p-h3-image, qwen-image-2.1-turbo-q8 ...: its family by architecture when registered, else by its id's prefix)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "natural")]
    pub target: Option<String>,
    /// how long: short ~35, medium ~90, long ~170 words (tags: 12 / 25 / 45)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "medium")]
    pub detail: Option<DescribeDetail>,
    /// about this many words instead of detail's
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 8, max = 400)]
    pub max_words: Option<i64>,
    /// a negative prompt too, for a target that reads one (natural, qwen-image, hunyuanimage, moss-image, tags); for the others none is written and notes says so
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = false)]
    pub include_negative: Option<bool>,
    /// the prompt's language, by name
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 40, default = "English")]
    pub language: Option<String>,
    /// more for the describer (what to stress, what to leave out)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 2000)]
    pub instructions: Option<String>,
    /// the picture is shown to the describer at most this large (Lanczos, its aspect kept)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 65536, max = 4194304, default = 1048576)]
    pub max_pixels: Option<i64>,
    /// the describer's tokens at most (default 2 x words + 40, + 80 with a negative)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 16, max = 4096)]
    pub max_tokens: Option<i64>,
    /// 0: greedy (the same picture, the same prompt); above 0 sampled, seed fixes it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 2, default = 0)]
    pub temperature: Option<f64>,
    /// the sampling's seed (temperature above 0)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0)]
    pub seed: Option<i64>,
    /// with describer best, the chat model that describes: one that reads pictures (system.models: capability describe); none - the loaded chat model when it reads pictures (no swap), else the enabled one whose card takes the least memory
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// who describes: best (a chat model that reads pictures: model, else the loaded or smallest); native (the target's own text encoder - the target model's, or the family's enabled model with the smallest encoder; system.models: capability describe_native); or a describer's id from image.describers (a chat model, or an image model's text encoder: qwen3-vl-8b-instruct, qwen3-vl-4b-instruct), with any target
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "best")]
    pub describer: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.vectorize takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageVectorizeReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageVectorizeBody,
}

/// What image.svg takes: image.vectorize's body (model: an Unlimited-SVG model, none: the enabled one)
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageSvgReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageVectorizeBody,
}

/// What image.vectorize makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageVectorizeBody {
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 8, default = 2)]
    pub beams: Option<i64>,
    /// the picture: PNG, JPEG or WebP as base64, a data: URL or upload:<name> (image.upload)
    pub image: String,
    /// the sequence at most as the model counts it (StarVector: the picture's 257 rows and the prompt first, 5000 leaves 4741
    /// tokens of SVG; Unlimited-SVG: up to 32768)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 260, max = 32768, default = 5000)]
    pub max_length: Option<i64>,
    /// the SVG's tokens at most (the picture and the prompt not counted); none: from max_length, else the model's default
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 32768)]
    pub max_tokens: Option<i64>,
    /// true: the SVG drawn here too (a PNG on white, its longer side render_size)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render: Option<bool>,
    /// the drawn PNG's longer side in pixels (default 1024)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 16, max = 4096)]
    pub render_size: Option<i64>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(rename = "repetition_penalty", default, skip_serializing_if = "Option::is_none")]
    #[schema(default = 1.0)]
    pub repetition_penalty: Option<f64>,
    /// false: the likeliest tokens (beam search, or greedy with beams 1)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub sample: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = 1.0)]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = 0.9)]
    pub top_p: Option<f64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// An SVG style (VectorFusion's): iconography (filled closed paths: LIVE) | pixelart (a grid of squares) | sketch (black
/// open strokes) | painting (coloured open strokes)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Rpc)]
pub enum SvgStyle {
    #[serde(rename = "iconography")]
    Iconography,
    #[serde(rename = "pixelart")]
    Pixelart,
    #[serde(rename = "sketch")]
    Sketch,
    #[serde(rename = "painting")]
    Painting,
}

/// How a picture is fitted with SVG paths (image.svg_fit, image.svg_generate)
#[derive(Deserialize, Serialize, Rpc, Default)]
pub struct SvgFitSettings {
    /// the paths' kind (default iconography)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<SvgStyle>,
    /// paths in all (pixelart: squares a side); default 128 (pixelart 32, sketch and painting 96)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 1024)]
    pub paths: Option<i64>,
    /// the paths each layer adds, in order (their sum is the paths); default: the paths over eight layers
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<Vec<i64>>,
    /// optimiser steps a layer (default 250); at most 40,000 steps a fit
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 5000)]
    pub iters: Option<i64>,
    /// cubic segments a path (default 4; sketch 2, painting 1)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 16)]
    pub segments: Option<i64>,
    /// the canvas's longer side in pixels: the picture is fitted at that size (the SVG keeps its own); default 384
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 64, max = 1024)]
    pub size: Option<i64>,
    /// sketch and painting: the strokes' width in canvas pixels (default the longer side / 160, painting / 60)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stroke_width: Option<f64>,
    /// LIVE's unsigned-distance weighting of the loss (default on; off for pixelart)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub udf: Option<bool>,
    /// LIVE's self-intersection loss weight (default 0.01)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0.0, max = 10.0)]
    pub xing_weight: Option<f64>,
    /// "#rrggbb": a background rectangle in the SVG, and what the paths are fitted over; none: white, not written
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 7)]
    pub background: Option<String>,
    /// the progress carries the SVG as it stands every this many steps (and at each layer's end; 0: then only); default 25
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 5000, default = 25)]
    pub preview_every: Option<i64>,
    /// true: the final paths rendered as a PNG too (png_b64_json)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = false)]
    pub png: Option<bool>,
}

/// What image.svg_fit takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageSvgFitReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageSvgFitBody,
}

/// What image.svg_fit makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageSvgFitBody {
    /// the picture: PNG, JPEG or WebP as base64, a data: URL or upload:<name> (image.upload)
    pub image: String,
    /// the fitter's id (svgrender-live); none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    #[serde(flatten)]
    pub fit: SvgFitSettings,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.svg_generate takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageSvgGenerateReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: ImageSvgGenerateBody,
}

/// What image.svg_generate makes from: a prompt drawn by a picture model, then fitted.
#[derive(Deserialize, Serialize, Rpc)]
pub struct ImageSvgGenerateBody {
    #[schema(max_length = 4000)]
    pub prompt: String,
    /// the words put after the prompt for the drawing (none: the style's, VectorFusion's - iconography: "minimal flat 2d vector icon. lineal color. on a white background. trending on artstation"); "" for none
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 1000)]
    pub prompt_suffix: Option<String>,
    /// the model that draws the picture first (none: z-image-turbo when enabled, else the first enabled model that draws)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draw_model: Option<String>,
    /// the drawing's size, WxH (default 1024x1024)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 12)]
    pub draw_size: Option<String>,
    /// the drawing's steps (none: its model's default)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 100)]
    pub draw_steps: Option<i64>,
    /// the fitter's id (svgrender-live); none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the drawing's seed and the fit's
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    #[serde(flatten)]
    pub fit: SvgFitSettings,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.inpaint takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct VideoInpaintReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: VideoInpaintBody,
}

/// What video.inpaint makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoInpaintBody {
    /// the clip: MP4 / WebM / MOV ... as base64 or a data: URL
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<String>,
    /// or a clip made here (a video.generate clip's name, h3_..., with or without .mp4)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// what to remove on every frame: a picture (PNG / JPEG / WebP, base64 or a data: URL; white = remove), scaled to
    /// the clip's size
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    /// or a mask clip, frame for frame with the clip (grey: non-zero = remove), base64 or a data: URL
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_video: Option<String>,
    /// the region put through the model, "X,Y,W,H" in the clip's pixels (sides rounded down to multiples of 8); default:
    /// the mask picture's bounds with 64 pixels round them, or the whole frame for a mask clip. The rest of each frame is
    /// the source's
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<String>,
    /// the model's id; none: the loaded one, else the first enabled model that inpaints clips
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// ProPainter's --subvideo_length (default 80): the flow completion's sub-videos and how far references reach
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 2, max = 400)]
    pub subvideo_length: Option<i64>,
    /// ProPainter's --neighbor_length (default 10): a window's local frames
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 2, max = 40)]
    pub neighbor_length: Option<i64>,
    /// ProPainter's --ref_stride (default 10)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 100)]
    pub ref_stride: Option<i64>,
    /// RAFT's iterations (default 20)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 40)]
    pub raft_iter: Option<i64>,
    /// the mask grown by this many pixels first (default 4)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 64)]
    pub mask_dilation: Option<i64>,
    /// the H.264 encode's quality (lower: better, bigger)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 40, default = 16)]
    pub crf: Option<i64>,
    /// url (default): the server keeps the MP4 and links it
    #[serde(rename = "response_format", default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.upscale takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct VideoUpscaleReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: VideoUpscaleBody,
}

/// What video.upscale makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoUpscaleBody {
    /// the H.264 encode's quality (lower: better, bigger)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 40, default = 16)]
    pub crf: Option<i64>,
    /// or a clip made here (a video.generate clip's name, h3_..., with or without .mp4)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// as image.upscale
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub noise: Option<i64>,
    /// url (default): the server keeps the MP4 and links it
    #[serde(rename = "response_format", default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// as image.upscale
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub scale: Option<i64>,
    /// as image.upscale
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub tile: Option<i64>,
    /// as image.upscale (realesr-animevideov3: trained on video frames)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    /// the clip: MP4 / WebM / MOV ... as base64 or a data: URL
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.ocr takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageOcrReq {
    /// find blocks set side by side (a gutter between) and read each on its own (default true)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub columns: Option<bool>,
    /// several pages: each read on its own with its tiles (default true); false: the model's one-pass multi-page reading
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub each_page: Option<bool>,
    /// read the text inside the pictures the model marks (a second pass each; default true)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub figures: Option<bool>,
    /// the pages, base64, data: URLs or upload:<name> (image.upload), in order: pictures, or PDFs (split into their pages, 150 dpi)
    pub images: Vec<String>,
    /// default 8192
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub max_tokens: Option<i64>,
    /// an OCR model's id (default: the first enabled)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// no n-gram of this many tokens repeated (35; 0: off)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub ngram: Option<i64>,
    /// "document parsing." (default), "Free OCR.", "<|grounding|>Convert the document to markdown.", "Parse the figure."; several pages: each page under it, or (each_page false) the model's "Multi page parsing."; a <PAGE> mark before each page
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// 0 (default): greedy
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// one page: read its 640-pixel tiles too (default true)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiles: Option<bool>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.info takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageInfoReq {
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.status takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageStatusReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.jobs takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageJobsReq {
    /// ended jobs listed
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 200, default = 20)]
    pub limit: Option<i64>,
    /// only this project's
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.queue.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageQueueListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.queue.move takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageQueueMoveReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, default = 1)]
    pub position: Option<i64>,
    /// give it this priority too (where later jobs go)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = -9, max = 9)]
    pub priority: Option<i64>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.queue.pause takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageQueuePauseReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.queue.resume takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageQueueResumeReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.upload takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageUploadReq {
    /// the picture, base64 (a data: URL too)
    pub data: String,
    /// the file's name: png jpg jpeg webp; kept as up_<unix seconds>_<name> (letters, digits, . _ - kept, the rest _, 60 characters)
    pub name: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.cancel takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageCancelReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.canvases.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageCanvasesListReq {
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.progress takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageProgressReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.history takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageHistoryReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.describers takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageDescribersReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What image.describePromptGuideMD takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct ImageDescribePromptGuideMdReq {
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What a song takes beyond the sound's common fields (audio.generate, and /v1/audio/speech for a song model)
#[derive(Deserialize, Serialize, Rpc)]
pub struct SongFields {
    /// yue2-3b-q8: a score (ABC text) to sing over instead of one drawn (cot melody or full) - a cover's melody, or the
    /// score an earlier song came back with (its score) to sing it again with new words: the same seed and style keep the melody
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 200000)]
    pub abc: Option<String>,
    /// yue2-3b-q8: what it writes before the music - full (a melody and chords score; default), melody (a melody alone: covers), off (none; the codes guided 1.01 by default)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cot: Option<SongCot>,
    /// acestep-1.5, a task on a recording: the recording (WAV, MP3, FLAC, Ogg, M4A as base64 or a data: URL, or upload:<name> from audio.upload); the song is as long as it (repaint: to repaint_end). yue2-3b-q8, a cover: the recording whose score (SheetSage2: its melody for cot melody - the default then -, melody and chords for full) is sung in the new style with input's words (the song's own or new ones); option score-only true: the score alone
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<String>,
    /// acestep-1.5: the tempo (else the planner's, or none said)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub bpm: Option<i64>,
    /// cover: how close the start is to the recording, 0 (from noise) to 1 (0)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover_noise: Option<f64>,
    /// cover / repaint: the share of the steps conditioned on the recording, 0 to 1 (0.5)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover_strength: Option<f64>,
    /// acestep-1.5: key and scale, "C major", "F# minor"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// acestep-1.5 text2music: the 5 Hz planner LM writes the metas, the caption and the song's audio codes first (true, as the platform's use_lm)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planner: Option<bool>,
    /// repaint: seconds; -1 or none: the recording's end; past it: the song extended to it
    #[serde(rename = "repaint_end", default, skip_serializing_if = "Option::is_none")]
    pub repaint_end: Option<f64>,
    /// repaint: how much of the recording is kept at the span's edges (balanced)
    #[serde(rename = "repaint_mode", default, skip_serializing_if = "Option::is_none")]
    pub repaint_mode: Option<RepaintMode>,
    /// repaint: seconds into the recording (0)
    #[serde(rename = "repaint_start", default, skip_serializing_if = "Option::is_none")]
    pub repaint_start: Option<f64>,
    /// repaint, balanced: 0 keeps the most, 1 the least (0.5)
    #[serde(rename = "repaint_strength", default, skip_serializing_if = "Option::is_none")]
    pub repaint_strength: Option<f64>,
    /// edit: the words the recording sings now
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_lyrics: Option<String>,
    /// acestep-1.5: text2music (default: from the words alone); with audio - cover (the recording performed anew: input its words, instructions its sound), repaint (repaint_start to repaint_end made again; an end past the recording extends it), edit (new words sung over the recording: source_lyrics the words it sings now), lego (a vocal track over an instrumental: acestep-1.5-base)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<AudioTask>,
    /// acestep-1.5: beats a bar: "4", "3", "6"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_signature: Option<String>,
}

/// What speech takes beyond the sound's common fields (audio.speak, and /v1/audio/speech for a speech model)
#[derive(Deserialize, Serialize, Rpc)]
pub struct SpeechFields {
    /// carry on from speech made here (a book in chunks): the file name (or url) of the chunk before; its last sentences (up to 15 s, cut at a pause) are the in-context reference, after the saved voice's sample when voice names one - pace and voice go on, anchored to the voice. Needs a model that clones (picked for you when model is not given); a built-in voice name is dropped
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 200)]
    pub continue_from: Option<String>,
    /// a recording of the voice to clone: WAV as base64 or a data: URL, or upload:<name> (audio.upload, any format it takes) - the Base model
    #[serde(rename = "ref_audio", default, skip_serializing_if = "Option::is_none")]
    pub ref_audio: Option<String>,
    /// what the recording says: the closer, in-context clone (Breeze TTS 2: required, the exact transcript)
    #[serde(rename = "ref_text", default, skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
    /// several speakers (VibeVoice: input a script of "Speaker N: words" lines): each speaker's voice, Speaker 1's first - a saved voice's name, a recording (WAV, MP3, FLAC, Ogg, M4A as base64 or a data: URL) or upload:<name>, or {ref_audio | voice, ref_text}; a model that takes them is picked when model is not given
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 4)]
    pub speakers: Option<Vec<serde_json::Value>>,
    /// nextsycl's form of speakers: saved voices' names, Speaker 1's first (taken as speakers)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 4)]
    pub voices: Option<Vec<String>>,
    /// nextsycl's form of speakers: recordings (base64, a data: URL or upload:<name>), Speaker 1's first (taken as speakers)
    #[serde(rename = "ref_audios", default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 4)]
    pub ref_audios: Option<Vec<String>>,
    /// a built-in voice (qwen3-tts-custom: serena, vivian, uncle_fu, ryan, aiden, ono_anna, sohee, eric, dylan; audio.info lists them) or a saved one (audio.voices.list: spoken by a model that clones). Checked when submitted, the model loaded or not: an unknown name is a 400 at once (the message lists the voices). /v1/audio/speech also takes OpenAI's names (alloy, ash, ballad, coral, echo, fable, nova, onyx, sage, shimmer, verse): built-in voices of qwen3-tts-custom (vivian, ryan, aiden, serena), or a model's own voice
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
}

/// What audio.generate takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct AudioGenerateReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: AudioGenerateBody,
}

/// What audio.generate makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioGenerateBody {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    /// the lyrics, [verse] / [chorus] tags on lines of their own (empty: instrumental)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    /// the music: genre, mood, tempo, instruments, voice (with audio it may be left out: the recording's sound is kept)
    pub instructions: String,
    /// acestep-1.5: the lyrics' language as a code (en, zh, ja, es ...; default unknown)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub steps: Option<i64>,
    /// a song's own: what acestep-1.5 takes (a recording to work on, tempo, key, a repaint ...)
    #[serde(flatten)]
    pub song: SongFields,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.speak takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct AudioSpeakReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: AudioSpeakBody,
}

/// What audio.speak makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioSpeakBody {
    /// guidance with instructions (Breeze TTS 2: 4 by default for design and direction; 1 turns it off)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    /// the text to say (Breeze TTS 2: vocal events inline - English (laugh) (sigh) (cough) (clears throat), Chinese [笑] [叹气] [咳嗽] [清嗓子])
    pub input: String,
    /// how to say it (CustomVoice), or the voice to make up (VoiceDesign, Breeze TTS 2: write it in the language of the text); with a cloned voice (ref_audio or a saved voice) the direction of its tone, emotion, pace (Breeze TTS 2: voice direction - picked for you when model is not given)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// english, chinese, japanese ... or auto (default). Checked when submitted against the model's list (Qwen3-TTS: chinese, english, german, italian, portuguese, spanish, japanese, korean, french, russian); VoxCPM2 has no list and takes any
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the engine's own: greedy, temperature, top-k, streaming
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<serde_json::Map<String, serde_json::Value>>,
    /// the most to make
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    /// speech's own: the voice, a recording to clone, several speakers, carrying on
    #[serde(flatten)]
    pub speech: SpeechFields,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.edit takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct AudioEditReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: AudioEditBody,
}

/// What audio.edit edits: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct AudioEditBody {
    /// the recording: WAV, MP3, FLAC, Ogg or M4A as base64, a data: URL, or upload:<name> (audio.upload); at most 30 s of one speaker
    pub audio: String,
    /// what the recording says (its transcript: audio.transcribe makes one)
    pub original_text: String,
    /// what it should say: the words that differ are said anew, the rest kept
    pub target_text: String,
    /// the model's id (one whose speech has edit: zonos3-mini); none: the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the draws (the same seed, the same edit)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    /// a code or a name; none: the text decides
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// the engine's own (temperature ...)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<serde_json::Map<String, serde_json::Value>>,
    /// wav (the file) or url (JSON with its link, the default)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.isolate takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct AudioIsolateReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: AudioIsolateBody,
}

/// What audio.isolate isolates: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct AudioIsolateBody {
    /// the recording: WAV, MP3, FLAC, Ogg or M4A as base64, a data: URL, or upload:<name> (audio.upload); any rate, mixed to mono
    pub audio: String,
    /// the model's id (a voice isolator: voice-isolator, offline; voice-isolator-realtime, causal); none: the loaded or first enabled one
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// samples a second of the answer; none: the recording's own
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 8000, max = 192000)]
    pub rate: Option<i64>,
    /// voice-isolator-realtime: the look-ahead in ms, 0, 20 or 40 (default 20) - the stream it renders reads each frame's output this much later
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 40)]
    pub lookahead_ms: Option<i64>,
    /// voice-isolator: the render's chunk in seconds (default the checkpoint's 8)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0.05, max = 8)]
    pub chunk_seconds: Option<f64>,
    /// voice-isolator: the chunks' crossfade in seconds (default 2; at most half a chunk)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 4)]
    pub overlap_seconds: Option<f64>,
    /// false: the voice alone (no background file)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<bool>,
    /// wav (the voice's file) or url (JSON with the voice's and the rest's links, the default)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.transcribe takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct AudioTranscribeReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: AudioTranscribeBody,
}

/// What audio.transcribe makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioTranscribeBody {
    /// the recording: WAV, MP3, FLAC, Ogg or M4A as base64, a data: URL, or upload:<name> (audio.upload); any rate, mixed to mono (or file: the same, OpenAI's name; one of them is required)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<String>,
    /// a code or a name (en, english, de, german ...); none or auto: detected on the first 30 s
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the engine's own: condition (each window prompted with the text before it), no-speech (the silence threshold), fallback (decode an unsure window again, warmer)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<serde_json::Map<String, serde_json::Value>>,
    /// text that leads the first window: names, spelling, style (Whisper's initial_prompt)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// into English instead of the language spoken
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translate: Option<bool>,
    /// each word's start and end (and the model's probability for it)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub words: Option<bool>,
    /// also answer `spoken`: the stretches with words in them, a pause between words of this many seconds or more ending one (a sung song's instrumental parts fall between them); none: not worked out
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_s: Option<f64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.voices.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioVoicesListReq {
    /// only this owner's voices
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.voices.add takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioVoicesAddReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// lowercase letters, digits, - and _
    pub name: String,
    /// who it belongs to (an app or a person): voices.list filters by it, and replace / voices.remove of an owned voice must name it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 60)]
    pub owner: Option<String>,
    /// over a voice of that name
    #[serde(rename = "replace", default, skip_serializing_if = "Option::is_none")]
    pub replace: Option<bool>,
    /// the recording, base64, a data: URL or upload:<name> (audio.upload)
    pub sample: String,
    /// what the recording says (a closer clone)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.voices.design takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioVoicesDesignReq {
    /// the voice: age, gender, timbre, pace, emotion, accent
    pub instructions: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// a voice-design model
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub name: String,
    /// who it belongs to (as voices.add)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 60)]
    pub owner: Option<String>,
    #[serde(rename = "replace", default, skip_serializing_if = "Option::is_none")]
    pub replace: Option<bool>,
    /// another seed, another speaker of that kind
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    /// what the sample says (default: a ten-second line in the language)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.voices.remove takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioVoicesRemoveReq {
    pub name: String,
    /// the voice's owner, when it has one
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.info takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioInfoReq {
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.progress takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioProgressReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.history takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioHistoryReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.status takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioStatusReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.jobs takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioJobsReq {
    /// ended jobs listed
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 200, default = 20)]
    pub limit: Option<i64>,
    /// only this project's
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.queue.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioQueueListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.queue.move takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioQueueMoveReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, default = 1)]
    pub position: Option<i64>,
    /// give it this priority too (where later jobs go)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = -9, max = 9)]
    pub priority: Option<i64>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.queue.pause takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioQueuePauseReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.queue.resume takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioQueueResumeReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.upload takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioUploadReq {
    /// the recording, base64 (a data: URL too)
    pub data: String,
    /// the file's name; kept as up_<unix seconds>_<name>.wav (letters, digits, . _ - kept, the rest _, 60 characters)
    pub name: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.cancel takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioCancelReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What audio.describePromptGuideMD takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct AudioDescribePromptGuideMdReq {
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.generate takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct Model3dGenerateReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: Model3dGenerateBody,
}

/// What model3d.generate makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dGenerateBody {
    /// guidance
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    /// at most this many triangles (decimated to it)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub faces: Option<i64>,
    /// or a GLB made here to paint (its file name or url), as mesh
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// the picture: PNG, JPEG or WebP as base64, a data: URL or upload:<name> (model3d.upload); a transparent background is the object's outline, an opaque one is cut out (remove_background) (or {image, side}, as an item of images)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<serde_json::Value>,
    /// several views of the object (a multi-view model: model3d.info's abilities.views); each a picture or {image, side}
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 8, json = r#"{"items": {"oneOf": [{"type": "string"}, {"properties": {"image": {"type": "string"}, "side": {"description": "front, back, left, right, top, bottom, or an azimuth in degrees", "type": "string"}}, "type": "object"}]}}"#)]
    pub images: Option<Vec<serde_json::Value>>,
    /// a mesh to paint instead of making one (a model that textures: Hunyuan3D 2.1, hunyuan3d-2.1-paint): a GLB or OBJ as base64 or a data: URL; image says how it is painted
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<String>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the engine's own (model3d.info lists them)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<serde_json::Map<String, serde_json::Value>>,
    /// cut the background out of an opaque picture
    #[serde(rename = "remove_background", default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub remove_background: Option<bool>,
    /// the background remover that cuts the pictures out before the 3D model sees them, by name (image.remove_background's: rmbg-3.0, birefnet, isnet-general-use); none: the 3D model cuts an opaque picture itself (remove_background)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remover: Option<String>,
    /// the shape's grid / octree resolution: detail against time and memory
    #[serde(rename = "resolution", default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub resolution: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    /// denoising steps of each stage
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub steps: Option<i64>,
    /// PBR textures too (base colour, metallic-roughness); default: what the model does (model3d.info)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texture: Option<bool>,
    /// the texture's side in texels
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub texture_size: Option<i64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.rig takes.
#[derive(Deserialize, Serialize, Rpc)]
pub struct Model3dRigReq {
    #[serde(flatten)]
    pub job: JobOpts,
    #[serde(flatten)]
    pub body: Model3dRigBody,
}

/// What model3d.rig makes from: the body its kind's server takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dRigBody {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    /// or a GLB made here (model3d.generate's file name or url)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<f64>,
    /// an animating model: frames to make (UniMate: its 60-frame clip resampled to this many, 2 to 600)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub frames: Option<i64>,
    /// the mesh: GLB or OBJ as base64, a data: URL or upload:<name> (model3d.upload); UniMate's a rigged GLB (a skin of at most 71 joints under one root)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<String>,
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the engine's own
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<serde_json::Map<String, serde_json::Value>>,
    /// an animating model: the motion, in words ("a dragon flapping its wings"; UniMate: plain ASCII, "An object walks forward.")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub steps: Option<i64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.tool takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dToolReq {
    /// remesh: the edge length (default: the mesh's mean)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<f64>,
    /// decimate: at most this many triangles
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub faces: Option<i64>,
    /// or a GLB made here
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// the mesh: GLB or OBJ as base64, a data: URL or upload:<name>
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<String>,
    pub op: MeshOp,
    /// remesh: passes (5)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub passes: Option<i64>,
    /// uv: the texture's side (2048)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub size: Option<i64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.info takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dInfoReq {
    /// the model's id; none: the loaded one, else the first enabled
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.progress takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dProgressReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.history takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dHistoryReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.status takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dStatusReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.jobs takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dJobsReq {
    /// ended jobs listed
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0, max = 200, default = 20)]
    pub limit: Option<i64>,
    /// only this project's
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.queue.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dQueueListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.queue.move takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dQueueMoveReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, default = 1)]
    pub position: Option<i64>,
    /// give it this priority too (where later jobs go)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = -9, max = 9)]
    pub priority: Option<i64>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.queue.pause takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dQueuePauseReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.queue.resume takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dQueueResumeReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.upload takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dUploadReq {
    /// base64 (a data: URL too)
    pub data: String,
    /// the file's name: png jpg jpeg webp glb obj; kept as up_<unix seconds>_<name>
    pub name: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.cancel takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dCancelReq {
    /// the job's label (looked up first)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// or the reentrant_id it was submitted with (used when label is absent or empty)
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    pub reentrant_id: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What model3d.describePromptGuideMD takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct Model3dDescribePromptGuideMdReq {
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.generate takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoGenerateReq {
    /// a group inside the project, held or cleared together
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 60)]
    pub batch: Option<String>,
    /// a camera name: prev_cam / first_cam anchor on the series' clips of the same camera
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    /// the clip's place in its project's timeline (1 and up). Say it: without it the timeline reads the label's NN/MM, else the #N of reentrant_id
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 100000)]
    pub clip: Option<i64>,
    /// how the clip carries on from another, as one object (it sets guide_clip, first_audio, first_audio_s, first_frame, chain_mode, exposure_ref; those given flat win). There is no renormalisation step here: pin_renorm and other keys are listed back in ignored
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(json = r#"{"properties": {"color_reanchor": {"description": "true (= from), an anchor or a picture: the carried pictures scaled to its brightness (exposure_ref) - gain 0.75-1.35 on luminance, against drift"}, "context_frames": {"description": "0 or 17k + 5 (22 = 0.92 s): the last N frames of from as one moving keyframe at frame 0 (guide_clip) - the clip replays them, so trim N/2 each side at the join", "type": "integer"}, "from": {"default": "prev", "description": "anchor or file: the clip carried on from", "type": "string"}, "mode": {"description": "still: chain_mode", "enum": ["video", "png", "latent"], "type": "string"}, "sound": {"default": true, "description": "with context_frames: the sound's last N/24 s too (first_audio, first_audio_s)", "type": "boolean"}, "still": {"description": "from's last frame as the first frame (first_frame); default: when context_frames is 0", "type": "boolean"}}}"#)]
    pub chain: Option<serde_json::Map<String, serde_json::Value>>,
    /// how a first_frame clip is carried over: its mp4's last frame, its lossless .last.png, its last latent, or not at all
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "video")]
    pub chain_mode: Option<ChainMode>,
    /// noise on the first frame (harmful here: shows as confetti)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cond_noise_aug: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 1, default = 1)]
    pub control_end: Option<f64>,
    /// a mask clip or picture (file): regenerate inside it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_mask: Option<String>,
    /// the clip the mask applies to (file)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_source: Option<String>,
    /// the part of the steps the control steers
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 1, default = 0)]
    pub control_start: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 10, default = 1)]
    pub control_strength: Option<f64>,
    /// a ControlNet control clip (file); not with Ref2VA
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_video: Option<String>,
    /// the engine, by video.engines.list's quant (Q8_0 is read as INT8): H3's denoisers (REF2VA is chosen by itself when ref_images or ref_videos are given), or ltx2 (LTX-2.5 shots), or ltx2_upscale (a finished clip, twice the size: with source_clip and an empty prompt)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "INT8")]
    pub engine: Option<String>,
    /// anchor or file: a picture whose exposure and colour the clip keeps
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_ref: Option<String>,
    /// anchor or file: the sound the clip continues from
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_audio: Option<String>,
    /// seconds of first_audio to continue from
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_audio_s: Option<f64>,
    /// file: a driving soundtrack (a song, video.upload): the clip's length of it from soundtrack_start pinned under the whole clip as an audio keyframe - the picture is made to it (a singer's mouth to the singing) and the clip carries the file's own sound. Not with first_audio; a chain carries the picture only. For a whole song: a chain of clips, each from where its first frame is in the song (the previous start + (frames - context_frames) / 24), joined, the song laid under the join
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soundtrack: Option<String>,
    /// seconds into the soundtrack at the clip's first frame (default 0)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, default = 0)]
    pub soundtrack_start: Option<f64>,
    /// anchor or file: the clip starts on this picture / clip's last frame. ltx2: a picture file in the clips directory (png, jpg, webp - video.upload it), the clip's first frame (image to video); an anchor word or a clip is refused
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_frame: Option<String>,
    /// the length exactly, instead of seconds. H3: 17k + 5 (22, 39, 56 ... 107, 124 ... 362); another count is refused, the message naming the nearest two. ltx2: any count from 9 to 361 (the model works on 8k + 1 and the clip is cut to what was asked); width/32 x height/32 x ((frames - 1)/8 + 1) is at most 9216 tokens (1024 x 576 for 121 frames; 12.8 s a step at 640 x 384 for 121 frames, 39 s at 1024 x 576)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 9, max = 362)]
    pub frames: Option<i64>,
    /// motion guides, comma-separated (feature video.multi_guide): each "<anchor or file>[:frames[:at]]" - the last frames of a clip as one moving keyframe,
    /// or a picture (frames 1, the default for a picture) held at a frame of the clip as a pose keyframe: "prev:22:0,anchor.png:1:120"; `at` defaults to 0 and counts from the end when negative
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guide_clip: Option<String>,
    /// as width
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 256, max = 1344, default = 576, json = r#"{"multipleOf": 32}"#)]
    pub height: Option<i64>,
    /// "<series> NN/MM: text", e.g. "Harbour 03/12: the lamp": NN is the clip's place in video.timeline (the edit order), the text before it the series the anchors prev / first look in and the project when none is given. Letters, digits, _ and  -.,:'()!?/ only (others are dropped); labels name clips for video.cancel, video.queue.move and video.queue.remove
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 80)]
    pub label: Option<String>,
    /// what people call this job: free text, 120 characters, never matched on
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 120)]
    pub title: Option<String>,
    /// anchor or file: the clip ends on this picture (prev: the newest clip anywhere)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_frame: Option<String>,
    /// "path:strength"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(json = r#"{"items": {"maxLength": 200, "type": "string"}}"#)]
    pub loras: Option<Vec<String>>,
    /// H3: ignored (it runs at cfg 1, one pass a step, no unconditional branch, so a negative prompt has nothing to steer - say what is there instead; accepted and listed in the answer's ignored). ltx2: read, as the text of the guidance's unconditional branch
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// a queued clip goes ahead of every clip of a lower priority (same priority: first come first made)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = -9, max = 9, default = 0)]
    pub priority: Option<i64>,
    /// default: the label's series
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 60)]
    pub project: Option<String>,
    /// ltx2_upscale: the finished clip to make twice the size (a file in the clips directory, name or name.mp4; sides multiples of 32); the sound is copied. The result is a new clip, with its own name
    #[serde(rename = "source_clip", default, skip_serializing_if = "Option::is_none")]
    pub source_clip: Option<String>,
    /// ltx2: the model - dev (the take: 30 guided steps) or distilled (a preview: 8 steps, unguided); default dev
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "dev")]
    pub variant: Option<LtxVariant>,
    /// read as written - tokenized whole, no template, no sections parsed (ltx2: one paragraph of prose describing what is seen and heard; ltx2_upscale: send an empty string). H3 was trained on three fields in a fixed order: integrated_multimodal_description (shots, actions, camera, dialogue), overall_soundscape, non_diegetic_music; video.describePromptGuideMD has the form and its rules
    pub prompt: String,
    /// queue the clip when the studio is busy (false: 409 busy)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = false)]
    pub queue: Option<bool>,
    /// idempotent submit: a clip of this id queued, running or made is answered (reentered: true) instead of a new one; a failed one is made again
    #[serde(rename = "reentrant_id", default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 200)]
    pub reentrant_id: Option<String>,
    /// voices to speak in: <Audio 1> ... in the prompt
    #[serde(rename = "ref_audios", default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 3)]
    pub ref_audios: Option<Vec<String>>,
    /// reference pictures resized to the canvas, or kept as large as fits
    #[serde(rename = "ref_image_size", default, skip_serializing_if = "Option::is_none")]
    pub ref_image_size: Option<RefImageSize>,
    /// Ref2VA reference pictures (files in the clips directory), <Image 1> ... in the prompt
    #[serde(rename = "ref_images", default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 9)]
    pub ref_images: Option<Vec<String>>,
    /// the reference clips' sound too
    #[serde(rename = "ref_video_sound", default, skip_serializing_if = "Option::is_none")]
    pub ref_video_sound: Option<bool>,
    /// Ref2VA reference clips
    #[serde(rename = "ref_videos", default, skip_serializing_if = "Option::is_none")]
    #[schema(max_items = 3)]
    pub ref_videos: Option<Vec<String>>,
    /// "from-to" seconds to regenerate in source; a source shorter than the clip is extended
    #[serde(rename = "regen", default, skip_serializing_if = "Option::is_none")]
    pub regen: Option<String>,
    /// "x0,y0,x1,y1" pixels: regenerate only inside
    #[serde(rename = "regen_box", default, skip_serializing_if = "Option::is_none")]
    pub regen_box: Option<String>,
    /// ComfyUI's name (none: the engine's own Euler)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// ComfyUI's name
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    /// a distilled model's own noise levels, as timesteps of 1000 falling to 0 (Pika H3 Flex: "1000,750,500,250,100,40,0" with sampler lcm); the run takes one step between two
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knots: Option<String>,
    /// H3: `pika-flex` is the model's six-step mode in one word (the Pika H3 Flex adapter, the lcm sampler on its knots, six steps; the adapter must be pulled: nextcuda models pull pika-h3-flex-fl2va); standard: as the other options say
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<H3Speed>,
    /// length; H3: snapped up to the model's frame grid (17k + 5 frames at 24 fps: 4 s -> 107 frames), trained on 5.2-15.1 s; ltx2: seconds x 24 frames, as asked (5 s = 120). The answer's frames and seconds say what is made
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 1, max = 15.1, default = 10)]
    pub seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = -2147483648, max = 2147483648, default = 0)]
    pub seed: Option<i64>,
    /// flow shift of the sound (3)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift_audio: Option<f64>,
    /// flow shift of the picture (12)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift_video: Option<f64>,
    /// anchor or file: a masked run - this clip's latents are kept outside the regenerated part
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// denoising steps; below 8 only with a turbo LoRA. ltx2: default 30 (variant dev) or 8 (distilled, which with no steps named runs its own eight sigmas)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 40, default = 10)]
    pub steps: Option<i64>,
    /// the text encoder
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "teacher")]
    pub te: Option<TextEncoder>,
    /// the text encoder sees the reference pictures
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub te_pictures: Option<bool>,
    /// upscale at decode (1.5: the canvas 1.5 times); above 1 only
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 1)]
    pub upscale: Option<f64>,
    /// with upscale
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "esrgan-general")]
    pub upscaler: Option<Upscaler>,
    /// a multiple of 32; width x height at most 1032192 pixels (768 x 1344); video.canvases.list has the tested ones
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 256, max = 1344, default = 768, json = r#"{"multipleOf": 32}"#)]
    pub width: Option<i64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.status takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoStatusReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.wait takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoWaitReq {
    /// the longest it waits (above 60: refused)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 60, default = 30)]
    pub timeout_s: Option<f64>,
    /// the last version seen
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.cancel takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoCancelReq {
    /// a clip's label (none: the running clip)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.queue.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoQueueListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.queue.move takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoQueueMoveReq {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, default = 1)]
    pub position: Option<i64>,
    /// give it this priority too (where later clips go)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = -9, max = 9)]
    pub priority: Option<i64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.queue.remove takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoQueueRemoveReq {
    pub label: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.queue.pause takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoQueuePauseReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.queue.resume takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoQueueResumeReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.queue.clear takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoQueueClearReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.jobs.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoJobsListReq {
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub limit: Option<i64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.jobs.get takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoJobsGetReq {
    /// h3_YYYYMMDD_HHMMSS
    pub name: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.timeline takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoTimelineReq {
    pub project: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.projects.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoProjectsListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.films.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoFilmsListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.templates.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoTemplatesListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.engines.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoEnginesListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.canvases.list takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoCanvasesListReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.plan takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoPlanReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.summary takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoSummaryReq {
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.upload takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoUploadReq {
    /// the file, base64 (a data: URL too)
    pub data: String,
    /// the file's name: png jpg jpeg webp mp4 mov webm mkv wav mp3 flac m4a ogg; saved as ref_<unix seconds>_<name> (letters, digits, . _ - kept, the rest _, 60 characters)
    pub name: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// A control signal H3's Fun ControlNet-Union steers by
#[derive(Deserialize, Serialize, Rpc, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum ControlKind {
    /// edges, white on black (OpenCV's Canny: thresholds low / high)
    Canny,
    /// the clip's brightness (the 2.0 checkpoint's gray control: recolouring)
    Gray,
    /// a depth map, near bright (a depth model's: Depth Anything V2 - an image-queue job)
    Depth,
    /// a body-pose skeleton (an estimator's: DWPose)
    Pose,
}

/// What video.control takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoControlReq {
    /// depth only (a job of the image queue): wait, label, reentrant_id ... as video.upscale's; canny and gray answer while the call waits
    #[serde(flatten)]
    pub job: JobOpts,
    /// the clip to read: a file in the clips directory (video.upload it - MP4, WebM, MOV, MKV - or a finished clip's name)
    pub file: String,
    /// what to make of it (default canny); the ones this box makes are its features video.control.<control> - the rest are refused (400). depth needs a depth model enabled (409 otherwise)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<ControlKind>,
    /// depth: the depth model's id; none: the loaded one, else the first enabled (capability depth)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the canvas the clip will be made at (the source is scaled to cover it and cut in the middle, as video.generate does with a control video); none: the source's aspect at about 768 x 576
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 256, max = 1344)]
    pub width: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 256, max = 1344)]
    pub height: Option<i64>,
    /// the clip's length in frames at 24 fps (17k + 5, 22-362); none: the most the source has from start_s. A shorter source holds its last frame
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 22, max = 362)]
    pub frames: Option<i64>,
    /// seconds into the source to start from
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, default = 0)]
    pub start_s: Option<f64>,
    /// canny: the lower threshold on the gradient's size (cv2.Canny's, 0-255 pictures): weaker edges are dropped unless joined to a strong one
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 1000, default = 100)]
    pub low: Option<f64>,
    /// canny: the upper threshold: stronger edges are always kept
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 1000, default = 200)]
    pub high: Option<f64>,
    /// canny: stretch the clip's brightness (its 1st to 99th percentile) to the full range first, so a dim room's edges pass the thresholds
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = true)]
    pub normalize: Option<bool>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// What video.describePromptGuideMD takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct VideoDescribePromptGuideMdReq {
    /// the model's registry id (system.models)
    pub model: String,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// The box: the GPUs (memory by process and vouched for), every model's state, the front ends. Each loaded model says how long it has been loaded and how long since its last request: loaded_at, last_request_at (UTC, Unix seconds; last_request_at is now while a request runs, else when the last one ended, null with none since it loaded), loaded_s_ago, idle_s (seconds, as of the answer), unload_in_s, and its copies (instances: card, port, busy, the same clocks); a card's vouched rows carry its copy there's
#[rpc(name = "system.state", tags = "system", example = r#"{}"#)]
fn system_state(h: &Arc<Home>, req: SystemStateReq) -> Answer {
    h.legacy("system.state", req)
}

/// Is anything working: a clip made or waiting to run, a picture, sound or chat answered, a model loading; where work runs (slots, each with its copy's loaded_at, last_request_at, loaded_s_ago, idle_s). video.accepts says whether video.generate starts a clip at once (else 409 busy without queue: true)
#[rpc(name = "system.busy", tags = "system", example = r#"{}"#)]
fn system_busy(h: &Arc<Home>, req: SystemBusyReq) -> Answer {
    h.legacy("system.busy", req)
}

/// Is the control plane here, and does it take work: `available` (it answered), `maintenance` and, when on, `reason` (the notice's words) and `retry_after_s`. Nothing is loaded or started: the cheap call a client makes before sending work and after an error
#[rpc(name = "system.ping", tags = "system", example = r#"{}"#)]
fn system_ping(h: &Arc<Home>, req: SystemPingReq) -> Answer {
    h.legacy("system.ping", req)
}

/// The release, the API's version, the kinds enabled, the features this build has (names a client can test for) and the methods callable now
#[rpc(name = "system.version", tags = "system", example = r#"{}"#)]
fn system_version(h: &Arc<Home>, req: SystemVersionReq) -> Answer {
    h.legacy("system.version", req)
}

/// A file an answer linked, its bytes in base64: one chunk of at most 16 MiB from offset (done: true when it reaches the end; ask again from offset + length for the rest), with the whole file's size, type and SHA-256. Replaces the deprecated GET /v1/<kind>/files/<name> links (nextsycl's call, alike)
#[rpc(name = "system.files.get", tags = "system", example = r#"{"kind": "image", "name": "img_1792400000_0.png"}"#)]
fn system_files_get(h: &Arc<Home>, req: SystemFilesGetReq) -> Answer {
    h.legacy("system.files.get", req)
}

/// What system.files.get takes.
#[derive(Deserialize, Serialize, Rpc)]
#[allow(non_snake_case)]
pub struct SystemFilesGetReq {
    pub kind: FileKind,
    /// the file's name (the last part of the URL an answer gave; what system.files.stat takes)
    pub name: String,
    /// the first byte sent (default 0)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0)]
    pub offset: Option<i64>,
    /// at most this many bytes: one chunk (default and largest 16 MiB); a larger file is read by asking again from
    /// offset + length until done
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 16777216)]
    pub length: Option<i64>,
    /// what else the caller sent: passed on as it came
    #[serde(flatten)]
    pub rest: serde_json::Map<String, serde_json::Value>,
}

/// A file an answer linked: its bytes and SHA-256 (to check a download), mtime, URL
#[rpc(name = "system.files.stat", tags = "system", example = r#"{"kind": "video", "name": "h3_20261011_220723.mp4"}"#)]
fn system_files_stat(h: &Arc<Home>, req: SystemFilesStatReq) -> Answer {
    h.legacy("system.files.stat", req)
}

/// Delete a file: a picture, a song or speech, a clip (with its record, last frame, latents and sound tail; not while it is made) or an upload (ref_...)
#[rpc(name = "system.files.delete", tags = "system", example = r#"{"kind": "video", "name": "h3_20261011_220723"}"#)]
fn system_files_delete(h: &Arc<Home>, req: SystemFilesDeleteReq) -> Answer {
    h.legacy("system.files.delete", req)
}

/// Whether the store has a blob, and what it is: exists, type, size, name, created. A client hashes its file (XXH3-128, 32 hex digits), asks here and skips blob.upload when exists is true. The bytes go in with blob.upload and out with blob.download (both POST, not JSON: docs/api/blob.md)
#[rpc(name = "blob.stat", tags = "blob", example = r#"{"id": "0123456789abcdef0123456789abcdef"}"#)]
fn blob_stat(h: &Arc<Home>, req: BlobStatReq) -> Answer {
    h.legacy("blob.stat", req)
}

/// Delete a blob (a made file's blob deletes the file; one id is every caller's copy)
#[rpc(name = "blob.delete", tags = "blob", example = r#"{"id": "0123456789abcdef0123456789abcdef"}"#)]
fn blob_delete(h: &Arc<Home>, req: BlobDeleteReq) -> Answer {
    h.legacy("blob.delete", req)
}

/// Every registered model: kind, enabled, its GPUs, its state (disabled, unloaded, loading, loaded, busy, ready), what it can do (capabilities, methods), and loaded: since when and since its last request (loaded_at, last_request_at in UTC Unix seconds - the latter now while a request runs, else when the last one ended, null with none since it loaded; loaded_s_ago, idle_s, unload_in_s in seconds; instances: each copy's card, port and clocks); downloaded: true. Then every model a card offers that is not downloaded: downloaded: false, state not_downloaded, enabled false, bytes, the drive and folder it would go to, fits, its download under way (pull) - system.models.pull fetches one
#[rpc(name = "system.models", tags = "system", example = r#"{}"#)]
fn system_models(h: &Arc<Home>, req: SystemModelsReq) -> Answer {
    h.legacy("system.models", req)
}

/// Download a model a card offers (system.models: downloaded false), in the background: its files fetched (or linked when the machine has them; a partial file resumed), each SHA-256 checked, then the model registered and enabled. Into the first models folder with the room (NS_MODELS, then NS_MODEL_DIRS, then each drive's); one download at a time a folder (a second waits, queued). Answers at once with the download (system.models.pulls follows it)
#[rpc(name = "system.models.pull", tags = "system", example = r#"{"model": "qwen-image-2.1-q8"}"#)]
fn system_models_pull(h: &Arc<Home>, req: SystemModelsPullReq) -> Answer {
    h.legacy("system.models.pull", req)
}

/// The downloads under way and the last ones, newest first: model, state (queued, downloading, verifying, done, failed, cancelled), bytes_done, bytes_total, pct, speed (bytes a second), eta_s, drive, folder, error
#[rpc(name = "system.models.pulls", tags = "system", example = r#"{}"#)]
fn system_models_pulls(h: &Arc<Home>, req: SystemModelsPullsReq) -> Answer {
    h.legacy("system.models.pulls", req)
}

/// Stop a model's download: curl stopped, what it fetched kept (a pull again resumes it), nothing registered
#[rpc(name = "system.models.pull.cancel", tags = "system", example = r#"{"model": "qwen-image-2.1-q8"}"#)]
fn system_models_pull_cancel(h: &Arc<Home>, req: SystemModelsPullCancelReq) -> Answer {
    h.legacy("system.models.pull.cancel", req)
}

/// The GPUs, one neutral list: name, memory (total, used, free, and what the enabled models are counted for), load, power, temperature, the models and processes on each
#[rpc(name = "system.cards", tags = "system", example = r#"{}"#)]
fn system_cards(h: &Arc<Home>, req: SystemCardsReq) -> Answer {
    h.legacy("system.cards", req)
}

/// Offer a model on GPU(s): it loads on its first request and unloads when idle; chat models join Open WebUI's list
#[rpc(name = "system.enable", tags = "system", example = r#"{"gpus": [0], "model": "qwen-image-2.1-q8"}"#)]
fn system_enable(h: &Arc<Home>, req: SystemEnableReq) -> Answer {
    h.legacy("system.enable", req)
}

/// Change the cards a model may use (enabled or not); more than fit is allowed (the card shows overbooked). A loaded model moved off its card unloads: its next request loads it on the new cards
#[rpc(name = "system.gpus", tags = "system", example = r#"{"gpus": [0, 1], "model": "qwen3.8-27b-q4"}"#)]
fn system_gpus(h: &Arc<Home>, req: SystemGpusReq) -> Answer {
    h.legacy("system.gpus", req)
}

/// Withdraw a model: unloaded (after the requests it is answering), off Open WebUI's list and this spec
#[rpc(name = "system.disable", tags = "system", example = r#"{"model": "qwen-image-2.1-q8"}"#)]
fn system_disable(h: &Arc<Home>, req: SystemDisableReq) -> Answer {
    h.legacy("system.disable", req)
}

/// Load an enabled model now (otherwise its first request does; the home page has no button for it: pin is the manual control)
#[rpc(name = "system.load", tags = "system", example = r#"{"model": "minimax-music3", "wait": true}"#)]
fn system_load(h: &Arc<Home>, req: SystemLoadReq) -> Answer {
    h.legacy("system.load", req)
}

/// Unload a model now (it stays enabled): after the requests it is answering, or with force_when_idle only while it is idle (409 busy otherwise, nothing stopped), over its pin and hold
#[rpc(name = "system.unload", tags = "system", example = r#"{"model": "minimax-music3", "force_when_idle": true}"#)]
fn system_unload(h: &Arc<Home>, req: SystemUnloadReq) -> Answer {
    if req.force_when_idle == Some(true) {
        return h.unload_when_idle(&req.model, req.gpu.map(|g| g.max(0) as u64)).map(Untyped).map_err(RpcFail);
    }
    h.legacy("system.unload", req)
}

/// Unload every idle model when the box has no job open (running or waiting): the cards free for work outside the front door without waiting NS_IDLE_MINUTES; with a job open, refused busy (retryable) and nothing unloaded. A model answering a request, loading or pinned is left and named; gpu: only the copies on that card
#[rpc(name = "system.unloadIdle", tags = "system", example = r#"{"gpu": 0}"#)]
fn system_unload_idle(h: &Arc<Home>, req: SystemUnloadIdleReq) -> Answer {
    h.unload_idle(req.gpu.map(|g| g.max(0) as u64)).map(Untyped).map_err(RpcFail)
}

/// Pin an enabled model: it loads now (in the background) and stays: no idle unload, never stopped for another model's room (that one answers 503 no_room naming the pin). Kept across a restart of the front door; disabling the model unpins it
#[rpc(name = "system.pin", tags = "system", example = r#"{"model": "minimax-music3"}"#)]
fn system_pin(h: &Arc<Home>, req: SystemPinReq) -> Answer {
    h.legacy("system.pin", req)
}

/// Unpin a model: only the flag is cleared; it stays loaded until the idle rules take it
#[rpc(name = "system.unpin", tags = "system", example = r#"{"model": "minimax-music3"}"#)]
fn system_unpin(h: &Arc<Home>, req: SystemUnpinReq) -> Answer {
    h.legacy("system.unpin", req)
}

/// The ETA a request would get now - {wait_s, run_s, total_s, samples, basis (shape | model | none), spread} from the last 100 requests of its shape - and whether max_willing_to_wait_s would accept it; nothing is started, queued or loaded, so a caller can ask first and choose another machine
#[rpc(name = "system.eta", tags = "system", example = r#"{"method": "image.generate", "params": {"width": 1024, "height": 1024, "steps": 28}, "max_willing_to_wait_s": 120}"#)]
fn system_eta(h: &Arc<Home>, req: SystemEtaReq) -> Answer {
    h.legacy("system.eta", req)
}

/// A model's last runs from statistics.db (the last 100 of each model are kept), newest first: each run's method, its metrics as its kind tracks them (llm: pp_tok_s, tg_tok_s, prompt_tokens, generated, ttft_s, context_tokens; image: seconds, megapixels, steps, s_per_mp; video: s_per_frame by resolution; audio: realtime, took_s; model3d: took_s), the box's activity at the run, an outlier flag with why, and the chart its kind is read with
#[rpc(name = "system.stats", tags = "system", example = r#"{"model": "qwen3.6-27b-q4", "limit": 100}"#)]
fn system_stats(h: &Arc<Home>, req: SystemStatsReq) -> Result<super::stats::StatsAnswer, RpcFail> {
    h.stats_answer(&req.model, req.limit.unwrap_or(super::stats::KEEP as i64)).map_err(RpcFail)
}

/// The settings file (nextcuda.conf): its text, every setting the program reads (value, default, what reads it), the file's others
#[rpc(name = "system.config", tags = "system", example = r#"{}"#)]
fn system_config(h: &Arc<Home>, req: SystemConfigReq) -> Answer {
    h.legacy("system.config", req)
}

/// Change settings (the file copied first): set {NAME: value, NAME: null to remove} or text (the whole file); answers what changed and what must restart
#[rpc(name = "system.configSet", tags = "system", example = r#"{"set": {"NS_IDLE_MINUTES": "15"}}"#)]
fn system_config_set(h: &Arc<Home>, req: SystemConfigSetReq) -> Answer {
    h.legacy("system.configSet", req)
}

/// Restart what reads the settings: serve, switch, studio, video, image, audio or llm
#[rpc(name = "system.restart", tags = "system", example = r#"{"service": "switch"}"#)]
fn system_restart(h: &Arc<Home>, req: SystemRestartReq) -> Answer {
    h.legacy("system.restart", req)
}

/// Maintenance mode: the box set aside for development. On, what would start work (llm.chat, image/audio/video generation, edits, speech, system.load / enable, the OpenAI POST routes) is refused with error code maintenance (retryable, retry_after_s, the notice in error.maintenance; /v1: HTTP 503 + Retry-After); status, listings, cancels and guides answer as always; queued image and audio jobs wait, the video queue pauses, running work finishes; system.busy / version / state carry the notice, and Open WebUI's chats are answered with it. The answer to turning it on carries a bypass key: a request with the header X-Maintenance-Bypass: <key> goes through (a developer testing meanwhile). Without on: the current state
#[rpc(name = "system.maintenance", tags = "system", example = r#"{"eta_s": 3600, "message": "kernel work", "on": true, "unload": true}"#)]
fn system_maintenance(h: &Arc<Home>, req: SystemMaintenanceReq) -> Answer {
    h.legacy("system.maintenance", req)
}

/// Restart serve at the first idle moment, so systemd starts it on the new binary: answers at once {pending, draining: false, busy, reasons}; serve ends (exit 0, Restart=always) once nothing has been busy on two looks in a row (every 2 s, and when a job ends). New work is still taken meanwhile. {"cancel": true} withdraws the request. system.busy shows restart_pending
#[rpc(name = "system.restart_when_idle", tags = "system", example = r#"{}"#)]
fn system_restart_when_idle(h: &Arc<Home>, req: SystemRestartWhenIdleReq) -> Answer {
    h.legacy("system.restart_when_idle", req)
}

/// Like system.restart_when_idle, but from the call NEW work is refused (what maintenance refuses: chat, generation, edits, speech, system.load / enable, the OpenAI POST routes) with error code draining (retryable, retry_after_s 60; /v1: HTTP 503 + Retry-After); work already running or queued finishes, then serve ends for systemd to restart it. State, listings, status and cancels answer as always. {"cancel": true} lifts the drain. system.busy shows restart_pending and draining
#[rpc(name = "system.drain_and_shutdown", tags = "system", example = r#"{}"#)]
fn system_drain_and_shutdown(h: &Arc<Home>, req: SystemDrainAndShutdownReq) -> Answer {
    h.legacy("system.drain_and_shutdown", req)
}

/// The drives the models are on: device, PCIe link, mount, size, free space, the models' bytes, the read speed as measured (and when); each model's bytes by drive, whether it streams its weights from the disk while it serves, and for each other drive what a move needs or why it cannot move now; the move under way (or the last)
#[rpc(name = "system.drives", tags = "system", example = r#"{}"#)]
fn system_drives(h: &Arc<Home>, req: SystemDrivesReq) -> Answer {
    h.legacy("system.drives", req)
}

/// Measure a drive's read speed in the background (up to 4 GiB of its largest model files read with O_DIRECT, past the page cache; nothing written), kept with its date (system.drives). Refused while a model loads from it or a move uses it
#[rpc(name = "system.drive.measure", tags = "system", example = r#"{"drive": "nvme1n1"}"#)]
fn system_drive_measure(h: &Arc<Home>, req: SystemDriveMeasureReq) -> Answer {
    h.legacy("system.drive.measure", req)
}

/// Move a model's files to another drive, as a job (its progress in system.drives' move): each file copied and read back (size, SHA-256), then the registry repointed, then the old files removed - those another model names stay. Refused while the model is loaded or loading (stop it first), another move runs, or the drive lacks the room (plus 1%, at least 4 GiB); nothing loads the model while it moves
#[rpc(name = "system.move", tags = "system", example = r#"{"drive": "nvme1n1", "model": "olmocr-2-7b-q8"}"#)]
fn system_move(h: &Arc<Home>, req: SystemMoveReq) -> Answer {
    h.legacy("system.move", req)
}

/// Stop the move under way: what it copied is removed and the registry stays as it was (once the registry is repointed it finishes)
#[rpc(name = "system.move.cancel", tags = "system", example = r#"{}"#)]
fn system_move_cancel(h: &Arc<Home>, req: SystemMoveCancelReq) -> Answer {
    h.legacy("system.move.cancel", req)
}

/// A chat completion (OpenAI's body; stream is ignored - use /v1/chat/completions to stream)
#[rpc(name = "llm.chat", tags = "llm", example = r#"{"max_tokens": 200, "messages": [{"content": "Say hello in five words.", "role": "user"}], "model": "qwen3.8-flash-next-iq2_xs"}"#)]
fn llm_chat(h: &Arc<Home>, req: LlmChatReq) -> Answer {
    h.legacy("llm.chat", req)
}

/// The chat requests running and the last ones that ended, with their speeds as the server reports them live: prompt tokens (reused from the cache), read seconds, tokens generated, tok/s
#[rpc(name = "llm.requests", tags = "llm", example = r#"{}"#)]
fn llm_requests(h: &Arc<Home>, req: LlmRequestsReq) -> Answer {
    h.legacy("llm.requests", req)
}

/// The enabled chat models (what Open WebUI lists) and which is loaded
#[rpc(name = "llm.models", tags = "llm", example = r#"{}"#)]
fn llm_models(h: &Arc<Home>, req: LlmModelsReq) -> Answer {
    h.legacy("llm.models", req)
}

/// How to prompt the model, as Markdown
#[rpc(name = "llm.describePromptGuideMD", tags = "llm", example = r#"{"model": "qwen3.8-flash-next-iq2_xs"}"#)]
fn llm_describe_prompt_guide_md(h: &Arc<Home>, req: LlmDescribePromptGuideMdReq) -> Answer {
    h.legacy("llm.describePromptGuideMD", req)
}

/// Pictures from a prompt, or from an init picture (image + strength: img2img); the model loads first if it must. Checked when submitted (a bad value is a 400 even with wait: false)
#[rpc(name = "image.generate", tags = "image", example = r#"{"model": "qwen-image-2.1-q8", "prompt": "a lighthouse at dusk, oil painting", "size": "1024x768"}"#)]
fn image_generate(h: &Arc<Home>, req: ImageGenerateReq) -> Answer {
    h.legacy("image.generate", req)
}

/// Edit or compose pictures: the first is changed, the others are references the prompt names. With reference: false and strength below 1 it is a plain img2img (as image.generate's image). Checked when submitted (a bad value is a 400 even with wait: false)
#[rpc(name = "image.edit", tags = "image", example = r#"{"images": ["data:image/png;base64,iVBORw0..."], "prompt": "make it night, keep the lighthouse"}"#)]
fn image_edit(h: &Arc<Home>, req: ImageEditReq) -> Answer {
    h.legacy("image.edit", req)
}

/// A picture made bigger (an upscaler: Real-ESRGAN - realesrgan-x4plus, realesrgan-x4plus-anime, realesr-animevideov3 2x/3x/4x - or waifu2x - cunet, upconv_7 anime / photo, denoise -1 to 3, 1x to 32x), in overlapped tiles; alpha kept. A job like image.generate (wait, reentrant_id, status, cancel)
#[rpc(name = "image.upscale", tags = "image", example = r#"{"image": "upload:up_1792400000_still.png", "model": "real-esrgan", "scale": 4, "variant": "realesrgan-x4plus"}"#)]
fn image_upscale(h: &Arc<Home>, req: ImageUpscaleReq) -> Answer {
    h.legacy("image.upscale", req)
}

/// A picture written as SVG code by a vectorizer: StarVector-1B im2svg (a CLIP encoder and StarCoder-1B; logos, icons, simple illustrations: the picture flattened on white, 2 beams sampled, top_p 0.9) or Unlimited-SVG (diagrams, charts, logos, photos: image.svg). The answer's SVG is closed if the length stopped it and checked as XML (valid, parse_error; render: true adds a PNG of it); the SVG so far is in image.status's progress while it is written. A job like image.generate (wait, reentrant_id, status, cancel)
#[rpc(name = "image.vectorize", tags = "image", example = r#"{"image": "upload:up_1792400000_logo.png", "max_length": 5000, "model": "starvector-1b-im2svg"}"#)]
fn image_vectorize(h: &Arc<Home>, req: ImageVectorizeReq) -> Answer {
    h.legacy("image.vectorize", req)
}

/// A picture redrawn as structured, editable SVG (Unlimited-SVG: the DeepSeek-OCR architecture - SAM-B + CLIP-L see the picture on white, padded to 2048 x 2048, as 1057 tokens; a 3B MoE decoder, 0.5B active, writes the SVG, often past 10,000 tokens). image.vectorize with an Unlimited-SVG model (the enabled one when model is not given): greedy by default as the model's own inference; temperature 0 - 0.3 for diagrams and charts, 0.5 - 0.8 for photos. The answer's SVG is closed if the length stopped it and checked as XML (valid, parse_error); the SVG so far is in image.status's progress while it is written. A job like image.generate (wait, reentrant_id, status, cancel)
#[rpc(name = "image.svg", tags = "image", example = r#"{"image": "upload:up_1792400000_chart.png", "render": true}"#)]
fn image_svg(h: &Arc<Home>, mut req: ImageSvgReq) -> Answer {
    let all = h.models();
    let usvg = |m: &Value| m["arch"] == "unlimited-svg";
    match req.body.model.as_deref() {
        Some(m) if !all.iter().any(|x| x["id"] == m && usvg(x)) => {
            return Err(RpcFail((400, format!("model: {m} is not an Unlimited-SVG model (image.vectorize takes any vectorizer)"))));
        }
        Some(_) => {}
        None => {
            let pick = all.iter().find(|m| usvg(m) && m["enabled"] != false).or_else(|| all.iter().find(|m| usvg(m)));
            let Some(m) = pick else {
                return Err(RpcFail((503, "no Unlimited-SVG model here (system.models.pull unlimited-svg)".into())));
            };
            req.body.model = m["id"].as_str().map(str::to_string);
        }
    }
    h.legacy("image.vectorize", req)
}

/// A picture fitted with SVG paths (svgrender: LIVE's layer-wise optimisation through DiffVG's differentiable rasterizer, in CUDA): paths added a layer at a time where the fit is worst and moved by Adam each step; styles iconography, pixelart, sketch, painting. Always a complete SVG. A job like image.vectorize (wait, reentrant_id, image.status - its progress carries the step, the loss and every preview_every steps the SVG so far -, image.cancel stops it at the next step)
#[rpc(name = "image.svg_fit", tags = "image", example = r#"{"image": "upload:up_1792400000_logo.png", "paths": 64, "style": "iconography"}"#)]
fn image_svg_fit(h: &Arc<Home>, req: ImageSvgFitReq) -> Answer {
    h.legacy("image.svg_fit", req)
}

/// Text to SVG (VectorFusion's first stages): the prompt, with the style's words, drawn by a picture model (Z-Image-Turbo), then that picture fitted with SVG paths as image.svg_fit. The answer has the SVG and the drawing. A job (wait, reentrant_id, image.status, image.cancel)
#[rpc(name = "image.svg_generate", tags = "image", example = r#"{"paths": 96, "prompt": "a red fox sitting in the snow", "style": "iconography"}"#)]
fn image_svg_generate(h: &Arc<Home>, req: ImageSvgGenerateReq) -> Answer {
    h.legacy("image.svg_generate", req)
}

/// A picture taken apart into RGBA layers (Qwen-Image-Layered): the picture and an optional caption in, `layers` transparent pictures out - background, objects, text - the bottom one first; with no caption a describer that reads pictures writes one first. A job like the other image methods (wait, reentrant_id, label, image.status)
#[rpc(name = "image.layers", tags = "image", example = r#"{"image": "upload:up_1792400000_poster.png", "layers": 4, "prompt": "a red house on a green hill under a blue sky, the word HELLO", "resolution": 640}"#)]
fn image_layers(h: &Arc<Home>, req: ImageLayersReq) -> Answer {
    h.legacy("image.layers", req)
}

/// A picture's background removed (BiRefNet, IS-Net general-use): the RGBA picture at its own size - its colours, the mask as straight alpha - and with mask: true the 8-bit mask alone; b64_json (default) or url. A job like image.upscale (wait, reentrant_id, status, cancel)
#[rpc(name = "image.remove_background", tags = "image", example = r#"{"image": "upload:up_1792400000_chair.png", "mask": true, "model": "birefnet"}"#)]
fn image_remove_background(h: &Arc<Home>, req: ImageRemoveBackgroundReq) -> Answer {
    h.legacy("image.remove_background", req)
}

/// A picture to the prompt that would draw it: a chat model that reads pictures (Qwen3.8-27B's vision tower) writes it for an image model's family (target), without thinking; the answer cut at PROMPT: / NEGATIVE:, with the size to draw it at (suggested_size). A job in the image queue like image.upscale (label, reentrant_id, wait, image.status, image.cancel)
#[rpc(name = "image.describe", tags = "image", example = r#"{"detail": "medium", "image": "upload:up_1792400000_barn.png", "label": "barn-prompt", "target": "z-image-turbo"}"#)]
fn image_describe(h: &Arc<Home>, req: ImageDescribeReq) -> Answer {
    h.legacy("image.describe", req)
}

/// A clip with what a mask covers removed and filled from the rest of the clip (a video inpainting model: ProPainter) - a job of the image queue: the mask a picture for every frame or a mask clip, only the region round it through the model, the MP4 linked (the audio copied)
#[rpc(name = "video.inpaint", tags = "video", example = r#"{"file": "h3_20261019_121939", "mask": "data:image/png;base64,iVBORw0...", "model": "propainter"}"#)]
fn video_inpaint(h: &Arc<Home>, req: VideoInpaintReq) -> Answer {
    h.legacy("video.inpaint", req)
}

/// A clip made bigger frame by frame by an upscaler (as image.upscale: the variant, scale, noise, tile), its sound copied as it was; an MP4 back. A job in the image queue (image.status, image.cancel)
#[rpc(name = "video.upscale", tags = "video", example = r#"{"file": "h3_20261019_121939", "model": "real-esrgan", "scale": 2, "variant": "realesr-animevideov3"}"#)]
fn video_upscale(h: &Arc<Home>, req: VideoUpscaleReq) -> Answer {
    h.legacy("video.upscale", req)
}

/// Read pages (an OCR model: Unlimited-OCR): their text as Markdown, tables as HTML, boxes with <|grounding|>
#[rpc(name = "image.ocr", tags = "image", example = r#"{"images": ["data:image/png;base64,iVBORw0..."], "prompt": "document parsing."}"#)]
fn image_ocr(h: &Arc<Home>, req: ImageOcrReq) -> Answer {
    h.legacy("image.ocr", req)
}

/// The model's defaults, samplers, schedules, options and LoRAs (loaded: from the server)
#[rpc(name = "image.info", tags = "image", example = r#"{}"#)]
fn image_info(h: &Arc<Home>, req: ImageInfoReq) -> Answer {
    h.legacy("image.info", req)
}

/// One job (image.generate / image.edit) by its label or reentrant_id (one of them is needed: image.jobs lists them): state, stage and what it waits for, its place in the queue, progress, its pictures when done
#[rpc(name = "image.status", tags = "image", example = r#"{"label": "poster-7"}"#)]
fn image_status(h: &Arc<Home>, req: ImageStatusReq) -> Answer {
    h.legacy("image.status", req)
}

/// The image jobs: running, waiting (in run order) and the last ended, each as image.status answers it
#[rpc(name = "image.jobs", tags = "image", example = r#"{"limit": 5}"#)]
fn image_jobs(h: &Arc<Home>, req: ImageJobsReq) -> Answer {
    h.legacy("image.jobs", req)
}

/// The waiting image jobs in run order (held ones too: held, waiting_for)
#[rpc(name = "image.queue.list", tags = "image", example = r#"{}"#)]
fn image_queue_list(h: &Arc<Home>, req: ImageQueueListReq) -> Answer {
    h.legacy("image.queue.list", req)
}

/// Move a waiting job to a place in the queue (1 = made next)
#[rpc(name = "image.queue.move", tags = "image", example = r#"{"label": "poster-9", "position": 1}"#)]
fn image_queue_move(h: &Arc<Home>, req: ImageQueueMoveReq) -> Answer {
    h.legacy("image.queue.move", req)
}

/// Hold a waiting job (label or reentrant_id), a project or batch (also the ones submitted later), or (none) the whole image queue; running jobs go on
#[rpc(name = "image.queue.pause", tags = "image", example = r#"{"project": "Harbour"}"#)]
fn image_queue_pause(h: &Arc<Home>, req: ImageQueuePauseReq) -> Answer {
    h.legacy("image.queue.pause", req)
}

/// Release what queue.pause held (none: everything)
#[rpc(name = "image.queue.resume", tags = "image", example = r#"{}"#)]
fn image_queue_resume(h: &Arc<Home>, req: ImageQueueResumeReq) -> Answer {
    h.legacy("image.queue.resume", req)
}

/// Keep a picture here once (PNG, JPEG, WebP; at most 40 MP): image.generate's image, image.edit's and image.ocr's images then name it as "upload:<name>" instead of sending it again. Kept until system.files.delete {kind: image, name}
#[rpc(name = "image.upload", tags = "image", example = r#"{"data": "iVBORw0KGgo...", "name": "hero.png"}"#)]
fn image_upload(h: &Arc<Home>, req: ImageUploadReq) -> Answer {
    h.legacy("image.upload", req)
}

/// Stop a job by its label or reentrant_id (running: between steps; waiting: at once; ended: ok with already_ended); neither: whatever the image servers are making
#[rpc(name = "image.cancel", tags = "image", example = r#"{"label": "poster-7"}"#)]
fn image_cancel(h: &Arc<Home>, req: ImageCancelReq) -> Answer {
    h.legacy("image.cancel", req)
}

/// Sizes for image.generate: the model's tested ones with their aspect, and the time measured here per size
#[rpc(name = "image.canvases.list", tags = "image", example = r#"{}"#)]
fn image_canvases_list(h: &Arc<Home>, req: ImageCanvasesListReq) -> Answer {
    h.legacy("image.canvases.list", req)
}

/// The request running: step of steps, how many wait
#[rpc(name = "image.progress", tags = "image", example = r#"{}"#)]
fn image_progress(h: &Arc<Home>, req: ImageProgressReq) -> Answer {
    h.legacy("image.progress", req)
}

/// The pictures made, newest first, with their settings
#[rpc(name = "image.history", tags = "image", example = r#"{}"#)]
fn image_history(h: &Arc<Home>, req: ImageHistoryReq) -> Answer {
    h.legacy("image.history", req)
}

/// The describers image.describe can use (its describer field): the chat models that read pictures and the image models' own text encoders that do - each with its id, name, base model, size and the image models that share it
#[rpc(name = "image.describers", tags = "image", example = r#"{}"#)]
fn image_describers(h: &Arc<Home>, req: ImageDescribersReq) -> Answer {
    h.legacy("image.describers", req)
}

/// How to prompt the model, as Markdown
#[rpc(name = "image.describePromptGuideMD", tags = "image", example = r#"{"model": "qwen-image-2.1-q8"}"#)]
fn image_describe_prompt_guide_md(h: &Arc<Home>, req: ImageDescribePromptGuideMdReq) -> Answer {
    h.legacy("image.describePromptGuideMD", req)
}

/// A song from a description and lyrics, or from a recording (acestep-1.5: a cover, a repaint or an extension, new words over it; yue2-3b-q8: a cover - the recording's score sung anew); the model loads first if it must; the answer links the WAV (yue2-3b-q8: and the score it sang over, nextsycl.score - give it back as abc with the same seed and style and new lyrics to keep the melody)
#[rpc(name = "audio.generate", tags = "audio", example = r#"{"input": "[verse]\nRiver runs slow tonight\n[chorus]\nCarry me home", "instructions": "warm acoustic folk, 90 BPM, a soft male voice", "model": "minimax-music3", "seconds": 60}"#)]
fn audio_generate(h: &Arc<Home>, req: AudioGenerateReq) -> Answer {
    h.legacy("audio.generate", req)
}

/// Speech from text (a speech model: Qwen3-TTS, VoxCPM2, Breeze TTS 2); the answer links the WAV. Checked when submitted (voice, language, continue_from, ref_audio: a 400 even with wait: false). Two run at once (one per card: system.busy.parallel), so a book can keep two chunks in flight with wait: false - but a chunk with continue_from needs the chunk before it finished
#[rpc(name = "audio.speak", tags = "audio", example = r#"{"input": "Good morning. The bread is still warm.", "instructions": "cheerful, a little hurried", "language": "english", "model": "qwen3-tts-custom", "voice": "ryan"}"#)]
fn audio_speak(h: &Arc<Home>, req: AudioSpeakReq) -> Answer {
    h.legacy("audio.speak", req)
}

/// Speech to text (a recogniser: Whisper large-v3-turbo, 99 languages): the text, its segments timed by the model's timestamps and (words, the default) each word timed by its cross-attention. A job like audio.speak (wait, reentrant_id, status, cancel); long recordings go in 30 s windows, so an hour takes minutes
#[rpc(name = "audio.transcribe", tags = "audio", example = r#"{"audio": "upload:up_1792400000_take2.wav", "language": "english", "words": true}"#)]
fn audio_transcribe(h: &Arc<Home>, req: AudioTranscribeReq) -> Answer {
    h.legacy("audio.transcribe", req)
}

/// A recording's voice and background (a voice isolator: Inworld's Voice Isolator - voice-isolator, offline; or
/// voice-isolator-realtime, causal, rendering it as its live stream would with lookahead_ms 0, 20 or 40): data holds the
/// voice and the background (the recording less the voice; background: false leaves it out), each with its role, float32
/// WAVs at the recording's rate and length. The offline model goes in 8 s windows (chunk_seconds, overlap_seconds). A job like audio.speak
#[rpc(name = "audio.isolate", tags = "audio", example = r#"{"audio": "upload:up_1792400000_take2.wav"}"#)]
fn audio_isolate(h: &Arc<Home>, req: AudioIsolateReq) -> Answer {
    h.legacy("audio.isolate", req)
}

/// Speech editing (a speech model whose card says edit: ZONOS3-Mini): a recording, what it says and what it should
/// say; the words that change are said anew in the recording's voice and the rest kept frame for frame. Clips of at
/// most 30 s; the transcript is the caller's (audio.transcribe makes one). A job like audio.speak
#[rpc(name = "audio.edit", tags = "audio", example = r#"{"audio": "upload:up_1792400000_take2.wav", "original_text": "It runs on weaker hardware.", "target_text": "It runs on older laptops."}"#)]
fn audio_edit(h: &Arc<Home>, req: AudioEditReq) -> Answer {
    h.legacy("audio.edit", req)
}

/// The saved voices (cloned or designed): name, owner, what the sample says, its description, length, whether it can be spoken now (ready) and by which enabled models; sample: its WAV
#[rpc(name = "audio.voices.list", tags = "audio", example = r#"{"owner": "film-app"}"#)]
fn audio_voices_list(h: &Arc<Home>, req: AudioVoicesListReq) -> Answer {
    h.legacy("audio.voices.list", req)
}

/// Save a voice cloned from a recording (WAV, MP3, FLAC, Ogg, M4A; 3-15 s of one speaker is best)
#[rpc(name = "audio.voices.add", tags = "audio", example = r#"{"name": "grandpa", "sample": "data:audio/mpeg;base64,SUQzBAAAAA...", "text": "Well, back in my day we walked to school."}"#)]
fn audio_voices_add(h: &Arc<Home>, req: AudioVoicesAddReq) -> Answer {
    h.legacy("audio.voices.add", req)
}

/// Make up a voice from a description (the voice-design model reads a sample) and save it
#[rpc(name = "audio.voices.design", tags = "audio", example = r#"{"instructions": "A deep, warm male narrator in his fifties, unhurried, a slight rasp.", "language": "english", "name": "narrator"}"#)]
fn audio_voices_design(h: &Arc<Home>, req: AudioVoicesDesignReq) -> Answer {
    h.legacy("audio.voices.design", req)
}

/// Delete a saved voice (an owned one: owner must match)
#[rpc(name = "audio.voices.remove", tags = "audio", example = r#"{"name": "narrator"}"#)]
fn audio_voices_remove(h: &Arc<Home>, req: AudioVoicesRemoveReq) -> Answer {
    h.legacy("audio.voices.remove", req)
}

/// The model's defaults, limits and options (a speech model: its voices and languages)
#[rpc(name = "audio.info", tags = "audio", example = r#"{}"#)]
fn audio_info(h: &Arc<Home>, req: AudioInfoReq) -> Answer {
    h.legacy("audio.info", req)
}

/// The request running: its phase and how far
#[rpc(name = "audio.progress", tags = "audio", example = r#"{}"#)]
fn audio_progress(h: &Arc<Home>, req: AudioProgressReq) -> Answer {
    h.legacy("audio.progress", req)
}

/// The songs and speech made, newest first
#[rpc(name = "audio.history", tags = "audio", example = r#"{}"#)]
fn audio_history(h: &Arc<Home>, req: AudioHistoryReq) -> Answer {
    h.legacy("audio.history", req)
}

/// One job (audio.generate / audio.speak) by its label or reentrant_id (one of them is needed: audio.jobs lists them): state, stage and what it waits for, its place in the queue, progress, its sound when done
#[rpc(name = "audio.status", tags = "audio", example = r#"{"label": "theme-3"}"#)]
fn audio_status(h: &Arc<Home>, req: AudioStatusReq) -> Answer {
    h.legacy("audio.status", req)
}

/// The audio jobs: running, waiting (in run order) and the last ended, each as audio.status answers it
#[rpc(name = "audio.jobs", tags = "audio", example = r#"{"limit": 5}"#)]
fn audio_jobs(h: &Arc<Home>, req: AudioJobsReq) -> Answer {
    h.legacy("audio.jobs", req)
}

/// The waiting audio jobs in run order (held ones too: held, waiting_for)
#[rpc(name = "audio.queue.list", tags = "audio", example = r#"{}"#)]
fn audio_queue_list(h: &Arc<Home>, req: AudioQueueListReq) -> Answer {
    h.legacy("audio.queue.list", req)
}

/// Move a waiting job to a place in the queue (1 = made next)
#[rpc(name = "audio.queue.move", tags = "audio", example = r#"{"label": "chapter-4", "position": 1}"#)]
fn audio_queue_move(h: &Arc<Home>, req: AudioQueueMoveReq) -> Answer {
    h.legacy("audio.queue.move", req)
}

/// Hold a waiting job (label or reentrant_id), a project or batch (also the ones submitted later), or (none) the whole audio queue; running jobs go on
#[rpc(name = "audio.queue.pause", tags = "audio", example = r#"{"project": "Harbour"}"#)]
fn audio_queue_pause(h: &Arc<Home>, req: AudioQueuePauseReq) -> Answer {
    h.legacy("audio.queue.pause", req)
}

/// Release what queue.pause held (none: everything)
#[rpc(name = "audio.queue.resume", tags = "audio", example = r#"{}"#)]
fn audio_queue_resume(h: &Arc<Home>, req: AudioQueueResumeReq) -> Answer {
    h.legacy("audio.queue.resume", req)
}

/// Keep a recording here once (WAV, MP3, FLAC, Ogg, M4A; kept as WAV): audio.speak's ref_audio and audio.voices.add's sample then name it as "upload:<name>" instead of sending it again. Kept until system.files.delete {kind: audio, name}
#[rpc(name = "audio.upload", tags = "audio", example = r#"{"data": "SUQzBAAAAA...", "name": "grandpa.mp3"}"#)]
fn audio_upload(h: &Arc<Home>, req: AudioUploadReq) -> Answer {
    h.legacy("audio.upload", req)
}

/// Stop a job by its label or reentrant_id (running: between steps or frames; waiting: at once; ended: ok with already_ended); neither: whatever the audio servers are making
#[rpc(name = "audio.cancel", tags = "audio", example = r#"{"label": "theme-3"}"#)]
fn audio_cancel(h: &Arc<Home>, req: AudioCancelReq) -> Answer {
    h.legacy("audio.cancel", req)
}

/// How to prompt the model, as Markdown
#[rpc(name = "audio.describePromptGuideMD", tags = "audio", example = r#"{"model": "minimax-music3"}"#)]
fn audio_describe_prompt_guide_md(h: &Arc<Home>, req: AudioDescribePromptGuideMdReq) -> Answer {
    h.legacy("audio.describePromptGuideMD", req)
}

/// A mesh from a picture of an object, or several views of it (TRELLIS.2, Hunyuan3D, Pixal3D; the model loads first if it must): its shape and, with texture, PBR textures - or, given a mesh (or file), that mesh painted like the picture; the answer links the GLB. A job like image.generate (wait, reentrant_id, status, cancel)
#[rpc(name = "model3d.generate", tags = "model3d", example = r#"{"image": "data:image/png;base64,iVBORw0...", "model": "trellis2", "reentrant_id": "chair-1", "seed": 42, "texture": true, "wait": false}"#)]
fn model3d_generate(h: &Arc<Home>, req: Model3dGenerateReq) -> Answer {
    h.legacy("model3d.generate", req)
}

/// A mesh given a skeleton and skin weights (UniRig, SkinTokens, RigNet), or set in motion by words (prompt): its vertices (AnimateAnyMesh: morph targets) or, for a rigged mesh, its skeleton (UniMate: glTF skeletal animation; capability needs_rig); the answer links the rigged or animated GLB. A job like model3d.generate
#[rpc(name = "model3d.rig", tags = "model3d", example = r#"{"file": "1792132541-trellis2-42.glb", "model": "unirig"}"#)]
fn model3d_rig(h: &Arc<Home>, req: Model3dRigReq) -> Answer {
    h.legacy("model3d.rig", req)
}

/// The CPU mesh tools, here (no GPU, no model): decimate (to a triangle budget), remesh (even triangles), uv (a fresh atlas, the texture or colours baked across), convert; the result is saved beside the meshes made (model3d.history) and linked
#[rpc(name = "model3d.tool", tags = "model3d", example = r#"{"faces": 20000, "file": "1792132541-trellis2-42.glb", "op": "decimate"}"#)]
fn model3d_tool(h: &Arc<Home>, req: Model3dToolReq) -> Answer {
    h.legacy("model3d.tool", req)
}

/// The model's abilities (generate, texture, views, rig, animate), defaults and options (loaded: from the server)
#[rpc(name = "model3d.info", tags = "model3d", example = r#"{}"#)]
fn model3d_info(h: &Arc<Home>, req: Model3dInfoReq) -> Answer {
    h.legacy("model3d.info", req)
}

/// The request running: its phase (image, structure, shape, texture, decode, mesh, bake, skeleton, skin, motion) and how far
#[rpc(name = "model3d.progress", tags = "model3d", example = r#"{}"#)]
fn model3d_progress(h: &Arc<Home>, req: Model3dProgressReq) -> Answer {
    h.legacy("model3d.progress", req)
}

/// The meshes made, newest first, with their settings and pictures
#[rpc(name = "model3d.history", tags = "model3d", example = r#"{}"#)]
fn model3d_history(h: &Arc<Home>, req: Model3dHistoryReq) -> Answer {
    h.legacy("model3d.history", req)
}

/// One job (model3d.generate / model3d.rig) by its label or reentrant_id: state, stage and what it waits for, its place in the queue, progress, its GLB when done
#[rpc(name = "model3d.status", tags = "model3d", example = r#"{"label": "chair-1"}"#)]
fn model3d_status(h: &Arc<Home>, req: Model3dStatusReq) -> Answer {
    h.legacy("model3d.status", req)
}

/// The 3D jobs: running, waiting (in run order) and the last ended, each as model3d.status answers it
#[rpc(name = "model3d.jobs", tags = "model3d", example = r#"{"limit": 5}"#)]
fn model3d_jobs(h: &Arc<Home>, req: Model3dJobsReq) -> Answer {
    h.legacy("model3d.jobs", req)
}

/// The waiting 3D jobs in run order (held ones too: held, waiting_for)
#[rpc(name = "model3d.queue.list", tags = "model3d", example = r#"{}"#)]
fn model3d_queue_list(h: &Arc<Home>, req: Model3dQueueListReq) -> Answer {
    h.legacy("model3d.queue.list", req)
}

/// Move a waiting job to a place in the queue (1 = made next)
#[rpc(name = "model3d.queue.move", tags = "model3d", example = r#"{"label": "chair-2", "position": 1}"#)]
fn model3d_queue_move(h: &Arc<Home>, req: Model3dQueueMoveReq) -> Answer {
    h.legacy("model3d.queue.move", req)
}

/// Hold a waiting job (label or reentrant_id), a project or batch (also the ones submitted later), or (none) the whole 3D queue; running jobs go on
#[rpc(name = "model3d.queue.pause", tags = "model3d", example = r#"{"project": "Props"}"#)]
fn model3d_queue_pause(h: &Arc<Home>, req: Model3dQueuePauseReq) -> Answer {
    h.legacy("model3d.queue.pause", req)
}

/// Release what queue.pause held (none: everything)
#[rpc(name = "model3d.queue.resume", tags = "model3d", example = r#"{}"#)]
fn model3d_queue_resume(h: &Arc<Home>, req: Model3dQueueResumeReq) -> Answer {
    h.legacy("model3d.queue.resume", req)
}

/// Keep a picture (PNG, JPEG, WebP) or a mesh (GLB, OBJ) here once: model3d.generate's image / images and model3d.rig's mesh then name it as "upload:<name>". Kept until system.files.delete {kind: model3d, name}
#[rpc(name = "model3d.upload", tags = "model3d", example = r#"{"data": "iVBORw0KGgo...", "name": "chair.png"}"#)]
fn model3d_upload(h: &Arc<Home>, req: Model3dUploadReq) -> Answer {
    h.legacy("model3d.upload", req)
}

/// Stop a job by its label or reentrant_id (running: between steps; waiting: at once; ended: ok with already_ended); neither: whatever the 3D servers are making
#[rpc(name = "model3d.cancel", tags = "model3d", example = r#"{"label": "chair-1"}"#)]
fn model3d_cancel(h: &Arc<Home>, req: Model3dCancelReq) -> Answer {
    h.legacy("model3d.cancel", req)
}

/// How to get good meshes from the model, as Markdown
#[rpc(name = "model3d.describePromptGuideMD", tags = "model3d", example = r#"{"model": "trellis2"}"#)]
fn model3d_describe_prompt_guide_md(h: &Arc<Home>, req: Model3dDescribePromptGuideMdReq) -> Answer {
    h.legacy("model3d.describePromptGuideMD", req)
}

/// Make a clip: it starts at once when the studio is idle (queued: false, the job), else it is queued with queue: true (queued: true, its position) or refused with 409 busy. Anchors (first_frame, last_frame, exposure_ref, first_audio, guide_clip, source) take prev, prev_cam, first, first_cam - clips of the label's series, see label - or a file in the clips directory (video.upload, or a finished clip's name)
#[rpc(name = "video.generate", tags = "video", example = r#"{"label": "Fox 01/03: snow", "prompt": "integrated_multimodal_description: [Shot 1] Live-action, a red fox trots through deep snow at dawn.\n\noverall_soundscape: soft wind, crunching snow.\n\nnon_diegetic_music: None.", "queue": true, "seconds": 5, "steps": 8}"#)]
fn video_generate(h: &Arc<Home>, req: VideoGenerateReq) -> Answer {
    h.legacy("video.generate", req)
}

/// The clip running or last: stage, percent, ETA, timings, a preview picture of the shot while it samples (preview), the queue, version
#[rpc(name = "video.status", tags = "video", example = r#"{}"#)]
fn video_status(h: &Arc<Home>, req: VideoStatusReq) -> Answer {
    h.legacy("video.status", req)
}

/// Long poll: answers when the status's version changes, or at the timeout
#[rpc(name = "video.wait", tags = "video", example = r#"{"timeout_s": 30, "version": ""}"#)]
fn video_wait(h: &Arc<Home>, req: VideoWaitReq) -> Answer {
    h.legacy("video.wait", req)
}

/// Stop the running clip at its next step; with a label, that clip only: stopped if it runs, dropped from the queue if it waits
#[rpc(name = "video.cancel", tags = "video", example = r#"{"label": "Fox 02/03: the den"}"#)]
fn video_cancel(h: &Arc<Home>, req: VideoCancelReq) -> Answer {
    h.legacy("video.cancel", req)
}

/// The queue in the order it will run (each item as video.generate checked it)
#[rpc(name = "video.queue.list", tags = "video", example = r#"{}"#)]
fn video_queue_list(h: &Arc<Home>, req: VideoQueueListReq) -> Answer {
    h.legacy("video.queue.list", req)
}

/// Move a queued clip (the first with that label) to a place in the queue: 1 = made next
#[rpc(name = "video.queue.move", tags = "video", example = r#"{"label": "Fox 03/03: night", "position": 1}"#)]
fn video_queue_move(h: &Arc<Home>, req: VideoQueueMoveReq) -> Answer {
    h.legacy("video.queue.move", req)
}

/// Drop the queued clips with that label (a running one: video.cancel)
#[rpc(name = "video.queue.remove", tags = "video", example = r#"{"label": "Fox 03/03: night"}"#)]
fn video_queue_remove(h: &Arc<Home>, req: VideoQueueRemoveReq) -> Answer {
    h.legacy("video.queue.remove", req)
}

/// Hold a project or batch (none: everything)
#[rpc(name = "video.queue.pause", tags = "video", example = r#"{"project": "Harbour"}"#)]
fn video_queue_pause(h: &Arc<Home>, req: VideoQueuePauseReq) -> Answer {
    h.legacy("video.queue.pause", req)
}

/// Release a project or batch (none: everything)
#[rpc(name = "video.queue.resume", tags = "video", example = r#"{}"#)]
fn video_queue_resume(h: &Arc<Home>, req: VideoQueueResumeReq) -> Answer {
    h.legacy("video.queue.resume", req)
}

/// Drop the queue, or a project's / batch's part of it
#[rpc(name = "video.queue.clear", tags = "video", example = r#"{}"#)]
fn video_queue_clear(h: &Arc<Home>, req: VideoQueueClearReq) -> Answer {
    h.legacy("video.queue.clear", req)
}

/// Finished clips (GET /v1/video/files/<file> fetches one)
#[rpc(name = "video.jobs.list", tags = "video", example = r#"{"limit": 20}"#)]
fn video_jobs_list(h: &Arc<Home>, req: VideoJobsListReq) -> Answer {
    h.legacy("video.jobs.list", req)
}

/// A clip's record: settings, per-stage seconds, energy
#[rpc(name = "video.jobs.get", tags = "video", example = r#"{"name": "h3_20261009_113734"}"#)]
fn video_jobs_get(h: &Arc<Home>, req: VideoJobsGetReq) -> Answer {
    h.legacy("video.jobs.get", req)
}

/// A project's clips in edit order: done (with its file's name), running, held, queued
#[rpc(name = "video.timeline", tags = "video", example = r#"{"project": "Harbour"}"#)]
fn video_timeline(h: &Arc<Home>, req: VideoTimelineReq) -> Answer {
    h.legacy("video.timeline", req)
}

/// The projects and batches
#[rpc(name = "video.projects.list", tags = "video", example = r#"{}"#)]
fn video_projects_list(h: &Arc<Home>, req: VideoProjectsListReq) -> Answer {
    h.legacy("video.projects.list", req)
}

/// Joined films
#[rpc(name = "video.films.list", tags = "video", example = r#"{}"#)]
fn video_films_list(h: &Arc<Home>, req: VideoFilmsListReq) -> Answer {
    h.legacy("video.films.list", req)
}

/// Prompt templates
#[rpc(name = "video.templates.list", tags = "video", example = r#"{}"#)]
fn video_templates_list(h: &Arc<Home>, req: VideoTemplatesListReq) -> Answer {
    h.legacy("video.templates.list", req)
}

/// The denoisers the daemon has, and the video.generate keys each takes: INT8 / Q6_K / Q4_K_M (text and image to video: anchors, guides, ControlNet, masked runs) and REF2VA (reference pictures and clips; no ControlNet or masked runs). ref_audios, anchors and guides work with every one
#[rpc(name = "video.engines.list", tags = "video", example = r#"{}"#)]
fn video_engines_list(h: &Arc<Home>, req: VideoEnginesListReq) -> Answer {
    h.legacy("video.engines.list", req)
}

/// The canvases and their measured cost
#[rpc(name = "video.canvases.list", tags = "video", example = r#"{}"#)]
fn video_canvases_list(h: &Arc<Home>, req: VideoCanvasesListReq) -> Answer {
    h.legacy("video.canvases.list", req)
}

/// What fits on the cards, for a platform to choose a clip's size and length by: `cap_gib` (the most a card holds), `gib_per_token` and `margin_gib` (the estimate beyond a measured size), `engines` (each denoiser's weights in GiB), `canvases`, and per GPU in `gpus` its `cells`: the sizes and lengths measured as `"<w>x<h>|<seconds>"` with `gib`, `s_per_step` and `tokens`, or `over: true` for a pair that does not fit. A GPU with no measured cell has an empty `cells` (run `nextcuda video plan measure`)
#[rpc(name = "video.plan", tags = "video", example = r#"{}"#)]
fn video_plan(h: &Arc<Home>, req: VideoPlanReq) -> Answer {
    h.legacy("video.plan", req)
}

/// Measured GPU time per second of video, energy, queue ETA
#[rpc(name = "video.summary", tags = "video", example = r#"{}"#)]
fn video_summary(h: &Arc<Home>, req: VideoSummaryReq) -> Answer {
    h.legacy("video.summary", req)
}

/// Put a reference, control video, mask or keyframe beside the clips (its name is what the other keys take). The request is at most 256 MiB, so the file at most about 190 MiB as base64. Uploads are kept: nothing deletes them (they sit in the clips directory with the clips)
#[rpc(name = "video.upload", tags = "video", example = r#"{"data": "iVBORw0KGgo...", "name": "fox.png"}"#)]
fn video_upload(h: &Arc<Home>, req: VideoUploadReq) -> Answer {
    h.legacy("video.upload", req)
}

/// A clip turned into a ControlNet control video for video.generate's control_video: canny edges or its brightness (gray), made on the CPU while the call waits (seconds), or its depth (near bright; the clip scaled by one range), a depth model's job in the image queue (image.status / image.cancel; wait false answers with the job) - at the clip's canvas and length (24 fps, scaled to cover, a short source's last frame held). The answer names the file beside the clips (control_video takes the name; system.files.delete removes it) and links it
#[rpc(name = "video.control", tags = "video", example = r#"{"control": "canny", "file": "ref_1792400000_take.webm", "frames": 124, "height": 576, "width": 768}"#)]
fn video_control(h: &Arc<Home>, req: VideoControlReq) -> Answer {
    h.legacy("video.control", req)
}

/// How to prompt the model, as Markdown
#[rpc(name = "video.describePromptGuideMD", tags = "video", example = r#"{"model": "minimax-h3"}"#)]
fn video_describe_prompt_guide_md(h: &Arc<Home>, req: VideoDescribePromptGuideMdReq) -> Answer {
    h.legacy("video.describePromptGuideMD", req)
}

rpcgen::rpc_methods![sync Arc<Home>, RpcFail;
    system_state, system_busy, system_ping, system_version, system_files_stat, system_files_get, system_files_delete, blob_stat, blob_delete,
    system_models, system_models_pull, system_models_pulls, system_models_pull_cancel, system_cards, system_enable,
    system_gpus, system_disable, system_load, system_unload, system_unload_idle, system_pin, system_unpin, system_eta, system_stats, system_config, system_config_set,
    system_restart, system_maintenance, system_restart_when_idle, system_drain_and_shutdown, system_drives, system_drive_measure, system_move, system_move_cancel,
    llm_chat, llm_requests, llm_models, llm_describe_prompt_guide_md, image_generate, image_edit,
    image_upscale, image_vectorize, image_svg, image_svg_fit, image_svg_generate, image_remove_background, image_layers, image_describe, image_describers, video_upscale, video_inpaint, image_ocr, image_info, image_status,
    image_jobs, image_queue_list, image_queue_move, image_queue_pause, image_queue_resume, image_upload,
    image_cancel, image_canvases_list, image_progress, image_history, image_describe_prompt_guide_md, audio_generate,
    audio_speak, audio_transcribe, audio_edit, audio_isolate, audio_voices_list, audio_voices_add, audio_voices_design, audio_voices_remove,
    audio_info, audio_progress, audio_history, audio_status, audio_jobs, audio_queue_list,
    audio_queue_move, audio_queue_pause, audio_queue_resume, audio_upload, audio_cancel, audio_describe_prompt_guide_md,
    model3d_generate, model3d_rig, model3d_tool, model3d_info, model3d_progress, model3d_history,
    model3d_status, model3d_jobs, model3d_queue_list, model3d_queue_move, model3d_queue_pause, model3d_queue_resume,
    model3d_upload, model3d_cancel, model3d_describe_prompt_guide_md, video_generate, video_status, video_wait,
    video_cancel, video_queue_list, video_queue_move, video_queue_remove, video_queue_pause, video_queue_resume,
    video_queue_clear, video_jobs_list, video_jobs_get, video_timeline, video_projects_list, video_films_list,
    video_templates_list, video_engines_list, video_canvases_list, video_plan, video_summary, video_upload, video_control, video_describe_prompt_guide_md,
];

#[cfg(test)]
mod tests {
    /// Every name a request refers to (an option's enum) is a named type of the table: the document's components
    /// carry them, so its $refs resolve.
    #[test]
    fn every_reference_is_described() {
        let comps = rpcgen::components(&super::infos()).unwrap();
        for m in super::methods() {
            for f in &m.fields {
                let s = serde_json::to_string(&rpcgen::field_schema(f)).unwrap();
                for r in s.split("#/components/schemas/").skip(1) {
                    let name = r.split('"').next().unwrap();
                    assert!(comps.contains_key(name), "{} {}: {name} is not described", m.full(), f.name);
                }
            }
        }
        assert!(comps.contains_key("ChainMode") && comps.contains_key("FileKind"));
    }
}

