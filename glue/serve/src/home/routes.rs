//! The front door's own routes (rpcgen `#[route]`): its page's API (`/internal_api/...`), its health and its documents - what
//! it dispatches by, what wfe/home calls (src/gen/routes.ts) and what docs/api/home.openapi.yml lists, from this
//! table. (`/rpc/...` are the methods, methods.rs; `/v1/...` the OpenAI-compatible routes, behind the token.) The
//! answers are typed here and each is held to its type as it is sent (`Checked`).

use std::collections::BTreeMap;
use std::sync::Arc;

use rpcgen::{route, routes, Checked, Rpc, Sent};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{err, yaml, Home};
use crate::page::{Cx, Fail, Health};

/// The machine: memory, load, CPUs
#[derive(Serialize, Deserialize, Rpc)]
pub struct HostStat {
    pub mem_total_mb: i64,
    pub mem_avail_mb: i64,
    pub load1: Option<f64>,
    pub cpus: i64,
}

/// A PCIe link: its generation and lanes
#[derive(Serialize, Deserialize, Rpc)]
pub struct Link {
    pub gen: Option<i64>,
    pub width: i64,
}

/// A card's PCIe link now, the most the card does and the most its slot does
#[derive(Serialize, Deserialize, Rpc)]
pub struct Pcie {
    pub cur: Link,
    pub card_max: Link,
    pub slot_max: Link,
}

/// A process on a card
#[derive(Serialize, Deserialize, Rpc)]
pub struct Proc {
    pub pid: i64,
    pub vram_mb: i64,
    /// nextcuda, or another program (python: its script)
    pub program: String,
    /// another program's command line (its start)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<String>,
    /// nextcuda's: the kind and command it runs (llm, image serve ...)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// the model's file, or its registry id where it is a registered one (model_id, title)
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default)]
    pub port: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<Vec<String>>,
    /// the title of the job this process is making, when it makes one and the job has a title
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_title: Option<String>,
    /// the label of the job this process is making
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_label: Option<String>,
}

/// An enabled model's memory vouched for on a card (chat and video models: one of the group, `of` them)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Vouched {
    pub model: String,
    pub kind: String,
    pub mb: i64,
    pub headroom_mb: i64,
    pub headroom_given: bool,
    /// the memory is what it took when it ran (else an estimate)
    pub measured: bool,
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub of: Option<i64>,
    /// false: one of a group that runs one at a time (chat models, video engines), listed beside the one that is counted
    /// (the loaded one, else the largest) and left out of the card's vouched total; true: counted in it
    pub counted: bool,
    /// its copy on this card: when it finished loading (UTC, Unix seconds; null: not loaded here)
    #[serde(default)]
    pub loaded_at: Option<f64>,
    /// its copy on this card: the last moment a request was on it - now while one runs, else when the last ended (UTC,
    /// Unix seconds; null: no request since it loaded, or not loaded here)
    #[serde(default)]
    pub last_request_at: Option<f64>,
    /// seconds since loaded_at, as of this answer
    #[serde(default)]
    pub loaded_s_ago: Option<i64>,
    /// seconds since last_request_at, as of this answer (0 while a request runs)
    #[serde(default)]
    pub idle_s: Option<i64>,
}

/// A loaded copy of a model (an image/audio/3D server, the chat server, a video worker on a card): since it loaded and
/// since its last request
#[derive(Serialize, Deserialize, Rpc)]
pub struct Instance {
    /// its card (a chat model spread over several: the first; gpus has them all)
    pub gpu: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<Vec<i64>>,
    /// its server's port (null: a video worker)
    pub port: Option<i64>,
    /// a request runs on it now
    pub busy: bool,
    /// when it finished loading (UTC, Unix seconds; a copy started before this front door: when it was first seen, or
    /// the chat server's own start)
    pub loaded_at: Option<f64>,
    /// the last moment a request was on it: now while one runs, else when the last one ended (UTC, Unix seconds; null:
    /// no request since it loaded)
    pub last_request_at: Option<f64>,
    /// seconds since loaded_at, as of this answer
    pub loaded_s_ago: Option<i64>,
    /// seconds since last_request_at, as of this answer (0 while a request runs; null: no request since it loaded)
    pub idle_s: Option<i64>,
    /// seconds until it unloads for idleness (null: it does not - pinned, held, a request on it, idle unload off, a chat model)
    pub unload_in_s: Option<i64>,
}

/// A card: its readings, its processes, the memory vouched for
#[derive(Serialize, Deserialize, Rpc)]
pub struct CardState {
    pub index: i64,
    pub name: String,
    pub pci: String,
    /// when it was read (unix seconds)
    pub ts: f64,
    pub vram_used_mb: i64,
    pub vram_total_mb: i64,
    pub busy_pct: f64,
    pub temp_pkg: Option<f64>,
    pub temp_vram: Option<f64>,
    pub temp_vram_max: Option<f64>,
    pub temp_pcie: Option<f64>,
    pub temp_mctrl: Option<f64>,
    pub power_w: Option<f64>,
    pub pkg_power_w: Option<f64>,
    pub power_cap_w: Option<i64>,
    pub pcie: Pcie,
    pub host_load1: f64,
    pub host_cpus: i64,
    /// the energy counter since the front door started, joules
    pub energy_j: f64,
    pub fan_pct: Option<f64>,
    pub fan_rpm: Option<f64>,
    pub freq_mhz: Option<i64>,
    pub procs: Vec<Proc>,
    pub vouched: Vec<Vouched>,
    pub vouched_mb: i64,
    pub vouched_headroom_mb: i64,
    /// the models vouched for pass the card
    pub overbooked: bool,
}

/// A model's state
#[derive(Serialize, Deserialize, Rpc)]
#[serde(rename_all = "lowercase")]
pub enum ModelState {
    Disabled,
    Unloaded,
    Loading,
    Loaded,
    Busy,
    /// a video model: the daemon has it (its engine), not loaded now
    Ready,
}

/// A model card's concurrency profile as the page shows it
#[derive(Serialize, Deserialize, Rpc)]
pub struct ConcurrencyView {
    pub max_copies_per_card: i64,
    pub recommended_copies: i64,
    /// copies -> total throughput relative to one copy (null: unmeasured)
    pub scaling: Value,
    /// {date, card, method, notes} or null
    pub measured: Value,
    /// "measured" or "unmeasured"
    pub status: String,
}

/// Whether other models may run on a model's card
#[derive(Serialize, Deserialize, Rpc)]
pub struct CoexistenceView {
    /// "shared" or "exclusive"
    pub mode: String,
    pub shared_with: Vec<String>,
    pub exclusive_reason: String,
    pub peak_extra_gib: Option<f64>,
}

/// A registered model: kind, enabled, its cards, its state, the memory vouched for
#[derive(Serialize, Deserialize, Rpc)]
pub struct ModelView {
    pub id: String,
    pub kind: String,
    pub title: Option<String>,
    /// two sentences for people choosing a model: what it is against its base model or siblings, and what that buys or
    /// costs (its entry's, else its model card's summary; none: not stated)
    #[serde(default)]
    pub summary: Option<String>,
    pub arch: Option<String>,
    pub enabled: bool,
    /// pinned (system.pin): loaded and kept - no idle unload, never stopped for another model's room
    pub pinned: bool,
    /// seconds a request's rsvp_s still holds it loaded (0: not held)
    pub held_s: f64,
    /// copies of it loaded now, and its profile's recommended and maximum per card
    pub copies_now: i64,
    pub recommended_copies: i64,
    pub max_copies_per_card: i64,
    /// its model card's concurrency profile (status "unmeasured": the defaults) and coexistence
    pub concurrency: ConcurrencyView,
    pub coexistence: CoexistenceView,
    pub gpus: Vec<i64>,
    pub state: ModelState,
    /// a chat model that spans every card
    pub spans: bool,
    pub capabilities: Vec<String>,
    /// the methods it serves (image.generate ...)
    pub methods: Vec<String>,
    /// card index -> MiB
    pub vouch_mb: BTreeMap<String, i64>,
    pub measured: bool,
    pub headroom_mb: BTreeMap<String, i64>,
    pub headroom_given: bool,
    /// the port its page is on
    pub page: i64,
    /// the licence of its weights, whether it allows commercial use (false: the pages tag it non-commercial), the conditions it puts on it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commercial: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_note: Option<String>,
    /// when its longest-loaded copy finished loading (UTC, Unix seconds; null: not loaded)
    #[serde(default)]
    pub loaded_at: Option<f64>,
    /// the last moment a request was on any copy: now while one runs, else when the last one ended (UTC, Unix seconds;
    /// null: no request since it loaded, or not loaded)
    #[serde(default)]
    pub last_request_at: Option<f64>,
    /// seconds since loaded_at, as of this answer
    #[serde(default)]
    pub loaded_s_ago: Option<i64>,
    /// seconds since last_request_at, as of this answer (0 while a request runs)
    #[serde(default)]
    pub idle_s: Option<i64>,
    /// seconds until its first copy unloads for idleness (null: none does - pinned, held, busy, idle unload off)
    #[serde(default)]
    pub unload_in_s: Option<i64>,
    /// its loaded copies, each with its card and clocks (empty: not loaded)
    #[serde(default)]
    pub instances: Vec<Instance>,
    /// its model card's family (DeepSeek, Qwen, H3 ...) and the day its original model was published (YYYY-MM-DD; its
    /// Hugging Face repository's createdAt); none: not stated
    /// what an image, video or 3D model was trained at or is best at (its model card's trained_resolution); none: not
    /// stated
    #[serde(default)]
    pub trained_resolution: Option<Trained>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub released: Option<String>,
    /// its functionality, as words for the page's filter (home/tags.rs: derived from its entry and card, then the card's
    /// own tags)
    #[serde(default)]
    pub tags: Vec<String>,
    /// a live conversation in lockstep over /v1/realtime (every frame of audio in answered by a frame out); its card's
    /// speech lists lockstep
    #[serde(default)]
    pub lockstep: bool,
    /// an audio model: the longest audio a request may ask (seconds), from its entry or card; none: not an audio model
    /// or not stated
    #[serde(default)]
    pub max_seconds: Option<f64>,
    /// an image model's request rules (its card's `controls`, schema 1: docs/models.md "Image controls"); none: not stated
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controls: Option<Value>,
    /// what its text may carry inline (its card's annotations, model-cards/annotations.yml) and the note beside them
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations_note: Option<Value>,
    /// runs kept in statistics.db (system.stats reads them); 0: none yet - the page shows its graph icon only above 0
    #[serde(default)]
    pub stats_runs: i64,
    /// its measured speed: the median over its kept runs of its kind's figures, the first the one the page sorts by
    /// (home/stats.rs speed_figures); none: no runs that say
    #[serde(default)]
    pub speed: Option<Vec<SpeedFigure>>,
}

/// A model card's trained_resolution: sizes (WxH) and / or areas, the area below which it is worse, where it comes from
#[derive(Serialize, Deserialize, Rpc)]
pub struct Trained {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sizes: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixels: Option<Vec<i64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pixels: Option<i64>,
    pub note: String,
}

/// One of a model's speed figures (home/stats.rs speed_of)
#[derive(Serialize, Deserialize, Rpc)]
pub struct SpeedFigure {
    /// the metrics key (tg_tok_s, s_per_mp, realtime ...)
    pub key: String,
    /// for people (tg, time a megapixel ...)
    pub label: String,
    pub unit: String,
    /// higher or lower: which way is better
    pub better: String,
    /// the median over its kept runs
    pub value: f64,
    /// how many of its runs have it
    pub runs: i64,
    /// its place in the kind's order: 0 the kind's own figure
    pub tier: i64,
}

/// A front end or helper beside the models
#[derive(Serialize, Deserialize, Rpc)]
pub struct Service {
    pub id: String,
    pub title: String,
    pub what: String,
    pub port: i64,
    pub up: bool,
    #[serde(default)]
    pub detail: Option<String>,
    /// its page, on its own port
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
    /// its page through this door
    #[serde(default)]
    pub href: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api: Option<String>,
}

/// Something the page ran (this program with arguments): its output's tail
#[derive(Serialize, Deserialize, Rpc)]
pub struct RunView {
    pub id: i64,
    pub label: String,
    pub started: f64,
    /// its exit code; null: running
    pub rc: Option<i64>,
    pub out: String,
}

/// The ports the page links
#[derive(Serialize, Deserialize, Rpc)]
pub struct Ports {
    pub video: i64,
    pub chat_ui: i64,
}

/// Maintenance mode's notice, as callers see it
#[derive(Serialize, Deserialize, Rpc)]
pub struct Maintenance {
    pub on: bool,
    pub message: String,
    /// unix seconds
    pub since: f64,
    /// about when it ends; null: unknown
    pub until: Option<f64>,
    pub retry_after_s: f64,
    /// the words a refused call gets
    pub notice: String,
    /// the key that lets a call through (the page's own copy)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypass: Option<String>,
}

/// A drive the models are (or may be) on
#[derive(Serialize, Deserialize, Rpc)]
pub struct DriveView {
    pub id: String,
    pub disk: String,
    pub model: String,
    pub link: Option<String>,
    pub link_gb_s: Option<f64>,
    pub device: String,
    pub fstype: String,
    pub mount: String,
    pub folder: String,
    pub size: i64,
    pub free: i64,
    /// what is kept free
    pub margin: i64,
    pub models_bytes: i64,
    pub models: Vec<String>,
    /// its read speed as measured (system.drive.measure); null: not measured
    pub measured: Option<Value>,
    pub measuring: bool,
    pub rate_gb_s: Option<f64>,
}

/// Whether a model's files may move to a drive: what they need there, or why not
#[derive(Serialize, Deserialize, Rpc)]
pub struct MoveCheck {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub need: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
}

/// A model's files on the drives
#[derive(Serialize, Deserialize, Rpc)]
pub struct ModelFiles {
    pub bytes: i64,
    pub files: i64,
    pub missing: i64,
    /// drive -> bytes on it
    pub drives: BTreeMap<String, i64>,
    /// it streams weights from its drive while it runs
    pub streams: bool,
    pub moving: bool,
    /// drive -> whether it may move there
    #[serde(rename = "move")]
    pub moves: BTreeMap<String, MoveCheck>,
}

/// The drives, the models' files on them, a move under way
#[derive(Serialize, Deserialize, Rpc)]
pub struct DrivesView {
    pub drives: Vec<DriveView>,
    pub models: BTreeMap<String, ModelFiles>,
    #[serde(rename = "move")]
    pub moving: Option<Value>,
    /// the drive being measured
    pub measuring: Option<String>,
    pub folders: Vec<String>,
}

/// A model download's state
#[derive(Serialize, Deserialize, Rpc)]
#[serde(rename_all = "lowercase")]
pub enum PullState {
    Queued,
    Downloading,
    Verifying,
    Done,
    Failed,
    Cancelled,
}

/// A model's download
#[derive(Serialize, Deserialize, Rpc)]
pub struct PullView {
    pub model: String,
    pub kind: Option<String>,
    pub title: Option<String>,
    pub drive: String,
    pub folder: String,
    pub state: PullState,
    pub error: Option<String>,
    pub bytes_total: i64,
    pub bytes_done: i64,
    pub pct: f64,
    /// bytes a second
    pub speed: f64,
    pub eta_s: Option<f64>,
    pub started: f64,
    pub ended: Option<f64>,
    /// the run its output is in
    pub run: i64,
}

/// An archived model's record (`nextcuda models archive`): the folder or file recorded, where its files went, the day
/// (YYYY-MM-DD), a note
#[derive(Serialize, Deserialize, Rpc)]
pub struct Archived {
    pub path: String,
    #[serde(rename = "where")]
    pub place: String,
    pub date: String,
    #[serde(default)]
    pub note: Option<String>,
}

/// A model a card offers that is not here yet
#[derive(Serialize, Deserialize, Rpc)]
pub struct Available {
    pub id: String,
    pub kind: String,
    pub title: Option<String>,
    /// two sentences for people choosing a model: what it is against its base model or siblings, and what that buys or
    /// costs (its entry's, else its model card's summary; none: not stated)
    #[serde(default)]
    pub summary: Option<String>,
    pub about: Option<String>,
    /// the cards it is made for, as its model card says
    pub gpus: Option<String>,
    pub bytes: i64,
    pub downloaded: bool,
    /// where it would go
    pub drive: String,
    pub folder: String,
    pub fits: bool,
    pub free: i64,
    pub pull: Option<PullView>,
    pub runs_here: bool,
    pub why_not: Option<String>,
    /// the licence of its weights, whether it allows commercial use (false: the pages tag it non-commercial), the conditions it puts on it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commercial: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_note: Option<String>,
    /// its model card's family (DeepSeek, Qwen, H3 ...) and the day its original model was published (YYYY-MM-DD; its
    /// Hugging Face repository's createdAt); none: not stated
    /// what an image, video or 3D model was trained at or is best at (its model card's trained_resolution); none: not
    /// stated
    #[serde(default)]
    pub trained_resolution: Option<Trained>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub released: Option<String>,
    /// its functionality, as words for the page's filter (home/tags.rs: derived from its entry and card, then the card's
    /// own tags)
    #[serde(default)]
    pub tags: Vec<String>,
    /// no longer in service: its files were moved off this box (`nextcuda models archive`) - where, when; none: not archived
    #[serde(default)]
    pub archived: Option<Archived>,
}

/// The box at a glance (the page polls it)
#[derive(Serialize, Deserialize, Rpc)]
pub struct State {
    pub ts: f64,
    pub host: HostStat,
    pub cards: Vec<CardState>,
    pub models: Vec<ModelView>,
    pub services: Vec<Service>,
    /// the last runs, newest first
    pub runs: Vec<RunView>,
    pub idle_minutes: i64,
    pub ports: Ports,
    pub maintenance: Option<Maintenance>,
    /// system.restart_when_idle or system.drain_and_shutdown stands: serve ends at the first idle moment
    #[serde(default)]
    pub restart_pending: bool,
    /// system.drain_and_shutdown stands: new work is refused with code draining
    #[serde(default)]
    pub draining: bool,
    pub drives: DrivesView,
    pub available: Vec<Available>,
    pub pulls: Vec<PullView>,
    /// a request for a model not downloaded fetches it (NS_AUTO_PULL)
    pub auto_pull: bool,
}

/// A setting this program reads
#[derive(Serialize, Deserialize, Rpc)]
pub struct SettingRow {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    pub what: String,
    /// the programs that read it
    pub readers: Vec<String>,
    /// its value in the file; null: not there
    pub file: Option<String>,
    /// its value in this service's environment (which wins over the file)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env: Option<String>,
}

/// A family of settings (a prefix)
#[derive(Serialize, Deserialize, Rpc)]
pub struct SettingPrefix {
    pub prefix: String,
    pub what: String,
    pub readers: Vec<String>,
}

/// The settings file and what each setting is
#[derive(Serialize, Deserialize, Rpc)]
pub struct Config {
    pub path: String,
    pub text: String,
    pub settings: Vec<SettingRow>,
    /// the file's lines that are no setting listed
    pub other: Vec<SettingRow>,
    pub prefixes: Vec<SettingPrefix>,
}

/// The API tab: the token and the document with it filled in
#[derive(Serialize, Deserialize, Rpc)]
pub struct Spec {
    /// the bearer token (this page's own copy)
    pub token: String,
    /// the OpenAPI document of what the enabled kinds offer
    pub spec: Value,
}

/// What a page button does
#[derive(Serialize, Deserialize, Rpc)]
#[serde(rename_all = "snake_case")]
pub enum ActionDo {
    Enable,
    Disable,
    Gpus,
    Load,
    Unload,
    Pin,
    Unpin,
    Config,
    Restart,
    Maintenance,
    RestartWhenIdle,
    DrainAndShutdown,
    Measure,
    Move,
    MoveCancel,
    Pull,
    PullCancel,
    AutoPull,
}

/// A page button: what it does and to what
#[derive(Serialize, Deserialize, Rpc)]
pub struct Action {
    #[serde(rename = "do")]
    pub act: ActionDo,
    /// the model (enable, disable, gpus, load, unload, pin, unpin, move, pull, pull_cancel)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// enable, gpus: the cards ([] or none: any)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<Value>,
    /// disable: even while it runs
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force: Option<bool>,
    /// restart: serve, switch, studio, video, or a kind
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service: Option<String>,
    /// restart_when_idle, drain_and_shutdown: true withdraws the request (and lifts a drain)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel: Option<bool>,
    /// measure, move: the drive
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive: Option<String>,
    /// auto_pull, maintenance: on or off
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<bool>,
    /// config: the whole file (text) or settings to set ({NAME: value | null}); maintenance: message, until ...
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// Whether the front door answers
#[route(get = "/health", tags = "page")]
fn health(_h: &Arc<Home>, _cx: &mut Cx) -> Result<Health, Fail> {
    Ok(Health { status: "ok".into() })
}

/// The OpenAPI document of what the enabled kinds offer (no token needed; its examples say <token>)
#[route(get = "/openapi.yml", tags = "documents", produces = "application/yaml")]
fn openapi_yml(h: &Arc<Home>, cx: &mut Cx) -> Result<Sent, Fail> {
    let spec = h.openapi(&cx.req, false);
    cx.bytes(200, "application/yaml; charset=utf-8", yaml::to_yaml(&spec).as_bytes(), "Cache-Control: no-cache\r\n");
    Ok(Sent::new())
}

/// The https port's certificate (PEM; never its key): trust it once on a device instead of clicking through the
/// browser's warning (NS_TLS_PORT, the same routes over https)
#[route(get = "/cert.pem", tags = "documents", produces = "application/x-pem-file")]
fn cert_pem(h: &Arc<Home>, cx: &mut Cx) -> Result<Sent, Fail> {
    let (cert, _) = h.tls_files();
    let pem = std::fs::read(&cert).map_err(|_| (404, "no https certificate: the https port is off (NS_TLS_PORT=0) or has not started".to_string()))?;
    cx.bytes(200, "application/x-pem-file", &pem, "Content-Disposition: attachment; filename=\"nextcuda-cert.pem\"\r\nCache-Control: no-cache\r\n");
    Ok(Sent::new())
}

/// The box at a glance: the cards, the models, the services, the drives, the downloads (the page polls it)
#[route(get = "/internal_api/state", tags = "page")]
fn state(h: &Arc<Home>, _cx: &mut Cx) -> Result<Checked<State>, Fail> {
    Ok(Checked::new(h.state()))
}

/// The settings file and what each setting is
#[route(get = "/internal_api/config", tags = "page")]
fn config(h: &Arc<Home>, _cx: &mut Cx) -> Result<Checked<Config>, Fail> {
    Ok(Checked::new(h.config()))
}

/// The API tab: the token and the document with it in the examples
#[route(get = "/internal_api/spec", tags = "page")]
fn spec(h: &Arc<Home>, cx: &mut Cx) -> Result<Spec, Fail> {
    Ok(Spec { token: h.token.clone(), spec: h.openapi(&cx.req, true) })
}

/// A page button: enable, disable, gpus, load, unload, config, restart, maintenance, measure, move, move_cancel, pull, pull_cancel, auto_pull; a load, a measurement and a move run on (the state shows them), the others answer when done
#[route(post = "/internal_api/action", tags = "page")]
fn action(h: &Arc<Home>, _cx: &mut Cx, req: Action) -> Result<Map<String, Value>, Fail> {
    let b = serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?;
    match h.action(&b)? {
        Value::Object(o) => Ok(o),
        other => Ok(Map::from_iter([("result".to_string(), other)])),
    }
}

routes![sync Arc<Home>, Cx, Fail; health, openapi_yml, cert_pem, state, config, spec, action];

/// The table, made once
pub fn table() -> &'static [rpcgen::SyncRoute<Arc<Home>, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<Arc<Home>, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (the page's client, the document)
pub fn infos() -> Vec<rpcgen::RouteInfo> {
    routes().into_iter().map(|r| r.info).collect()
}

/// An error as the page's routes word one
pub(super) fn fail(m: String) -> Value {
    err(m)
}

#[cfg(test)]
mod tests {
    /// A live box's answer against its type: `NS_STATE_SAMPLE=state.json cargo test -p nextcuda-serve live_state -- --ignored`
    /// (a sample taken with curl http://127.0.0.1:8000/internal_api/state on the box)
    #[test]
    #[ignore]
    fn live_state_sample_is_a_state() {
        let p = std::env::var("NS_STATE_SAMPLE").expect("NS_STATE_SAMPLE");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        if let Err(m) = rpcgen::conforms::<super::State>(&v) {
            panic!("{m}");
        }
    }
}
