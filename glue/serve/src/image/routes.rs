//! The image server's routes (rpcgen `#[route]`): what it serves, what wfe/image and wfe/ocr call
//! (`src/gen/routes.ts`) and what docs/api/image.openapi.yml lists, all from this table. The OpenAI-compatible
//! ones take the bodies the front door's methods relay (home/methods.rs: image.generate's body is
//! ImageGenerateBody, the job's options aside); the answers are typed here and each is held to its type as it is
//! sent (`Checked`).

use std::sync::atomic::Ordering;

use rpcgen::{route, routes, Checked, Rpc, Sent};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{edit_body, err, init_picture, ImageServer};
use crate::home::methods::{ImageEditBody, ImageGenerateBody, ImageLayersBody, ImageOcrReq, ImageRemoveBackgroundBody, ImageSvgFitBody, ImageUpscaleBody, ImageVectorizeBody, VideoInpaintBody, VideoUpscaleBody};
use crate::page::{CancelReq, Cancelled, Cx, Fail, FileName, Gpu, Health, ModelList};

/// The engine's own defaults (a request's absent fields)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Defaults {
    pub width: i64,
    pub height: i64,
    pub steps: i64,
    pub cfg: f64,
    pub sampler: String,
    pub schedule: String,
    pub shift: f64,
}

/// An instruction an OCR model is trained on
#[derive(Serialize, Deserialize, Rpc)]
pub struct OcrPromptInfo {
    pub id: String,
    pub prompt: String,
    /// what it reads
    pub title: String,
}

/// An option of the engine's own (a request sends it in `options`)
#[derive(Serialize, Deserialize, Rpc)]
pub struct EngineOptionInfo {
    pub name: String,
    /// what its value looks like ("" a flag)
    pub value: String,
    pub help: String,
}

/// A LoRA registered for the model
#[derive(Serialize, Deserialize, Rpc)]
pub struct LoraInfo {
    pub id: String,
    pub title: String,
    /// the scale it is merged at now; null: not loaded
    pub loaded: Option<f64>,
}

/// The sizes an engine offers: aspect ratios ("W:H") and pixel budgets
#[derive(Serialize, Deserialize, Rpc)]
pub struct SizesInfo {
    pub ratios: Vec<String>,
    pub pixels: Vec<i64>,
}

/// A variant an upscaler offers
#[derive(Serialize, Deserialize, Rpc)]
pub struct UpscaleInfo {
    pub variant: String,
    pub about: String,
    pub scales: Vec<i64>,
    /// the denoise levels it takes (empty: none)
    pub noise: Vec<i64>,
}

/// The model and what it takes; while it loads, the model and `loading` only
#[derive(Serialize, Deserialize, Rpc)]
pub struct Info {
    pub model: String,
    /// the licence of its weights, whether it allows commercial use (false: the page tags it non-commercial), the conditions it puts on it
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commercial: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loading: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// it takes pictures (edits)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edits: Option<bool>,
    /// it reads pictures (an OCR model: the OCR page)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reads: Option<bool>,
    /// it inpaints a mask through a clip (a video inpainting model: video.inpaint)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inpaints_clips: Option<bool>,
    /// it takes guidance: cfg above 1 and a negative prompt
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance: Option<bool>,
    /// the grid the picture's sides are multiples of
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<i64>,
    /// "transparent" gives an alpha channel
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transparent: Option<bool>,
    /// the schedule's shift can be set
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<bool>,
    /// the schedules the shift changes (a page offers it only for those)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift_schedules: Option<Vec<String>>,
    /// the aspect ratios and pixel budgets it offers for a size (a size is a budget at a ratio)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sizes: Option<SizesInfo>,
    /// it takes a negative prompt
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative: Option<bool>,
    /// the step count changes the picture (false: a few-step entry runs its own)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps_free: Option<bool>,
    /// it merges per-request LoRAs
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub takes_loras: Option<bool>,
    /// what a reading takes besides the pages and the instruction: tiles, figures, columns, guard, each_page; boxes when it writes them
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr_takes: Option<Vec<String>>,
    /// the shortest and longest side it draws
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_side: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_side: Option<i64>,
    /// the most pixels a picture may have, when the card's room limits it below the longest sides squared
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pixels: Option<i64>,
    /// the most pictures an edit takes
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pictures: Option<i64>,
    /// the most pages a reading takes
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pages: Option<i64>,
    /// an OCR model's instructions
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts: Option<Vec<OcrPromptInfo>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub defaults: Option<Defaults>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samplers: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedules: Option<Vec<String>>,
    /// the engine's own per-request options (sent as `options`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<EngineOptionInfo>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loras: Option<Vec<LoraInfo>>,
    /// it keeps what it makes (an output directory: links, the history)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saves: Option<bool>,
    /// it serves its page
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wfe: Option<bool>,
    /// it writes pictures as SVG (a vectorizer)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vectorize: Option<bool>,
    /// it fits pictures with SVG paths (svgrender: image.svg_fit)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub svg_fit: Option<bool>,
    /// an upscaler's variants (empty: it draws)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upscale: Option<Vec<UpscaleInfo>>,
}

/// What the server is doing: busy false, or what it is making and how far it is
#[derive(Serialize, Deserialize, Rpc)]
pub struct Progress {
    pub busy: bool,
    /// LoRAs being merged (the engine reloaded)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loading: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// the picture being made (1-based) of `pictures`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pictures: Option<i64>,
    /// the step (or tile, or token) done of `of`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub of: Option<i64>,
    /// what is counted: tiles (an upscale), frames (a clip's), tokens (a vectorize)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// a reading (OCR): its pages, the text so far and its tokens
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reading: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pages: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<i64>,
    /// seconds since it started
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// an SVG fit: the layer of `layers`, the paths drawn, the loss after the step
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paths: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<f64>,
    /// an SVG fit: the SVG as it stood at `svg_at` (every preview_every steps and each layer's end)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub svg: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub svg_at: Option<i64>,
    /// the picture so far (a PNG data URL) after step `preview_at`, from an engine that shows one (Nemotron-Labs-Image:
    /// the rows drawn, decoded)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_at: Option<i64>,
    /// requests waiting for the engine
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting: Option<i64>,
    /// the front door's job running, if it named one
    #[serde(default)]
    pub request_id: Option<String>,
}

/// What a history entry was: a picture made (none), or another kind of work
#[derive(Serialize, Deserialize, Rpc)]
pub enum HistoryKind {
    #[serde(rename = "ocr")]
    Ocr,
    #[serde(rename = "vectorize")]
    Vectorize,
    #[serde(rename = "svg-fit")]
    SvgFit,
    #[serde(rename = "upscale")]
    Upscale,
    #[serde(rename = "upscale-video")]
    UpscaleVideo,
    #[serde(rename = "inpaint-video")]
    InpaintVideo,
    #[serde(rename = "cutout")]
    Cutout,
}

/// Something the server made, newest first: a picture (with its settings), or a reading, an SVG, an upscale
#[derive(Serialize, Deserialize, Rpc)]
pub struct HistoryEntry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<HistoryKind>,
    /// the file (GET it here): a picture, an upscale, a clip
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// the prompt, or what the work was ("realesrgan-x4plus 4x")
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loras: Option<Vec<String>>,
    /// the pictures it was made from (an edit; 0: none)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pictures: Option<i64>,
    /// a reading's pages, text and tokens
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pages: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tok_s: Option<f64>,
    pub seconds: f64,
    /// the card's energy, watt-hours
    #[serde(default)]
    pub wh: Option<f64>,
    /// unix seconds
    pub created: i64,
}

/// What the server made, newest first (files deleted since drop out)
#[derive(Serialize, Deserialize, Rpc)]
pub struct History {
    pub data: Vec<HistoryEntry>,
}

/// A picture made: its link (response_format url) or its PNG (b64_json)
#[derive(Serialize, Deserialize, Rpc)]
pub struct PictureMade {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    pub revised_prompt: String,
    pub seed: i64,
    pub width: i64,
    pub height: i64,
}

/// How pictures were made
#[derive(Serialize, Deserialize, Rpc)]
pub struct PicturesRun {
    pub seconds: f64,
    pub steps: i64,
    /// the first picture's; the n-th is seed + n
    pub seed: i64,
    /// name:scale, as merged
    pub loras: Vec<String>,
    /// the card's energy, watt-hours
    pub wh: Option<f64>,
    /// P-H3-Image: the sampler run (lcm or euler)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// P-H3-Image: the sampler's eta
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta: Option<f64>,
    /// P-H3-Image: the fresh noise's scale
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s_noise: Option<f64>,
    /// P-H3-Image: the deblock filter after the decoder, on or off
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deblock: Option<String>,
    /// P-H3-Image: the deblock filter's strength, when on
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deblock_strength: Option<f64>,
}

/// OpenAI's images answer, with how they were made (`nextsycl`: the key nextsycl's contract names it; the front
/// door's methods call it run)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Pictures {
    pub created: i64,
    pub data: Vec<PictureMade>,
    pub nextsycl: PicturesRun,
}

/// An SVG written
#[derive(Serialize, Deserialize, Rpc)]
pub struct Svg {
    /// the SVG: complete (a model the limit stopped short has what it wrote cut back and closed)
    pub svg: String,
    /// it is complete and parses
    pub closed: bool,
    /// the length limit stopped the model before </svg>
    #[serde(default)]
    pub truncated: bool,
    /// the engine changed the model's text (cut, closed, a namespace added)
    #[serde(default)]
    pub repaired: bool,
    pub tokens: i64,
    /// the sequence length it was held to
    #[serde(default)]
    pub max_length: i64,
    /// the SVG parses as XML (checked here), else the parser's reason
    #[serde(default)]
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parse_error: Option<String>,
    /// render: true - the SVG drawn here: a PNG (base64), its size; or why it could not be drawn
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub png: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub png_width: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub png_height: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_error: Option<String>,
}

/// How an SVG was written
#[derive(Serialize, Deserialize, Rpc)]
pub struct VectorizeRun {
    pub seconds: f64,
    pub prompt_seconds: f64,
    #[serde(default)]
    pub prompt_tokens: i64,
    pub tokens: i64,
    pub tok_s: f64,
    /// prompt tokens (the picture's and the prompt's) read a second
    #[serde(default)]
    pub pp_tok_s: f64,
    pub wh: Option<f64>,
}

/// A picture written as SVG
#[derive(Serialize, Deserialize, Rpc)]
pub struct Vectorized {
    pub created: i64,
    #[serde(default)]
    pub model: String,
    pub data: Vec<Svg>,
    pub nextsycl: VectorizeRun,
}

/// A picture fitted with SVG paths
#[derive(Serialize, Deserialize, Rpc)]
pub struct SvgFitted {
    /// a complete SVG document: the canvas as its viewBox, shown at the picture's size
    pub svg: String,
    pub paths: i64,
    pub layers: i64,
    pub steps: i64,
    /// the canvas it was fitted on
    pub width: i64,
    pub height: i64,
    /// the last step's loss; the fit's MSE and PSNR (dB) against the picture at the canvas's size, over the background
    pub loss: f64,
    pub mse: f64,
    pub psnr: f64,
    /// png: true - the paths rendered at the canvas's size
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub png_b64_json: Option<String>,
}

/// How a fit ran
#[derive(Serialize, Deserialize, Rpc)]
pub struct SvgFitRun {
    pub seconds: f64,
    pub steps: i64,
    pub ms_per_step: f64,
    pub wh: Option<f64>,
}

/// A picture fitted with SVG paths (image.svg_fit's answer)
#[derive(Serialize, Deserialize, Rpc)]
pub struct SvgFit {
    pub created: i64,
    pub data: Vec<SvgFitted>,
    pub nextsycl: SvgFitRun,
}

/// A picture or a clip upscaled: its link or its bytes (b64_json)
#[derive(Serialize, Deserialize, Rpc)]
pub struct UpscaledItem {
    pub width: i64,
    pub height: i64,
    pub variant: String,
    /// the factor made (waifu2x 4x and up: its 2x model again each time)
    pub scale: i64,
    pub noise: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// a clip: its frames, frame rate (as ffprobe gives it, 24/1) and file name
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// A picture with its background removed: the RGBA picture (and the mask) as links or bytes
#[derive(Serialize, Deserialize, Rpc)]
pub struct CutOutItem {
    /// the picture's own size
    pub width: i64,
    pub height: i64,
    /// the model that made it
    pub model: String,
    /// the RGBA PNG (its own colours, the mask as straight alpha): a link (response_format url) or base64
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// with mask: true, the 8-bit grey PNG of the mask alone
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_b64_json: Option<String>,
}

/// How a background removal went
#[derive(Serialize, Deserialize, Rpc)]
pub struct CutOutRun {
    pub seconds: f64,
}

/// A picture's background removed
#[derive(Serialize, Deserialize, Rpc)]
pub struct CutOut {
    pub created: i64,
    pub data: Vec<CutOutItem>,
    pub nextsycl: CutOutRun,
}

/// One layer of a decomposition: the RGBA PNG (straight alpha) at the working size
#[derive(Serialize, Deserialize, Rpc)]
pub struct LayerItem {
    /// its place, the bottom layer (the background) 0
    pub index: i64,
    pub width: i64,
    pub height: i64,
    /// a link (response_format url, the default) or base64 (b64_json)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
}

/// How a decomposition went
#[derive(Serialize, Deserialize, Rpc)]
pub struct LayersRun {
    pub seconds: f64,
    /// the card's energy over the request, watt-hours
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wh: Option<f64>,
    pub steps: i64,
    pub seed: i64,
}

/// A picture taken apart into layers
#[derive(Serialize, Deserialize, Rpc)]
pub struct Layers {
    pub created: i64,
    pub model: String,
    /// the layers, the bottom one first as the model returns them
    pub data: Vec<LayerItem>,
    /// what the layers were made under: the request's prompt, or the one a describer wrote
    pub caption: String,
    /// a describer wrote the caption (the request gave none)
    pub captioned: bool,
    /// the layers asked for
    pub layers: i64,
    pub width: i64,
    pub height: i64,
    pub steps: i64,
    pub cfg: f64,
    pub resolution: i64,
    pub seed: i64,
    pub nextsycl: LayersRun,
}

/// How an upscale went
#[derive(Serialize, Deserialize, Rpc)]
pub struct UpscaleRun {
    pub seconds: f64,
    /// a picture: its tiles and their side
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiles: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile: Option<i64>,
    /// a clip: its frames and frames a second made
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps_done: Option<f64>,
    pub wh: Option<f64>,
}

/// A picture or a clip upscaled
#[derive(Serialize, Deserialize, Rpc)]
pub struct Upscaled {
    pub created: i64,
    pub data: Vec<UpscaledItem>,
    pub nextsycl: UpscaleRun,
}

/// An inpainted clip: the MP4 (a link or bytes), its size, frames, rate and the region that went through the model
#[derive(Serialize, Deserialize, Rpc)]
pub struct InpaintedItem {
    pub width: i64,
    pub height: i64,
    pub frames: i64,
    /// as ffprobe gives it (24000/1001)
    pub fps: String,
    /// the region through the model, "X,Y,W,H"
    pub crop: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
}

/// How an inpainting went
#[derive(Serialize, Deserialize, Rpc)]
pub struct InpaintRun {
    pub seconds: f64,
    pub frames: i64,
    /// the frames the model made (as many as went in)
    pub engine_frames: i64,
    pub fps_done: f64,
    /// the card's energy over the run, when the card reports it
    pub wh: Option<f64>,
}

/// video.inpaint's answer
#[derive(Serialize, Deserialize, Rpc)]
pub struct Inpainted {
    pub created: i64,
    pub data: Vec<InpaintedItem>,
    pub nextsycl: InpaintRun,
}

/// A reading (OCR): the text and how it went
#[derive(Serialize, Deserialize, Rpc)]
pub struct Reading {
    pub created: i64,
    pub model: String,
    /// as the model wrote it (its layout markup kept; several pages: a <PAGE> mark before each)
    pub text: String,
    pub prompt: String,
    pub pages: i64,
    pub tokens: i64,
    pub prompt_tokens: i64,
    pub prompt_seconds: f64,
    pub read_tok_s: f64,
    pub write_seconds: f64,
    pub tok_s: f64,
    pub seconds: f64,
    pub wh: Option<f64>,
}

/// The card: its name, memory, power and temperatures
#[route(get = "/internal_api/gpu", tags = "page")]
fn gpu(s: &ImageServer, _cx: &mut Cx) -> Result<Gpu, Fail> {
    Ok(s.gpu_json())
}

/// Whether the server answers: ok, or loading (HTTP 503) while its engine loads (a pipeline not loaded and not
/// loading - deferred for a describe, or dropped for the describer - is ok: it loads with the first picture)
#[route(get = "/health", tags = "page")]
fn health(s: &ImageServer, cx: &mut Cx) -> Result<Sent<Health>, Fail> {
    let loading = s.progress.lock().map(|p| p["loading"] == true).unwrap_or(false);
    let loaded = s.engine.try_lock().map(|e| e.is_some() || !loading).unwrap_or(true);
    cx.json(if loaded { 200 } else { 503 }, &json!(Health { status: if loaded { "ok" } else { "loading" }.into() }));
    Ok(Sent::new())
}

/// The model served, as OpenAI lists models
#[route(get = "/v1/models", tags = "openai")]
fn models(s: &ImageServer, _cx: &mut Cx) -> Result<ModelList, Fail> {
    Ok(ModelList::of(&s.model))
}

/// The model and what it takes: its defaults, samplers, LoRAs, options; an OCR model's instructions, an upscaler's variants
#[route(get = "/internal_api/info", tags = "page")]
fn info(s: &ImageServer, _cx: &mut Cx) -> Result<Checked<Info>, Fail> {
    Ok(Checked::new(crate::page::with_license(s.info(), &s.license)))
}

/// What the server is doing now (the page polls it)
#[route(get = "/internal_api/progress", tags = "page")]
fn progress(s: &ImageServer, _cx: &mut Cx) -> Result<Checked<Progress>, Fail> {
    let mut p = s.progress.lock().unwrap().clone();
    p["waiting"] = json!(s.waiting.load(Ordering::Relaxed));
    p["request_id"] = json!(s.cancel.current());
    Ok(Checked::new(p))
}

/// What the server made, newest first
#[route(get = "/internal_api/history", tags = "page")]
fn history(s: &ImageServer, _cx: &mut Cx) -> Result<Checked<History>, Fail> {
    // files deleted since (system.files.delete) drop out
    let mut h = s.history.lock().unwrap();
    if let Some(d) = &s.out_dir {
        h.retain(|e| e["url"].as_str().and_then(|u| u.rsplit('/').next()).is_none_or(|f| d.join(f).exists()));
    }
    Ok(Checked::new(json!({"data": h.iter().collect::<Vec<_>>()})))
}

/// Stops a request: the one named (running or waiting), else the one running
#[route(post = "/internal_api/cancel", tags = "page")]
fn cancel(s: &ImageServer, _cx: &mut Cx, req: CancelReq) -> Result<Cancelled, Fail> {
    let busy = s.progress.lock().unwrap()["busy"] == true;
    let running = s.cancel.request(req.id.as_deref(), busy);
    Ok(Cancelled { cancelled: running, id: req.id })
}

/// A picture (or an upscaled clip) an answer links
#[route(get = "/v1/images/files/{name}", tags = "files", produces = "image/png, video/mp4")]
fn file(s: &ImageServer, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    s.file(cx, &req.name);
    Ok(Sent::new())
}

/// Pictures from a prompt (OpenAI's images API, and ours: steps, seed, sampler, schedule, cfg, negative_prompt, loras); an init picture (image) makes it an img2img
#[route(post = "/v1/images/generations", tags = "openai")]
fn generations(s: &ImageServer, cx: &mut Cx, req: ImageGenerateBody) -> Result<Checked<Pictures>, Fail> {
    let mut body = serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?;
    // an init picture: a plain img2img (the denoise starts from it; it is no edit's reference)
    let mut pics = Vec::new();
    if let Some(i) = ["image", "init_image"].iter().find_map(|k| body[*k].as_str().filter(|v| !v.is_empty())).map(str::to_string) {
        pics.push(init_picture(&i).map_err(|m| (400, m))?);
        body["reference"] = json!(false);
    }
    s.generate(&body, &cx.base(), pics).map(Checked::new)
}

/// An edit: pictures (up to 8) and the instructions, as OpenAI's multipart form (image, image[] files) or JSON with images (base64 / data URLs)
#[route(post = "/v1/images/edits", tags = "openai", body = "json, multipart", form = "ImageEditBody")]
fn edits(s: &ImageServer, cx: &mut Cx) -> Result<Checked<Pictures>, Fail> {
    let (body, pics) = edit_body(&cx.req).map_err(|m| (400, m))?;
    s.generate(&body, &cx.base(), pics).map(Checked::new)
}

/// A picture written as SVG by a vectorizer (StarVector, Unlimited-SVG): the SVG closed and checked as XML (valid,
/// parse_error); render: true adds the SVG drawn here (png); the SVG so far is in /internal_api/progress while it is written.
/// Internal (OpenAI has no vectorize route): the public call is image.vectorize on the front door
#[route(post = "/internal_api/images/vectorize", tags = "internal")]
fn vectorize(s: &ImageServer, _cx: &mut Cx, req: ImageVectorizeBody) -> Result<Checked<Vectorized>, Fail> {
    s.vectorize(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?).map(Checked::new)
}

/// A picture fitted with SVG paths (svgrender: LIVE's optimisation on the vector rasterizer)
#[route(post = "/internal_api/images/svg-fit", tags = "openai")]
fn svg_fit(s: &ImageServer, _cx: &mut Cx, req: ImageSvgFitBody) -> Result<Checked<SvgFit>, Fail> {
    s.svg_fit(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?).map(Checked::new)
}

/// A picture upscaled (Real-ESRGAN, waifu2x): a link, or the PNG as base64
#[route(post = "/internal_api/images/upscale", tags = "openai")]
fn upscale(s: &ImageServer, cx: &mut Cx, req: ImageUpscaleBody) -> Result<Checked<Upscaled>, Fail> {
    s.upscale(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?, &cx.base()).map(Checked::new)
}

/// A picture taken apart into RGBA layers (Qwen-Image-Layered): each a link, or the PNG as base64; the denoising step is in
/// /internal_api/progress. The public call is image.layers on the front door (which writes the caption when none is given)
#[route(post = "/internal_api/images/layers", tags = "internal")]
fn layers(s: &ImageServer, cx: &mut Cx, req: ImageLayersBody) -> Result<Checked<Layers>, Fail> {
    s.layers(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?, &cx.base()).map(Checked::new)
}

/// A picture's background removed (BiRefNet, IS-Net): the RGBA PNG and with mask the mask, linked or as base64
#[route(post = "/internal_api/images/remove-background", tags = "openai")]
fn remove_background(s: &ImageServer, cx: &mut Cx, req: ImageRemoveBackgroundBody) -> Result<Checked<CutOut>, Fail> {
    s.remove_background(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?, &cx.base()).map(Checked::new)
}

/// A clip upscaled frame by frame (ffmpeg decodes and encodes, the audio copied): the MP4 linked, or as base64
#[route(post = "/internal_api/videos/upscale", tags = "openai")]
fn upscale_video(s: &ImageServer, cx: &mut Cx, req: VideoUpscaleBody) -> Result<Checked<Upscaled>, Fail> {
    s.upscale_video(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?, &cx.base()).map(Checked::new)
}

/// Internal (OpenAI has no inpaint route): a clip with what a mask covers removed (a video inpainting model), the MP4
/// linked or as base64; the public call is video.inpaint on the front door, the page's is this
#[route(post = "/internal_api/videos/inpaint", tags = "internal")]
fn inpaint_video(s: &ImageServer, cx: &mut Cx, req: VideoInpaintBody) -> Result<Checked<Inpainted>, Fail> {
    s.inpaint_video(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?, &cx.base()).map(Checked::new)
}

/// What /internal_api/videos/depth takes: a clip on this machine and the depth control video to make of it beside it (the front
/// door's video.control with control depth sends it)
#[derive(Serialize, Deserialize, Rpc)]
pub struct VideoDepthBody {
    /// the source clip: a path on this machine (a file of the clips directory)
    pub path: String,
    /// the control video's name, written beside the source: ref_<unix>_<stem>-depth.mp4
    pub name: String,
    /// the canvas (multiples of 32, 256-1344): the source scaled to cover it and cut in the middle
    #[serde(deserialize_with = "rpcgen::de::int")]
    #[schema(min = 256, max = 1344)]
    pub width: i64,
    #[serde(deserialize_with = "rpcgen::de::int")]
    #[schema(min = 256, max = 1344)]
    pub height: i64,
    /// frames at 24 fps (17k + 5); a shorter source holds its last frame
    #[serde(deserialize_with = "rpcgen::de::int")]
    #[schema(min = 22, max = 362)]
    pub frames: i64,
    /// seconds into the source
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, default = 0)]
    pub start_s: Option<f64>,
    /// this server's model (another: 404)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the front door's job id (POST /internal_api/cancel {id} stops it)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// A depth control video made
#[derive(Serialize, Deserialize, Rpc)]
pub struct DepthVideo {
    /// its name beside the source
    pub name: String,
    /// frames written
    pub frames: i64,
    /// the clip's depth range that became black to white (the model's relative inverse depth: the 0.5th and 99.5th
    /// percentiles of every frame's values)
    pub range: Vec<f64>,
    pub seconds: f64,
    /// the depth's seconds a frame (the network and the host's resizes; decoding and encoding apart)
    pub frame_seconds: f64,
    pub model: String,
    pub wh: Option<f64>,
}

/// A clip made a depth control video beside it (a depth model: Depth Anything V2) - every frame's depth, the clip
/// scaled by one range, near bright
#[route(post = "/internal_api/videos/depth", tags = "openai")]
fn depth_video(s: &ImageServer, _cx: &mut Cx, req: VideoDepthBody) -> Result<Checked<DepthVideo>, Fail> {
    s.depth_video(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?).map(Checked::new)
}

/// What /internal_api/images/describe takes: the picture and the instruction (the front door's image.describe writes it)
#[derive(Serialize, Deserialize, Rpc)]
pub struct ImageDescribeNativeBody {
    /// the picture: PNG, JPEG or WebP as base64 or a data: URL, at the size the describer is to see it
    pub image: String,
    /// the instruction (the system turn)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// the user's words after the picture
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(default = "Write the prompt for this picture.")]
    pub user: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 4096, default = 220)]
    pub max_tokens: Option<i64>,
    /// 0: greedy
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 0, max = 2, default = 0)]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0)]
    pub seed: Option<i64>,
    /// this server's model (another: 404)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// the front door's job id (POST /internal_api/cancel {id} stops it)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// A size in pixels
#[derive(Serialize, Deserialize, Rpc)]
pub struct WidthHeight {
    pub width: i64,
    pub height: i64,
}

/// What the model's text encoder wrote
#[derive(Serialize, Deserialize, Rpc)]
pub struct NativeDescribed {
    /// the answer as written (the front door cuts it at PROMPT: / NEGATIVE:)
    pub text: String,
    /// the text encoder ("Qwen3-VL-8B-Instruct")
    pub encoder: String,
    pub model: String,
    /// the prompt's rows, the picture's included
    pub prompt_tokens: i64,
    pub generated: i64,
    /// stop or length
    pub finish: String,
    /// the vision tower and the prompt's pass
    pub read_seconds: f64,
    pub generate_seconds: f64,
    /// the whole request, a load included
    pub seconds: f64,
    /// the describer loaded for this request (the pipeline dropped first): its load; null: it was loaded
    pub load_seconds: Option<f64>,
    /// the size the vision tower read (sides multiples of 32)
    pub seen: WidthHeight,
    /// the card's memory the describer held, MiB
    pub held_mb: i64,
    pub energy_wh: Option<f64>,
}

/// A picture described by the model's own text encoder (its vision tower and language model): image.describe's describer "native"
#[route(post = "/internal_api/images/describe", tags = "openai")]
fn describe(s: &ImageServer, _cx: &mut Cx, req: ImageDescribeNativeBody) -> Result<Checked<NativeDescribed>, Fail> {
    s.describe(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?).map(Checked::new)
}

/// Pages read (an OCR model): pictures or PDFs, the text as the model writes it
#[route(post = "/internal_api/ocr", tags = "openai")]
fn ocr(s: &ImageServer, _cx: &mut Cx, req: ImageOcrReq) -> Result<Checked<Reading>, Fail> {
    s.ocr(&serde_json::to_value(&req).map_err(|e| (500, e.to_string()))?).map(Checked::new)
}

routes![sync ImageServer, Cx, Fail; gpu, health, models, info, progress, history, cancel, file, generations, edits, vectorize, svg_fit, upscale, remove_background, layers, upscale_video, inpaint_video, depth_video, ocr, describe];

/// The table, made once
pub fn table() -> &'static [rpcgen::SyncRoute<ImageServer, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<ImageServer, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (the page's client, the document)
pub fn infos() -> Vec<rpcgen::RouteInfo> {
    routes().into_iter().map(|r| r.info).collect()
}

/// An error in OpenAI's shape (what the routes answer)
pub(super) fn fail(m: String) -> Value {
    err(m)
}
