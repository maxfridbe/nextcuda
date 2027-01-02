//! The contract between the image server / command line and the image engines. An engine is one model architecture's
//! whole pipeline - text encoder, denoiser, sampler steps, VAE decode - with its own kernels (`kernels/image/<arch>`)
//! and memory plan. The server drives it only through `ImageEngine`; it is chosen by the architecture its registry
//! entry names (`ImageKind`). Samplers, schedules, LoRAs and pictures are `nextcuda_diffusion`'s.

pub mod layout;
pub mod matte;
pub mod svg;

/// The picture so far of a request being made, for the page (`progress`: preview, preview_at): an engine that can show
/// one (Nemotron-Labs-Image decodes the rows drawn so far) puts a PNG here every few steps; the image server passes the
/// latest along with the progress. One request runs at a time in a model's server, so one slot is enough.
pub mod preview {
    use std::sync::Mutex;

    static LATEST: Mutex<Option<(u32, Vec<u8>)>> = Mutex::new(None);

    /// The picture after step `at` (a PNG)
    pub fn set(at: u32, png: Vec<u8>) {
        if let Ok(mut l) = LATEST.lock() {
            *l = Some((at, png));
        }
    }

    /// The latest picture and its step, if a request has one
    pub fn latest() -> Option<(u32, Vec<u8>)> {
        LATEST.lock().ok().and_then(|l| l.clone())
    }

    /// No picture (a request starts or ends)
    pub fn clear() {
        if let Ok(mut l) = LATEST.lock() {
            *l = None;
        }
    }
}

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

pub use nextcuda_core::options::Given;
pub use nextcuda_core::{At, EngineOption, Error, Gpu, Result};
pub use nextcuda_diffusion::{LoraUse, Picture, Sampler, Schedule};

/// One generation: the prompt and its settings. `None` fields take the engine's defaults.
#[derive(Clone, Debug, Default)]
pub struct ImageRequest {
    pub prompt: String,
    /// what to steer away from (classifier-free guidance's negative prompt)
    pub negative: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    /// guidance scale (1.0: no guidance - one model call a step)
    pub cfg: Option<f32>,
    pub seed: u64,
    /// pictures to make (seeds seed, seed + 1, ...)
    pub n: u32,
    pub sampler: Option<Sampler>,
    pub schedule: Option<Schedule>,
    pub shift: Option<f32>,
    /// LoRAs for this request only (a preset's LoRAs were merged at load)
    pub loras: Vec<LoraUse>,
    /// an edit: the picture to change and its instructions are `prompt`
    pub edit: Option<Edit>,
    /// keep an alpha channel (models that make transparency)
    pub rgba: bool,
    /// the engine's own options for this request, by name (`--opt-NAME`, an API request's `options`), checked
    /// against those it declares for requests
    pub extra: Given,
}

/// What an edit starts from
#[derive(Clone, Debug)]
pub struct Edit {
    pub image: Picture,
    /// more reference pictures ("put this chair by the window")
    pub refs: Vec<Picture>,
    /// where the edit may change the picture (white: change)
    pub mask: Option<Picture>,
    /// how far from the original (1.0: as far as a new picture)
    pub strength: f32,
    /// the pictures also condition the model as an edit's (its references, read by its vision tower); false: a plain
    /// img2img - the denoise starts from `image` (strength below 1) and the prompt alone guides it
    pub condition: bool,
}

/// A picture split into layers (`ImageEngine::decompose`: Qwen-Image-Layered): the picture, RGBA, and how to take it apart
#[derive(Clone, Debug)]
pub struct LayersRequest {
    /// the picture to decompose (RGBA; an RGB one is opaque)
    pub picture: Picture,
    /// what the picture shows (the server writes one with a describer when the caller gives none)
    pub caption: Option<String>,
    /// what to steer away from (None: the model's own, a single space)
    pub negative: Option<String>,
    /// how many layers to make besides the picture's own composite (the model was trained on 3 to 8)
    pub layers: u32,
    pub steps: Option<u32>,
    /// true classifier-free guidance (above 1: two passes a step)
    pub cfg: Option<f32>,
    /// the working size's bucket: the picture is scaled to about resolution x resolution pixels (640 or 1024)
    pub resolution: Option<u32>,
    pub seed: u64,
    /// rescale the guided prediction to the conditional one's norm
    pub cfg_normalize: Option<bool>,
    pub extra: Given,
}

/// The layers made: RGBA pictures at the working size, the bottom layer first as the model returns them
#[derive(Clone, Debug, Default)]
pub struct LayersOutput {
    pub layers: Vec<Picture>,
    /// the caption the layers were made under
    pub caption: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seconds: f64,
}

/// One reading (an OCR model's request): pictures in reading order and the instruction
#[derive(Clone, Debug, Default)]
pub struct OcrRequest {
    /// the pages, in order (a single picture: its tiles are read too; several: each page whole)
    pub pages: Vec<Picture>,
    /// the instruction ("document parsing.", "Free OCR.", "<|grounding|>Convert the document to markdown.", ...);
    /// empty: the engine's default; several pages are read under the model's multi-page instruction
    pub prompt: String,
    /// read a single picture's tiles as well as the whole (more detail, more tokens); None: the engine's default
    pub tiles: Option<bool>,
    /// tokens to write at most (0: the engine's default)
    pub max_tokens: u32,
    /// no n-gram of this many tokens repeated within the window (0: off; None: the model's own setting)
    pub ngram: Option<u32>,
    pub ngram_window: Option<u32>,
    /// sampling temperature (0: greedy - the model's own setting for reading)
    pub temperature: f32,
    pub seed: u64,
    /// read the text inside the pictures the model only marks (a second pass a picture); None: the engine's default
    pub figures: Option<bool>,
    /// find columns (blocks side by side, a gutter between) and read each on its own, in reading order; None: the
    /// engine's default
    pub columns: Option<bool>,
    /// several pages: each read on its own (its tiles too), the readings joined with `<PAGE>` marks - else the model's
    /// own multi-page reading in one pass (each page seen whole); None: the engine's default
    pub each_page: Option<bool>,
    /// the engine's own options for this request, by name
    pub extra: Given,
}

/// An instruction an OCR model is trained on: its id, the text, what it reads
#[derive(Clone, Debug)]
pub struct OcrPrompt {
    pub id: &'static str,
    pub prompt: &'static str,
    pub title: &'static str,
}

/// What a reading made
#[derive(Clone, Debug, Default)]
pub struct OcrOutput {
    /// the text as the model wrote it (its layout markup kept: boxes, tables; several pages: a `<PAGE>` mark before each)
    pub text: String,
    /// the instruction it read under (several pages: the model's multi-page one)
    pub prompt: String,
    pub prompt_tokens: u32,
    pub tokens: u32,
    /// seconds to see the pages and read the prompt, then to write
    pub prompt_seconds: f64,
    pub seconds: f64,
}

/// One upscale (an upscaler's request): the picture and the variant's settings. `None` fields take the engine's
/// defaults
#[derive(Clone, Debug)]
pub struct UpscaleRequest {
    pub picture: Picture,
    /// the variant of the family (Real-ESRGAN: realesrgan-x4plus, realesrgan-x4plus-anime, realesr-animevideov3;
    /// waifu2x: models-cunet, models-upconv_7_anime_style_art_rgb, models-upconv_7_photo)
    pub variant: Option<String>,
    /// the factor (Real-ESRGAN: 2, 3, 4 as the variant takes; waifu2x: 1, 2, 4 ... 32)
    pub scale: Option<u32>,
    /// waifu2x's denoise level, -1 (none) to 3
    pub noise: Option<i32>,
    /// the tile's side in input pixels (the picture goes through the model in tiles this big, overlapped)
    pub tile: Option<u32>,
}

/// A whole clip for a video upscaler (video super-resolution: the model sees the frames together, in order). The frames
/// come from the caller one at a time (RGB bytes [height, width, 3]); the made ones go back the same way, in order and
/// as many. `None` fields take the engine's defaults
#[derive(Clone, Debug, Default)]
pub struct ClipUpscaleRequest {
    pub width: u32,
    pub height: u32,
    /// the clip's frame count when known (for progress only: the clip ends when the frames do)
    pub frames: Option<u32>,
    pub variant: Option<String>,
    pub scale: Option<u32>,
    pub seed: Option<u64>,
    /// the engine's own options, by name
    pub extra: Given,
}

/// One clip to inpaint (a video inpainting model: ProPainter): what each frame's mask covers taken out and filled from
/// the rest of the clip. Frames come from the caller one at a time with their masks (RGB bytes [height, width, 3] and a
/// byte a pixel, non-zero = remove); the made frames go back the same way, in order and as many
#[derive(Clone, Debug, Default)]
pub struct ClipInpaintRequest {
    pub width: u32,
    pub height: u32,
    /// the clip's frame count when known (for progress only: the clip ends when the frames do)
    pub frames: Option<u32>,
    /// the engine's own options, by name
    pub extra: Given,
}

/// What an inpainting was made with
#[derive(Clone, Debug, Default)]
pub struct InpaintInfo {
    pub frames: u32,
    pub seconds: f64,
}

/// What an upscale was made with
#[derive(Clone, Debug, Default)]
pub struct UpscaleInfo {
    pub variant: String,
    pub scale: u32,
    pub noise: Option<i32>,
    pub tile: u32,
    pub tiles: u32,
    pub seconds: f64,
}

/// One vectorization (a picture-to-SVG model's request: StarVector, Unlimited-SVG). `None` fields take the model's own
/// settings (StarVector's generate_im2svg: 2 beams sampled, top_p 0.9, temperature 1; Unlimited-SVG: greedy)
#[derive(Clone, Debug)]
pub struct VectorizeRequest {
    pub picture: Picture,
    /// the sequence's length at most, as the model's `max_length` counts it (the picture's embedding rows and the prompt
    /// included); 0: the engine's default
    pub max_length: u32,
    /// the SVG's tokens at most (the picture and the prompt not counted); 0: from max_length, else the engine's default
    pub max_tokens: u32,
    /// beams (1: no beam search)
    pub beams: Option<u32>,
    /// sample (true: the model's own setting) or take the most likely tokens
    pub sample: Option<bool>,
    pub top_p: Option<f32>,
    pub temperature: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: u64,
}

impl Default for VectorizeRequest {
    fn default() -> Self {
        VectorizeRequest { picture: Picture::new(1, 1, 3), max_length: 0, max_tokens: 0, beams: None, sample: None, top_p: None, temperature: None, repetition_penalty: None, seed: 0 }
    }
}

/// What a vectorization made
#[derive(Clone, Debug, Default)]
pub struct VectorizeOutput {
    /// the SVG: complete and well-formed XML ("<svg" to "</svg>"). A model that ended it itself is returned as it
    /// wrote it; when the length limit stopped it short the engine closes what it had (see `truncated`)
    pub svg: String,
    /// `svg` is complete: it ends with "</svg>" and parses (false only when even the closed text did not parse)
    pub closed: bool,
    /// the length limit stopped the model before it wrote "</svg>": `svg` is what it had written, cut back to its
    /// last whole piece and closed
    pub truncated: bool,
    /// the engine changed the model's text (cut a partial token, closed open elements, added a namespace)
    pub repaired: bool,
    /// the sequence length the request was held to (max_length as the model counts it: the picture's rows and the
    /// prompt included)
    pub max_length: u32,
    pub tokens: u32,
    pub prompt_tokens: u32,
    /// seconds to see the picture and read the prompt, then to write
    pub prompt_seconds: f64,
    pub seconds: f64,
}

/// One fit of a picture with vector paths (svgrender: LIVE's layer-wise optimisation through a differentiable
/// rasterizer). Zero / empty fields take the style's defaults.
#[derive(Clone, Debug)]
pub struct SvgFitRequest {
    pub picture: Picture,
    /// iconography (filled closed paths: LIVE), pixelart (a grid of squares), sketch (black open strokes), painting
    /// (coloured open strokes)
    pub style: String,
    /// paths in all (pixelart: squares a side)
    pub paths: u32,
    /// the paths each layer adds (their sum is the paths; empty: the style's schedule)
    pub schedule: Vec<u32>,
    /// optimiser steps a layer
    pub iters: u32,
    /// cubic segments a path
    pub segments: u32,
    /// the canvas's longer side in pixels (the picture is fitted at that size; the SVG keeps the picture's size)
    pub size: u32,
    /// the SVG's stroke width (sketch, painting), in canvas pixels
    pub stroke_width: f32,
    /// LIVE's unsigned-distance weighting of the loss
    pub udf: Option<bool>,
    pub xing_weight: Option<f32>,
    /// a rectangle of this colour under the paths (and what they are fitted over); None: white, not written
    pub background: Option<[f32; 3]>,
    /// a preview SVG in the progress every this many steps (0: at each layer's end only)
    pub preview_every: u32,
    pub seed: u64,
}

impl Default for SvgFitRequest {
    fn default() -> Self {
        SvgFitRequest { picture: Picture::new(1, 1, 3), style: String::new(), paths: 0, schedule: Vec::new(), iters: 0, segments: 0, size: 0, stroke_width: 0.0,
                        udf: None, xing_weight: None, background: None, preview_every: 0, seed: 0 }
    }
}

/// How a fit goes, reported each step
#[derive(Clone, Debug, Default)]
pub struct SvgProgress {
    /// steps done, of all the layers' steps
    pub at: u32,
    pub of: u32,
    pub layer: u32,
    pub layers: u32,
    /// paths drawn now
    pub paths: u32,
    /// the image loss (the weighted MSE) and the xing loss after this step
    pub loss: f32,
    pub xing: f32,
    /// the SVG as it stands (every preview_every steps and at each layer's end)
    pub svg: Option<String>,
    pub seconds: f64,
}

/// What a fit made
#[derive(Clone, Debug, Default)]
pub struct SvgFitOutput {
    /// a complete SVG document
    pub svg: String,
    pub paths: u32,
    pub steps: u32,
    pub layers: u32,
    /// the canvas it was fitted on
    pub width: u32,
    pub height: u32,
    /// the last step's loss, and the fit's MSE / PSNR against the target at the canvas's size (unweighted)
    pub loss: f32,
    pub mse: f32,
    pub psnr: f32,
    /// the final paths rendered (RGB8, the canvas's size)
    pub render: Option<Picture>,
    pub seconds: f64,
}

/// One variant an upscaler offers, for `info` and a page
#[derive(Clone, Debug)]
pub struct UpscaleVariant {
    pub id: &'static str,
    pub about: &'static str,
    pub scales: &'static [u32],
    /// the denoise levels it takes (empty: none)
    pub noise: &'static [i32],
}

/// The engine's own defaults, shown by `info` and used for the request's `None` fields
#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: Sampler,
    pub schedule: Schedule,
    pub shift: f32,
}

/// Progress, reported as the engine goes
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// which picture of the request (0-based)
    pub picture: u32,
    /// the denoising step done, of `of` (0 of n: the text is encoded)
    pub at: u32,
    pub of: u32,
    /// seconds since the request started
    pub seconds: f64,
}

/// A model's files by role ("transformer", "text-encoder", "vae", ...: the engine says which it needs)
pub type ModelFiles = BTreeMap<String, PathBuf>;

/// How an engine is loaded
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// LoRAs merged into the weights at load (a preset's)
    pub merge_loras: Vec<LoraUse>,
    /// settings by name (a registry entry's and its LoRAs' `env`): what the process environment would hold when the
    /// engine is served; an engine reads a setting here first, then from the environment
    pub settings: BTreeMap<String, String>,
}

impl LoadOptions {
    /// A setting: from `settings`, else the environment
    pub fn setting(&self, name: &str) -> Option<String> {
        self.settings.get(name).cloned().or_else(|| std::env::var(name).ok())
    }
}

/// The aspect ratios and pixel budgets an engine offers for choosing a size
#[derive(Clone, Debug)]
pub struct SizePresets {
    pub ratios: &'static [&'static str],
    pub pixels: &'static [u32],
}

/// The runtime one image architecture brings
pub trait ImageEngine: Send + Sync {
    /// its architecture (the registry entry's "arch")
    fn arch(&self) -> &'static str;
    fn defaults(&self) -> Defaults;
    /// whether it takes `ImageRequest::edit`
    fn edits(&self) -> bool {
        false
    }
    /// the samplers it runs (a request naming another is refused)
    fn samplers(&self) -> Vec<Sampler> {
        Sampler::ALL.to_vec()
    }
    /// the schedules it runs
    fn schedules(&self) -> Vec<Schedule> {
        Schedule::ALL.to_vec()
    }
    /// whether it takes guidance (cfg above 1, a negative prompt)
    fn guidance(&self) -> bool {
        true
    }
    /// the grid a picture's sides are multiples of (a page snaps its size fields to it)
    fn grid(&self) -> u32 {
        16
    }
    /// whether `ImageRequest::rgba` gives a picture with an alpha channel (a page offers the box only then)
    fn transparent(&self) -> bool {
        false
    }
    /// the sizes a page can compute for it: aspect ratios ("W:H") and pixel budgets (a size is a budget at a ratio,
    /// each side rounded to the grid; MOSS-Image's: its Gradio app's)
    fn size_presets(&self) -> Option<SizePresets> {
        None
    }
    /// whether it takes `ImageRequest::shift` (the schedule's shift; else the model's own is used)
    fn shift(&self) -> bool {
        true
    }
    /// the schedules `ImageRequest::shift` changes (all it runs, where it takes a shift at all; Qwen-Image's Rust engine
    /// runs the model's own schedule at the image size's shift and honours a request's on the others only)
    fn shift_schedules(&self) -> Vec<Schedule> {
        if self.shift() { self.schedules() } else { Vec::new() }
    }
    /// whether it takes a negative prompt (guidance against it; else against an empty or zero condition)
    fn negative(&self) -> bool {
        self.guidance()
    }
    /// whether `steps` changes anything (a few-step entry runs its own count)
    fn steps_free(&self) -> bool {
        true
    }
    /// whether it merges per-request LoRAs (the server reloads it with them)
    fn takes_loras(&self) -> bool {
        true
    }
    /// the shortest and longest side it draws (a request outside them is refused)
    fn sides(&self) -> (u32, u32) {
        (256, 4096)
    }
    /// the most pixels it draws in one picture, when its card's room sets a limit below its longest sides squared
    /// (MOSS-Image: 4 M, as 2048 x 2048; a 4096 x 1024 picture is the same); None: the sides alone
    fn max_pixels(&self) -> Option<u32> {
        None
    }
    /// the options it takes beyond the request's fields (its kind's `options`)
    fn options(&self) -> &'static [EngineOption] {
        &[]
    }
    /// the prompt as the model is given it (an answer's `revised_prompt`): the request's, unless the engine adds to it
    /// (P-H3-Image puts "Edit <Picture 1>. " before an edit's instruction)
    fn rendered_prompt(&self, req: &ImageRequest) -> String {
        req.prompt.clone()
    }
    /// the steps a request runs (its own, else the defaults; an engine whose options change it says so)
    fn steps_for(&self, req: &ImageRequest) -> u32 {
        req.steps.unwrap_or(self.defaults().steps)
    }
    /// what the request runs with beyond the steps, for the answer's run details (P-H3-Image: its sampler, eta and
    /// s_noise); a number's text is given as a number
    fn run_info(&self, _req: &ImageRequest) -> Vec<(&'static str, String)> {
        Vec::new()
    }
    /// seconds the load took
    fn load_seconds(&self) -> f64;
    /// make the request's pictures, reporting each step (an error from `progress` stops it there: a cancel)
    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>>;
    /// lines for `status`: its GPUs, memory, what is loaded where
    fn report(&self) -> Vec<String> {
        Vec::new()
    }
    /// whether it reads pictures (an OCR model: `ocr`) rather than makes them
    fn reads(&self) -> bool {
        false
    }
    /// the instructions it reads by (the first is its default), for a page to offer
    fn ocr_prompts(&self) -> Vec<OcrPrompt> {
        Vec::new()
    }
    /// what of an `OcrRequest` it takes beyond the pages, the prompt, max_tokens and temperature (the rest it ignores):
    /// "tiles", "figures", "columns", "guard" (ngram), "each_page"; "boxes" when it writes them (`<|det|>`)
    fn ocr_takes(&self) -> &'static [&'static str] {
        &[]
    }
    /// read the request's pages, each piece of text as it is written to `text`
    fn ocr(&self, _req: &OcrRequest, _text: &mut dyn FnMut(&str)) -> Result<OcrOutput> {
        Err(Error(format!("{} makes pictures; it does not read them", self.arch())))
    }
    /// the variants it upscales with (an upscaler: `upscale`); empty for every other engine
    fn upscale_variants(&self) -> Vec<UpscaleVariant> {
        Vec::new()
    }
    /// a picture made bigger, reporting each tile done (`Step::at` of `of`)
    fn upscale(&self, _req: &UpscaleRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<(Picture, UpscaleInfo)> {
        Err(Error(format!("{} does not upscale (an upscaler: real-esrgan, waifu2x)", self.arch())))
    }
    /// Whether `decompose` works: the engine takes a picture apart into RGBA layers (Qwen-Image-Layered)
    fn decomposes(&self) -> bool {
        false
    }
    /// A picture taken apart into layers; `progress` is told each step and may stop the run by returning an error
    fn decompose(&self, _req: &LayersRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<LayersOutput> {
        Err(Error(format!("{} does not decompose pictures into layers (qwen-image-layered does)", self.arch())))
    }
    /// whether it removes pictures' backgrounds (`remove_background`: BiRefNet, IS-Net, RMBG-3.0)
    fn removes_background(&self) -> bool {
        false
    }
    /// the picture's object kept, its background removed: (the picture as RGBA - its own RGB, straight alpha: the mask -
    /// and the mask alone, 8 bits a pixel), both the picture's size; `post_process`: rembg's post_process_mask (an
    /// opening, a blur, a threshold: a hard 0 / 255 mask)
    fn remove_background(&self, _pic: &Picture, _post_process: bool) -> Result<(Picture, Picture)> {
        Err(Error(format!("{} does not remove backgrounds (birefnet, isnet-general-use, rmbg-3.0 do)", self.arch())))
    }
    /// whether it estimates depth (`depth`: Depth Anything); video.control's depth control video is made with it
    fn estimates_depth(&self) -> bool {
        false
    }
    /// the picture's relative inverse depth (near = large; its scale is the model's own, not metres), one value a pixel
    /// at the picture's size, rows top to bottom
    fn depth(&self, _pic: &Picture) -> Result<Vec<f32>> {
        Err(Error(format!("{} does not estimate depth (depth-anything-v2 does)", self.arch())))
    }
    /// whether it upscales whole clips (`upscale_clip`: a video super-resolution model); video.upscale then gives it
    /// the clip rather than each frame to `upscale`
    fn upscales_clips(&self) -> bool {
        false
    }
    /// a clip made bigger: frames from `next` (None: the clip's end) until it ends, each made frame to `emit` in order,
    /// progress as frames done (`Step::at` of `of`, 0 when the count is not known); an error from `emit` or `progress`
    /// stops it (a cancel)
    fn upscale_clip(&self, _req: &ClipUpscaleRequest, _next: &mut dyn FnMut() -> Result<Option<Vec<u8>>>, _emit: &mut dyn FnMut(Picture) -> Result<()>,
                    _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<UpscaleInfo> {
        Err(Error(format!("{} does not upscale clips (a video super-resolution model: flashvsr)", self.arch())))
    }
    /// whether it inpaints whole clips (`inpaint_clip`: a video inpainting model)
    fn inpaints_clips(&self) -> bool {
        false
    }
    /// a clip with what its masks cover removed: frames and their masks from `next` (None: the clip's end) until it
    /// ends, each made frame to `emit` in order, progress as frames done (`Step::at` of `of`, 0 when the count is not
    /// known); an error from `emit` or `progress` stops it (a cancel)
    fn inpaint_clip(&self, _req: &ClipInpaintRequest, _next: &mut dyn FnMut() -> Result<Option<(Vec<u8>, Vec<u8>)>>, _emit: &mut dyn FnMut(Picture) -> Result<()>,
                    _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<InpaintInfo> {
        Err(Error(format!("{} does not inpaint clips (a video inpainting model: propainter)", self.arch())))
    }
    /// whether it fits pictures with vector paths (`svg_fit`: svgrender)
    fn fits_svg(&self) -> bool {
        false
    }
    /// the picture fitted with paths, reporting each step (an error from `progress` stops it: a cancel)
    fn svg_fit(&self, _req: &SvgFitRequest, _progress: &mut dyn FnMut(&SvgProgress) -> Result<()>) -> Result<SvgFitOutput> {
        Err(Error(format!("{} does not fit pictures with paths (svgrender does)", self.arch())))
    }
    /// whether it writes a picture as SVG (`vectorize`: StarVector)
    fn vectorizes(&self) -> bool {
        false
    }
    /// the picture as SVG, each piece of text as it is written to `text` (an error from `text` stops it: a cancel)
    fn vectorize(&self, _req: &VectorizeRequest, _text: &mut dyn FnMut(&str) -> Result<()>) -> Result<VectorizeOutput> {
        Err(Error(format!("{} does not vectorize pictures (starvector does)", self.arch())))
    }
}

/// image.describe with an image model's own text encoder (the "native" describer): the picture read by the encoder's
/// vision tower and its language model writing the prompt, under the same instruction as the chat describer
#[derive(Clone, Debug)]
pub struct DescribeRequest {
    /// the picture as the describer sees it (RGB, already at most the request's max_pixels)
    pub picture: Picture,
    /// the instruction (the system turn)
    pub system: String,
    /// the user's words after the picture
    pub user: String,
    pub max_tokens: usize,
    /// 0: greedy
    pub temperature: f32,
    pub seed: u64,
}

/// What the encoder wrote
#[derive(Clone, Debug, Default)]
pub struct DescribeOutput {
    pub text: String,
    /// the whole prompt's rows, the picture's included
    pub prompt_tokens: usize,
    pub generated: usize,
    /// the vision tower and the prompt's pass
    pub read_seconds: f64,
    pub generate_seconds: f64,
    /// "stop" (a stop token) or "length" (max_tokens)
    pub finish: String,
    /// the size the vision tower read (sides multiples of 32)
    pub seen: (u32, u32),
    /// the card's memory the describer held, in MiB (weights, cache, buffers: the most of its samples after each stage)
    pub held_mb: u64,
}

/// A text encoder that reads pictures and writes (an image model's, loaded in place of its pipeline)
pub trait Describer: Send + Sync {
    /// what it is, for the answer's `model` ("Qwen3-VL-8B-Instruct")
    fn encoder(&self) -> String;
    fn load_seconds(&self) -> f64;
    /// the prompt written; `progress(tokens so far)` after each token (an error stops it: a cancel)
    fn describe(&self, req: &DescribeRequest, progress: &mut dyn FnMut(usize) -> Result<()>) -> Result<DescribeOutput>;
}

/// How a describer loads: the image model's files, its GPU, a log
pub type DescribeLoadFn = fn(&ModelFiles, &[Arc<Gpu>], &mut dyn FnMut(String)) -> Result<Box<dyn Describer>>;

/// How an engine loads: its files, its GPUs, the options, a log
pub type LoadFn = fn(&ModelFiles, &[Arc<Gpu>], &LoadOptions, &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>>;

/// An engine's registry entry
pub struct ImageKind {
    /// the architectures it serves (a registry entry's "arch", or a GGUF's general.architecture)
    pub archs: &'static [&'static str],
    /// what it is
    pub name: &'static str,
    /// the file roles it needs
    pub roles: &'static [&'static str],
    pub load: LoadFn,
    /// the options it takes (`--opt-NAME`: nextcuda_core::options) - at load as the variables they name (in
    /// `LoadOptions::settings` too), per request in `ImageRequest::extra`
    pub options: &'static [EngineOption],
}

/// The entry of `kinds` serving `arch`
pub fn kind_for<'k>(kinds: &'k [ImageKind], arch: &str) -> std::result::Result<&'k ImageKind, String> {
    kinds.iter().find(|k| k.archs.contains(&arch)).ok_or_else(|| {
        let known: Vec<&str> = kinds.iter().flat_map(|k| k.archs.iter().copied()).collect();
        format!("image architecture {arch:?} has no engine here (known: {})", known.join(", "))
    })
}

/// An engine's refusal for want of card memory at run time (the weights fit; this size of work does not): the message
/// tagged `no_room[gpu=G,short_mb=N]: ...` so the front door answers 503 no_room (a retryable answer), stops idle
/// workers on that card for the N MiB it lacks, and tries once more - rather than a plain failure the caller gives up on.
pub fn no_room_error(gpu: usize, short_mb: u64, msg: &str) -> Error {
    Error(nextcuda_core::no_room_message(gpu, short_mb, msg))
}

/// An engine's failure as the front door should see it: a tagged no_room stays; a card out of memory deep inside an error
/// that wraps it (a context in front of the allocation's words) is hoisted to the front tag, and a bare driver
/// out-of-memory is tagged for card `gpu` (None: card unknown, 0) - so any engine's allocation failure is a retryable no_room
pub fn tag_device_oom(e: &str, gpu: Option<usize>) -> String {
    if untag_no_room(e).is_some() {
        return e.to_string();
    }
    if let Some(at) = e.find("no_room[gpu=") {
        if let Some((g, mb, _)) = untag_no_room(&e[at..]) {
            return nextcuda_core::no_room_message(g, mb, e);
        }
    }
    if nextcuda_core::is_oom_message(e) {
        let bytes = e.split("device allocation of ").nth(1).or_else(|| e.split("allocating ").nth(1))
            .and_then(|r| r.split_whitespace().next()).and_then(|n| n.parse::<u64>().ok()).unwrap_or(0);
        return nextcuda_core::no_room_message(gpu.unwrap_or(0), (bytes >> 20) + 1, e);
    }
    e.to_string()
}

/// The card, the MiB it lacks and the words of a [`no_room_error`] message (None: any other message)
pub fn untag_no_room(e: &str) -> Option<(usize, u64, String)> {
    let rest = e.strip_prefix("no_room[gpu=")?;
    let (gpu, rest) = rest.split_once(",short_mb=")?;
    let (short, words) = rest.split_once("]: ")?;
    Some((gpu.parse().ok()?, short.parse().ok()?, words.to_string()))
}

#[cfg(test)]
mod no_room_tests {
    use super::*;

    #[test]
    fn the_no_room_tag_round_trips_and_other_messages_are_not_one() {
        let e = no_room_error(1, 2048, "flashvsr: 1920 x 1080 needs 3.0 GiB more");
        assert_eq!(untag_no_room(&e.0), Some((1, 2048, "flashvsr: 1920 x 1080 needs 3.0 GiB more".to_string())));
        assert_eq!(untag_no_room("cancelled"), None);
        assert_eq!(untag_no_room("no_room[gpu=x,short_mb=1]: a"), None);
    }

    #[test]
    fn a_device_allocation_failure_becomes_a_no_room_wherever_it_is_wrapped() {
        let raw = "video.upscale failed: allocating 132120576 bytes on NVIDIA GeForce RTX 5070: device allocation of 132120576 bytes failed: out of memory";
        let t = tag_device_oom(raw, Some(0));
        assert_eq!(untag_no_room(&t).map(|(g, mb, _)| (g, mb)), Some((0, 127)));
        let inner = no_room_error(1, 127, "allocating 132120576 bytes: device allocation of 132120576 bytes failed: out of memory").0;
        let wrapped = format!("segment 3: {inner}");
        assert_eq!(untag_no_room(&tag_device_oom(&wrapped, None)).map(|(g, mb, _)| (g, mb)), Some((1, 127)));
        assert_eq!(tag_device_oom(&inner, None), inner);
        assert_eq!(tag_device_oom("sparse_ratio 9: 0.25 to 8", Some(0)), "sparse_ratio 9: 0.25 to 8");
    }
}
