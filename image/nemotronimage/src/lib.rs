//! Nemotron-Labs-Image-30B-A3B (NVIDIA, NVIDIA One-Way Noncommercial License): text to image by autoregression, after
//! the release's infer.py. Nemotron 3 Nano's hybrid 30B-A3B (Mamba-2, 128-expert MoE with 6 a token, attention; its
//! vocabulary grown to 327,680 rows: 196,560 picture codes and three framing tokens) reads
//!
//! ```text
//!   <|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nGenerate a {W}x{H} image.\n\n{prompt}<|im_end|>\n
//!   <|im_start|>assistant\n<think></think><|img_start|>height={H} width={W}<|vis_row|>
//! ```
//!
//! and writes the picture's grid of 16 x 16 patches row by row, a `<|vis_row|>` before each row and `<|img_end|>` after
//! the last, drawn at temperature 0.9 over every token (top-p 1, no top-k). Here the draws are held to that frame: inside
//! a row only picture codes, the row markers and the end put in where they fall (the release prefills the size and
//! rejects a grid of the wrong shape; this makes it right by construction). The L24SQ decoder (`decoder`) makes the
//! pixels.
//!
//! The language model is the nemotronh engine's (a GGUF of the release's weights: experts that do not fit the card
//! through its cache of pinned host memory), on the first card; the decoder on the second when there is one.

mod decoder;
mod ffi;

pub use decoder::{normalize, rope_tables, unpatchify, Decoder, PATCH};

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_gguf::safetensors::SafeTensors;
use nextcuda_image::{At, Defaults, EngineOption, Error, Gpu, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule,
                     Step};
use nextcuda_llm_nemotronh::{NemotronH, Options};
use nextcuda_tok::Tokenizer;

pub const ARCH: &str = "nemotron-labs-image";
const NAME: &str = "Nemotron-Labs-Image";
/// the roles: the language model's GGUF, the L24SQ tokenizer's safetensors (the decoder)
const ROLES: &[&str] = &["lm", "decoder"];

/// the framing and picture tokens (unitron_extension_manifest.json's ranges)
pub const IMG_START: u32 = 131072;
pub const IMG_END: u32 = 131073;
pub const VIS_ROW: u32 = 131074;
pub const VIS_START: u32 = 131075;
pub const VIS_END: u32 = 327635;
/// the release's settings (README: recommended generation settings)
const TEMPERATURE: f32 = 0.9;
const NATIVE: u32 = 1024;
/// the decoder's heads (config.json: heads 16)
const HEADS: usize = 16;
/// the largest grid it is asked for: the release's 4,352-token budget less the row markers (1024 x 1024: 4,096 codes)
const MAX_CODES: usize = 4352 - 96;

pub const SYSTEM: &str = "Generate an image matching the requested resolution by detailing the color, quantity, text, shape, size, texture, spatial \
                          relationships of the objects and background.";

const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "temperature", env: "NS_NLI_TEMPERATURE", value: "T", help: "the picture codes' sampling temperature (default 0.9, the release's)", at: At::Request },
    EngineOption { name: "top-p", env: "NS_NLI_TOP_P", value: "P", help: "nucleus sampling over the picture codes (default 1: all, the release's)", at: At::Request },
    EngineOption { name: "preview-every", env: "NS_NLI_PREVIEW_EVERY", value: "ROWS", help: "the picture so far decoded every ROWS rows for the page (default 8; 0: none)", at: At::Request },
];

/// The rows drawn so far as a half-size PNG (the page's preview): the decoder works at any grid, so the top rows decode
/// as a picture of their own (a little different at its lower edge from what the whole grid gives)
fn preview_png(dec: &Decoder, codes: &[u32], rows: usize, gw: usize) -> Result<Vec<u8>> {
    let rgb = dec.decode(&codes[..rows * gw], rows, gw)?;
    let (w, h) = (gw * PATCH, rows * PATCH);
    let (hw, hh) = (w / 2, h / 2);
    let mut half = vec![0u8; hw * hh * 3];
    for y in 0..hh {
        for x in 0..hw {
            for c in 0..3 {
                let at = |yy: usize, xx: usize| rgb[((2 * y + yy) * w + 2 * x + xx) * 3 + c] as u32;
                half[(y * hw + x) * 3 + c] = ((at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1) + 2) / 4) as u8;
            }
        }
    }
    let pic = nextcuda_diffusion::picture::Picture { width: hw as u32, height: hh as u32, channels: 3, data: half };
    pic.png_bytes(&[]).map_err(Error)
}

pub fn kind() -> ImageKind {
    ImageKind {
        archs: &[ARCH],
        name: "Nemotron-Labs-Image (NVIDIA: Nemotron 3 Nano 30B-A3B writes a picture's 16 x 16 patches as codes row by row, the L24SQ ViT decoder makes the pixels; Rust + CUDA)",
        roles: ROLES,
        load,
        options: OPTIONS,
    }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    Ok(Box::new(NemotronImage::load(files, gpus, log)?))
}

fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// The prompt as the release's chat template renders it (a system and a user message, thinking off, the generation
/// prompt) and the picture's prefilled header
pub fn template(prompt: &str, w: u32, h: u32) -> String {
    format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nGenerate a {w}x{h} image.\n\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>")
}

/// xorshift64* from a seed (splitmix64'd so near seeds differ)
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Rng((z ^ (z >> 31)) | 1)
    }
    fn f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A picture code drawn from the logits' code range at `temp` with nucleus `top_p` (1: all): the code's index
pub fn draw(logits: &[f32], temp: f32, top_p: f32, u: f64) -> u32 {
    let codes = &logits[VIS_START as usize..VIS_END as usize];
    if temp <= 1e-4 {
        return codes.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0 as u32;
    }
    let mx = codes.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<(u32, f64)> = codes.iter().enumerate().map(|(i, v)| (i as u32, (((v - mx) / temp) as f64).exp())).collect();
    if top_p < 1.0 {
        p.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = p.iter().map(|x| x.1).sum();
        let mut acc = 0.0;
        let mut keep = p.len();
        for (k, x) in p.iter().enumerate() {
            acc += x.1;
            if acc >= top_p as f64 * total {
                keep = k + 1;
                break;
            }
        }
        p.truncate(keep);
    }
    let sum: f64 = p.iter().map(|x| x.1).sum();
    let mut r = u * sum;
    for (i, pi) in &p {
        if r < *pi {
            return *i;
        }
        r -= pi;
    }
    p.last().map_or(0, |x| x.0)
}

pub struct NemotronImage {
    lm: NemotronH,
    tok: Tokenizer,
    dec: Decoder,
    lm_gpu: String,
    dec_gpu: String,
    load_s: f64,
    busy: Mutex<()>,
}

impl NemotronImage {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<NemotronImage> {
        let t0 = Instant::now();
        nextcuda_core::use_kind("image");
        let g0 = gpus.first().ok_or_else(|| Error("no GPU".into()))?.clone();
        let g1 = gpus.get(1).cloned().unwrap_or_else(|| g0.clone());
        // the decoder first (it is small and on its own card when there are two): the language model takes the rest
        let st = SafeTensors::open(role(files, "decoder")?).map_err(|e| Error(e.0))?;
        let dec = Decoder::load(&st, &g1, HEADS)?;
        if dec.codes != (VIS_END - VIS_START) as usize {
            return Err(Error(format!("{ARCH}: a codebook of {} for {} picture tokens", dec.codes, VIS_END - VIS_START)));
        }
        log(format!("nemotron-labs-image: the L24SQ decoder ({:.0} MB, {} codes) on {}", dec.bytes as f64 / 1e6, dec.codes, g1.name));
        let mut o = Options { gpu: g0.index, ctx: 6144, ..Options::default() };
        if g1.index == g0.index {
            o.reserve_mib += (dec.bytes >> 20) + 1536;
        }
        let lm_path = role(files, "lm")?;
        let lm = NemotronH::load(lm_path, &o, log)?;
        let profile = lm_path.with_file_name("expert-profile.txt");
        lm.preload(Some(&profile), log)?;
        let tok = lm.tokenizer().map_err(Error)?;
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("nemotron-labs-image: loaded in {load_s:.1} s (the language model on {}, the decoder on {})", g0.name, g1.name));
        Ok(NemotronImage { lm, tok, dec, lm_gpu: g0.name.clone(), dec_gpu: g1.name.clone(), load_s, busy: Mutex::new(()) })
    }

    /// The picture's codes, row by row: `gh` rows of `gw` codes
    #[allow(clippy::too_many_arguments)]
    fn codes(&self, prompt: &str, w: u32, h: u32, temp: f32, top_p: f32, seed: u64, preview_every: usize, at0: usize,
             progress: &mut dyn FnMut(usize) -> Result<()>) -> Result<Vec<u32>> {
        let (gh, gw) = ((h / PATCH as u32) as usize, (w / PATCH as u32) as usize);
        let mut ids = self.tok.encode(&template(prompt, w, h));
        ids.push(IMG_START);
        ids.extend(self.tok.encode_ordinary(&format!("height={h} width={w}")));
        ids.push(VIS_ROW);
        let mut s = self.lm.session(ids.len() + gh * (gw + 1) + 8)?;
        let (_, rows) = self.lm.feed(&mut s, &ids, 1, &|_| false)?;
        let mut logits = rows.into_iter().last().ok_or_else(|| Error("the prompt gave no logits".into()))?;
        let mut rng = Rng::new(seed);
        let mut out = Vec::with_capacity(gh * gw);
        for r in 0..gh {
            for c in 0..gw {
                let code = draw(&logits, temp, top_p, rng.f64());
                out.push(code);
                // the next token's logits: after the row's last code comes the row marker, whose logits start the next
                // row (the last row's end is not fed: nothing follows it)
                let last_of_picture = r + 1 == gh && c + 1 == gw;
                if !last_of_picture {
                    logits = self.lm.forward(&mut s, &[VIS_START + code], 1)?.pop().ok_or_else(|| Error("no logits".into()))?;
                    if c + 1 == gw {
                        logits = self.lm.forward(&mut s, &[VIS_ROW], 1)?.pop().ok_or_else(|| Error("no logits".into()))?;
                    }
                }
            }
            // the picture so far for the page, every few rows (not the last: the whole picture follows at once)
            if preview_every > 0 && (r + 1) % preview_every == 0 && r + 1 < gh {
                match preview_png(&self.dec, &out, r + 1, gw) {
                    Ok(png) => nextcuda_image::preview::set((at0 + r + 1) as u32, png),
                    Err(e) => eprintln!("{ARCH}: the preview after row {}: {}", r + 1, e.0),
                }
            }
            progress(r + 1)?;
        }
        Ok(out)
    }
}

impl ImageEngine for NemotronImage {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        let s = NATIVE / PATCH as u32;
        Defaults { width: NATIVE, height: NATIVE, steps: s * s, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 1.0 }
    }
    fn samplers(&self) -> Vec<Sampler> {
        Vec::new()
    }
    fn schedules(&self) -> Vec<Schedule> {
        Vec::new()
    }
    fn guidance(&self) -> bool {
        false
    }
    fn negative(&self) -> bool {
        false
    }
    /// the steps are the picture's codes, set by its size
    fn steps_free(&self) -> bool {
        false
    }
    fn takes_loras(&self) -> bool {
        false
    }
    fn grid(&self) -> u32 {
        PATCH as u32
    }
    fn sides(&self) -> (u32, u32) {
        (256, 1536)
    }
    fn max_pixels(&self) -> Option<u32> {
        Some((MAX_CODES * PATCH * PATCH) as u32)
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn steps_for(&self, req: &ImageRequest) -> u32 {
        (req.width.unwrap_or(NATIVE) / PATCH as u32) * (req.height.unwrap_or(NATIVE) / PATCH as u32)
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }

    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        let _one = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        let t0 = Instant::now();
        if req.edit.is_some() {
            return Err(Error(format!("{NAME} makes pictures from text only (the release's image model has no picture input)")));
        }
        if req.negative.as_deref().is_some_and(|n| !n.trim().is_empty()) {
            return Err(Error(format!("{NAME} takes no negative prompt (it draws without guidance)")));
        }
        if !req.loras.is_empty() {
            return Err(Error(format!("{NAME} takes no LoRAs")));
        }
        if req.rgba {
            return Err(Error(format!("{NAME} makes opaque pictures (RGB): no rgba")));
        }
        let (w, h) = (req.width.unwrap_or(NATIVE), req.height.unwrap_or(NATIVE));
        let p = PATCH as u32;
        if w % p != 0 || h % p != 0 || !(256..=1536).contains(&w) || !(256..=1536).contains(&h) {
            return Err(Error(format!("{w}x{h}: sides multiples of {p} from 256 to 1536 (the release recommends 1024x1024, 1184x880, 1248x832, 880x1184)")));
        }
        let (gh, gw) = ((h / p) as usize, (w / p) as usize);
        if gh * gw > MAX_CODES {
            return Err(Error(format!("{w}x{h}: {} patches; at most {MAX_CODES} (the release's budget: 1024x1024 is 4,096)", gh * gw)));
        }
        let num = |k: &str, env: &str, d: f32| -> Result<f32> {
            match req.extra.get(k) {
                Some(v) => v.parse().map_err(|_| Error(format!("{k} {v:?}: a number"))),
                None => Ok(std::env::var(env).ok().and_then(|v| v.parse().ok()).unwrap_or(d)),
            }
        };
        let temp = num("temperature", "NS_NLI_TEMPERATURE", TEMPERATURE)?;
        let top_p = num("top-p", "NS_NLI_TOP_P", 1.0)?;
        let preview_every = num("preview-every", "NS_NLI_PREVIEW_EVERY", 8.0)?.max(0.0) as usize;
        if !(0.0..=2.0).contains(&temp) || !(0.0..=1.0).contains(&top_p) || top_p <= 0.0 {
            return Err(Error(format!("temperature {temp} (0 to 2), top-p {top_p} (above 0, at most 1)")));
        }
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(Error("prompt: what to draw".into()));
        }
        let n = req.n.clamp(1, 4) as usize;
        let of = (n * gh) as u32;
        let mut out = Vec::new();
        let tag = |e: Error| Error(nextcuda_image::tag_device_oom(&e.0, None));
        for i in 0..n {
            progress(Step { picture: i as u32, at: (i * gh) as u32, of, seconds: t0.elapsed().as_secs_f64() })?;
            let codes = self.codes(prompt, w, h, temp, top_p, req.seed.wrapping_add(i as u64), preview_every, i * gh, &mut |row| {
                progress(Step { picture: i as u32, at: (i * gh + row) as u32, of, seconds: t0.elapsed().as_secs_f64() })
            }).map_err(tag)?;
            let tc = t0.elapsed().as_secs_f64();
            let rgb = self.dec.decode(&codes, gh, gw).map_err(tag)?;
            eprintln!("{ARCH}: picture {}/{n} {w}x{h}: {} codes in {tc:.1} s ({:.1} a second), decoded in {:.2} s", i + 1, gh * gw, (gh * gw) as f64 / tc.max(1e-9),
                      t0.elapsed().as_secs_f64() - tc);
            out.push(Picture { width: w, height: h, channels: 3, data: rgb });
        }
        Ok(out)
    }

    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} in Rust and CUDA: the 30B-A3B language model (nemotronh engine) on {}, the L24SQ decoder in float32 on {}", self.lm_gpu, self.dec_gpu)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_is_the_releases_chat_template() {
        let t = template("a red fox", 1024, 1024);
        assert!(t.starts_with("<|im_start|>system\nGenerate an image matching the requested resolution"));
        assert!(t.ends_with("<|im_start|>user\nGenerate a 1024x1024 image.\n\na red fox<|im_end|>\n<|im_start|>assistant\n<think></think>"));
        assert_eq!(VIS_END - VIS_START, 196_560);
    }

    #[test]
    fn a_draw_takes_only_picture_codes() {
        let mut l = vec![0f32; VIS_END as usize + 45];
        // a text token far above every code: never drawn
        l[5] = 1000.0;
        l[VIS_START as usize + 7] = 50.0;
        assert_eq!(draw(&l, 0.9, 1.0, 0.5), 7, "the one code that stands out");
        assert_eq!(draw(&l, 0.0, 1.0, 0.9), 7, "greedy");
        // nucleus: with p 0.5 only the top code is left
        l[VIS_START as usize + 7] = 1.0;
        l[VIS_START as usize + 9] = 1.0;
        let d = draw(&l, 1.0, 1e-6, 0.99);
        assert!(d == 7 || d == 9);
    }
}
