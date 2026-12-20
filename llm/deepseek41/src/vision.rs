//! Pictures (opt-in, `NS_DS41_VISION`): AtomicChat's mmproj beside the model (`mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf`,
//! llama.cpp's clip: projector `deepseek41v`, a ViT of 32 blocks 1,024 wide, 16 heads, patches of 14, 3 x 3 patches a
//! row of the aligner, rows of 5,120) read as nextsycl's engine reads its own sidecar (llm/deepseek41/src/vision.rs
//! there): a picture's plan and patches as the reference's image_processor.py (and llama.cpp's mtmd) make them, its span
//! of ids in a prompt, the pictures handed in, the tower's weights in host memory while pictures come.
//!
//! A picture is a span of positions, `[start] ([image] x w, [newline]) x h [end]`, whose input rows are the projector's
//! (its three learned rows, and the ViT + aligner's rows in reading order) instead of token embeddings. The span's ids
//! are past the vocabulary (`nextcuda_llm::PICTURE_TOKEN` set): the picture's key (from its bytes, the server's) and the
//! position in its span. The same picture gives the same ids, so the prompt cache stays right; the rows are made when a
//! pass first reads the span (forward/vision.rs, on the card) and kept with the picture (8 pictures held). The span's
//! positions route by the layers' image bias (`blk.N.exp_probs_b_vl.bias`, the model's file) and take nothing from the
//! Engram.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nextcuda_core::Result;
use nextcuda_diffusion::picture::Picture;
use nextcuda_gguf::{GType, Gguf, Value};
use nextcuda_llm::{PICTURE_INDEX_BITS, PICTURE_TOKEN};

use crate::e;

/// the placeholder a chat template writes where a picture goes (`<｜deepseek_image｜>`, a single token)
pub const MARKER: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";

/// pictures kept (their patches, then their rows once made)
const KEEP: usize = 8;

pub fn is_image(id: u32) -> bool {
    id & PICTURE_TOKEN != 0
}
pub fn key_of(id: u32) -> u32 {
    id >> PICTURE_INDEX_BITS
}
pub fn pos_of(id: u32) -> usize {
    (id & ((1 << PICTURE_INDEX_BITS) - 1)) as usize
}

/// What a position of a span holds
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Slot {
    Start,
    End,
    Newline,
    /// the aligner's row this many into the picture's rows
    Row(usize),
}

/// The projector's settings (its metadata; image_processor.py's arguments, mtmd's for deepseek41v)
#[derive(Clone, Debug)]
pub struct Cfg {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub ff: usize,
    pub patch: usize,
    pub theta: f32,
    pub ratio: usize,
    pub max_tokens: usize,
    pub min_pixels: u64,
    pub eps: f32,
    /// the rows the aligner makes (the model's width)
    pub out: usize,
}

/// A picture's sizes: the ViT's patch grid, the LLM's grid after the aligner, the pixels it is padded to
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub vh: usize,
    pub vw: usize,
    pub lh: usize,
    pub lw: usize,
    pub bh: usize,
    pub bw: usize,
}

impl Plan {
    /// the span's positions: start, h rows of (w images, a newline), end
    pub fn span(&self) -> usize {
        self.lh * (self.lw + 1) + 2
    }
    pub fn slot(&self, i: usize) -> Slot {
        if i == 0 {
            return Slot::Start;
        }
        if i + 1 == self.span() {
            return Slot::End;
        }
        let (r, c) = ((i - 1) / (self.lw + 1), (i - 1) % (self.lw + 1));
        if c == self.lw { Slot::Newline } else { Slot::Row(r * self.lw + c) }
    }
}

/// image_processor.py's llm_grid
fn llm_grid(bh: usize, bw: usize, p: usize, r: usize) -> (usize, usize) {
    ((bh / p).div_ceil(r), (bw / p).div_ceil(r))
}

/// image_processor.py's solve_resize_ratio: the largest aspect-keeping size whose grid fits max tokens
fn solve_resize_ratio(height: f64, width: f64, p: usize, r: usize, max: usize) -> (usize, usize) {
    let ratio = height / width;
    let max_w = ((max as f64 - 2.0) / ratio + 0.25).sqrt() - 0.5;
    let max_h = max_w * ratio;
    let cell = p * r;
    if max_w < 1.0 {
        return ((max - 2) / 2 * cell, cell);
    }
    if max_h < 1.0 {
        return (cell, (max - 3) * cell);
    }
    let beta = (max_w.floor() * cell as f64 / width).min(max_h.floor() * cell as f64 / height);
    (((height * beta / p as f64).floor() as usize) * p, ((width * beta / p as f64).floor() as usize) * p)
}

/// image_processor.py's plan_image_grid (mtmd's plan_grid for deepseek41v; no wide-picture ratio)
pub fn plan(width: u32, height: u32, c: &Cfg) -> Plan {
    let p = c.patch;
    let (mut w, mut h) = (width as f64, height as f64);
    let area = width as u64 * height as u64;
    if area > 0 && area < c.min_pixels {
        let k = (c.min_pixels as f64 / area as f64).sqrt();
        w = (w * k).trunc();
        h = (h * k).trunc();
    }
    let (mut bw, mut bh) = (((w / p as f64).ceil() as usize) * p, ((h / p as f64).ceil() as usize) * p);
    let (mut lh, mut lw) = llm_grid(bh, bw, p, c.ratio);
    if lh * (lw + 1) + 2 > c.max_tokens {
        (bh, bw) = solve_resize_ratio(h, w, p, c.ratio, c.max_tokens);
        (lh, lw) = llm_grid(bh, bw, p, c.ratio);
    }
    Plan { vh: bh / p, vw: bw / p, lh, lw, bh, bw }
}

/// float32 rounded to bfloat16 (nearest, ties to even) and back: the reference's pixels are bf16
fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000)
}

/// ImageOps.pad(picture, (bw, bh), color 127): resized (bicubic, as PIL and mtmd) to fit, centred on gray
fn pad(pic: &Picture, bw: usize, bh: usize) -> Picture {
    let (w, h) = (pic.width as usize, pic.height as usize);
    let (im, dest) = (w as f64 / h as f64, bw as f64 / bh as f64);
    if im == dest {
        return if (w, h) == (bw, bh) { pic.clone() } else { pic.resize_bicubic(bw as u32, bh as u32) };
    }
    let mut out = Picture { width: bw as u32, height: bh as u32, channels: 3, data: vec![127; bw * bh * 3] };
    let (rw, rh, x0, y0) = if im > dest {
        let nh = (h as f64 / w as f64 * bw as f64).round_ties_even() as usize;
        (bw, nh, 0, ((bh as f64 - nh as f64) * 0.5).round_ties_even() as usize)
    } else {
        let nw = (w as f64 / h as f64 * bh as f64).round_ties_even() as usize;
        (nw, bh, ((bw as f64 - nw as f64) * 0.5).round_ties_even() as usize, 0)
    };
    let r = if (rw, rh) == (w, h) { pic.clone() } else { pic.resize_bicubic(rw as u32, rh as u32) };
    for y in 0..rh.min(bh.saturating_sub(y0)) {
        let (d, s) = (((y0 + y) * bw + x0) * 3, y * rw * 3);
        let n = rw.min(bw - x0) * 3;
        out.data[d..d + n].copy_from_slice(&r.data[s..s + n]);
    }
    out
}

/// A picture's ViT input: [vh * vw][3 * p * p] (a patch's channels, then its rows, then its columns), the pixels
/// (x / 255 - 0.5) / 0.5 rounded to bf16 as the reference's
pub fn patches(pic: &Picture, pl: &Plan, p: usize) -> Vec<f32> {
    let img = pad(pic, pl.bw, pl.bh);
    let px = |y: usize, x: usize, c: usize| bf16_round((img.data[(y * pl.bw + x) * 3 + c] as f32 / 255.0 - 0.5) / 0.5);
    let mut out = Vec::with_capacity(pl.vh * pl.vw * 3 * p * p);
    for i in 0..pl.vh {
        for j in 0..pl.vw {
            for c in 0..3 {
                for y in 0..p {
                    for x in 0..p {
                        out.push(px(i * p + y, j * p + x, c));
                    }
                }
            }
        }
    }
    out
}

/// A picture handed in: its plan, its patches until its rows are made, then its rows ([lh * lw][out])
pub struct Img {
    pub plan: Plan,
    pub patches: Mutex<Option<Arc<Vec<f32>>>>,
    pub rows: Mutex<Option<Arc<Vec<f32>>>>,
}

/// A tensor's bytes as the card takes them: BF16 matrices as they are (made float32 there), F32 as they are
pub struct W {
    pub bytes: Vec<u8>,
    pub bf16: bool,
    pub n: usize,
}

/// The tower's weights in host memory: the patch product, the blocks', the last norm, the aligner's
pub struct Weights {
    pub patch_w: W,
    pub patch_b: W,
    /// each block's ln1, qkv, qkv bias, out, out bias, ln2, gate, up, down
    pub blocks: Vec<[W; 9]>,
    pub post_ln: W,
    pub mm1_w: W,
    pub mm1_b: W,
    pub mm2_w: W,
    pub mm2_b: W,
    pub bytes: u64,
}

/// The images held by key, and their keys oldest first
type Held = (HashMap<u32, Arc<Img>>, Vec<u32>);

/// The projector: its file, settings, learned rows and the routers' image biases, the pictures handed in, the
/// weights while pictures come
pub struct Vision {
    pub path: PathBuf,
    file: Gguf,
    pub cfg: Cfg,
    pub start: Vec<f32>,
    pub end: Vec<f32>,
    pub newline: Vec<f32>,
    /// the routers' biases for image positions, by layer (the model's file)
    pub bias_vl: Vec<Option<Vec<f32>>>,
    images: Mutex<Held>,
    weights: Arc<Mutex<Option<(Arc<Weights>, Instant)>>>,
    idle: Duration,
}

/// NS_DS41_VISION: the projector's file (unset, empty or 0: none; the model card names it)
pub fn path_of(model: &Path) -> Option<PathBuf> {
    match std::env::var("NS_DS41_VISION") {
        Ok(v) if !v.is_empty() && v != "0" => {
            let p = PathBuf::from(&v);
            // a bare name: beside the model
            Some(if p.is_absolute() || p.exists() { p } else { model.parent().map_or(p.clone(), |d| d.join(&v)) })
        }
        _ => None,
    }
}

/// A tensor's values as float32 (F32, F16 or BF16)
pub fn floats(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name} is missing")))?;
    let raw = f.read(t).map_err(|x| e(x.0))?;
    Ok(match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        ty => return Err(e(format!("{name}: {} (the projector's tensors are F32 or BF16 here)", ty.name()))),
    })
}

fn read_w(f: &Gguf, name: &str, n: usize) -> Result<W> {
    let t = f.tensor(name).ok_or_else(|| e(format!("the projector has no {name}")))?;
    if t.elements() as usize != n {
        return Err(e(format!("{name}: {} values, {n} expected", t.elements())));
    }
    let bf16 = match t.ty {
        GType::BF16 => true,
        GType::F32 => false,
        ty => return Err(e(format!("{name}: {} (F32 or BF16 here)", ty.name()))),
    };
    Ok(W { bytes: f.read(t).map_err(|x| e(x.0))?, bf16, n })
}

impl Vision {
    /// The projector at `path` for the model `f` (n_layer layers, rows of n_embd)
    pub fn open(path: &Path, f: &Gguf, n_layer: usize, n_embd: usize) -> Result<Vision> {
        let file = Gguf::open(path).map_err(|x| e(format!("the vision projector {}: {}", path.display(), x.0)))?;
        let s = |k: &str| file.meta(k).and_then(Value::as_str).map(str::to_string);
        if s("clip.projector_type").as_deref() != Some("deepseek41v") {
            return Err(e(format!("{}: not a deepseek41v projector (clip.projector_type {:?})", path.display(), s("clip.projector_type"))));
        }
        let u = |k: &str| file.meta(k).and_then(Value::as_u64).ok_or_else(|| e(format!("the projector: {k} is missing")));
        let cfg = Cfg {
            layers: u("clip.vision.block_count")? as usize,
            dim: u("clip.vision.embedding_length")? as usize,
            heads: u("clip.vision.attention.head_count")? as usize,
            ff: u("clip.vision.feed_forward_length")? as usize,
            patch: u("clip.vision.patch_size")? as usize,
            // mtmd's for deepseek41v (not in the file): theta 10,000, at most 1,024 positions a picture
            theta: 10000.0,
            ratio: u("clip.vision.projector.scale_factor")? as usize,
            max_tokens: 1024,
            min_pixels: u("clip.vision.image_min_pixels")?,
            eps: file.meta("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            out: u("clip.vision.projection_dim")? as usize,
        };
        if cfg.dim / cfg.heads != 64 || cfg.out != n_embd || cfg.max_tokens > 1 << PICTURE_INDEX_BITS {
            return Err(e(format!("the projector: heads of {} (64 here), rows of {} (the model's {n_embd}), spans of {} positions (at most {})",
                                 cfg.dim / cfg.heads, cfg.out, cfg.max_tokens, 1 << PICTURE_INDEX_BITS)));
        }
        let row = |n: &str| -> Result<Vec<f32>> {
            let v = floats(&file, n)?;
            if v.len() != n_embd {
                return Err(e(format!("{n}: {} values, the model's rows {n_embd}", v.len())));
            }
            Ok(v)
        };
        let (start, end, newline) = (row("v.token_embd.img_start")?, row("v.token_embd.img_end")?, row("v.image_newline")?);
        let mut bias_vl = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let name = format!("blk.{l}.exp_probs_b_vl.bias");
            bias_vl.push(if f.tensor(&name).is_some() { Some(floats(f, &name)?) } else { None });
        }
        let idle = Duration::from_secs(std::env::var("NS_DS41_VISION_IDLE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(300));
        let weights: Arc<Mutex<Option<(Arc<Weights>, Instant)>>> = Arc::new(Mutex::new(None));
        if !idle.is_zero() {
            // the weights dropped after `idle` without a picture
            let watch = Arc::downgrade(&weights);
            let _ = std::thread::Builder::new().name("ds41-vision-idle".into()).spawn(move || loop {
                std::thread::sleep(Duration::from_secs(5));
                let Some(h) = watch.upgrade() else { return };
                let mut h = h.lock().unwrap();
                if h.as_ref().is_some_and(|(_, at)| at.elapsed() >= idle) {
                    *h = None;
                }
            });
        }
        Ok(Vision { path: path.to_path_buf(), file, cfg, start, end, newline, bias_vl, images: Mutex::new((HashMap::new(), Vec::new())), weights, idle })
    }

    /// The layers with an image bias
    pub fn biased_layers(&self) -> usize {
        self.bias_vl.iter().filter(|b| b.is_some()).count()
    }

    /// The tower's weights, read from the file when they are not held (and held for the next pictures)
    pub fn weights(&self) -> Result<(Arc<Weights>, f64)> {
        let mut h = self.weights.lock().unwrap();
        if let Some((w, at)) = h.as_mut() {
            *at = Instant::now();
            return Ok((w.clone(), 0.0));
        }
        let t0 = Instant::now();
        let (c, f) = (&self.cfg, &self.file);
        let (d, ff, pp, k) = (c.dim, c.ff, 3 * c.patch * c.patch, c.dim * c.ratio * c.ratio);
        let mut blocks = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let n = |s: &str| format!("v.blk.{l}.{s}");
            blocks.push([read_w(f, &n("ln1.weight"), d)?, read_w(f, &n("attn_qkv.weight"), 3 * d * d)?, read_w(f, &n("attn_qkv.bias"), 3 * d)?,
                         read_w(f, &n("attn_out.weight"), d * d)?, read_w(f, &n("attn_out.bias"), d)?, read_w(f, &n("ln2.weight"), d)?,
                         read_w(f, &n("ffn_gate.weight"), ff * d)?, read_w(f, &n("ffn_up.weight"), ff * d)?, read_w(f, &n("ffn_down.weight"), d * ff)?]);
        }
        let mut w = Weights {
            patch_w: read_w(f, "v.patch_embd.weight", d * pp)?,
            patch_b: read_w(f, "v.patch_embd.bias", d)?,
            blocks,
            post_ln: read_w(f, "v.post_ln.weight", d)?,
            mm1_w: read_w(f, "mm.1.weight", c.out * k)?,
            mm1_b: read_w(f, "mm.1.bias", c.out)?,
            mm2_w: read_w(f, "mm.2.weight", c.out * c.out)?,
            mm2_b: read_w(f, "mm.2.bias", c.out)?,
            bytes: 0,
        };
        w.bytes = [&w.patch_w, &w.patch_b, &w.post_ln, &w.mm1_w, &w.mm1_b, &w.mm2_w, &w.mm2_b].iter().map(|x| x.bytes.len() as u64).sum::<u64>()
            + w.blocks.iter().flatten().map(|x| x.bytes.len() as u64).sum::<u64>();
        let w = Arc::new(w);
        if !self.idle.is_zero() {
            *h = Some((w.clone(), Instant::now()));
        }
        Ok((w, t0.elapsed().as_secs_f64()))
    }

    /// A picture (RGB8 rows, w x h) under `key` (the server's, from its bytes): its plan and patches, held for the
    /// passes that read its span; the span's length
    pub fn add(&self, key: u32, rgb: &[u8], w: usize, h: usize) -> Result<usize> {
        if w == 0 || h == 0 || rgb.len() != w * h * 3 {
            return Err(e(format!("a picture of {w} x {h} with {} bytes", rgb.len())));
        }
        let key = key_of(key);
        let mut g = self.images.lock().unwrap();
        let span = match g.0.get(&key) {
            Some(im) => im.plan.span(),
            None => {
                let pic = Picture { width: w as u32, height: h as u32, channels: 3, data: rgb.to_vec() };
                let pl = plan(w as u32, h as u32, &self.cfg);
                let px = patches(&pic, &pl, self.cfg.patch);
                g.0.insert(key, Arc::new(Img { plan: pl, patches: Mutex::new(Some(Arc::new(px))), rows: Mutex::new(None) }));
                pl.span()
            }
        };
        g.1.retain(|k| *k != key);
        g.1.push(key);
        while g.1.len() > KEEP {
            let old = g.1.remove(0);
            g.0.remove(&old);
        }
        Ok(span)
    }

    /// The picture an id of a span names
    pub fn image(&self, id: u32) -> Result<Arc<Img>> {
        self.images.lock().unwrap().0.get(&key_of(id)).cloned()
            .ok_or_else(|| e("an image span whose picture is no longer held (more than 8 pictures since): send it again"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Cfg {
        Cfg { layers: 32, dim: 1024, heads: 16, ff: 2816, patch: 14, theta: 10000.0, ratio: 3, max_tokens: 1024, min_pixels: 544 * 544, eps: 1e-6, out: 5120 }
    }

    #[test]
    fn plans_as_the_processor() {
        // small: scaled up to the minimum pixels, 544 x 544 -> 39 x 39 patches, 13 x 13 rows
        let p = plan(100, 100, &cfg());
        assert_eq!((p.vh, p.vw, p.lh, p.lw), (39, 39, 13, 13));
        assert_eq!(p.span(), 13 * 14 + 2);
        // large: shrunk to fit 1024 positions
        let p = plan(4000, 3000, &cfg());
        assert!(p.span() <= 1024, "{p:?}");
        assert_eq!((p.lh, p.lw), (p.vh.div_ceil(3), p.vw.div_ceil(3)));
        // the slots in reading order
        let p = Plan { vh: 6, vw: 6, lh: 2, lw: 2, bh: 84, bw: 84 };
        let s: Vec<Slot> = (0..p.span()).map(|i| p.slot(i)).collect();
        assert_eq!(s, vec![Slot::Start, Slot::Row(0), Slot::Row(1), Slot::Newline, Slot::Row(2), Slot::Row(3), Slot::Newline, Slot::End]);
    }

    #[test]
    fn ids_carry_key_and_place() {
        let key = PICTURE_TOKEN | (0x1ABCD << PICTURE_INDEX_BITS);
        let id = key | 517;
        assert!(is_image(id) && !is_image(129264));
        assert_eq!((key_of(id), pos_of(id)), (key_of(key), 517));
        assert_eq!(bf16_round(1.0), 1.0);
        assert_eq!(bf16_round(f32::from_bits(0x3F80_8000)), 1.0, "a tie to even");
    }

    #[test]
    fn a_picture_is_padded_on_gray_and_patched_channel_first() {
        // 28 x 14 red: padded to 28 x 28, the red band in the middle rows, gray above and below
        let pic = Picture { width: 28, height: 14, channels: 3, data: [255u8, 0, 0].repeat(28 * 14) };
        let pl = Plan { vh: 2, vw: 2, lh: 1, lw: 1, bh: 28, bw: 28 };
        let px = patches(&pic, &pl, 14);
        assert_eq!(px.len(), 4 * 3 * 196);
        let gray = bf16_round((127.0 / 255.0 - 0.5) / 0.5);
        // patch 0: rows 0..14 of the picture, of which 0..7 are gray; channel 0 (red) of its row 0, then of its row 13
        assert_eq!((px[0], px[13 * 14]), (gray, 1.0));
        // channel 1 (green) of the same rows
        assert_eq!((px[196], px[196 + 13 * 14]), (gray, -1.0));
    }
}
