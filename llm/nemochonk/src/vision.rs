//! Pictures (opt-in, `NS_NC_VISION`): AtomicChat's mmproj for NemoChonk (`mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`,
//! llama.cpp's clip with projector `pixtral`: Mistral's Pixtral ViT of 30 blocks 2,048 wide, 16 heads of 128, patches of
//! 14, and Mistral Small 3.1's patch merger, 2 x 2 patches a row, rows of 3,072) - the deepseek41 engine's design (its
//! vision.rs): a picture's plan and patches as llama.cpp's mtmd makes them, its span of ids in a prompt, the pictures
//! handed in, the tower's weights in host memory while pictures come (vision_run.rs runs it on the card).
//!
//! A picture is a span of positions, `([row] x w, [IMG_BREAK]) x (h - 1), [row] x w, [IMG_END]`: the rows the merger and
//! projector make in reading order, the projector's `[IMG_BREAK]` row after each row of them but the last, and the model's
//! own `[IMG_END]` token. The prompt holds `[IMG]` where a picture goes (the server's marker); the span's ids are past the
//! vocabulary (`nextcuda_llm::PICTURE_TOKEN` set): the picture's key (from its bytes, the server's) and the position in
//! its span. The same picture gives the same ids, so the prompt cache stays right; the rows are made when a pass first
//! reads the span and kept with the picture (8 pictures held).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nextcuda_core::Result;
use nextcuda_gguf::{GType, Gguf, Value};
use nextcuda_llm::{PICTURE_INDEX_BITS, PICTURE_TOKEN};

use crate::e;

/// the placeholder the prompt holds where a picture goes (`[IMG]`, one token)
pub const MARKER: &str = "[IMG]";
/// `[IMG_END]`: the span's last position, the model's own token row
pub const IMG_END: u32 = 13;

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
    /// the projector's row this many into the picture's rows
    Row(usize),
    Break,
    End,
}

/// The projector's settings (its metadata; mtmd's for pixtral)
#[derive(Clone, Debug)]
pub struct Cfg {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub ff: usize,
    pub patch: usize,
    pub merge: usize,
    pub theta: f32,
    pub eps: f32,
    /// the longest side a picture is brought to (clip.vision.preproc_image_size)
    pub longest: usize,
    /// mtmd's cap on a picture's pixels (46 x 46 x 4 patches' worth)
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// the rows the projector makes (the model's width)
    pub out: usize,
}

/// A picture's sizes: the pixels it is resized to, its patch grid, the merged grid
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub w: usize,
    pub h: usize,
    pub vw: usize,
    pub vh: usize,
    pub lw: usize,
    pub lh: usize,
}

impl Plan {
    /// the span's positions: h rows of w, a break between rows, [IMG_END]
    pub fn span(&self) -> usize {
        self.lh * self.lw + self.lh - 1 + 1
    }
    pub fn slot(&self, i: usize) -> Slot {
        if i + 1 == self.span() {
            return Slot::End;
        }
        let (r, c) = (i / (self.lw + 1), i % (self.lw + 1));
        if c == self.lw { Slot::Break } else { Slot::Row(r * self.lw + c) }
    }
}

/// mtmd's longest-edge preprocessor for pixtral with `bicubic_opencv` (mtmd_image_preprocessor_longest_edge::get_target_size
/// and img_tool::calc_size_preserved_ratio): a side past the longest scaled down (rounded half to even), each side up to
/// whole merged patches, then held under the pixel cap
pub fn plan(width: usize, height: usize, c: &Cfg) -> Plan {
    let (mut w, mut h) = (width as i64, height as i64);
    let ratio = w.max(h) as f64 / c.longest as f64;
    if ratio > 1.0 {
        let rs = |edge: i64| ((edge as f64 / ratio).round_ties_even() as i64).max(1);
        (w, h) = (rs(w), rs(h));
    }
    let align = (c.patch * c.merge) as i64;
    let af = align as f32;
    let long = (c.longest as i64).min(w.max(h));
    let scale = (long as f32 / w as f32).min(long as f32 / h as f32);
    let ceil_f = |x: f32| ((x / af).ceil() as i64) * align;
    let floor_f = |x: f32| ((x / af).floor() as i64) * align;
    let (mut wb, mut hb) = (ceil_f(w as f32 * scale), ceil_f(h as f32 * scale));
    let maxp = c.max_pixels as i64;
    if maxp > 0 && hb * wb > maxp {
        let beta = (h as f32 * w as f32 / maxp as f32).sqrt();
        hb = align.max(floor_f(h as f32 / beta));
        wb = align.max(floor_f(w as f32 / beta));
    }
    if maxp > 0 && wb * hb > maxp {
        if wb > hb {
            wb = align.max(maxp / hb / align * align);
        } else {
            hb = align.max(maxp / wb / align * align);
        }
    }
    let (wb, hb) = (wb as usize, hb as usize);
    let (vw, vh) = (wb / c.patch, hb / c.patch);
    Plan { w: wb, h: hb, vw, vh, lw: vw / c.merge, lh: vh / c.merge }
}

/// mtmd_image_f32::resize_bicubic_opencv (cv2.INTER_CUBIC on float pixels, a = -0.75, edges clamped, no antialiasing)
/// then / 255: [h][w][3]
fn resize_bicubic_opencv(rgb: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if (sw, sh) == (dw, dh) {
        return rgb.iter().map(|&v| v as f32 / 255.0).collect();
    }
    let filters = |inn: usize, out: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = inn as f64 / out as f64;
        let a = -0.75f32;
        (0..out).map(|i| {
            let pos = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let base = pos.floor() as i64;
            let x = pos - base as f32;
            let y = 1.0f32 - x;
            let mut idx = [0usize; 4];
            for (j, v) in idx.iter_mut().enumerate() {
                *v = (base + j as i64 - 1).clamp(0, inn as i64 - 1) as usize;
            }
            let w0 = a * x * y * y;
            let w1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            let w2 = ((a + 2.0) * y - (a + 3.0)) * y * y + 1.0;
            let w3 = 1.0 - w0 - w1 - w2;
            (idx, [w0, w1, w2, w3])
        }).collect()
    };
    let (cols, rows) = (filters(sw, dw), filters(sh, dh));
    let mut out = Vec::with_capacity(dw * dh * 3);
    for (ry, wy) in &rows {
        for (cx, wx) in &cols {
            let mut acc = [0f32; 3];
            for j in 0..4 {
                for i in 0..4 {
                    let p = (ry[j] * sw + cx[i]) * 3;
                    let w = wx[i] * wy[j];
                    for (ch, a) in acc.iter_mut().enumerate() {
                        *a += rgb[p + ch] as f32 * w;
                    }
                }
            }
            for a in acc {
                out.push(a / 255.0);
            }
        }
    }
    out
}

/// A picture's ViT input: [vh * vw][3 * p * p] (a patch's channels, then its rows, then its columns; patches in reading
/// order), the pixels resized and normalized as mtmd's
pub fn patches(rgb: &[u8], sw: usize, sh: usize, pl: &Plan, c: &Cfg) -> Vec<f32> {
    let mut img = resize_bicubic_opencv(rgb, sw, sh, pl.w, pl.h);
    for px in img.chunks_exact_mut(3) {
        for ch in 0..3 {
            px[ch] = (px[ch] - c.mean[ch]) / c.std[ch];
        }
    }
    let p = c.patch;
    let mut out = Vec::with_capacity(pl.vh * pl.vw * 3 * p * p);
    for i in 0..pl.vh {
        for j in 0..pl.vw {
            for ch in 0..3 {
                for y in 0..p {
                    for x in 0..p {
                        out.push(img[((i * p + y) * pl.w + j * p + x) * 3 + ch]);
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
}

/// The tower's weights in host memory
pub struct Weights {
    pub patch_w: W,
    pub pre_ln: W,
    /// each block's ln1, q, k, v, out, ln2, gate, up, down
    pub blocks: Vec<[W; 9]>,
    pub in_norm: W,
    pub merger: W,
    pub mm1: W,
    pub mm2: W,
    pub bytes: u64,
}

/// The images held by key, and their keys oldest first
type Held = (HashMap<u32, Arc<Img>>, Vec<u32>);

/// The projector: its file, settings, the break row, the pictures handed in, the weights while pictures come
pub struct Vision {
    file: Gguf,
    pub cfg: Cfg,
    pub brk: Vec<f32>,
    images: Mutex<Held>,
    weights: Arc<Mutex<Option<(Arc<Weights>, Instant)>>>,
    idle: Duration,
}

/// NS_NC_VISION: the projector's file (unset, empty or 0: none; the model card names it)
pub fn path_of(model: &Path) -> Option<PathBuf> {
    match std::env::var("NS_NC_VISION") {
        Ok(v) if !v.is_empty() && v != "0" => {
            let p = PathBuf::from(&v);
            // a bare name: beside the model
            Some(if p.is_absolute() || p.exists() { p } else { model.parent().map_or(p.clone(), |d| d.join(&v)) })
        }
        _ => None,
    }
}

/// A tensor's values as float32 (F32 or BF16)
fn floats(f: &Gguf, name: &str) -> Result<Vec<f32>> {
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
    Ok(W { bytes: f.read(t).map_err(|x| e(x.0))?, bf16 })
}

impl Vision {
    /// The projector at `path` for a model of rows of n_embd
    pub fn open(path: &Path, n_embd: usize) -> Result<Vision> {
        let file = Gguf::open(path).map_err(|x| e(format!("the vision projector {}: {}", path.display(), x.0)))?;
        let s = |k: &str| file.meta(k).and_then(Value::as_str).map(str::to_string);
        if s("clip.projector_type").as_deref() != Some("pixtral") {
            return Err(e(format!("{}: not a pixtral projector (clip.projector_type {:?})", path.display(), s("clip.projector_type"))));
        }
        let u = |k: &str| file.meta(k).and_then(Value::as_u64).ok_or_else(|| e(format!("the projector: {k} is missing")));
        let three = |k: &str| -> Result<[f32; 3]> {
            match file.meta(k) {
                Some(Value::Array(a)) if a.len() == 3 => {
                    let v: Vec<f32> = a.iter().filter_map(Value::as_f64).map(|x| x as f32).collect();
                    if v.len() == 3 { Ok([v[0], v[1], v[2]]) } else { Err(e(format!("the projector: {k} is not 3 numbers"))) }
                }
                _ => Err(e(format!("the projector: {k} is missing"))),
            }
        };
        let (patch, merge) = (u("clip.vision.patch_size")? as usize, u("clip.vision.spatial_merge_size")? as usize);
        let cfg = Cfg {
            layers: u("clip.vision.block_count")? as usize,
            dim: u("clip.vision.embedding_length")? as usize,
            heads: u("clip.vision.attention.head_count")? as usize,
            ff: u("clip.vision.feed_forward_length")? as usize,
            patch,
            merge,
            // mtmd's for pixtral
            theta: 10000.0,
            eps: file.meta("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            longest: u("clip.vision.preproc_image_size")? as usize,
            // mtmd's default cap: 46 x 46 x 4 patches, merged 2 x 2
            max_pixels: 46 * 46 * 4 / (merge * merge) * patch * patch * merge * merge,
            mean: three("clip.vision.image_mean")?,
            std: three("clip.vision.image_std")?,
            out: u("clip.vision.projection_dim")? as usize,
        };
        if s("clip.vision.image_resize_algo").as_deref() != Some("bicubic_opencv") {
            return Err(e(format!("the projector resizes by {:?} (bicubic_opencv here)", s("clip.vision.image_resize_algo"))));
        }
        let span_max = cfg.max_pixels / (patch * merge * patch * merge) + 2 * (cfg.longest / (patch * merge) + 1);
        if cfg.dim / cfg.heads != 128 || cfg.out != n_embd || span_max > 1 << PICTURE_INDEX_BITS {
            return Err(e(format!("the projector: heads of {} (128 here), rows of {} (the model's {n_embd}), spans up to {span_max} positions (at most {})",
                                 cfg.dim / cfg.heads, cfg.out, 1 << PICTURE_INDEX_BITS)));
        }
        let brk = floats(&file, "v.token_embd.img_break")?;
        if brk.len() != n_embd {
            return Err(e(format!("v.token_embd.img_break: {} values, the model's rows {n_embd}", brk.len())));
        }
        let idle = Duration::from_secs(std::env::var("NS_NC_VISION_IDLE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(300));
        let weights: Arc<Mutex<Option<(Arc<Weights>, Instant)>>> = Arc::new(Mutex::new(None));
        if !idle.is_zero() {
            // the weights dropped after `idle` without a picture
            let watch = Arc::downgrade(&weights);
            let _ = std::thread::Builder::new().name("nc-vision-idle".into()).spawn(move || loop {
                std::thread::sleep(Duration::from_secs(5));
                let Some(h) = watch.upgrade() else { return };
                let mut h = h.lock().unwrap();
                if h.as_ref().is_some_and(|(_, at)| at.elapsed() >= idle) {
                    *h = None;
                }
            });
        }
        Ok(Vision { file, cfg, brk, images: Mutex::new((HashMap::new(), Vec::new())), weights, idle })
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
        let (d, ff, pp, k) = (c.dim, c.ff, 3 * c.patch * c.patch, c.dim * c.merge * c.merge);
        let mut blocks = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let n = |s: &str| format!("v.blk.{l}.{s}");
            blocks.push([read_w(f, &n("ln1.weight"), d)?, read_w(f, &n("attn_q.weight"), d * d)?, read_w(f, &n("attn_k.weight"), d * d)?,
                         read_w(f, &n("attn_v.weight"), d * d)?, read_w(f, &n("attn_out.weight"), d * d)?, read_w(f, &n("ln2.weight"), d)?,
                         read_w(f, &n("ffn_gate.weight"), ff * d)?, read_w(f, &n("ffn_up.weight"), ff * d)?, read_w(f, &n("ffn_down.weight"), d * ff)?]);
        }
        let mut w = Weights {
            patch_w: read_w(f, "v.patch_embd.weight", d * pp)?,
            pre_ln: read_w(f, "v.pre_ln.weight", d)?,
            blocks,
            in_norm: read_w(f, "mm.input_norm.weight", d)?,
            merger: read_w(f, "mm.patch_merger.weight", d * k)?,
            mm1: read_w(f, "mm.1.weight", c.out * d)?,
            mm2: read_w(f, "mm.2.weight", c.out * c.out)?,
            bytes: 0,
        };
        w.bytes = [&w.patch_w, &w.pre_ln, &w.in_norm, &w.merger, &w.mm1, &w.mm2].iter().map(|x| x.bytes.len() as u64).sum::<u64>()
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
                let pl = plan(w, h, &self.cfg);
                let px = patches(rgb, w, h, &pl, &self.cfg);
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
        Cfg { layers: 30, dim: 2048, heads: 16, ff: 6144, patch: 14, merge: 2, theta: 10000.0, eps: 1e-5, longest: 1540, max_pixels: 2116 * 784,
              mean: [0.5; 3], std: [0.5; 3], out: 3072 }
    }

    #[test]
    fn plans_as_mtmd() {
        // 1280 x 800: under the longest side, up to whole 28s: 1288 x 812, 92 x 58 patches, 46 x 29 rows
        let p = plan(1280, 800, &cfg());
        assert_eq!((p.w, p.h, p.vw, p.vh, p.lw, p.lh), (1288, 812, 92, 58, 46, 29));
        assert_eq!(p.span(), 46 * 29 + 28 + 1);
        // large: under the pixel cap
        let p = plan(2875, 1500, &cfg());
        assert!(p.w * p.h <= 2116 * 784, "{p:?}");
        // the slots in reading order
        let p = Plan { w: 56, h: 56, vw: 4, vh: 4, lw: 2, lh: 2 };
        let s: Vec<Slot> = (0..p.span()).map(|i| p.slot(i)).collect();
        assert_eq!(s, vec![Slot::Row(0), Slot::Row(1), Slot::Break, Slot::Row(2), Slot::Row(3), Slot::End]);
    }

    #[test]
    fn ids_carry_key_and_place() {
        let key = PICTURE_TOKEN | (0x1ABCD << PICTURE_INDEX_BITS);
        let id = key | 517;
        assert!(is_image(id) && !is_image(129264));
        assert_eq!((key_of(id), pos_of(id)), (key_of(key), 517));
    }
}
