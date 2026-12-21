//! One generation as the pipeline makes it (`Cosmos3OmniPipeline.__call__`): the prompt's tokens through the text
//! pathway once (`Dit::prefill`, the guided and the negative prompt), the conditioning frames through the VAE's encoder
//! (an image's first latent frame, a clip's first latent frames), the starting noise from PyTorch's CPU generator, then
//! the UniPC steps - each a pass of the generation pathway for the prompt and one for the negative, combined
//! uncond + cfg (cond - uncond) on the noisy frames - and the decode.
//!
//! Modes, by what is given: a picture (`frames` 1), text to video, image to video (`image`: latent frame 0 held), video
//! to video (`video`: the latent frames `cond_frames` held), and the action modes (`action`, see action.rs).

use std::sync::Arc;

use nextcuda_core::{DevBuf, Error, Gpu, Result};
use nextcuda_diffusion::kernels::Nsd;
use nextcuda_diffusion::Picture;
use nextcuda_tok::Tokenizer;

use crate::action;
use crate::dit::{self, Dit, GenLayout, Prefix, Taps};
use crate::prompt::{self, Meta};
use crate::rope;
use crate::sched::{self, UniPc};
use crate::vae::Vae;

/// What a generation asks for
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    /// the negative prompt (None: empty)
    pub negative: Option<String>,
    pub width: usize,
    pub height: usize,
    /// 1: a picture; else 1 + 4k frames
    pub frames: usize,
    pub fps: f32,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub seed: u64,
    /// the metadata sentences (resolution, duration) appended to the prompts
    pub templates: bool,
    /// the mode's system prompt in the chat template
    pub system: bool,
    /// image to video: the first frame
    pub image: Option<Picture>,
    /// video to video: the source clip's frames
    pub video: Option<Vec<Picture>>,
    /// video to video: the latent frames held (default [0, 1])
    pub cond_frames: Vec<usize>,
    /// video to video: take the conditioning frames from the clip's end
    pub keep_last: bool,
    /// an action mode (`image` or `video` its conditioning)
    pub action: Option<action::Action>,
}

impl Default for Request {
    fn default() -> Request {
        Request {
            prompt: String::new(),
            negative: None,
            width: 832,
            height: 480,
            frames: 121,
            fps: 24.0,
            steps: 20,
            cfg: 6.0,
            shift: 12.0,
            seed: 0,
            templates: true,
            system: false,
            image: None,
            video: None,
            cond_frames: vec![0, 1],
            keep_last: false,
            action: None,
        }
    }
}

/// The model on one card: tokenizer, transformer, VAE
pub struct Model {
    pub dir: std::path::PathBuf,
    pub tok: Tokenizer,
    pub dit: Dit,
    pub vae: Vae,
    pub nsd: Nsd,
    pub gpu: Arc<Gpu>,
    /// the reasoner's vision tower and lm_head, loaded on its first question
    pub reasoner: std::sync::Mutex<Option<crate::reason::Reasoner>>,
}

/// What came out: frames in [0, 1] float32 [f, H, W, 3] (or handed to `frame` as they decode), and the latents
pub struct Output {
    pub latents: Vec<f32>,
    pub shape: (usize, usize, usize),
    pub actions: Option<Vec<Vec<f32>>>,
}

/// Progress: (stage, done, of)
pub type Progress<'a> = &'a mut dyn FnMut(&'static str, usize, usize);

impl Model {
    pub fn load(dir: &std::path::Path, gpu: &Arc<Gpu>, encoder: bool, log: &mut dyn FnMut(String)) -> Result<Model> {
        let tok = Tokenizer::from_hf_json(&dir.join("text_tokenizer/tokenizer.json")).map_err(Error)?;
        let nsd = Nsd::new(gpu)?;
        let dit = Dit::load(&dir.join("transformer"), gpu, log)?;
        let vae = Vae::load(&dir.join("vae"), gpu, encoder)?;
        log(format!("cosmos3: VAE on {} ({:.2} GiB)", gpu.name, vae.bytes as f64 / (1u64 << 30) as f64));
        Ok(Model { dir: dir.to_path_buf(), tok, dit, vae, nsd, gpu: gpu.clone(), reasoner: std::sync::Mutex::new(None) })
    }

    /// A question about a picture (or none): the reasoner (crate::reason), loaded on first use. Returns (the whole
    /// reply, the answer after its thinking, prompt tokens, tokens written)
    #[allow(clippy::too_many_arguments)]
    pub fn reason(&self, pic: Option<&Picture>, question: &str, max_tokens: usize, temperature: f32, top_p: f32, seed: u64, thinking: bool,
                  on_token: &mut dyn FnMut(&str), taps: Option<&mut crate::reason::ReasonTaps>) -> Result<(String, String, usize, usize)> {
        let mut g = self.reasoner.lock().unwrap();
        if g.is_none() {
            *g = Some(crate::reason::Reasoner::load(&self.dir, &self.dit, &self.gpu)?);
        }
        g.as_ref().unwrap().answer(&self.dit, &self.nsd, &self.tok, pic, question, max_tokens, temperature, top_p, seed, thinking, on_token, taps)
    }

    /// The prompt's and the negative's token ids, as the pipeline's tokenize_prompt makes them
    pub fn tokens(&self, r: &Request) -> (Vec<u32>, Vec<u32>) {
        let m = Meta { frames: r.frames, width: r.width, height: r.height, fps: r.fps, resolution: r.templates, duration: r.templates };
        let sys = r.system.then_some(if r.frames == 1 { prompt::SYSTEM_IMAGE } else { prompt::SYSTEM_VIDEO });
        let c = prompt::with_templates(&r.prompt, &m, false);
        let u = prompt::with_templates(r.negative.as_deref().unwrap_or(""), &m, true);
        (prompt::tokens(&self.tok, &c, sys), prompt::tokens(&self.tok, &u, sys))
    }

    /// The latent shape (t, h, w) of a request
    pub fn latent_shape(r: &Request) -> (usize, usize, usize) {
        ((r.frames - 1) / 4 + 1, r.height / 16, r.width / 16)
    }

    pub fn check(r: &Request) -> Result<()> {
        if r.width % 32 != 0 || r.height % 32 != 0 || r.width == 0 || r.height == 0 {
            return Err(Error(format!("{}x{}: the sides must be multiples of 32", r.width, r.height)));
        }
        if r.frames == 0 || (r.frames - 1) % 4 != 0 {
            return Err(Error(format!("{} frames: 1, or 1 + 4k", r.frames)));
        }
        if r.steps == 0 || r.steps > 200 {
            return Err(Error(format!("{} steps", r.steps)));
        }
        Ok(())
    }

    /// The conditioning picture as the pipeline prepares it (_preprocess_conditioning_image): scaled to cover W x H
    /// (bilinear, antialiased), centre-cropped, in [-1, 1]
    pub fn prepare_picture(p: &Picture, w: usize, h: usize) -> Vec<f32> {
        let p = p.rgb();
        let (sw, sh) = (p.width as f64, p.height as f64);
        let s = (w as f64 / sw).max(h as f64 / sh);
        let (rw, rh) = ((s * sw).ceil() as usize, (s * sh).ceil() as usize);
        let r = p.resize_bilinear(rw as u32, rh as u32);
        let top = ((rh - h) as f64 / 2.0).round() as usize;
        let left = ((rw - w) as f64 / 2.0).round() as usize;
        let mut out = vec![0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    out[(y * w + x) * 3 + c] = r.data[((top + y) * rw + left + x) * 3 + c] as f32 / 127.5 - 1.0;
                }
            }
        }
        out
    }

    /// A video frame as the pipeline's VideoProcessor prepares it: stretched to W x H (PIL's bilinear), in [-1, 1]
    pub fn prepare_frame(p: &Picture, w: usize, h: usize) -> Vec<f32> {
        let r = p.rgb().resize_bilinear(w as u32, h as u32);
        r.data.iter().map(|b| *b as f32 / 127.5 - 1.0).collect()
    }

    /// A request as it runs: an action run's canvas, frame count and caption filled in, with its prepared clip
    /// (float32 [frames, H, W, 3] in [-1, 1]), the content's latent size and the embodiment's (domain, width)
    #[allow(clippy::type_complexity)]
    pub fn prepare(r: &Request) -> Result<(Request, Option<(Vec<f32>, (usize, usize), (action::Action, usize, usize))>)> {
        let mut r = r.clone();
        let Some(a) = r.action.clone() else { return Ok((r, None)) };
        let clip: Vec<Picture> = match (&r.image, &r.video) {
            (Some(i), None) => vec![i.clone()],
            (None, Some(v)) if !v.is_empty() => v.clone(),
            _ => return Err(Error("an action run takes a picture or a clip (not both)".into())),
        };
        if a.mode == action::Mode::InverseDynamics && r.video.is_none() {
            return Err(Error("inverse dynamics takes a clip".into()));
        }
        let src = &clip[0];
        let (ch, cw) = action::canvas(a.tier, src.height as usize / 16 * 16, src.width as usize / 16 * 16)?;
        r.frames = a.chunk + 1;
        if (r.frames - 1) % 4 != 0 {
            return Err(Error(format!("action chunk {}: chunk + 1 frames must be 1 + 4k", a.chunk)));
        }
        r.width = cw;
        r.height = ch;
        r.templates = false;
        r.prompt = action::caption(&r.prompt, &a.view_point, r.frames, r.fps, ch, cw);
        let (px, kh, kw) = action::prepare(&clip, r.frames, ch, cw);
        r.image = None;
        r.video = None;
        let ids = (action::domain_id(&a.domain)?, action::width(&a.domain)?);
        Ok((r, Some((px, ((kh / 16).max(1), (kw / 16).max(1)), (a, ids.0, ids.1)))))
    }

    /// Generate: the latents after the last step (and the actions, in an action mode); `taps` for a check of the
    /// first cond pass
    pub fn generate(&self, r: &Request, progress: Progress, cancel: &dyn Fn() -> bool, taps: &mut Taps) -> Result<Output> {
        let (r, act) = Self::prepare(r)?;
        match act {
            Some((px, crop, a)) => self.generate_inner(&r, Some(px), Some(crop), Some(a), progress, cancel, taps),
            None => self.generate_inner(&r, None, None, None, progress, cancel, taps),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_inner(&self, r: &Request, action_px: Option<Vec<f32>>, crop: Option<(usize, usize)>, act: Option<(action::Action, usize, usize)>,
                      progress: Progress, cancel: &dyn Fn() -> bool, taps: &mut Taps) -> Result<Output> {
        Self::check(r)?;
        let (lt, mut lh, mut lw) = Self::latent_shape(r);
        let (cid, uid) = self.tokens(r);
        progress("prompt", 0, 2);
        let mut quiet = Taps::default();
        let cpre = self.dit.prefill(&self.nsd, &cid, false, taps)?;
        let guided = r.cfg != 1.0;
        let upre = if guided { Some(self.dit.prefill(&self.nsd, &uid, false, &mut quiet)?) } else { None };
        progress("prompt", 2, 2);

        // conditioning: which latent frames are held, and their latents
        let mut held: Vec<usize> = Vec::new();
        let mut z0: Option<(Vec<f32>, usize)> = None;
        if let (Some(px), Some((a, _, _))) = (&action_px, &act) {
            progress("encode", 0, 1);
            // forward dynamics and policy hold the first frame; inverse dynamics the whole clip
            let enc = if a.mode == action::Mode::InverseDynamics { r.frames } else { 1 };
            let z = self.vae.encode(&self.nsd, &px[..enc * r.width * r.height * 3], enc, r.height, r.width)?;
            let zt = (enc - 1) / 4 + 1;
            held = (0..zt).collect();
            // the latents cropped to the content (the canvas' padding off)
            let (ch, cw) = crop.unwrap_or((lh, lw));
            let mut c = vec![0f32; dit::LATENT * zt * ch * cw];
            for k in 0..dit::LATENT * zt {
                for y in 0..ch {
                    for x in 0..cw {
                        c[(k * ch + y) * cw + x] = z[(k * lh + y) * lw + x];
                    }
                }
            }
            lh = ch;
            lw = cw;
            z0 = Some((c, zt));
            progress("encode", 1, 1);
        } else if r.frames > 1 {
            if let Some(img) = &r.image {
                progress("encode", 0, 1);
                let px = Self::prepare_picture(img, r.width, r.height);
                z0 = Some((self.vae.encode(&self.nsd, &px, 1, r.height, r.width)?, 1));
                held = vec![0];
                progress("encode", 1, 1);
            } else if let Some(v) = &r.video {
                if v.is_empty() {
                    return Err(Error("video to video: an empty clip".into()));
                }
                let max = *r.cond_frames.iter().max().unwrap_or(&0);
                if max >= lt {
                    return Err(Error(format!("conditioning latent frame {max} past the clip's {lt}")));
                }
                let need = max * 4 + 1;
                let src: Vec<&Picture> = if r.keep_last { v.iter().rev().take(need).rev().collect() } else { v.iter().take(need).collect() };
                // the leading frames, then the last repeated (the pipeline pads the clip with its last frame)
                let mut px = Vec::with_capacity(need * r.width * r.height * 3);
                for i in 0..need {
                    px.extend(Self::prepare_frame(src[i.min(src.len() - 1)], r.width, r.height));
                }
                progress("encode", 0, 1);
                z0 = Some((self.vae.encode(&self.nsd, &px, need, r.height, r.width)?, max + 1));
                held = r.cond_frames.clone();
                held.sort();
                held.dedup();
                progress("encode", 1, 1);
            }
        }
        // the held frames must lead (the noisy frames one run of rows)
        if held.iter().enumerate().any(|(i, f)| i != *f) {
            return Err(Error(format!("conditioning frames {held:?}: the held latent frames must be the first ones")));
        }
        if lh % 2 != 0 || lw % 2 != 0 {
            return Err(Error(format!("a latent canvas of {lw}x{lh}: both sides must be even (sides multiples of 32)")));
        }
        let nheld = held.len();
        let n = dit::LATENT * lt * lh * lw;
        let mut x0 = vec![0f32; n];
        if let Some((z, zt)) = &z0 {
            put_frames(&mut x0, z, lt, lh, lw, 0, *zt);
        }

        // the starting noise: torch.randn of the latents' shape from a CPU generator seeded with the seed, then the
        // actions' from the same generator
        let mut rng = nextcuda_diffusion::torch_rng::Mt19937::new(r.seed);
        let noise = rng.randn(n);
        let fsz = lh * lw;
        let mut lat = noise.clone();
        for c in 0..dit::LATENT {
            for f in 0..nheld {
                let o = (c * lt + f) * fsz;
                lat[o..o + fsz].copy_from_slice(&x0[o..o + fsz]);
            }
        }
        // the actions: [len, 64], the forward dynamics' given (held), else noise; the columns past the embodiment's
        // width zero
        let alen = act.as_ref().map_or(0, |(a, _, _)| a.chunk);
        let mut alat: Vec<f32> = Vec::new();
        let mut a_noisy = false;
        if let Some((a, _, width)) = &act {
            let an = rng.randn(alen * dit::ACTION_DIM);
            if a.mode == action::Mode::ForwardDynamics {
                if a.actions.is_empty() {
                    return Err(Error("forward dynamics: no actions".into()));
                }
                alat = vec![0f32; alen * dit::ACTION_DIM];
                for i in 0..alen {
                    let row = &a.actions[i.min(a.actions.len() - 1)];
                    if row.len() != *width {
                        return Err(Error(format!("actions of width {}: {} takes {width}", row.len(), a.domain)));
                    }
                    alat[i * dit::ACTION_DIM..i * dit::ACTION_DIM + width].copy_from_slice(row);
                }
            } else {
                alat = an;
                a_noisy = true;
                for i in 0..alen {
                    for c in *width..dit::ACTION_DIM {
                        alat[i * dit::ACTION_DIM + c] = 0.0;
                    }
                }
            }
        }

        if taps.want {
            taps.start = lat.clone();
        }
        // the token layout of each pass: the vision tokens (their t past each prompt's text), then the actions
        let (ph, pw) = (lh / dit::PATCH, lw / dit::PATCH);
        let ftok = ph * pw;
        let vrows = lt * ftok;
        let rows = vrows + alen;
        let fps = if lt > 1 { Some(r.fps) } else { None };
        let noisy0 = if nheld < lt { nheld * ftok } else { vrows };
        let noisy1 = if a_noisy { rows } else { vrows };
        let layout = |pre: &Prefix| -> Result<GenLayout> {
            let mut pos = rope::vision(lt, ph, pw, pre.vision_offset, fps, 0, rope::TEMPORAL_COMPRESSION);
            if alen > 0 {
                pos.extend(rope::vision(alen, 1, 1, pre.vision_offset, Some(r.fps), 1, 1.0));
            }
            Ok(GenLayout { rows, cs: DevBuf::from_f32(&self.gpu, &rope::table(&pos))?, noisy: (noisy0, noisy1 - noisy0) })
        };
        let clay = layout(&cpre)?;
        let ulay = match &upre {
            Some(p) => Some(layout(p)?),
            None => None,
        };
        let heads = match &act {
            Some((_, d, _)) => Some((self.dit.action_in(*d)?, self.dit.action_out(*d)?, self.dit.actions.as_ref().unwrap().embed.clone())),
            None => None,
        };

        let sch = sched::schedule(r.steps, r.shift);
        let mut uni = UniPc::new(&sch);
        let mut auni = UniPc::new(&sch);
        let tokens = DevBuf::new(&self.gpu, rows * dit::DIM * 2)?;
        let width = act.as_ref().map_or(0, |a| a.2);
        for (i, &t) in sch.timesteps.iter().enumerate() {
            if cancel() {
                return Err(Error("cancelled".into()));
            }
            let temb = self.dit.t_embed(t as f32);
            if taps.want && i == 0 {
                taps.t_emb = temb.clone();
            }
            let pass = |pre: &Prefix, lay: &GenLayout, taps: &mut Taps| -> Result<(Vec<f32>, Vec<f32>)> {
                self.dit.embed_patches(&self.nsd, &dit::patchify(&lat, lt, lh, lw), &tokens)?;
                if let Some((ain, _, emb)) = &heads {
                    self.dit.embed_actions(&self.nsd, ain, emb, &alat, &tokens, vrows)?;
                }
                if lay.noisy.1 > 0 {
                    self.dit.add_t(&tokens, lay.noisy.0, lay.noisy.1, &temb)?;
                }
                let h = self.dit.gen_pass(&self.nsd, pre, &tokens, lay, taps)?;
                let mut v = vec![0f32; n];
                if nheld < lt {
                    let vt = self.dit.velocity_rows(&self.nsd, &h, nheld * ftok, vrows - nheld * ftok)?;
                    dit::unpatchify_into(&vt, &mut v, lt, lh, lw, nheld, lt - nheld);
                }
                let mut va = Vec::new();
                if let (Some((_, aout, _)), true) = (&heads, a_noisy) {
                    va = self.dit.action_rows(&self.nsd, aout, &h, vrows, alen)?;
                    for row in va.chunks_mut(dit::ACTION_DIM) {
                        row[width..].iter_mut().for_each(|x| *x = 0.0);
                    }
                }
                Ok((v, va))
            };
            let (vc, ac) = pass(&cpre, &clay, taps)?;
            let first = taps.want;
            taps.want = false;
            let (v, va): (Vec<f32>, Vec<f32>) = match (&upre, &ulay) {
                (Some(up), Some(ul)) => {
                    let (vu, au) = pass(up, ul, &mut quiet)?;
                    let v = vu.iter().zip(&vc).map(|(u, c)| u + r.cfg * (c - u)).collect();
                    let va = au.iter().zip(&ac).map(|(u, c)| u + r.cfg * (c - u)).collect();
                    if first {
                        taps.v_uncond = vu;
                    }
                    (v, va)
                }
                _ => (vc.clone(), ac),
            };
            if first {
                taps.v_cond = vc;
                taps.v = v.clone();
            }
            lat = uni.step(&v, &lat);
            if a_noisy {
                alat = auni.step(&va, &alat);
                for row in alat.chunks_mut(dit::ACTION_DIM) {
                    row[width..].iter_mut().for_each(|x| *x = 0.0);
                }
            }
            if taps.keep_steps {
                taps.steps.push(lat.clone());
            }
            progress("denoise", i + 1, sch.timesteps.len());
        }
        let actions = act.filter(|(a, _, _)| a.mode != action::Mode::ForwardDynamics).map(|_| alat.chunks(dit::ACTION_DIM).map(|r| r[..width].to_vec()).collect());
        Ok(Output { latents: lat, shape: (lt, lh, lw), actions })
    }

    /// The latents to frames [f, H, W, 3] in [0, 1], a chunk at a time into `frame`
    pub fn decode(&self, out: &Output, progress: Progress, frame: &mut dyn FnMut(Vec<f32>) -> Result<()>) -> Result<()> {
        let (lt, lh, lw) = out.shape;
        // the denoise's work buffers and scratch back to the card first: the decode needs the room
        self.dit.pool.clear();
        self.nsd.trim()?;
        if std::env::var("C3_MEM").is_ok() {
            eprintln!("cosmos3: before the decode {:?}", self.gpu.memory());
        }
        let mut done = 0;
        let r = self.vae.decode(&self.nsd, &out.latents, lt, lh, lw, &mut |_n, px| {
            done += 1;
            if done == 2 && std::env::var("C3_MEM").is_ok() {
                eprintln!("cosmos3: after two latent frames {:?}, the pool holding {} MiB free", self.gpu.memory(), self.vae.held() >> 20);
            }
            progress("decode", done, lt);
            frame(px.iter().map(|v| (v / 2.0 + 0.5).clamp(0.0, 1.0)).collect())
        });
        // the decode's buffers back to the card
        self.vae.release();
        r?;
        self.nsd.trim()
    }
}

/// Latent frames [f0, f0 + n) of `z` ([48, n, h, w]) into `x0` ([48, t, h, w])
fn put_frames(x0: &mut [f32], z: &[f32], t: usize, h: usize, w: usize, f0: usize, n: usize) {
    let zt = z.len() / (dit::LATENT * h * w);
    for c in 0..dit::LATENT {
        for f in 0..n.min(zt) {
            let src = (c * zt + f) * h * w;
            let dst = (c * t + f0 + f) * h * w;
            x0[dst..dst + h * w].copy_from_slice(&z[src..src + h * w]);
        }
    }
}

/// Frames in [0, 1] to 8-bit RGB pictures
pub fn to_pictures(px: &[f32], w: usize, h: usize) -> Vec<Picture> {
    px.chunks_exact(w * h * 3)
        .map(|f| Picture { width: w as u32, height: h as u32, channels: 3, data: f.iter().map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8).collect() })
        .collect()
}
