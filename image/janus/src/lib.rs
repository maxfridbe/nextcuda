//! Janus-Pro-7B (DeepSeek, MIT code / DeepSeek model license) text to image, after deepseek-ai/Janus's
//! generation_inference.py: the language model reads `<|User|>: PROMPT\n\n<|Assistant|>:<begin_of_image>` and writes
//! 24 x 24 picture tokens one at a time - each step's last hidden state through the generation head (a linear, GELU, a
//! linear to the 16,384 codes), classifier-free guidance against the same prompt with its text replaced by padding
//! (logits = uncond + cfg (cond - uncond), cfg 5), a draw at temperature 1; the code's row of the generation embedding
//! (16,384 x 8) through the generation aligner (a linear, GELU, a linear to 4,096) is the next input. LlamaGen's VQ-16
//! decoder makes the 384 x 384 picture of the grid (`vq`).
//!
//! The language model is the llama engine's (`nextcuda-llm-llama`, the mradermacher Q4_K_M GGUF), the conditional and
//! unconditional rows of every picture in one pass. The generation head, aligner, embedding and the VQ decoder come
//! from the release's first checkpoint shard (`pytorch_model-00001-of-00002.bin`, read without Python): the aligner over
//! the whole embedding is computed once at load (a table of 16,384 input rows), the head in float32, the decoder in half.

mod ffi;
pub mod vq;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextcuda_core::DevBuf;
use nextcuda_diffusion::kernels::{Dt, Nsd};
use nextcuda_gguf::Gguf;
use nextcuda_image::{At, Defaults, EngineOption, Error, Gpu, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule,
                     Step};
use nextcuda_llm_llama::{LSession, Llama};
use nextcuda_tok::Tokenizer;

pub const ARCH: &str = "janus-pro";
const NAME: &str = "Janus-Pro";
/// the roles: the language model's GGUF, the release's checkpoint shard with the generation parts
const ROLES: &[&str] = &["lm", "gen"];
/// a picture token covers 16 x 16 pixels; the model was trained on 24 x 24 of them (384 x 384)
const PATCH: u32 = 16;
const NATIVE: u32 = 384;
const CFG: f32 = 5.0;
const PAD: u32 = 100015;
const BEGIN_IMAGE: &str = "<begin_of_image>";

const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "temperature", env: "NS_JANUS_TEMPERATURE", value: "T", help: "the picture tokens' sampling temperature (default 1, the release's)", at: At::Request },
];

pub fn kind() -> ImageKind {
    ImageKind {
        archs: &[ARCH],
        name: "Janus-Pro (DeepSeek's unified model: its 7B language model writes 24 x 24 picture tokens with guidance, LlamaGen's VQ-16 decoder; Rust + CUDA)",
        roles: ROLES,
        load,
        options: OPTIONS,
    }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    Ok(Box::new(Janus::load(files, gpus, log)?))
}

fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

fn ge(e: nextcuda_gguf::Error) -> Error {
    Error(e.0)
}

/// The prompt as Janus's generation reads it (its `deepseek` format with no system prompt, then the picture's start)
pub fn template(prompt: &str) -> String {
    format!("<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><|User|>: {prompt}\n\n<|Assistant|>:{BEGIN_IMAGE}")
}

/// A float32 matrix [rows][cols] on the GPU and its bias [rows]
struct Lin {
    w: DevBuf,
    b: DevBuf,
    rows: usize,
    cols: usize,
}

pub struct Janus {
    lm: Llama,
    tok: Tokenizer,
    nsd: Nsd,
    gpu: Arc<Gpu>,
    /// the generation aligner over every code: the input row of each, float32 [codes][n_embd]
    table: DevBuf,
    head1: Lin,
    head2: Lin,
    vq: vq::Vq,
    load_s: f64,
    busy: Mutex<()>,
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

impl Janus {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<Janus> {
        let t0 = Instant::now();
        nextcuda_core::use_kind("image");
        let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?.clone();
        let f = Gguf::open(role(files, "lm")?).map_err(ge)?;
        let tok = Tokenizer::from_gguf(&f).map_err(Error)?;
        // the sessions are made per request (a picture's two: some 650 tokens each)
        let lm = Llama::load(&f, std::slice::from_ref(&gpu), &nextcuda_llm::LoadOptions { kv: (4096, 2), ..Default::default() }, log)?;
        let st = nextcuda_gguf::pthst::open(role(files, "gen")?).map_err(ge)?;
        let nsd = Nsd::new(&gpu)?;
        let ne = lm.geometry().n_embd;
        let lin = |p: &str| -> Result<Lin> {
            let t = st.need(&format!("{p}.weight")).map_err(ge)?;
            let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
            Ok(Lin { w: DevBuf::from_f32(&gpu, &st.f32(&format!("{p}.weight")).map_err(ge)?)?, b: DevBuf::from_f32(&gpu, &st.f32(&format!("{p}.bias")).map_err(ge)?)?,
                     rows, cols })
        };
        let head1 = lin("gen_head.output_mlp_projector")?;
        let head2 = lin("gen_head.vision_head")?;
        let al0 = lin("gen_aligner.layers.0")?;
        let al2 = lin("gen_aligner.layers.2")?;
        let emb = st.need("gen_embed.weight").map_err(ge)?;
        let (codes, edim) = (emb.shape[0] as usize, emb.shape[1] as usize);
        if head1.cols != ne || head2.cols != head1.rows || head2.rows != codes || al0.cols != edim || al2.rows != ne || al2.cols != al0.rows {
            return Err(Error(format!("{ARCH}: the generation head / aligner / embedding do not fit a language model of {ne}")));
        }
        // the aligner over the whole embedding, once: table [codes][ne] = W2 gelu(W0 e + b0) + b2
        let e = DevBuf::from_f32(&gpu, &st.f32("gen_embed.weight").map_err(ge)?)?;
        let mid = DevBuf::f32(&gpu, codes * al0.rows)?;
        nsd.linear(e.ptr(), Dt::F32, codes, edim, al0.w.ptr(), al0.rows, al0.b.ptr(), mid.ptr(), Dt::F32)?;
        nsd.gelu(mid.ptr(), Dt::F32, codes * al0.rows, false)?;
        let table = DevBuf::f32(&gpu, codes * ne)?;
        nsd.linear(mid.ptr(), Dt::F32, codes, al2.cols, al2.w.ptr(), ne, al2.b.ptr(), table.ptr(), Dt::F32)?;
        nsd.wait()?;
        drop((mid, e, al0, al2));
        let vq = vq::Vq::load(&st, &nsd)?;
        if vq.codes() != codes {
            return Err(Error(format!("{ARCH}: a codebook of {} for a head of {codes}", vq.codes())));
        }
        log(format!("janus-pro: generation head, aligner table ({codes} codes) and VQ decoder ({:.0} MB) on {} in {:.1} s", vq.bytes as f64 / 1e6, gpu.name,
                    t0.elapsed().as_secs_f64()));
        Ok(Janus { lm, tok, nsd, gpu, table, head1, head2, vq, load_s: t0.elapsed().as_secs_f64(), busy: Mutex::new(()) })
    }

    /// The generation head over rows h [n][n_embd] on the GPU: logits [n][codes] on the host
    fn head(&self, h: &DevBuf, n: usize) -> Result<Vec<f32>> {
        let nsd = &self.nsd;
        let mid = DevBuf::f32(&self.gpu, n * self.head1.rows)?;
        nsd.linear(h.ptr(), Dt::F32, n, self.head1.cols, self.head1.w.ptr(), self.head1.rows, self.head1.b.ptr(), mid.ptr(), Dt::F32)?;
        nsd.gelu(mid.ptr(), Dt::F32, n * self.head1.rows, false)?;
        let out = DevBuf::f32(&self.gpu, n * self.head2.rows)?;
        nsd.linear(mid.ptr(), Dt::F32, n, self.head2.cols, self.head2.w.ptr(), self.head2.rows, self.head2.b.ptr(), out.ptr(), Dt::F32)?;
        nsd.wait()?;
        out.to_f32()
    }

    /// `n` pictures' grids of side x side codes, sampled with guidance `cfg` at `temp`, seeds seed, seed + 1, ...
    #[allow(clippy::too_many_arguments)]
    fn tokens(&self, prompt: &str, n: usize, side: usize, cfg: f32, temp: f32, seed: u64, progress: &mut dyn FnMut(usize) -> Result<()>) -> Result<Vec<Vec<u32>>> {
        let cond = self.tok.encode(&template(prompt));
        if cond.len() < 3 {
            return Err(Error("the prompt's tokens".into()));
        }
        let mut uncond = cond.clone();
        let last = uncond.len() - 1;
        uncond[1..last].iter_mut().for_each(|t| *t = PAD);
        let total = side * side;
        let ctx = cond.len() + total + 1;
        // sessions: picture i's conditional 2i, unconditional 2i + 1
        let mut ss: Vec<LSession> = (0..2 * n).map(|_| self.lm.new_lsession(ctx)).collect::<Result<_>>()?;
        let ne = self.lm.geometry().n_embd;
        let codes = self.head2.rows;
        let mut rngs: Vec<Rng> = (0..n).map(|i| Rng::new(seed.wrapping_add(i as u64))).collect();
        let mut out = vec![Vec::with_capacity(total); n];
        let rows = DevBuf::f32(&self.gpu, 2 * n * ne)?;
        self.lm.with_work(|lm| {
            let mut refs: Vec<&mut LSession> = ss.iter_mut().collect();
            let toks: Vec<&[u32]> = (0..2 * n).map(|i| if i % 2 == 0 { &cond[..] } else { &uncond[..] }).collect();
            let mut h = lm.hidden_from_tokens(&mut refs, &toks)?;
            for k in 0..total {
                self.gpu.sync()?;
                let logits = self.head(&h, 2 * n)?;
                for i in 0..n {
                    let (c, u) = (&logits[2 * i * codes..(2 * i + 1) * codes], &logits[(2 * i + 1) * codes..(2 * i + 2) * codes]);
                    let l: Vec<f64> = c.iter().zip(u).map(|(c, u)| ((*u + cfg * (*c - *u)) / temp.max(1e-4)) as f64).collect();
                    let mx = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let p: Vec<f64> = l.iter().map(|v| (v - mx).exp()).collect();
                    let sum: f64 = p.iter().sum();
                    let mut r = rngs[i].f64() * sum;
                    let mut y = codes - 1;
                    for (j, pj) in p.iter().enumerate() {
                        if r < *pj {
                            y = j;
                            break;
                        }
                        r -= pj;
                    }
                    out[i].push(y as u32);
                    for s in 0..2 {
                        rows.copy_within((2 * i + s) * ne * 4, &self.table, y * ne * 4, ne * 4)?;
                    }
                }
                if (k + 1) % side == 0 {
                    progress((k + 1) / side)?;
                }
                if k + 1 < total {
                    h = lm.hidden_from_rows(&mut refs, &rows)?;
                }
            }
            Ok(())
        })?;
        Ok(out)
    }
}

impl ImageEngine for Janus {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: NATIVE, height: NATIVE, steps: (NATIVE / PATCH) * (NATIVE / PATCH), cfg: CFG, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 1.0 }
    }
    fn samplers(&self) -> Vec<Sampler> {
        Vec::new()
    }
    fn schedules(&self) -> Vec<Schedule> {
        Vec::new()
    }
    fn guidance(&self) -> bool {
        true
    }
    fn negative(&self) -> bool {
        false
    }
    /// the steps are the picture's tokens, set by its size
    fn steps_free(&self) -> bool {
        false
    }
    fn takes_loras(&self) -> bool {
        false
    }
    fn grid(&self) -> u32 {
        PATCH
    }
    fn sides(&self) -> (u32, u32) {
        (256, 512)
    }
    fn max_pixels(&self) -> Option<u32> {
        Some(512 * 512)
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn steps_for(&self, req: &ImageRequest) -> u32 {
        let s = req.width.unwrap_or(NATIVE) / PATCH;
        s * s
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }

    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        let _one = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        let t0 = Instant::now();
        if req.edit.is_some() {
            return Err(Error(format!("{NAME} makes pictures from text only here (its picture understanding - SigLIP and its aligner - is not ported)")));
        }
        if req.negative.as_deref().is_some_and(|n| !n.trim().is_empty()) {
            return Err(Error(format!("{NAME} takes no negative prompt: its guidance is against the prompt with its text padded out")));
        }
        if !req.loras.is_empty() {
            return Err(Error(format!("{NAME} takes no LoRAs")));
        }
        if req.rgba {
            return Err(Error(format!("{NAME} makes opaque pictures (RGB): no rgba")));
        }
        let (w, h) = (req.width.unwrap_or(NATIVE), req.height.unwrap_or(NATIVE));
        if w != h || w % PATCH != 0 || !(256..=512).contains(&w) {
            return Err(Error(format!("{w}x{h}: square, a multiple of {PATCH} from 256 to 512 ({NAME} is made for {NATIVE}x{NATIVE}; other sizes are a grid it was not trained on)")));
        }
        let cfg = req.cfg.unwrap_or(CFG);
        if !(0.0..=20.0).contains(&cfg) {
            return Err(Error(format!("cfg {cfg}: 0 to 20 (the release's is {CFG})")));
        }
        let temp: f32 = match req.extra.get("temperature") {
            Some(v) => v.parse().map_err(|_| Error(format!("temperature {v:?}: a number")))?,
            None => std::env::var("NS_JANUS_TEMPERATURE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
        };
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(Error("prompt: what to draw".into()));
        }
        let side = (w / PATCH) as usize;
        let n = req.n.clamp(1, 4) as usize;
        let of = side as u32;
        progress(Step { picture: 0, at: 0, of, seconds: t0.elapsed().as_secs_f64() })?;
        let tag = |e: Error| Error(nextcuda_image::tag_device_oom(&e.0, Some(self.gpu.index)));
        let grids = self.tokens(prompt, n, side, cfg, temp, req.seed, &mut |row| {
            progress(Step { picture: 0, at: row as u32, of, seconds: t0.elapsed().as_secs_f64() })
        }).map_err(tag)?;
        let tt = t0.elapsed().as_secs_f64();
        let mut out = Vec::new();
        for g in &grids {
            let (rgb, px) = self.vq.decode(&self.nsd, g, side).map_err(tag)?;
            out.push(Picture { width: px as u32, height: px as u32, channels: 3, data: rgb });
        }
        eprintln!("{ARCH}: {n} picture(s) {w}x{h}, {} tokens each, cfg {cfg}, temperature {temp}: tokens {tt:.2} s, decode {:.2} s, total {:.2} s",
                  side * side, t0.elapsed().as_secs_f64() - tt, t0.elapsed().as_secs_f64());
        Ok(out)
    }

    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} in Rust and CUDA on {}: the 7B language model Q4_K_M (llama engine), the generation head and aligner in float32, LlamaGen's VQ-16 decoder in half",
                     self.gpu.name)]
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_prompt_is_janus_generation_format() {
        assert_eq!(super::template("a cat"), "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><|User|>: a cat\n\n<|Assistant|>:<begin_of_image>");
    }
}
