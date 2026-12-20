//! Ergo's DSpark drafter (a `dflash` GGUF with a Markov head: 5 layers as wide as the model, blocks of 8; the reference is
//! llama.cpp's src/models/{dflash,dspark}.cpp). It borrows the model's embeddings and head.
//!
//! ```text
//!   every position the model has passed: g = rms(fc . [h into layers 2, 17, 32, 47, 62], enc.output_norm);
//!     each drafter layer keeps k = rope(rms(attn_k . g, attn_k_norm)) and v = attn_v . g of it
//!   a draft after the token x at p: the rows [x, MASK x 7] at p.. through 5 layers (attention over the positions before p
//!     and the whole block, not causal; a SwiGLU), each row normed (hid) and through the model's head: base logits
//!   then one token after another: e = markov_w1[the token before]; token i = argmax(base[i] + markov_w2 . e);
//!     its confidence = sigmoid(conf_proj . [hid[i], e] + b): the chance that the model agrees, given it agreed so far
//! ```
//!
//! The last layer's values pass 65504, so the half cache holds every layer's divided by VS and attn_output's product
//! is multiplied back (after it: the activations' blocks have half scales too). The drafter's rotary pairs are (i, i + 64) where the kernel's are (2i, 2i + 1): the query and key
//! matrices' rows (and their norms) are put in the kernel's order at load, which changes no product of the two.

use crate::dense::Spec;
use super::*;

/// What the cached values are divided by
const VS: f32 = 64.0;
const MASK: u32 = 4;
/// Rows the drafter's caches are fed at once
const FEED: usize = 64;

struct Api {
    embed: unsafe extern "C" fn(*mut c_void, i32, *const c_void, i64, *const i32, i64, i64, *mut f32) -> i32,
    swiglu: unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i64, f32) -> i32,
    argmax: unsafe extern "C" fn(*mut c_void, *const f32, i64, i64, *mut i32) -> i32,
}

impl Api {
    fn bind() -> Result<Api> {
        let lib = nextcuda_core::api()?;
        let sym = |n: &str| Some(lib.symbol(n)).filter(|p| !p.is_null()).ok_or_else(|| e(format!("{n} is not in the kernel library")));
        // SAFETY: nh.h's ns_nh_embed and q35.h's ns_q35_swiglu, ns_q35_argmax have the fields' signatures.
        #[allow(clippy::missing_transmute_annotations)]
        unsafe {
            Ok(Api { embed: std::mem::transmute(sym("ns_nh_embed")?), swiglu: std::mem::transmute(sym("ns_q35_swiglu")?), argmax: std::mem::transmute(sym("ns_q35_argmax")?) })
        }
    }
}

struct DLayer {
    attn_norm: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    ffn_norm: DevBuf,
    gate: Mat,
    up: Mat,
    down: Mat,
}

pub struct Drafter {
    api: Api,
    layers: Vec<DLayer>,
    fc: Mat,
    enc_norm: DevBuf,
    norm: DevBuf,
    w1: Mat,
    w2: Mat,
    /// [1][n_embd + rank], and its bias
    conf: DevBuf,
    conf_b: f32,
    /// the layers whose output the features are (the file names the layers they go into)
    pub taps: Vec<usize>,
    pub block: usize,
    rank: usize,
    ff: usize,
    /// features [FEED][taps][n_embd] about to be fed
    feats: DevBuf,
    /// a longer pass's features, a tap after another [taps][rows][n_embd], in host memory (a prompt's are 160 KB a row)
    wide: Mutex<(usize, Vec<u8>)>,
    zero: DevBuf,
    down: DevBuf,
    up: DevBuf,
    pub bytes: u64,
}

/// A conversation's drafter caches: every position below `pos` fed
pub struct DraftState {
    pub(crate) kv: Vec<(DevBuf, DevBuf)>,
    pub(crate) cap: usize,
    /// the caches' form: the model's global layers'
    pub(crate) form: KvForm,
    pub pos: usize,
}

/// Tensor `name`'s matrix in VRAM; with `head`, each head's rows from the pairs (i, i + head / 2) to (2i, 2i + 1)
fn matrix(f: &Gguf, gpu: &Arc<Gpu>, (k, spec): (&ffi::Api, &Spec), name: &str, head: usize, bytes: &mut u64) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("the drafter: no {name}")))?;
    let [rows, cols] = t.shape[..] else { return Err(e(format!("the drafter: {name}: {:?}, not a matrix", t.shape))) };
    let mut raw = f.read(t).map_err(|x| e(x.0))?;
    if head > 0 {
        let row = raw.len() / rows as usize;
        let src = raw.clone();
        for (r, dst) in raw.chunks_exact_mut(row).enumerate() {
            let (h, i) = (r / head * head, r % head);
            let from = h + i / 2 + i % 2 * (head / 2);
            dst.copy_from_slice(&src[from * row..(from + 1) * row]);
        }
    }
    let buf = DevBuf::new(gpu, raw.len())?;
    buf.write(0, &raw)?;
    if let Some(ty) = spec.of(t) {
        let n = ty.bytes(t.elements()).ok_or_else(|| e(format!("the drafter: {name}: no whole blocks of {}", ty.name())))?;
        let dst = DevBuf::new(gpu, n as usize)?;
        // SAFETY: the tensor's blocks, no weights of the errors (the model's importance matrix has other matrices under these names), room for ty's.
        ffi::check(unsafe { (k.requant)(gpu.raw(), t.ty.code() as i32, buf.ptr(), std::ptr::null(), rows as i64, cols as i64, ty.code() as i32, dst.ptr()) }, name)?;
        gpu.sync()?;
        *bytes += n;
        return Ok(Mat { buf: dst, _host: None, ty, rows: rows as usize, cols: cols as usize });
    }
    *bytes += raw.len() as u64;
    Ok(Mat { buf, _host: None, ty: t.ty, rows: rows as usize, cols: cols as usize })
}

impl Drafter {
    /// The drafter's matrices in VRAM, in the types `dense` says (`dense::Spec`: "file", "q4k", ..): a coarser drafter is
    /// wrong more often, the tokens stay the model's. Before `Ergo::load`, so that the model plans with what is left
    pub fn load(path: &std::path::Path, g: &Geometry, gpu: &Arc<Gpu>, dense: &str) -> Result<Drafter> {
        nextcuda_core::use_kind("llm");
        let k = ffi::api()?;
        let f = Gguf::open(path).map_err(|x| e(x.0))?;
        let mu = |n: &str| f.meta(&format!("dflash.{n}")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let taps: Vec<usize> = f.meta("dflash.target_layers").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
        let shape = (mu("embedding_length"), mu("attention.head_count"), mu("attention.head_count_kv"), mu("attention.key_length"));
        if shape != (g.n_embd, g.heads, g.heads_kv, g.head) || taps.is_empty() || taps.iter().any(|t| *t == 0 || *t >= g.layers) {
            return Err(e(format!("the drafter is not this model's: width, heads, key heads, head {shape:?}, target layers {taps:?}")));
        }
        let (block, ff) = (mu("block_size"), mu("feed_forward_length"));
        let mut bytes = 0;
        let spec = Spec::parse(dense).map_err(e)?;
        let file = Spec::parse("file").map_err(e)?;
        let vec = |name: &str| -> Result<DevBuf> { Ok(vector(&f, gpu, k, name)?.0) };
        let perm = |name: &str| -> Result<DevBuf> {
            let v = vec(name)?.to_f32()?;
            let h = g.head;
            DevBuf::from_f32(gpu, &(0..h).map(|i| v[i / 2 + i % 2 * (h / 2)]).collect::<Vec<_>>())
        };
        let mut layers = Vec::new();
        for l in 0..mu("block_count") {
            let w = |s: &str| format!("blk.{l}.{s}.weight");
            let mut m = |s: &str, head: usize| matrix(&f, gpu, (k, &spec), &w(s), head, &mut bytes);
            layers.push(DLayer {
                q: m("attn_q", g.head)?,
                k: m("attn_k", g.head)?,
                v: m("attn_v", 0)?,
                o: m("attn_output", 0)?,
                gate: m("ffn_gate", 0)?,
                up: m("ffn_up", 0)?,
                down: m("ffn_down", 0)?,
                attn_norm: vec(&w("attn_norm"))?,
                q_norm: perm(&w("attn_q_norm"))?,
                k_norm: perm(&w("attn_k_norm"))?,
                ffn_norm: vec(&w("ffn_norm"))?,
            });
        }
        let mut m = |s: &str, spec: &Spec| matrix(&f, gpu, (k, spec), s, 0, &mut bytes);
        // (w1's rows are looked up, not multiplied: as the file has them)
        let (fc, w1, w2) = (m("fc.weight", &spec)?, m("markov_w1.weight", &file)?, m("markov_w2.weight", &spec)?);
        let conf_b = vec("conf_proj.bias")?.to_f32()?[0];
        let rank = w1.cols;
        let products = layers.iter().flat_map(|l| [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down]).chain([&fc, &w2]);
        for x in products {
            // SAFETY: arithmetic only.
            if unsafe { (k.mmvq_supported)(x.ty.code() as i32) } == 0 {
                return Err(e(format!("the drafter: a matrix in {}, which the products do not take", x.ty.name())));
            }
        }
        if fc.cols != taps.len() * g.n_embd || w2.rows != g.vocab || block == 0 {
            return Err(e(format!("the drafter: fc of {} inputs, markov_w2 of {} rows, blocks of {block}", fc.cols, w2.rows)));
        }
        let filled = |v: f32, n: usize| DevBuf::from_f32(gpu, &vec![v; n]);
        let d = Drafter {
            api: Api::bind()?,
            layers,
            fc,
            enc_norm: vec("enc.output_norm.weight")?,
            norm: vec("output_norm.weight")?,
            w1,
            w2,
            conf: vec("conf_proj.weight")?,
            conf_b,
            feats: DevBuf::f32(gpu, FEED * taps.len() * g.n_embd)?,
            wide: Default::default(),
            taps: taps.iter().map(|t| t - 1).collect(),
            block,
            rank,
            ff,
            zero: filled(0.0, g.n_embd)?,
            down: filled(1.0 / VS, g.n_embd)?,
            up: filled(VS, g.n_embd)?,
            bytes,
        };
        gpu.sync()?;
        Ok(d)
    }
}

impl Drafter {
    /// VRAM of a conversation's caches
    pub fn state_bytes(&self, g: &Geometry, max_ctx: usize, form: KvForm) -> u64 {
        let (kr, vr) = form.rows(g.head);
        (self.layers.len() * (g.heads_kv * (max_ctx + self.block) * (kr + vr) + form.mu_bytes(g.heads_kv, g.head))) as u64
    }
}

impl Ergo {
    pub fn draft_state(&self, d: &Drafter, max_ctx: usize) -> Result<DraftState> {
        let cap = max_ctx + d.block;
        let form = self.kv_draft;
        let (kr, vr) = form.rows(self.g.head);
        let (kb, vb) = (self.g.heads_kv * cap * kr + form.mu_bytes(self.g.heads_kv, self.g.head), self.g.heads_kv * cap * vr);
        let kv = d.layers.iter().map(|_| Ok((DevBuf::new(&self.gpu, kb)?, DevBuf::new(&self.gpu, vb)?))).collect::<Result<_>>()?;
        Ok(DraftState { kv, cap, form, pos: 0 })
    }

    /// `pass`, the drafter's features of its rows kept in `d`; `more` sees every tapped value too
    pub fn pass_tapped(&self, d: &Drafter, s: &mut Session, tokens: &[u32], n_out: usize, mut more: Option<nextcuda_llm::Tap>) -> Result<Vec<Vec<f32>>> {
        let (c, n, t) = (self.g.n_embd * 4, d.taps.len(), tokens.len());
        let names: Vec<String> = d.taps.iter().map(|l| format!("l_out-{l}")).collect();
        let mut wide = d.wide.lock().unwrap();
        wide.0 = if t > FEED { t } else { 0 };
        let need = if t > FEED { n * t * c } else { 0 };
        wide.1.resize(need, 0);
        let mut tap = |name: &str, h: &DevBuf| {
            match names.iter().position(|x| x == name) {
                Some(i) if t > FEED => h.read(0, &mut wide.1[i * t * c..(i + 1) * t * c])?,
                Some(i) => d.feats.copy_2d(i * c, n * c, h, 0, c, c, t)?,
                None => (),
            }
            more.as_mut().map_or(Ok(()), |m| m(name, h))
        };
        self.pass(s, tokens, n_out, Some(&mut tap))
    }

    /// x [t][c] times the constant `by` holds, in place
    fn scale(&self, d: &Drafter, x: &DevBuf, by: &DevBuf, t: usize, c: usize) -> Result<()> {
        // SAFETY: rows [t][c], c <= n_embd; 0 * norm(x) + by * x.
        ffi::check(unsafe { (self.k.resid)(self.raw(), x.fp(), d.zero.fp(), x.fp(), by.fp(), x.fp(), t as i64, c as i64, self.g.eps) }, "scaling rows")
    }

    /// Keys and values of rows x (their Q8_1 blocks) at `pos` into layer l's cache
    fn draft_kv(&self, d: &Drafter, st: &DraftState, l: usize, xq: &DevBuf, t: usize, pos: usize) -> Result<()> {
        let (g, k, dl) = (&self.g, self.k, &d.layers[l]);
        let nk = g.heads_kv * g.head;
        let (k0, v) = (self.mul(&dl.k, xq, t)?, self.mul(&dl.v, xq, t)?);
        let kr = self.arena.f32(t * nk)?;
        self.rms(k0.fp(), &dl.k_norm, &kr, t * g.heads_kv, g.head)?;
        self.scale(d, &v, &d.down, t, nk)?;
        let (hk, dh, w) = (g.heads_kv as i64, g.head as i64, nk as i64);
        // SAFETY: t rows of keys and values, the layer's cache of st.cap positions.
        unsafe {
            ffi::check((k.rope)(self.raw(), kr.fp(), t as i64, hk, dh, self.rope.fp(), pos as i64), "rotating the drafter's keys")?;
            if st.form == KvForm::HALF {
                ffi::check((k.kv_store)(self.raw(), kr.fp(), w, v.fp(), w, t as i64, hk, dh, st.cap as i64, pos as i64, st.kv[l].0.ptr(), st.kv[l].1.ptr()), "the drafter's cache")
            } else {
                let mu = kv_mu(k, self.raw(), st.form, &st.kv[l].0, st.cap, g, kr.fp(), w, t, pos)?;
                ffi::check((k.kv_store_q)(self.raw(), st.form.k, st.form.v, kr.fp(), w, v.fp(), w, t as i64, hk, dh, st.cap as i64, pos as i64, st.kv[l].0.ptr(), st.kv[l].1.ptr(), mu), "the drafter's cache")
            }
        }
    }

    /// The first `t` rows of the last tapped pass, at st.pos.., into the drafter's caches
    pub fn draft_feed(&self, d: &Drafter, st: &mut DraftState, t: usize) -> Result<()> {
        let mut wide = d.wide.lock().unwrap();
        let (c, n) = (self.g.n_embd * 4, d.taps.len());
        if wide.0 == 0 {
            return self.feed_rows(d, st, t);
        }
        let rows = wide.0;
        let mut part = Vec::with_capacity(FEED * n * c);
        for r in (0..t).step_by(FEED) {
            part.clear();
            for q in r..(r + FEED).min(t) {
                (0..n).for_each(|i| part.extend_from_slice(&wide.1[(i * rows + q) * c..(i * rows + q + 1) * c]));
            }
            d.feats.write(0, &part)?;
            self.feed_rows(d, st, (t - r).min(FEED))?;
        }
        *wide = Default::default();
        Ok(())
    }

    /// Features from elsewhere (a reference's) [rows][taps][n_embd], at st.pos.., into the drafter's caches
    pub fn draft_feed_from(&self, d: &Drafter, st: &mut DraftState, rows: &[f32]) -> Result<()> {
        let w = d.taps.len() * self.g.n_embd;
        for part in rows.chunks(FEED * w) {
            d.feats.write(0, bytes_of(part))?;
            self.feed_rows(d, st, part.len() / w)?;
        }
        Ok(())
    }

    fn feed_rows(&self, d: &Drafter, st: &mut DraftState, t: usize) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        self.arena.reset();
        let c = self.g.n_embd;
        let f = self.mul(&d.fc, &self.quantize(d.feats.fp(), d.fc.cols, t)?, t)?;
        let x = self.arena.f32(t * c)?;
        self.rms(f.fp(), &d.enc_norm, &x, t, c)?;
        let xq = self.quantize(x.fp(), c, t)?;
        for l in 0..d.layers.len() {
            let mark = self.arena.mark();
            self.draft_kv(d, st, l, &xq, t, st.pos)?;
            self.arena.rewind(mark);
        }
        st.pos += t;
        Ok(())
    }

    /// The block's tokens after `tail` (the committed token at st.pos, not passed yet) and each one's confidence. The whole
    /// block is always computed: the mask rows see each other, so a shorter one would draft something else
    pub fn draft(&self, d: &Drafter, st: &DraftState, tail: u32) -> Result<Vec<(u32, f32)>> {
        let (g, k, n, p) = (&self.g, self.k, d.block, st.pos);
        if (p + n) * g.head * 4 > self.rope.len {
            return Ok(Vec::new());
        }
        self.arena.reset();
        let (c, nq, raw) = (g.n_embd, g.heads * g.head, self.raw());
        let mut ids = vec![MASK; n];
        ids[0] = tail;
        let x = self.embed(&ids)?;
        let h = self.arena.f32(n * c)?;
        for (l, dl) in d.layers.iter().enumerate() {
            let mark = self.arena.mark();
            self.rms(x.fp(), &dl.attn_norm, &h, n, c)?;
            let hq = self.quantize(h.fp(), c, n)?;
            self.draft_kv(d, st, l, &hq, n, p)?;
            let q0 = self.mul(&dl.q, &hq, n)?;
            let (q, att) = (self.arena.f32(n * nq)?, self.arena.f32(n * nq)?);
            self.rms(q0.fp(), &dl.q_norm, &q, n * g.heads, g.head)?;
            // SAFETY: the rows [n][heads][head] and the layer's cache, the block's keys stored above. A row alone, asked as the
            // block's last position, sees every key up to it: the block is not causal.
            unsafe {
                ffi::check((k.rope)(raw, q.fp(), n as i64, g.heads as i64, g.head as i64, self.rope.fp(), p as i64), "rotating the drafter's queries")?;
                for r in 0..n {
                    if st.form == KvForm::HALF {
                        ffi::check((k.attn)(raw, q.fp().add(r * nq), st.kv[l].0.ptr(), st.kv[l].1.ptr(), 1, g.heads as i64, g.heads_kv as i64, g.head as i64, st.cap as i64,
                                            (p + n - 1) as i64, 0, att.fp().add(r * nq)), "the drafter's attention")?;
                    } else {
                        ffi::check((k.attn_q)(raw, st.form.k, st.form.v, q.fp().add(r * nq), st.kv[l].0.ptr(), st.kv[l].1.ptr(), 1, g.heads as i64, g.heads_kv as i64,
                                              g.head as i64, st.cap as i64, (p + n - 1) as i64, 0, att.fp().add(r * nq)), "the drafter's attention")?;
                    }
                }
            }
            let o = self.mul(&dl.o, &self.quantize(att.fp(), nq, n)?, n)?;
            self.scale(d, &o, &d.up, n, c)?;
            // SAFETY: n * n_embd floats each.
            ffi::check(unsafe { (k.add)(raw, x.fp(), o.fp(), (n * c) as i64) }, "the drafter's residual")?;
            self.rms(x.fp(), &dl.ffn_norm, &h, n, c)?;
            let hq = self.quantize(h.fp(), c, n)?;
            let (gt, up) = (self.mul(&dl.gate, &hq, n)?, self.mul(&dl.up, &hq, n)?);
            // SAFETY: n * ff floats each, in place.
            ffi::check(unsafe { (d.api.swiglu)(raw, gt.fp(), up.fp(), gt.fp(), (n * d.ff) as i64, f32::INFINITY) }, "the drafter's SwiGLU")?;
            let o = self.mul(&dl.down, &self.quantize(gt.fp(), d.ff, n)?, n)?;
            // SAFETY: as above.
            ffi::check(unsafe { (k.add)(raw, x.fp(), o.fp(), (n * c) as i64) }, "the drafter's residual")?;
            self.arena.rewind(mark);
        }
        let hid = self.arena.f32(n * c)?;
        self.rms(x.fp(), &d.norm, &hid, n, c)?;
        let base = self.mul(&self.output, &self.quantize(hid.fp(), c, n)?, n)?;
        let toks = self.arena.bytes((n + 1) * 4)?;
        toks.copy_within(0, &self.up(&[tail as i32])?, 0, 4)?;
        let wide = c + d.rank;
        let feat = self.arena.f32(n * wide)?;
        feat.copy_2d(0, wide * 4, &hid, 0, c * 4, c * 4, n)?;
        let row = (d.w1.buf.len / d.w1.rows) as i64;
        for i in 0..n {
            let mark = self.arena.mark();
            let w = self.arena.f32(d.rank)?;
            let (from, to) = (toks.view(i * 4, 4)?, toks.view(i * 4 + 4, 4)?);
            // SAFETY: markov_w1's rows of `rank` values, a token id on the device; w one row.
            ffi::check(unsafe { (d.api.embed)(raw, d.w1.ty.code() as i32, d.w1.buf.ptr(), row, from.ptr().cast(), 1, d.rank as i64, w.fp()) }, "the Markov row")?;
            feat.copy_within((i * wide + c) * 4, &w, 0, d.rank * 4)?;
            let b = self.mul(&d.w2, &self.quantize(w.fp(), d.rank, 1)?, 1)?;
            // SAFETY: a row of `vocab` logits and its bias; one id written.
            unsafe {
                let y = base.fp().add(i * g.vocab);
                ffi::check((k.add)(raw, y, b.fp(), g.vocab as i64), "the Markov bias")?;
                ffi::check((d.api.argmax)(raw, y, 1, g.vocab as i64, to.ptr().cast()), "the drafted token")?;
            }
            self.arena.rewind(mark);
        }
        let cf = self.arena.f32(n)?;
        // SAFETY: conf [1][wide] . feat [n][wide].
        ffi::check(unsafe { (k.gemv_f32)(raw, d.conf.fp(), feat.fp(), cf.fp(), n as i64, 1, wide as i64) }, "the confidences")?;
        let mut t = vec![0u8; n * 4];
        toks.read(4, &mut t)?;
        let ids = t.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        Ok(ids.zip(cf.to_f32()?.into_iter().map(|x| 1.0 / (1.0 + (-x - d.conf_b).exp()))).collect())
    }
}

/// How much of a block is passed to the model: drafts up to the first whose chance of being reached and right (the product
/// of the confidences so far) is below `floor`, `max` at most
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    pub max: usize,
    pub floor: f32,
}

impl Policy {
    pub fn cut(&self, block: &[(u32, f32)]) -> usize {
        let mut p = 1.0;
        block.iter().take(self.max).take_while(|x| { p *= x.1; p >= self.floor }).count()
    }
}

impl Ergo {
    /// A prompt into the model and the drafter: the last row's logits
    pub fn draft_prompt(&self, d: &Drafter, s: &mut Session, st: &mut DraftState, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for c in tokens.chunks(self.group) {
            out = self.pass_tapped(d, s, c, 1, None)?.pop().unwrap_or_default();
            self.draft_feed(d, st, c.len())?;
        }
        Ok(out)
    }

    /// One step after `tail` (committed, not passed): a block drafted and cut by `pol`, verified in one pass with it. `pick`
    /// draws each position's token from its logits as it would without drafts, so the output is the model's own. Returns
    /// the tokens committed (the last one the next tail) and how many drafts were passed
    pub fn draft_step(&self, d: &Drafter, s: &mut Session, st: &mut DraftState, tail: u32, pol: Policy, pick: &mut dyn FnMut(&[f32]) -> u32) -> Result<(Vec<u32>, usize)> {
        let room = s.max_ctx.saturating_sub(s.pos + 1);
        let block = if pol.max == 0 || room == 0 { Vec::new() } else { self.draft(d, st, tail)? };
        let n = pol.cut(&block).min(room);
        let rows: Vec<u32> = std::iter::once(tail).chain(block[..n].iter().map(|x| x.0)).collect();
        let logits = self.pass_tapped(d, s, &rows, rows.len(), None)?;
        let mut out = Vec::with_capacity(rows.len());
        for (i, l) in logits.iter().enumerate() {
            let y = pick(l);
            out.push(y);
            if rows.get(i + 1) != Some(&y) {
                break;
            }
        }
        self.rollback_to(s, s.pos - (rows.len() - out.len()))?;
        self.draft_feed(d, st, out.len())?;
        Ok((out, n))
    }
}

#[cfg(test)]
mod tests {
    use super::Policy;

    #[test]
    fn a_block_is_cut_where_its_product_falls_below_the_floor() {
        let b = [(1, 0.9), (2, 0.8), (3, 0.5), (4, 1.0)];
        assert_eq!(Policy { max: 8, floor: 0.7 }.cut(&b), 2);
        assert_eq!(Policy { max: 1, floor: 0.0 }.cut(&b), 1);
        assert_eq!(Policy { max: 8, floor: 0.95 }.cut(&b), 0);
        assert_eq!(Policy { max: 8, floor: 0.0 }.cut(&b), 4);
    }
}
