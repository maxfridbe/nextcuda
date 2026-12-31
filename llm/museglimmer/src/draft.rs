//! The DFlash2 drafter (Meta's `dflash-Muse-Glimmer-*.gguf` beside the model; llama.cpp's src/models/dflash.cpp,
//! dflash2.cpp and the greedy walk of common/speculative.cpp): a 5-layer block-diffusion drafter. Every committed
//! position's target rows going into layers 2, 14, 26, 38, 50 go through fc and the encoder's norm into each drafter
//! layer's keys and values (its own ring of the window, NeoX rotation). A draft is one pass of a block [last token,
//! mask x 15] at the next positions over those rows and the block's own (not causal; a dynamic depthwise convolution
//! along the block around the attention and the MLP), the drafter's norm and the target's head reading positions 1..;
//! each row's 16 best by logit scored with the pick before it by the selector (logit + successor[c] . (predecessor[prev]
//! * gate(h))), the best taken - one chain. Drafts only: the verify pass decides.

use super::*;

const MASK_KEY: &str = "tokenizer.ggml.mask_token_id";
/// rows a session's drafter keeps waiting: a decode step's kept rows and a verify pass's (a tree's every node)
const LAG: usize = 48;
/// a checkpoint's drafter rows: this, then done, lag, positions kept, layers, a row's width, fc's width (u64 each)
const DF_MAGIC: &[u8; 8] = b"NSMDF001";
const DF_HEAD: usize = 8 + 6 * 8;

pub(crate) struct DLayer {
    attn_norm: DevBuf,
    attn_proj: Mat,
    attn_base: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    ffn_norm: DevBuf,
    ffn_proj: Mat,
    ffn_base: DevBuf,
    gate: Mat,
    up: Mat,
    down: Mat,
}

pub(crate) struct Draft {
    layers: Vec<DLayer>,
    pub fc: Mat,
    hnorm: DevBuf,
    norm: DevBuf,
    sel_h: Mat,
    sel_prev: Vec<u16>,
    sel_next: Vec<u16>,
    rank: usize,
    top_k: usize,
    pub taps: Vec<usize>,
    pub block: usize,
    mask: u32,
    heads: usize,
    kvh: usize,
    window: usize,
    theta: f32,
    eps: f32,
    conv_k: usize,
    conv_g: usize,
    _bufs: Vec<DevBuf>,
    pub bytes: usize,
}

/// A session's drafter rows: each layer's keys and values (a ring of the window and a pass, [slots][kv heads][128]
/// half), fc's rows of the decode steps not injected yet (16 at most), the next position to inject
pub(crate) struct DfSess {
    kc: Vec<DevBuf>,
    vc: Vec<DevBuf>,
    cap: usize,
    pub lag: usize,
    lag_acc: DevBuf,
    pub done: usize,
}

impl DfSess {
    pub fn reset(&mut self) {
        self.lag = 0;
        self.done = 0;
    }
    /// rows the drafter missed (a restored or copied session): its window refills as decode goes on
    pub fn skip_to(&mut self, pos: usize) {
        self.lag = 0;
        self.done = pos;
    }
}

/// The drafter's file: NS_MG_DRAFT, else the smallest dflash-*.gguf beside the model
pub(crate) fn find(f: &Gguf) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("NS_MG_DRAFT") {
        if p.is_empty() || p == "none" {
            return None;
        }
        return Some(p.into());
    }
    let dir = f.paths.first()?.parent()?;
    let mut best: Option<(u64, std::path::PathBuf)> = None;
    for ent in std::fs::read_dir(dir).ok()?.flatten() {
        let name = ent.file_name().to_string_lossy().to_string();
        if name.starts_with("dflash") && name.ends_with(".gguf") {
            let len = ent.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
            if best.as_ref().is_none_or(|(l, _)| len < *l) {
                best = Some((len, ent.path()));
            }
        }
    }
    best.map(|(_, p)| p)
}

fn bf16_to_q8(raw: &[u8]) -> Vec<u8> {
    let v: Vec<f32> = raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect();
    let mut out = Vec::with_capacity(v.len() / 32 * 34);
    nextcuda_gguf::quant::q8_0(&v, &mut out);
    out
}

impl Draft {
    pub(crate) fn load(path: &std::path::Path, gpu: &Arc<Gpu>, k: &'static ffi::Api, g: &Geometry, log: &mut dyn FnMut(String)) -> Result<Draft> {
        let f = Gguf::open(path).map_err(|x| e(format!("{}: {}", path.display(), x.0)))?;
        if f.architecture() != "dflash" {
            return Err(e(format!("{}: a {} file, not a DFlash drafter", path.display(), f.architecture())));
        }
        let u = |key: &str| f.arch_meta(key).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| e(format!("the drafter has no dflash.{key}")));
        let fl = |key: &str| f.arch_meta(key).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| e(format!("the drafter has no dflash.{key}")));
        let taps: Vec<usize> = f.arch_meta("target_layers").and_then(|v| v.as_array()).ok_or_else(|| e("the drafter has no dflash.target_layers"))?
            .iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect();
        if taps.is_empty() || taps.len() > MAX_TAPS || taps.iter().any(|l| *l >= g.layers) {
            return Err(e(format!("the drafter's target layers {taps:?} for {} layers", g.layers)));
        }
        let (ne, heads, kvh, head, nl) = (u("embedding_length")?, u("attention.head_count")?, u("attention.head_count_kv")?, u("attention.key_length")?,
                                          u("block_count")?);
        if ne != g.n_embd || head != 128 || heads % kvh != 0 || heads * 128 != 4096 || kvh * 128 != 1024 {
            return Err(e(format!("a drafter of {ne} with {heads} / {kvh} heads of {head}: not this model's")));
        }
        let (block, conv_k, conv_g, rank, top_k) = (u("block_size")?, u("conv_kernel_size")?, u("conv_group_size")?, u("selector_rank")?, u("selector_top_k")?);
        if !(2..=16).contains(&block) || top_k > 32 || ne % conv_g != 0 {
            return Err(e(format!("a drafter's block {block}, top {top_k}, conv group {conv_g}")));
        }
        let window = u("attention.sliding_window").unwrap_or(0);
        let mask = f.meta(MASK_KEY).and_then(|v| v.as_u64()).ok_or_else(|| e("the drafter has no mask token"))? as u32;
        let (theta, eps) = (fl("rope.freq_base")?, fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-5));
        let mut bufs = Vec::new();
        let mut bytes = 0usize;
        let mut up = |b: &[u8]| -> Result<DevBuf> {
            let d = DevBuf::new(gpu, b.len().max(4))?;
            d.write(0, b)?;
            bytes += b.len();
            let v = d.view(0, b.len().max(4))?;
            bufs.push(d);
            Ok(v)
        };
        let get = |name: &str| f.tensor(name).ok_or_else(|| e(format!("the drafter has no {name}")));
        // a matrix as stored (K-quants), or from bfloat16 to Q8_0
        let mat = |name: &str, up: &mut dyn FnMut(&[u8]) -> Result<DevBuf>| -> Result<Mat> {
            let t = get(name)?;
            if t.shape.len() != 2 {
                return Err(e(format!("the drafter's {name}: not a matrix")));
            }
            let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
            let raw = f.read(t).map_err(|x| e(x.0))?;
            let (data, ty) = if t.ty == GType::BF16 { (bf16_to_q8(&raw), GType::Q8_0) } else { (raw, t.ty) };
            // SAFETY: arithmetic only.
            if unsafe { (k.mmvq_supported)(ty.code() as c_int) } == 0 {
                return Err(e(format!("the drafter's {name}: {} (no product for it)", ty.name())));
            }
            Ok(Mat { buf: up(&data)?, ty, rows, cols })
        };
        let fl32 = |name: &str, up: &mut dyn FnMut(&[u8]) -> Result<DevBuf>| -> Result<DevBuf> {
            let t = get(name)?;
            if t.ty != GType::F32 {
                return Err(e(format!("the drafter's {name}: {} (float32 expected)", t.ty.name())));
            }
            up(&f.read(t).map_err(|x| e(x.0))?)
        };
        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let n = |p: &str| format!("blk.{l}.{p}");
            layers.push(DLayer {
                attn_norm: fl32(&n("attn_norm.weight"), &mut up)?,
                attn_proj: mat(&n("attn_conv_proj.weight"), &mut up)?,
                attn_base: fl32(&n("attn_conv_base"), &mut up)?,
                q: mat(&n("attn_q.weight"), &mut up)?,
                k: mat(&n("attn_k.weight"), &mut up)?,
                v: mat(&n("attn_v.weight"), &mut up)?,
                o: mat(&n("attn_output.weight"), &mut up)?,
                q_norm: fl32(&n("attn_q_norm.weight"), &mut up)?,
                k_norm: fl32(&n("attn_k_norm.weight"), &mut up)?,
                ffn_norm: fl32(&n("ffn_norm.weight"), &mut up)?,
                ffn_proj: mat(&n("ffn_conv_proj.weight"), &mut up)?,
                ffn_base: fl32(&n("ffn_conv_base"), &mut up)?,
                gate: mat(&n("ffn_gate.weight"), &mut up)?,
                up: mat(&n("ffn_up.weight"), &mut up)?,
                down: mat(&n("ffn_down.weight"), &mut up)?,
            });
        }
        let fc = mat("fc.weight", &mut up)?;
        if fc.cols != taps.len() * ne || fc.rows != ne {
            return Err(e(format!("the drafter's fc {} x {} for {} taps", fc.rows, fc.cols, taps.len())));
        }
        let hnorm = fl32("enc.output_norm.weight", &mut up)?;
        let norm = fl32("output_norm.weight", &mut up)?;
        let sel_h = mat("selector_hidden.weight", &mut up)?;
        drop(up);
        let book = |name: &str| -> Result<Vec<u16>> {
            let t = get(name)?;
            if t.ty != GType::BF16 || t.shape != [g.vocab as u64, rank as u64] {
                return Err(e(format!("the drafter's {name}: {} {:?}", t.ty.name(), t.shape)));
            }
            let b = f.read(t).map_err(|x| e(x.0))?;
            Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        };
        let (sel_prev, sel_next) = (book("selector_predecessor.weight")?, book("selector_successor.weight")?);
        log(format!("museglimmer DFlash2: {} ({nl} layers, block {block}, taps {taps:?}, {:.0} MiB on the card; the selector's codebooks in host memory)",
                    path.display(), bytes as f64 / (1 << 20) as f64));
        Ok(Draft { layers, fc, hnorm, norm, sel_h, sel_prev, sel_next, rank, top_k, taps, block, mask, heads, kvh, window, theta, eps, conv_k, conv_g,
                   _bufs: bufs, bytes })
    }

    /// A session's ring slots
    fn cap(&self, max_ctx: usize, chunk: usize) -> usize {
        if self.window > 0 { max_ctx.min(self.window + chunk.max(self.block)) } else { max_ctx + self.block }
    }

    pub(crate) fn session_bytes(&self, chunk: usize, n_embd: usize) -> usize {
        let cap = self.window.max(1) + chunk.max(self.block);
        2 * self.layers.len() * cap * self.kvh * 128 * 2 + LAG * n_embd * 4
    }

    pub(crate) fn session(&self, gpu: &Arc<Gpu>, max_ctx: usize, chunk: usize, n_embd: usize) -> Result<DfSess> {
        let cap = self.cap(max_ctx, chunk);
        let mut kc = Vec::new();
        let mut vc = Vec::new();
        for _ in 0..self.layers.len() {
            kc.push(DevBuf::new(gpu, cap * self.kvh * 128 * 2)?);
            vc.push(DevBuf::new(gpu, cap * self.kvh * 128 * 2)?);
        }
        Ok(DfSess { kc, vc, cap, lag: 0, lag_acc: DevBuf::new(gpu, LAG * n_embd * 4)?, done: 0 })
    }

    /// The arena a draft or an injection needs beside a pass's
    pub(crate) fn arena_bytes(&self, g: &Geometry) -> usize {
        let b = self.block;
        let ne = g.n_embd;
        let wide = self.layers.first().map_or(0, |l| l.gate.rows);
        // SAFETY: arithmetic only.
        let ff = ffi::api().map_or(0, |k| unsafe { (k.dfa_scratch)(b as i64, self.heads as i64, self.window.max(1) as i64 + b as i64) } as usize * 4);
        4 * b * (8 * ne + 2 * wide + 4 * self.heads * 128) + ff + 4 * b * g.vocab + (16 << 20)
    }
}

impl Muse {
    /// Rows `acc` [n][C] (fc's sums) into every drafter layer's keys and values at positions p0..
    fn df_inject(&self, ds: &mut DfSess, acc: &DevBuf, n: usize, p0: usize) -> Result<()> {
        let df = self.df.as_ref().unwrap();
        let k = self.k;
        let (ne, a) = (self.g.n_embd, &self.arena);
        let mk = a.mark();
        let gx = a.f32(n * ne)?;
        self.rms(acc, &df.hnorm, &gx, n, ne, df.eps)?;
        let kd = df.kvh * 128;
        let (kx, vx) = (a.f32(n * kd)?, a.f32(n * kd)?);
        let mut xq: XQ = Vec::new();
        for (l, ly) in df.layers.iter().enumerate() {
            self.matmul(&ly.k, &gx, &mut xq, n, &kx)?;
            self.matmul(&ly.v, &gx, &mut xq, n, &vx)?;
            self.rms(&kx, &ly.k_norm, &kx, n * df.kvh, 128, df.eps)?;
            // SAFETY: the rows' keys turned at their positions; then keys and values into the ring at p0..
            unsafe {
                ffi::check((k.df_rope)(self.raw(), kx.fp(), n as i64, df.kvh as i64, 128, p0 as i64, df.theta), "draft rope")?;
                ffi::check((k.df_put)(self.raw(), kx.fp(), ds.kc[l].ptr(), ds.cap as i64, p0 as i64, n as i64, kd as i64), "draft put")?;
                ffi::check((k.df_put)(self.raw(), vx.fp(), ds.vc[l].ptr(), ds.cap as i64, p0 as i64, n as i64, kd as i64), "draft put")?;
            }
        }
        a.rewind(mk);
        Ok(())
    }

    fn df_flush(&self, ds: &mut DfSess) -> Result<()> {
        if ds.lag > 0 {
            let lag_acc = ds.lag_acc.view(0, ds.lag_acc.len)?;
            self.df_inject(ds, &lag_acc, ds.lag, ds.done)?;
            ds.done += ds.lag;
            ds.lag = 0;
        }
        Ok(())
    }

    /// After a target pass of t rows at p0 (fc's sums `acc` [t][C]): a decode step's rows wait (a rollback drops some),
    /// a prompt's go in
    pub(crate) fn df_after(&self, s: &mut MSession, acc: &DevBuf, t: usize, p0: usize) -> Result<()> {
        let Some(mut ds) = s.df.take() else { return Ok(()) };
        let r = (|| -> Result<()> {
            if ds.done + ds.lag != p0 {
                // (rows the drafter missed: its drafts only worse until its window refills)
                ds.lag = 0;
                ds.done = p0 + t;
                return Ok(());
            }
            let ne = self.g.n_embd;
            if t <= LAG - 16 {
                // (the rows waiting are kept ones: a rollback came between)
                if ds.lag + t > LAG {
                    self.df_flush(&mut ds)?;
                }
                ds.lag_acc.copy_within(ds.lag * ne * 4, acc, 0, t * ne * 4)?;
                ds.lag += t;
                return Ok(());
            }
            self.df_flush(&mut ds)?;
            self.df_inject(&mut ds, acc, t, p0)?;
            ds.done = p0 + t;
            Ok(())
        })();
        s.df = Some(ds);
        r
    }

    /// After a tree's verify pass of n rows (all waiting): its kept rows `keep` (node indices, ascending) made the
    /// waiting rows' tail in order
    pub(crate) fn df_keep(&self, s: &mut MSession, keep: &[usize], n: usize) -> Result<()> {
        let Some(ds) = s.df.as_mut() else { return Ok(()) };
        if ds.lag < n {
            return Ok(());
        }
        let lag0 = ds.lag - n;
        let row = self.g.n_embd * 4;
        for (i, &j) in keep.iter().enumerate() {
            if i != j {
                ds.lag_acc.copy_within((lag0 + i) * row, &ds.lag_acc, (lag0 + j) * row, row)?;
            }
        }
        ds.lag = lag0 + keep.len();
        Ok(())
    }

    /// A session's drafter rows for a checkpoint at `pos`: each layer's keys and values over the window's last
    /// positions and the rows still waiting, so a restored conversation drafts as the one it came from did (None: a
    /// drafter without a window, or rows that do not end at `pos`)
    pub(crate) fn df_save(&self, ds: &DfSess, pos: usize) -> Result<Option<Vec<u8>>> {
        let Some(df) = self.df.as_ref() else { return Ok(None) };
        if df.window == 0 || ds.done + ds.lag != pos {
            return Ok(None);
        }
        let (kd, ne, nl) = (df.kvh * 128, self.g.n_embd, df.layers.len());
        let row = kd * 2;
        // (a draft at p reads p - window + 1 ..; later drafts read only later rows)
        let n = ds.done.min(df.window).min(ds.cap);
        let lo = ds.done - n;
        let mut b = Vec::with_capacity(DF_HEAD + 2 * nl * n * row + ds.lag * ne * 4);
        b.extend_from_slice(DF_MAGIC);
        for v in [ds.done, ds.lag, n, nl, kd, ne] {
            b.extend_from_slice(&(v as u64).to_le_bytes());
        }
        for l in 0..nl {
            for c in [&ds.kc[l], &ds.vc[l]] {
                let at = b.len();
                b.resize(at + n * row, 0);
                for (p, m) in runs(lo, ds.done, ds.cap, usize::MAX) {
                    let o = at + (p - lo) * row;
                    c.read((p % ds.cap) * row, &mut b[o..o + m * row])?;
                }
            }
        }
        if ds.lag > 0 {
            let at = b.len();
            b.resize(at + ds.lag * ne * 4, 0);
            ds.lag_acc.read(0, &mut b[at..])?;
        }
        Ok(Some(b))
    }

    /// `df_save`'s rows back into a session at `pos`; false (nothing written) for rows of another drafter, shape or
    /// position
    pub(crate) fn df_restore(&self, ds: &mut DfSess, b: &[u8], pos: usize) -> Result<bool> {
        let Some(df) = self.df.as_ref() else { return Ok(false) };
        if b.len() < DF_HEAD || &b[..8] != DF_MAGIC {
            return Ok(false);
        }
        let h: Vec<usize> = b[8..DF_HEAD].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as usize).collect();
        let (done, lag, n, nl, kd, ne) = (h[0], h[1], h[2], h[3], h[4], h[5]);
        let row = kd * 2;
        if done.checked_add(lag) != Some(pos) || nl != df.layers.len() || kd != df.kvh * 128 || ne != self.g.n_embd || n > done || n > ds.cap
            || lag > LAG || Some(b.len()) != (2 * nl * n).checked_mul(row).and_then(|x| x.checked_add(DF_HEAD + lag * ne * 4)) {
            return Ok(false);
        }
        let lo = done - n;
        let mut at = DF_HEAD;
        for l in 0..nl {
            for c in [&ds.kc[l], &ds.vc[l]] {
                for (p, m) in runs(lo, done, ds.cap, usize::MAX) {
                    let o = at + (p - lo) * row;
                    c.write((p % ds.cap) * row, &b[o..o + m * row])?;
                }
                at += n * row;
            }
        }
        if lag > 0 {
            ds.lag_acc.write(0, &b[at..])?;
        }
        ds.done = done;
        ds.lag = lag;
        Ok(true)
    }

    /// A session's drafter rows into another's at `pos` (a copied session), on the card; false: not copied
    pub(crate) fn df_copy(&self, dst: &mut DfSess, src: &DfSess, pos: usize) -> Result<bool> {
        let Some(df) = self.df.as_ref() else { return Ok(false) };
        if df.window == 0 || src.done + src.lag != pos {
            return Ok(false);
        }
        let row = df.kvh * 128 * 2;
        let n = src.done.min(df.window).min(src.cap).min(dst.cap);
        let lo = src.done - n;
        for l in 0..df.layers.len() {
            for (d, s) in [(&dst.kc[l], &src.kc[l]), (&dst.vc[l], &src.vc[l])] {
                for (p, m) in runs(lo, src.done, dst.cap, src.cap) {
                    d.copy_within((p % dst.cap) * row, s, (p % src.cap) * row, m * row)?;
                }
            }
        }
        if src.lag > 0 {
            dst.lag_acc.copy_within(0, &src.lag_acc, 0, src.lag * self.g.n_embd * 4)?;
        }
        dst.done = src.done;
        dst.lag = src.lag;
        Ok(true)
    }

    /// The drafter's chain after the committed token x (position s.pos): its picks at positions 1.. of the block
    pub(crate) fn df_draft(&self, s: &mut MSession, x: u32) -> Result<Vec<u32>> {
        Ok(self.df_lattice(s, x)?.map(|l| self.lattice(&l).walk(x)).unwrap_or_default())
    }

    /// The selector's lattice over a block's rows
    pub(crate) fn lattice<'a>(&'a self, r: &DraftRows) -> tree::Lattice<'a> {
        let df = self.df.as_ref().unwrap();
        tree::Lattice { nd: r.nd, k: df.top_k, rank: df.rank, cands: r.cands.clone(), unary: r.unary.clone(), gate: r.gate.clone(), prev: &df.sel_prev, next: &df.sel_next }
    }

    /// The drafter's block after the committed token x (position s.pos): its rows' candidates (None: no drafter, no
    /// room, or its rows behind)
    pub(crate) fn df_lattice(&self, s: &mut MSession, x: u32) -> Result<Option<DraftRows>> {
        let Some(df) = &self.df else { return Ok(None) };
        let p = s.pos;
        if p + df.block > s.max_ctx {
            return Ok(None);
        }
        let Some(mut ds) = s.df.take() else { return Ok(None) };
        let _w = self.work.lock().unwrap();
        self.arena.reset();
        let r = self.df_draft_on(&mut ds, x, p);
        s.df = Some(ds);
        r
    }

    fn df_draft_on(&self, ds: &mut DfSess, x: u32, p: usize) -> Result<Option<DraftRows>> {
        let df = self.df.as_ref().unwrap();
        let k = self.k;
        let (ne, a) = (self.g.n_embd, &self.arena);
        self.df_flush(ds)?;
        if ds.done != p {
            return Ok(None);
        }
        let b = df.block;
        let nd = self.drafts.min(b - 1).max(1);
        let toks: Vec<u32> = std::iter::once(x).chain(std::iter::repeat_n(df.mask, b - 1)).collect();
        self.prof.begin("draft", b);
        self.pm("d.embed");
        let xs = self.embed(&toks)?;
        let (qd, kd) = (df.heads * 128, df.kvh * 128);
        // the rows the block sees: row 0's window (the later rows see a few keys more than llama.cpp's would)
        let lo = if df.window > 0 { p.saturating_sub(df.window - 1) } else { 0 };
        // SAFETY: arithmetic only.
        let scratch_n = unsafe { (k.dfa_scratch)(b as i64, df.heads as i64, (p - lo) as i64) } as usize;
        let scratch = a.f32(scratch_n.max(64))?;
        let mk = a.mark();
        let scale = 1.0 / 128f32.sqrt();
        let (cg, ck) = (df.conv_g as i64, df.conv_k as i64);
        for (l, ly) in df.layers.iter().enumerate() {
            a.rewind(mk);
            let nn = a.f32(b * ne)?;
            self.pm("d.small");
            self.rms(&xs, &ly.attn_norm, &nn, b, ne, df.eps)?;
            let dyn_ = a.f32(b * ly.attn_proj.rows)?;
            self.pm("d.proj");
            self.matmul(&ly.attn_proj, &nn, &mut Vec::new(), b, &dyn_)?;
            self.pm("d.small");
            let c0 = a.f32(b * ne)?;
            // SAFETY: the block's rows [b][C], its dynamic kernels [b][proj rows], the bases [2][K][C].
            ffi::check(unsafe { (k.df_conv)(self.raw(), nn.fp(), dyn_.fp(), ly.attn_proj.rows as i64, ly.attn_base.fp(), 0, c0.fp(), b as i64, ne as i64, cg, ck) },
                       "draft conv")?;
            let (q, kx, vx) = (a.f32(b * qd)?, a.f32(b * kd)?, a.f32(b * kd)?);
            let mut xq: XQ = Vec::new();
            self.pm("d.qkv");
            self.matmul(&ly.q, &c0, &mut xq, b, &q)?;
            self.matmul(&ly.k, &c0, &mut xq, b, &kx)?;
            self.matmul(&ly.v, &c0, &mut xq, b, &vx)?;
            self.pm("d.small");
            self.rms(&q, &ly.q_norm, &q, b * df.heads, 128, df.eps)?;
            self.rms(&kx, &ly.k_norm, &kx, b * df.kvh, 128, df.eps)?;
            let att = a.f32(b * qd)?;
            self.pm("d.attn");
            // SAFETY: the block's heads turned at p..; the attention over the ring's rows lo..p and the block's own.
            unsafe {
                ffi::check((k.df_rope)(self.raw(), q.fp(), b as i64, df.heads as i64, 128, p as i64, df.theta), "draft rope")?;
                ffi::check((k.df_rope)(self.raw(), kx.fp(), b as i64, df.kvh as i64, 128, p as i64, df.theta), "draft rope")?;
                self.pm("d.attn2");
                ffi::check((if self.df_tc { k.dfa_tc } else { k.dfa })(self.raw(), q.fp(), ds.kc[l].ptr(), ds.vc[l].ptr(), ds.cap as i64, lo as i64, p as i64, kx.fp(), vx.fp(), att.fp(), b as i64,
                                   df.heads as i64, df.kvh as i64, scale, scratch.fp()), "draft attention")?;
            }
            let o = a.f32(b * ne)?;
            self.pm("d.o");
            self.matmul(&ly.o, &att, &mut Vec::new(), b, &o)?;
            self.pm("d.small");
            let c1 = a.f32(b * ne)?;
            // SAFETY: as above, side 1; then the residual.
            ffi::check(unsafe { (k.df_conv)(self.raw(), o.fp(), dyn_.fp(), ly.attn_proj.rows as i64, ly.attn_base.fp(), 1, c1.fp(), b as i64, ne as i64, cg, ck) },
                       "draft conv")?;
            self.add(&xs, &c1, b * ne)?;
            let fx = a.f32(b * ne)?;
            self.rms(&xs, &ly.ffn_norm, &fx, b, ne, df.eps)?;
            let dyn2 = a.f32(b * ly.ffn_proj.rows)?;
            self.pm("d.proj");
            self.matmul(&ly.ffn_proj, &fx, &mut Vec::new(), b, &dyn2)?;
            self.pm("d.small");
            let f0 = a.f32(b * ne)?;
            // SAFETY: as above, the MLP's side 0.
            ffi::check(unsafe { (k.df_conv)(self.raw(), fx.fp(), dyn2.fp(), ly.ffn_proj.rows as i64, ly.ffn_base.fp(), 0, f0.fp(), b as i64, ne as i64, cg, ck) },
                       "draft conv")?;
            let (gt, u) = (a.f32(b * ly.gate.rows)?, a.f32(b * ly.up.rows)?);
            let mut xq4: XQ = Vec::new();
            self.pm("d.gu");
            self.matmul(&ly.gate, &f0, &mut xq4, b, &gt)?;
            self.matmul(&ly.up, &f0, &mut xq4, b, &u)?;
            self.pm("d.small");
            // SAFETY: b x n_ff floats each; the result over the gate.
            ffi::check(unsafe { (k.swiglu)(self.raw(), gt.fp(), u.fp(), gt.fp(), (b * ly.gate.rows) as i64, f32::INFINITY) }, "draft swiglu")?;
            let d = a.f32(b * ne)?;
            self.pm("d.down");
            self.matmul(&ly.down, &gt, &mut Vec::new(), b, &d)?;
            self.pm("d.small");
            let c2 = a.f32(b * ne)?;
            // SAFETY: as above, side 1; the residual.
            ffi::check(unsafe { (k.df_conv)(self.raw(), d.fp(), dyn2.fp(), ly.ffn_proj.rows as i64, ly.ffn_base.fp(), 1, c2.fp(), b as i64, ne as i64, cg, ck) },
                       "draft conv")?;
            self.add(&xs, &c2, b * ne)?;
        }
        a.rewind(mk);
        // rows 1..=nd: the drafter's norm, the target's head (its raw logits: the drafter's file sets no multiplier or
        // cap, as llama.cpp reads it), each row's top candidates, the selector's walk
        let hn = a.f32(nd * ne)?;
        self.rms(&xs.view(ne * 4, nd * ne * 4)?, &df.norm, &hn, nd, ne, df.eps)?;
        let v = self.g.vocab;
        let logits = a.f32(nd * v)?;
        let mut xq_h: XQ = Vec::new();
        self.pm("d.head");
        self.matmul(&self.out, &hn, &mut xq_h, nd, &logits)?;
        let gate = a.f32(nd * df.rank)?;
        self.pm("d.sel");
        self.matmul(&df.sel_h, &hn, &mut xq_h, nd, &gate)?;
        self.pm("d.topk");
        let tk = df.top_k;
        let idx = a.bytes(nd * tk * 4)?;
        let val = a.f32(nd * tk)?;
        if self.dtop {
            // SAFETY: arithmetic only; then logits [nd][vocab] -> each row's tk best (int32) and their logits.
            let ts = a.f32(unsafe { (k.dtop_scratch)(nd as i64, v as i64) }.max(1) as usize)?;
            ffi::check(unsafe { (k.dtop)(self.raw(), logits.fp(), nd as i64, v as i64, tk as i64, idx.ptr().cast(), val.fp(), ts.fp()) }, "draft top")?;
        } else {
            // SAFETY: arithmetic only; then logits [nd][vocab] -> each row's tk best (int32), their logits.
            let ts = a.f32(unsafe { (k.topk_scratch)(nd as i64, tk as i64) }.max(1) as usize)?;
            ffi::check(unsafe { (k.topk)(self.raw(), logits.fp(), nd as i64, v as i64, tk as i64, idx.ptr().cast(), ts.fp()) }, "draft top")?;
            ffi::check(unsafe { (k.pick)(self.raw(), logits.fp(), idx.ptr().cast(), val.fp(), nd as i64, v as i64, tk as i64) }, "draft pick")?;
        }
        self.prof.end(self.raw());
        let mut ib = vec![0u8; nd * tk * 4];
        idx.read(0, &mut ib)?;
        let cands: Vec<i32> = ib.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Some(DraftRows { nd, cands, unary: val.to_f32()?, gate: gate.to_f32()? }))
    }
}

/// A drafter block's rows: nd rows of top_k candidates (token ids), their logits, each row's selector gate
pub(crate) struct DraftRows {
    pub nd: usize,
    pub cands: Vec<i32>,
    pub unary: Vec<f32>,
    pub gate: Vec<f32>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn walk_takes_the_selector_into_account() {
        // vocab 4, rank 2; the anchor's predecessor code [1, 0], gate [1, 1]: candidate 2's successor [5, 0] adds 5
        let prev = [0x3f80u16, 0, 0x3f80, 0, 0x3f80, 0, 0x3f80, 0]; // 1.0 in bf16
        let next = [0, 0, 0, 0, 0x40a0, 0, 0, 0]; // token 2: 5.0
        let l = crate::tree::Lattice { nd: 1, k: 2, rank: 2, cands: vec![1, 2], unary: vec![3.0, 0.0], gate: vec![1.0, 1.0], prev: &prev, next: &next };
        let out = l.walk(0);
        assert_eq!(out, vec![2]);
    }
}
