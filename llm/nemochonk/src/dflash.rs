//! The DFlash2 drafter (NS_NC_DFLASH: TensorFold/NemoChonk-Nano-95B-A7B-DFlash2's directory): a 5-layer block-diffusion
//! drafter (after llama.cpp's src/models/dflash.cpp, dflash2.cpp). Every committed position's trunk readouts after blocks
//! 0, 10, 19, 29, 39 go through fc and hidden_norm into each drafter layer's keys and values ("injection"); a draft is
//! one pass of a block [last token, mask x 15] at the next positions over those rows and its own (not causal, a dynamic
//! depthwise convolution along the block around the attention and the MLP), the target's head reading positions 1.. .
//! The weights in Q8_0 on the card (made from the bfloat16 file at load). Drafts only: the verify pass decides.

use super::*;
use nextcuda_gguf::safetensors::SafeTensors;

const BLOCK: usize = 16;
const MASK: u32 = 999;
const TAPS: [usize; 5] = [0, 10, 19, 29, 39];
const WINDOW: usize = 4096;
const HEADS: usize = 24;
const KVH: usize = 8;
const HD: usize = 128;
const THETA: f32 = 10000.0;
const EPS: f32 = 1e-6;
const CHUNK: usize = 256;

pub(crate) struct DfLayer {
    an: DevBuf,
    fnorm: DevBuf,
    acp: Mat,
    acb: DevBuf,
    mcp: Mat,
    mcb: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    qn: DevBuf,
    kn: DevBuf,
    gate: Mat,
    up: Mat,
    down: Mat,
}

pub(crate) struct Df {
    layers: Vec<DfLayer>,
    /// fc's five column blocks (one a tap)
    fc: Vec<Mat>,
    hnorm: DevBuf,
    norm: DevBuf,
    /// the candidate selector: its gate [256][C] on the card, its codebooks [vocab][256] (bfloat16) on the host
    sel_h: Mat,
    sel_prev: Vec<u16>,
    sel_next: Vec<u16>,
    /// NS_NC_DF_SEL=0: the logits' best alone
    sel: bool,
    /// NS_NC_DF_NOCTX=1: skip context rows in drafter attention (cached at load)
    noctx: bool,
    _bufs: Vec<DevBuf>,
    pub bytes: usize,
    /// the readout: 0 the streams' mean, 1 the head's read weights, 2 the head's read and norm
    tap_mode: u8,
    /// positions of a block the head reads (drafts at most), the verify width's threshold
    pub max: usize,
    pub tau: f32,
}

/// A session's drafter rows: each layer's keys and values (layers 0..3 a ring of WINDOW, layer 4 all), fc's sums of the
/// positions not injected yet (a decode step's, 16 at most), the next position to inject
pub(crate) struct DfSess {
    kc: Vec<DevBuf>,
    vc: Vec<DevBuf>,
    cap: Vec<usize>,
    pub lag: usize,
    lag_acc: DevBuf,
    pub done: usize,
}

fn bf_q8(st: &SafeTensors, name: &str) -> Result<(Vec<u8>, usize, usize)> {
    let t = st.need(name).map_err(|x| e(x.0))?;
    let (rows, cols) = (t.shape[0] as usize, t.shape.iter().skip(1).product::<u64>() as usize);
    let v = st.f32(name).map_err(|x| e(x.0))?;
    Ok((mtp::q8_0(&v), rows, cols))
}

impl Df {
    pub(crate) fn load(dir: &std::path::Path, gpu: &Arc<Gpu>, k: &'static ffi::Api, g: &Geometry, log: &mut dyn FnMut(String)) -> Result<Df> {
        ffi::dfk()?;
        let st = SafeTensors::open(&dir.join("model.safetensors")).map_err(|x| e(format!("{}: {}", dir.display(), x.0)))?;
        if g.n_embd != 3072 || g.layers != 40 {
            return Err(e("DFlash2: a drafter for NemoChonk-Nano (3072 wide, 40 layers)"));
        }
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
        let mut mat = |name: &str| -> Result<Mat> {
            let (q, rows, cols) = bf_q8(&st, name)?;
            // SAFETY: arithmetic only.
            if unsafe { (k.mmvq_supported)(GType::Q8_0.code() as c_int) } == 0 {
                return Err(e("DFlash2: no Q8_0 product"));
            }
            Ok(Mat { buf: up(&q)?, ty: GType::Q8_0, rows, cols })
        };
        // (the borrow of `up` by `mat` ends before the float tensors)
        let mut mats = std::collections::HashMap::new();
        for l in 0..5 {
            for n in ["attention_conv.kernel_projection", "mlp_conv.kernel_projection", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                      "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                let name = format!("layers.{l}.{n}.weight");
                mats.insert(name.clone(), mat(&name)?);
            }
        }
        // fc [3072][15360]: five [3072][3072] blocks of columns
        let fcv = st.f32("fc.weight").map_err(|x| e(x.0))?;
        let mut fc_blocks = Vec::new();
        for j in 0..5 {
            let mut blk = Vec::with_capacity(3072 * 3072);
            for r in 0..3072 {
                blk.extend_from_slice(&fcv[r * 15360 + j * 3072..r * 15360 + (j + 1) * 3072]);
            }
            fc_blocks.push(mtp::q8_0(&blk));
        }
        let sel_h = mat("candidate_selector.hidden_projection.weight")?;
        drop(mat);
        let book = |name: &str| -> Result<Vec<u16>> {
            let t = st.need(name).map_err(|x| e(x.0))?;
            if t.dtype != "BF16" || t.shape != [262144, 256] {
                return Err(e(format!("DFlash2: {name} {} {:?}", t.dtype, t.shape)));
            }
            let b = st.read(t).map_err(|x| e(x.0))?;
            Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        };
        let (sel_prev, sel_next) = (book("candidate_selector.predecessor_codebook")?, book("candidate_selector.successor_codebook")?);
        let mut fc = Vec::new();
        for b in &fc_blocks {
            fc.push(Mat { buf: up(b)?, ty: GType::Q8_0, rows: 3072, cols: 3072 });
        }
        let mut fl = |name: &str| -> Result<DevBuf> {
            let v = st.f32(name).map_err(|x| e(x.0))?;
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            up(&b)
        };
        let mut layers = Vec::new();
        for l in 0..5 {
            let n = |p: &str| format!("layers.{l}.{p}");
            let mut take = |p: &str| mats.remove(&n(&format!("{p}.weight"))).ok_or_else(|| e(format!("DFlash2: {p}")));
            let (acp, mcp, q, kk, v, o, gate, upm, down) = (take("attention_conv.kernel_projection")?, take("mlp_conv.kernel_projection")?,
                                                             take("self_attn.q_proj")?, take("self_attn.k_proj")?, take("self_attn.v_proj")?,
                                                             take("self_attn.o_proj")?, take("mlp.gate_proj")?, take("mlp.up_proj")?, take("mlp.down_proj")?);
            layers.push(DfLayer {
                an: fl(&n("input_layernorm.weight"))?,
                fnorm: fl(&n("post_attention_layernorm.weight"))?,
                acb: fl(&n("attention_conv.base_kernel"))?,
                mcb: fl(&n("mlp_conv.base_kernel"))?,
                qn: fl(&n("self_attn.q_norm.weight"))?,
                kn: fl(&n("self_attn.k_norm.weight"))?,
                acp,
                mcp,
                q,
                k: kk,
                v,
                o,
                gate,
                up: upm,
                down,
            });
        }
        let hnorm = fl("hidden_norm.weight")?;
        let norm = fl("norm.weight")?;
        drop(fl);
        drop(up);
        let tap_mode = match std::env::var("NS_NC_DF_TAP").as_deref() {
            Ok("mean") => 0,
            Ok("head") => 1,
            _ => 2,
        };
        log(format!("nemochonk DFlash2: {} ({:.0} MiB of Q8_0 weights on the card, readout {})", dir.display(), bytes as f64 / (1 << 20) as f64,
                    ["mean", "head", "head+norm"][tap_mode as usize]));
        Ok(Df { layers, fc, hnorm, norm, sel_h, sel_prev, sel_next, sel: std::env::var("NS_NC_DF_SEL").map_or(true, |v| v != "0"),
                noctx: std::env::var("NS_NC_DF_NOCTX").is_ok_and(|v| v == "1"), _bufs: bufs, bytes, tap_mode, max: env_usize("NS_NC_DF_MAX").unwrap_or(4).clamp(1, 7),
                tau: std::env::var("NS_NC_DF_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3) })
    }
}

impl Nc {
    pub(crate) fn df_session(&self, own: usize) -> Result<DfSess> {
        let mut kc = Vec::new();
        let mut vc = Vec::new();
        let mut cap = Vec::new();
        for l in 0..5 {
            let c = if l < 4 { WINDOW.min(own) } else { own };
            kc.push(DevBuf::new(&self.gpu, c * KVH * HD * 2)?);
            vc.push(DevBuf::new(&self.gpu, c * KVH * HD * 2)?);
            cap.push(c);
        }
        Ok(DfSess { kc, vc, cap, lag: 0, lag_acc: DevBuf::new(&self.gpu, 16 * self.g.n_embd * 4)?, done: 0 })
    }

    /// Whether layer l's output is a drafter tap: fc's block for it times the readout of the streams x [t][C][3] added
    /// into acc [t][C]
    pub(crate) fn df_tap(&self, l: usize, x: &DevBuf, t: usize, acc: &DevBuf) -> Result<()> {
        let Some(df) = &self.df else { return Ok(()) };
        let Some(j) = TAPS.iter().position(|&x| x == l) else { return Ok(()) };
        let (ne, a) = (self.g.n_embd, &self.arena);
        let dk = ffi::dfk()?;
        let mk = a.mark();
        let y = a.f32(t * ne)?;
        let hr = self.head_read;
        match df.tap_mode {
            // SAFETY: the streams [t][C][3] into y [t][C].
            0 => ffi::check(unsafe { (dk.tap)(self.raw(), x.fp(), 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, y.fp(), t as i64, ne as i64) }, "tap")?,
            1 => ffi::check(unsafe { (dk.tap)(self.raw(), x.fp(), hr[0], hr[1], hr[2], y.fp(), t as i64, ne as i64) }, "tap")?,
            _ => self.hc_read(x, &hr, &self.out_norm, &y, t)?,
        }
        let p = a.f32(t * ne)?;
        self.mm(&df.fc[j], &y, &mut Vec::new(), t, &p)?;
        // SAFETY: t x C floats.
        ffi::check(unsafe { (self.k.add2)(self.raw(), acc.fp(), p.fp(), acc.fp(), (t * ne) as i64) }, "add")?;
        a.rewind(mk);
        Ok(())
    }

    /// Rows `acc` [n][C] (fc's sums) into every drafter layer's keys and values at positions p0..
    fn df_inject(&self, ds: &mut DfSess, acc: &DevBuf, n: usize, p0: usize) -> Result<()> {
        let df = self.df.as_ref().unwrap();
        let dk = ffi::dfk()?;
        let (ne, a) = (self.g.n_embd, &self.arena);
        let mk = a.mark();
        let gx = a.f32(n * ne)?;
        self.rms_eps(acc, &df.hnorm, &gx, n, ne, EPS)?;
        let (kx, vx) = (a.f32(n * KVH * HD)?, a.f32(n * KVH * HD)?);
        let mut xq: XQ = Vec::new();
        for (l, ly) in df.layers.iter().enumerate() {
            self.mm(&ly.k, &gx, &mut xq, n, &kx)?;
            self.mm(&ly.v, &gx, &mut xq, n, &vx)?;
            self.rms_eps(&kx, &ly.kn, &kx, n * KVH, HD, EPS)?;
            // SAFETY: rows of the pass into the ring caches; the keys rotated at their positions (no rotation in layer 4).
            unsafe {
                if l < 4 {
                    ffi::check((dk.rope)(self.raw(), kx.fp(), n as i64, KVH as i64, HD as i64, p0 as i64, THETA), "rope")?;
                }
                ffi::check((dk.put)(self.raw(), kx.fp(), ds.kc[l].ptr(), ds.cap[l] as i64, p0 as i64, n as i64, (KVH * HD) as i64), "put")?;
                ffi::check((dk.put)(self.raw(), vx.fp(), ds.vc[l].ptr(), ds.cap[l] as i64, p0 as i64, n as i64, (KVH * HD) as i64), "put")?;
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

    /// After a trunk pass of t rows at p0 (fc's sums `acc` [t][C]): a decode step's rows wait (a rollback drops some),
    /// a prompt's go in
    pub(crate) fn df_after(&self, s: &mut NSession, acc: &DevBuf, t: usize, p0: usize) -> Result<()> {
        let Some(mut ds) = s.df.take() else { return Ok(()) };
        let r = (|| -> Result<()> {
            if ds.done + ds.lag != p0 || p0 + t > s.own {
                // (rows the drafter missed - a restored or copied session, or past its rows: its drafts only worse)
                ds.lag = 0;
                ds.done = p0 + t;
                return Ok(());
            }
            let ne = self.g.n_embd;
            if t <= 8 && ds.lag + t <= 16 {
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

    /// The drafter's block after the committed token x (position s.pos): its picks at positions 1..max of the block and
    /// their probabilities (the head on the first NS_NC_MTP_VOCAB rows)
    pub(crate) fn df_draft(&self, s: &mut NSession, x: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        let p = s.pos;
        if s.long || p + BLOCK > s.own {
            return Ok((Vec::new(), Vec::new()));
        }
        let Some(mut ds) = s.df.take() else { return Ok((Vec::new(), Vec::new())) };
        let r = self.df_draft_on(&mut ds, x, p);
        s.df = Some(ds);
        r
    }

    fn df_draft_on(&self, ds: &mut DfSess, x: u32, p: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let df = self.df.as_ref().unwrap();
        let dk = ffi::dfk()?;
        let (ne, k, a) = (self.g.n_embd, self.k, &self.arena);
        a.reset();
        self.df_flush(ds)?;
        if ds.done != p {
            return Ok((Vec::new(), Vec::new()));
        }
        let b = BLOCK;
        let toks: Vec<u32> = std::iter::once(x).chain(std::iter::repeat_n(MASK, b - 1)).collect();
        let x0 = self.embed(&toks)?;
        let xs = a.f32(b * ne)?;
        xs.copy_within(0, &x0, 0, b * ne * 4)?;
        let scratch_n = unsafe { (dk.attn_scratch)(b as i64, HEADS as i64, KVH as i64, p as i64, CHUNK as i64) } as usize;
        let scratch = a.bytes(scratch_n.max(256))?;
        let mk = a.mark();
        let scale = 1.0 / (HD as f32).sqrt();
        for (l, ly) in df.layers.iter().enumerate() {
            a.rewind(mk);
            let mut xq: XQ = Vec::new();
            let nn = a.f32(b * ne)?;
            self.rms_eps(&xs, &ly.an, &nn, b, ne, EPS)?;
            let dyn_ = a.f32(b * ly.acp.rows)?;
            self.mm(&ly.acp, &nn, &mut xq, b, &dyn_)?;
            let c0 = a.f32(b * ne)?;
            let (q, kx, vx) = (a.f32(b * HEADS * HD)?, a.f32(b * KVH * HD)?, a.f32(b * KVH * HD)?);
            let att = a.f32(b * HEADS * HD)?;
            let (lo, cap) = if l < 4 { (p.saturating_sub(WINDOW - b), ds.cap[l]) } else { (0, ds.cap[l]) };
            // (NS_NC_DF_NOCTX=1, a check: no context rows)
            let lo = if df.noctx { p } else { lo };
            // SAFETY: the block's rows [b][C], its dynamic kernels [b][1536], the bases [2][4][C]; then its heads.
            unsafe {
                ffi::check((dk.conv)(self.raw(), nn.fp(), dyn_.fp(), ly.acp.rows as i64, ly.acb.fp(), 0, c0.fp(), b as i64, ne as i64, 16, 4), "conv")?;
            }
            let mut xq2: XQ = Vec::new();
            self.mm(&ly.q, &c0, &mut xq2, b, &q)?;
            self.mm(&ly.k, &c0, &mut xq2, b, &kx)?;
            self.mm(&ly.v, &c0, &mut xq2, b, &vx)?;
            self.rms_eps(&q, &ly.qn, &q, b * HEADS, HD, EPS)?;
            self.rms_eps(&kx, &ly.kn, &kx, b * KVH, HD, EPS)?;
            // SAFETY: as above; the attention over the cache's rows lo..p and the block's own.
            unsafe {
                if l < 4 {
                    ffi::check((dk.rope)(self.raw(), q.fp(), b as i64, HEADS as i64, HD as i64, p as i64, THETA), "rope")?;
                    ffi::check((dk.rope)(self.raw(), kx.fp(), b as i64, KVH as i64, HD as i64, p as i64, THETA), "rope")?;
                }
                ffi::check((dk.attn)(self.raw(), q.fp(), ds.kc[l].ptr(), ds.vc[l].ptr(), cap as i64, lo as i64, p as i64, kx.fp(), vx.fp(), att.fp(), b as i64,
                                     HEADS as i64, KVH as i64, scale, scratch.ptr().cast(), CHUNK as i64), "attention")?;
            }
            let o = a.f32(b * ne)?;
            self.mm(&ly.o, &att, &mut Vec::new(), b, &o)?;
            let c1 = a.f32(b * ne)?;
            // SAFETY: as above, side 1; then the residual.
            unsafe {
                ffi::check((dk.conv)(self.raw(), o.fp(), dyn_.fp(), ly.acp.rows as i64, ly.acb.fp(), 1, c1.fp(), b as i64, ne as i64, 16, 4), "conv")?;
                ffi::check((k.add2)(self.raw(), xs.fp(), c1.fp(), xs.fp(), (b * ne) as i64), "add")?;
            }
            let fx = a.f32(b * ne)?;
            self.rms_eps(&xs, &ly.fnorm, &fx, b, ne, EPS)?;
            let dyn2 = a.f32(b * ly.mcp.rows)?;
            let mut xq3: XQ = Vec::new();
            self.mm(&ly.mcp, &fx, &mut xq3, b, &dyn2)?;
            let f0 = a.f32(b * ne)?;
            // SAFETY: as above, the MLP's side 0.
            unsafe {
                ffi::check((dk.conv)(self.raw(), fx.fp(), dyn2.fp(), ly.mcp.rows as i64, ly.mcb.fp(), 0, f0.fp(), b as i64, ne as i64, 16, 4), "conv")?;
            }
            let (gt, u) = (a.f32(b * ly.gate.rows)?, a.f32(b * ly.up.rows)?);
            let mut xq4: XQ = Vec::new();
            self.mm(&ly.gate, &f0, &mut xq4, b, &gt)?;
            self.mm(&ly.up, &f0, &mut xq4, b, &u)?;
            // SAFETY: b x 12288 floats.
            ffi::check(unsafe { (dk.silu_mul)(self.raw(), gt.fp(), u.fp(), (b * ly.gate.rows) as i64) }, "silu")?;
            let d = a.f32(b * ne)?;
            self.mm(&ly.down, &gt, &mut Vec::new(), b, &d)?;
            let c2 = a.f32(b * ne)?;
            // SAFETY: as above, side 1; the residual.
            unsafe {
                ffi::check((dk.conv)(self.raw(), d.fp(), dyn2.fp(), ly.mcp.rows as i64, ly.mcb.fp(), 1, c2.fp(), b as i64, ne as i64, 16, 4), "conv")?;
                ffi::check((k.add2)(self.raw(), xs.fp(), c2.fp(), xs.fp(), (b * ne) as i64), "add")?;
            }
        }
        a.rewind(mk);
        // the head on positions 1..=max
        let m = df.max.min(b - 1);
        let hn = a.f32(m * ne)?;
        self.rms_eps(&xs.view(ne * 4, m * ne * 4)?, &df.norm, &hn, m, ne, EPS)?;
        let n = self.mtp_vocab.min(self.g.vocab);
        let rb = self.out.ty.bytes(self.out.cols as u64).ok_or_else(|| e("the head's row size"))? as usize;
        let head = Mat { buf: self.out.buf.view(0, n * rb)?, ty: self.out.ty, rows: n, cols: self.out.cols };
        let logits = a.f32(m * n)?;
        let gate = a.f32(m * 256)?;
        let mut xq_h: XQ = Vec::new();
        self.mm(&head, &hn, &mut xq_h, m, &logits)?;
        self.mm(&df.sel_h, &hn, &mut xq_h, m, &gate)?;
        let v = logits.to_f32()?;
        // the selector: each position's top 32 by logit, scored with the pick before it (the anchor for the first):
        // logit + successor[c] . (predecessor[prev] * gate(h)); the best taken, its probability the scores' softmax at it
        let gate = gate.to_f32()?;
        let bf = |x: u16| f32::from_bits((x as u32) << 16);
        let (mut toks, mut probs) = (Vec::new(), Vec::new());
        let mut prev = x as usize;
        for (r, row) in v.chunks(n).enumerate() {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.select_nth_unstable_by(31, |&i, &j| row[j].total_cmp(&row[i]));
            let cand = &idx[..32];
            let pg: Vec<f32> = (0..256).map(|i| bf(df.sel_prev[prev * 256 + i]) * gate[r * 256 + i]).collect();
            let sc: Vec<f32> = cand.iter().map(|&c| row[c] + if df.sel { (0..256).map(|i| bf(df.sel_next[c * 256 + i]) * pg[i]).sum::<f32>() } else { 0.0 }).collect();
            let (mut bi, mut bv) = (0usize, f32::MIN);
            for (i, &x) in sc.iter().enumerate() {
                if x > bv {
                    bv = x;
                    bi = i;
                }
            }
            let z: f32 = sc.iter().map(|&x| (x - bv).exp()).sum();
            toks.push(cand[bi] as u32);
            probs.push(1.0 / z);
            prev = cand[bi];
        }
        Ok((toks, probs))
    }
}

impl Nc {
    /// A decode step's drafts and how many were kept (NS_NC_TIMES: printed every 64 steps)
    pub(crate) fn draft_stat(&self, made: usize, kept: usize) {
        if !self.times.on {
            return;
        }
        let mut st = self.draft_stats.lock().unwrap();
        st.0 += 1;
        st.1 += made as u64;
        st.2 += kept as u64;
        st.3[kept.min(7)] += 1;
        st.4[made.min(7)] += 1;
        if st.0 % 64 == 0 {
            eprintln!("[nc drafts: 64 steps, {} drafted, {} kept ({:.2} tokens a step); kept 0..7: {:?}; drafted 0..7: {:?}]", st.1, st.2,
                      1.0 + st.2 as f64 / 64.0, st.3, st.4);
            *st = (0, 0, 0, [0; 8], [0; 8]);
        }
    }
}
