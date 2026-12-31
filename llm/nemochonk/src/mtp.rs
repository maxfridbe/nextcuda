//! The multi-token prediction block (NS_NC_MTP: the side file nemochonk-mtp.gguf, blk.40): a token's row and the trunk's
//! final normed row of the position before it -> the next position's prediction (llama.cpp build_mtp):
//!   x = eh_proj(rms(embed(t), enorm) | rms(h, hnorm)); r = x + mqa(rms(x, attn_norm));
//!   out = r + moe(rms(r, ffn_norm), routed rms(x, ffn_pre_exp_norm)); h' = rms(out, shared_head_norm); logits = output(h')
//! Its attention keeps its own rows (a session of one attention layer beside the trunk's), its experts take the expert
//! cache's slots as layer `g.layers`.

use super::*;

pub(crate) struct Mtp {
    pub ly: Layer,
    pub eh: Mat,
    pub enorm: DevBuf,
    pub hnorm: DevBuf,
    pub shnorm: DevBuf,
    _slab: DevBuf,
    pub host_bytes: usize,
}

/// Draft statistics: per depth, tries and hits
#[derive(Default)]
pub(crate) struct MtpStats {
    pub tries: [u64; 8],
    pub hits: [u64; 8],
    pub rows: u64,
}

/// A session's MTP state: its attention rows (a session of one layer), the trunk's last normed row (the next pass's
/// first row pairs with it), the drafts made for positions not yet seen
pub(crate) struct MtpSess {
    pub s: NSession,
    pub pending: DevBuf,
    /// the last pass's normed rows (up to 8: a rollback's pending row)
    pub last_hn: DevBuf,
    /// tokens fed to the trunk whose MTP rows are not made yet (a decode step's: made with the next draft's row, in one
    /// pass) and their trunk rows (the row before each), 16 at most
    pub lag: Vec<u32>,
    pub lag_h: DevBuf,
    /// the next decode pass's first rows already made (a draft's)
    pub skip: usize,
    /// (position, token, depth) predictions
    pub preds: Vec<(usize, u32, usize)>,
}

impl Mtp {
    pub(crate) fn load(path: &std::path::Path, gpu: &Arc<Gpu>, k: &'static ffi::Api, g: &Geometry, log: &mut dyn FnMut(String)) -> Result<Mtp> {
        let f = Gguf::open(path).map_err(|x| e(format!("{}: {}", path.display(), x.0)))?;
        let l = g.layers;
        let get = |name: &str| f.tensor(name).ok_or_else(|| e(format!("MTP: {name} missing")));
        let n = |p: &str| format!("blk.{l}.{p}.weight");
        let b = |p: &str| format!("blk.{l}.{p}.bias");
        let mut names: Vec<String> = ["nextn.eh_proj", "nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm", "attn_norm", "attn_q", "attn_k", "attn_v",
                                      "attn_output", "indexer.attn_k", "indexer.attn_q_b", "indexer.proj", "indexer.k_norm", "indexer.q_norm", "ffn_norm",
                                      "ffn_pre_exp_norm", "ffn_gate_inp", "ffn_latent_down", "ffn_latent_up", "ffn_routed_norm", "ffn_up_shexp",
                                      "ffn_down_shexp"]
            .iter().map(|p| n(p)).collect();
        names.extend([b("indexer.k_norm"), b("indexer.q_norm"), b("exp_probs_b")]);
        let mut at = Vec::new();
        let mut total = 0usize;
        for nm in &names {
            total = total.next_multiple_of(256);
            at.push(total);
            total += get(nm)?.bytes as usize;
        }
        let slab = DevBuf::new(gpu, total)?;
        let mut buf = Vec::new();
        for (nm, off) in names.iter().zip(&at) {
            let t = get(nm)?;
            buf.resize(t.bytes as usize, 0);
            f.read_into(t, 0, &mut buf).map_err(|x| e(x.0))?;
            if nm.ends_with("indexer.proj.weight") && t.ty == GType::F32 {
                // (the products take no float32 matrix: as Q8_0 blocks, which both the one-row and the prompt products take)
                let x: Vec<f32> = buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                buf = q8_0(&x);
            }
            slab.write(*off, &buf)?;
        }
        let view = |name: &str| -> Result<DevBuf> {
            let i = names.iter().position(|x| x == name).ok_or_else(|| e(format!("MTP: {name} not loaded")))?;
            slab.view(at[i], get(name)?.bytes as usize)
        };
        let mat = |name: &str| -> Result<Mat> {
            let t: &Tensor = get(name)?;
            let (rows, cols) = rc(t);
            if name.ends_with("indexer.proj.weight") && t.ty == GType::F32 {
                let i = names.iter().position(|x| x == name).ok_or_else(|| e(format!("MTP: {name} not loaded")))?;
                return Ok(Mat { buf: slab.view(at[i], rows * cols / 32 * 34)?, ty: GType::Q8_0, rows, cols });
            }
            // SAFETY: arithmetic only.
            if unsafe { (k.mmvq_supported)(t.ty.code() as c_int) } == 0 {
                return Err(e(format!("MTP: {name}: {} (no product for it)", t.ty.name())));
            }
            Ok(Mat { buf: view(name)?, ty: t.ty, rows, cols })
        };
        let vecf = |name: &str| -> Result<DevBuf> {
            let t = get(name)?;
            if t.ty != GType::F32 {
                return Err(e(format!("MTP: {name}: {} (float32 expected)", t.ty.name())));
            }
            view(name)
        };
        let (tu, td) = (get(&n("ffn_up_exps"))?, get(&n("ffn_down_exps"))?);
        let (ut, dt) = (tu.ty.code() as i32, td.ty.code() as i32);
        if ut != cpu::Q3_K || dt != cpu::Q4_K || tu.bytes as usize % g.experts != 0 {
            return Err(e(format!("MTP: experts of {} / {} (Q3_K ups, Q4_K downs: the main file's slots)", tu.ty.name(), td.ty.name())));
        }
        let mut up = HostBuf::new(gpu, tu.bytes as usize)?;
        let mut down = HostBuf::new(gpu, td.bytes as usize)?;
        f.read_into(tu, 0, up.as_mut_slice()).map_err(|x| e(x.0))?;
        f.read_into(td, 0, down.as_mut_slice()).map_err(|x| e(x.0))?;
        let up_dev = up.device_view(0, up.len)?.ptr() as u64;
        let down_dev = down.device_view(0, down.len)?.ptr() as u64;
        let host_bytes = (tu.bytes + td.bytes) as usize;
        let moe = Moe {
            moe_read: [0.0; 3],
            pre_norm: vecf(&n("ffn_pre_exp_norm"))?,
            gate_inp: vecf(&n("ffn_gate_inp"))?,
            bias: vecf(&b("exp_probs_b"))?,
            latent_down: mat(&n("ffn_latent_down"))?,
            latent_up: mat(&n("ffn_latent_up"))?,
            routed_norm: vecf(&n("ffn_routed_norm"))?,
            up_sh: mat(&n("ffn_up_shexp"))?,
            down_sh: mat(&n("ffn_down_shexp"))?,
            up_bytes: tu.bytes as usize / g.experts,
            down_bytes: td.bytes as usize / g.experts,
            up,
            down,
            iq2: None,
            up_ty: ut,
            down_ty: dt,
            up_dev,
            down_dev,
        };
        let ly = Layer {
            attn_norm: vecf(&n("attn_norm"))?,
            hc_attn: Hc::default(),
            out: mat(&n("attn_output"))?,
            mix: Mix::Mqa(Box::new(Mqa {
                q: mat(&n("attn_q"))?,
                k: mat(&n("attn_k"))?,
                v: mat(&n("attn_v"))?,
                idx_k: mat(&n("indexer.attn_k"))?,
                idx_k_norm: (vecf(&n("indexer.k_norm"))?, vecf(&b("indexer.k_norm"))?),
                idx_q_norm: (vecf(&n("indexer.q_norm"))?, vecf(&b("indexer.q_norm"))?),
                idx_q_b: mat(&n("indexer.attn_q_b"))?,
                idx_proj: mat(&n("indexer.proj"))?,
                kik: None,
            })),
            ffn_norm: Some(vecf(&n("ffn_norm"))?),
            hc_ffn: Hc::default(),
            ffn: Ffn::Moe(Box::new(moe)),
        };
        log(format!("nemochonk MTP: {} ({:.0} MiB dense on the card, {:.2} GiB of experts pinned)", path.display(), total as f64 / (1 << 20) as f64,
                    host_bytes as f64 / (1u64 << 30) as f64));
        Ok(Mtp { ly, eh: mat(&n("nextn.eh_proj"))?, enorm: vecf(&n("nextn.enorm"))?, hnorm: vecf(&n("nextn.hnorm"))?,
                 shnorm: vecf(&n("nextn.shared_head_norm"))?, _slab: slab, host_bytes })
    }
}

impl Nc {
    /// A session's MTP state (its attention rows: as many as the session's own)
    pub(crate) fn mtp_session(&self, own: usize) -> Result<MtpSess> {
        let g = &self.g;
        let (kc, vc, ik) = (DevBuf::new(&self.gpu, own * g.head * 2)?, DevBuf::new(&self.gpu, own * g.head * 2)?, DevBuf::new(&self.gpu, own * g.idx_dim * 2)?);
        let pending = DevBuf::new(&self.gpu, g.n_embd * 4)?;
        pending.fill(0)?;
        let s = NSession { pos: 0, max_ctx: own, st: vec![LState::Mqa { k: kc, v: vc, ik }], last_rows: 0, own, long: false, host: None, view: None, mtp: None, snaps: None, df: None,
                           id: 0, gen: 0 };
        Ok(MtpSess { s, pending, last_hn: DevBuf::new(&self.gpu, 8 * g.n_embd * 4)?, preds: Vec::new(), lag: Vec::new(), skip: 0,
                     lag_h: DevBuf::new(&self.gpu, 16 * g.n_embd * 4)? })
    }

    /// The MTP block over t rows at position p0: tokens and the trunk's normed rows `h` [t][n_embd]; its normed output
    /// rows [t][n_embd] (in the arena)
    pub(crate) fn mtp_rows(&self, ms: &mut MtpSess, tokens: &[u32], h: &DevBuf, p0: usize) -> Result<DevBuf> {
        let mt = self.mtp.as_ref().ok_or_else(|| e("no MTP block"))?;
        let (g, k, a) = (&self.g, self.k, &self.arena);
        let (ne, t) = (g.n_embd, tokens.len());
        let l = g.layers;
        let em = self.embed(tokens)?;
        let cat = a.f32(t * 2 * ne)?;
        let (en, hn) = (a.f32(t * ne)?, a.f32(t * ne)?);
        self.rms(&em, &mt.enorm, &en, t, ne)?;
        self.rms(h, &mt.hnorm, &hn, t, ne)?;
        cat.copy_2d(0, 2 * ne * 4, &en, 0, ne * 4, ne * 4, t)?;
        cat.copy_2d(ne * 4, 2 * ne * 4, &hn, 0, ne * 4, ne * 4, t)?;
        let x = a.f32(t * ne)?;
        self.mm(&mt.eh, &cat, &mut Vec::new(), t, &x)?;
        let Mix::Mqa(mq) = &mt.ly.mix else { return Err(e("MTP: not an attention layer")) };
        let Ffn::Moe(m) = &mt.ly.ffn else { return Err(e("MTP: no experts")) };
        let cur = a.f32(t * ne)?;
        self.rms(&x, &mt.ly.attn_norm, &cur, t, ne)?;
        let u = a.f32(t * ne)?;
        ms.s.pos = p0;
        self.mqa(0, mq, &mt.ly.out, &cur, &mut ms.s, t, &u)?;
        ms.s.pos = p0 + t;
        let res = a.f32(t * ne)?;
        // SAFETY: t x n_embd floats.
        ffi::check(unsafe { (k.add2)(self.raw(), x.fp(), u.fp(), res.fp(), (t * ne) as i64) }, "add")?;
        let (fx, r) = (a.f32(t * ne)?, a.f32(t * ne)?);
        self.rms(&res, mt.ly.ffn_norm.as_ref().unwrap(), &fx, t, ne)?;
        self.rms(&x, &m.pre_norm, &r, t, ne)?;
        let rt = self.moe_route(l, m, &r, t, &mut |_, _| Ok(()))?;
        let y = a.f32(t * ne)?;
        self.shared(m, &fx, t, &y)?;
        if t <= 8 && self.cpu.is_some() {
            self.moe_experts_cpu(l, m, &rt, t, &y)?
        } else {
            self.moe_experts(l, m, &rt, t, &y)?
        }
        // SAFETY: t x n_embd floats.
        ffi::check(unsafe { (k.add2)(self.raw(), res.fp(), y.fp(), res.fp(), (t * ne) as i64) }, "add")?;
        let out = a.f32(t * ne)?;
        self.rms(&res, &mt.shnorm, &out, t, ne)?;
        Ok(out)
    }

    /// The head's best token for one normed row
    pub(crate) fn head_best(&self, row: &DevBuf) -> Result<u32> {
        Ok(self.head_best_p(row)?.0)
    }

    /// The head's best token for one normed row and its probability (over the rows the head reads)
    pub(crate) fn head_best_p(&self, row: &DevBuf) -> Result<(u32, f32)> {
        let a = &self.arena;
        let mk = a.mark();
        // (a draft's head: the first NS_NC_MTP_VOCAB rows of the vocabulary, its most common tokens - a draft past them
        // is only a draft the verify pass turns down)
        let n = self.mtp_vocab.min(self.g.vocab);
        let rb = self.out.ty.bytes(self.out.cols as u64).ok_or_else(|| e("the head's row size"))? as usize;
        let head = Mat { buf: self.out.buf.view(0, n * rb)?, ty: self.out.ty, rows: n, cols: self.out.cols };
        let logits = a.f32(n)?;
        self.mm(&head, row, &mut Vec::new(), 1, &logits)?;
        if self.mtp_tau <= 0.0 {
            let id = a.bytes(4)?;
            // SAFETY: logits [1][n] -> id [1] int32 argmax (tie-breaking to lowest index).
            ffi::check(unsafe { (self.k.argmax)(self.raw(), logits.fp(), id.ptr().cast(), 1, n as i64) }, "mtp argmax")?;
            let mut raw = [0u8; 4];
            id.read(0, &mut raw)?;
            a.rewind(mk);
            return Ok((i32::from_le_bytes(raw) as u32, 1.0));
        }
        let v = logits.to_f32()?;
        a.rewind(mk);
        let mut best = 0usize;
        for (i, x) in v.iter().enumerate() {
            if *x > v[best] {
                best = i;
            }
        }
        let m = v[best];
        let p = 1.0 / v.iter().map(|&x| (x - m).exp()).sum::<f32>();
        Ok((best as u32, p))
    }

    /// After a trunk pass of `tokens` at p0 (its normed rows `hn` [t][n_embd]): the MTP block's rows for them (each token
    /// with the row before it), then (decode) drafts of the next NS_NC_MTP_MEASURE positions, checked when they come
    pub(crate) fn mtp_after(&self, s: &mut NSession, tokens: &[u32], hn: &DevBuf, p0: usize) -> Result<()> {
        let Some(mut ms) = s.mtp.take() else { return Ok(()) };
        let r = self.mtp_after_on(&mut ms, tokens, hn, p0);
        s.mtp = Some(ms);
        r
    }

    fn mtp_after_on(&self, ms: &mut MtpSess, tokens: &[u32], hn: &DevBuf, p0: usize) -> Result<()> {
        let (ne, t) = (self.g.n_embd, tokens.len());
        if p0 + t + 8 > ms.s.own {
            ms.lag.clear();
            return Ok(());
        }
        if self.mtp_measure == 0 {
            if t <= 8 {
                // a decode step: its rows wait for the next draft (or 16 of them)
                if ms.lag.len() + t > 16 {
                    self.mtp_flush(ms, p0)?;
                }
                let skip = std::mem::take(&mut ms.skip).min(t);
                for i in skip..t {
                    let at = ms.lag.len() * ne * 4;
                    if i == 0 {
                        ms.lag_h.copy_within(at, &ms.pending, 0, ne * 4)?;
                    } else {
                        ms.lag_h.copy_within(at, hn, (i - 1) * ne * 4, ne * 4)?;
                    }
                    ms.lag.push(tokens[i]);
                }
                ms.pending.copy_within(0, hn, (t - 1) * ne * 4, ne * 4)?;
                ms.last_hn.copy_within(0, hn, 0, t * ne * 4)?;
                return Ok(());
            }
            // a prompt pass: the rows waiting, then its own
            let a = &self.arena;
            let mk = a.mark();
            let n = ms.lag.len();
            let h = a.f32((n + t) * ne)?;
            if n > 0 {
                h.copy_within(0, &ms.lag_h, 0, n * ne * 4)?;
            }
            h.copy_within(n * ne * 4, &ms.pending, 0, ne * 4)?;
            h.copy_within((n + 1) * ne * 4, hn, 0, (t - 1) * ne * 4)?;
            ms.pending.copy_within(0, hn, (t - 1) * ne * 4, ne * 4)?;
            let toks: Vec<u32> = ms.lag.iter().chain(tokens).copied().collect();
            ms.lag.clear();
            self.mtp_rows(ms, &toks, &h, p0 - n)?;
            a.rewind(mk);
            return Ok(());
        }
        // the predictions for these positions
        {
            let mut st = self.mtp_stats.lock().unwrap();
            ms.preds.retain(|&(p, tok, d)| {
                if p >= p0 && p < p0 + t {
                    st.tries[d] += 1;
                    if tokens[p - p0] == tok {
                        st.hits[d] += 1;
                    }
                    false
                } else {
                    p >= p0 + t
                }
            });
        }
        let a = &self.arena;
        let mk = a.mark();
        let h = a.f32(t * ne)?;
        h.copy_within(0, &ms.pending, 0, ne * 4)?;
        if t > 1 {
            h.copy_within(ne * 4, hn, 0, (t - 1) * ne * 4)?;
        }
        ms.pending.copy_within(0, hn, (t - 1) * ne * 4, ne * 4)?;
        if t <= 8 {
            ms.last_hn.copy_within(0, hn, 0, t * ne * 4)?;
        }
        let out = self.mtp_rows(ms, tokens, &h, p0)?;
        if t <= 8 && self.mtp_measure > 0 {
            // the last row (the token at p0 + t - 1 with the trunk's row before it) predicts position p0 + t - the draft
            // speculative decoding makes as soon as that token is picked; deeper drafts chain on the block's own rows
            let mut row = out.view((t - 1) * ne * 4, ne * 4)?;
            let mut d = self.head_best(&row)?;
            ms.preds.push((p0 + t, d, 0));
            for depth in 1..self.mtp_measure.min(8) {
                row = self.mtp_rows(ms, &[d], &row, p0 + t - 1 + depth)?;
                d = self.head_best(&row)?;
                ms.preds.push((p0 + t + depth, d, depth));
            }
            ms.s.pos = p0 + t;
            let mut st = self.mtp_stats.lock().unwrap();
            st.rows += 1;
            if self.times.on && st.rows % 64 == 0 {
                let parts: Vec<String> = (0..self.mtp_measure.min(8)).filter(|&i| st.tries[i] > 0)
                    .map(|i| format!("d{} {:.1} % of {}", i + 1, 100.0 * st.hits[i] as f64 / st.tries[i] as f64, st.tries[i])).collect();
                eprintln!("[nc mtp drafts: {}]", parts.join(", "));
            }
        }
        a.rewind(mk);
        Ok(())
    }
}

/// floats -> Q8_0 blocks (32 values: a half scale, 32 int8), as ggml quantizes them
pub(crate) fn q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for b in x.chunks_exact(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f2h(d).to_le_bytes());
        out.extend(b.iter().map(|v| ((v * id).round() as i32).clamp(-127, 127) as i8 as u8));
    }
    out
}

/// float32 -> half, rounded to nearest even (finite values of the size weights have)
fn f2h(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = 1u32 << (shift - 1);
        let r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let r = if rem > half || (rem == half && r & 1 == 1) { r + 1 } else { r };
        return sign | r as u16;
    }
    let r = man >> 13;
    let rem = man & 0x1fff;
    let mut v = ((exp as u32) << 10) | r;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        v += 1;
    }
    sign | v as u16
}

impl Nc {
    /// The rows waiting (`lag`, ending before p_end) through the MTP block
    fn mtp_flush(&self, ms: &mut MtpSess, p_end: usize) -> Result<()> {
        let n = ms.lag.len();
        if n == 0 {
            return Ok(());
        }
        let a = &self.arena;
        let mk = a.mark();
        let h = a.f32(n * self.g.n_embd)?;
        h.copy_within(0, &ms.lag_h, 0, n * self.g.n_embd * 4)?;
        let toks = std::mem::take(&mut ms.lag);
        self.mtp_rows(ms, &toks, &h, p_end - n)?;
        a.rewind(mk);
        Ok(())
    }

    /// Up to `k` drafts after the committed token `x` (not fed yet): the MTP block's rows of the tokens waiting and of x
    /// (with the trunk's rows before each) in one pass, then rows chained on its own; none when the session's rows have
    /// no room for them
    pub(crate) fn mtp_draft(&self, s: &mut NSession, x: u32, k: usize) -> Result<Vec<u32>> {
        let ne = self.g.n_embd;
        if k == 0 || s.long || s.pos + k + 9 > s.own {
            return Ok(Vec::new());
        }
        let p = s.pos;
        let Some(ms) = s.mtp.as_mut() else { return Ok(Vec::new()) };
        let a = &self.arena;
        a.reset();
        let n = ms.lag.len();
        let h = a.f32((n + 1) * ne)?;
        if n > 0 {
            h.copy_within(0, &ms.lag_h, 0, n * ne * 4)?;
        }
        h.copy_within(n * ne * 4, &ms.pending, 0, ne * 4)?;
        let mut toks = std::mem::take(&mut ms.lag);
        toks.push(x);
        let rows = self.mtp_rows(ms, &toks, &h, p - n)?;
        let mut row = rows.view(n * ne * 4, ne * 4)?;
        // drafts while the running product of their probabilities stays at least NS_NC_MTP_TAU (0: k of them)
        let mut out = Vec::with_capacity(k);
        let (mut d, pr) = self.head_best_p(&row)?;
        let mut cum = pr;
        if cum >= self.mtp_tau {
            out.push(d);
        }
        for i in 1..k {
            if cum < self.mtp_tau {
                break;
            }
            row = self.mtp_rows(ms, &[d], &row, p + i)?;
            let (d2, pr) = self.head_best_p(&row)?;
            cum *= pr;
            if cum < self.mtp_tau {
                break;
            }
            d = d2;
            out.push(d);
        }
        // (x's row is made: the verify pass's first row leaves no row waiting)
        ms.skip = 1;
        Ok(out)
    }
}
