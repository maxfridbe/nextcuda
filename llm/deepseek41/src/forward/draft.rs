//! The DSpark drafter (docs/ports/deepseek41.md, section 4; llama.cpp src/models/dspark.cpp `graph_dsv41` and the Markov
//! head, common/speculative.cpp). It borrows the target's embeddings and head.
//!
//! ```text
//!   every position the target passes: g = rms(fc . [mean of the streams into layers 37, 38, 39], enc.output_norm);
//!     each stage keeps k = rope(rms(attn_kv . g, attn_kv_a_norm)) in its window
//!   a block after the token x at p: [x, MASK x (n - 1)] at p.. through 3 stages, each a V4.1 layer (lagged mixes, 64
//!     heads over one key, sinks, sqrt-softplus MoE 128 / 3 on the host, shared expert); every row sees the window of
//!     the anchor (p - 128 .. p - 1) and the whole block, not causal
//!   then hc_out, output_norm, the target's head: base logits; e_i = markov_w1[prev_i] (prev_0 = x),
//!     token i = argmax(base_i + markov_w2 . e_i), its confidence sigmoid(conf_proj . [hc_out_i, e_i])
//! ```
//!
//! The routed experts (MXFP4) stay in page-locked host memory and are multiplied by the host's cores (cpu/): the card keeps
//! its memory for the target's experts. Drafts are greedy and only ever proposals: the target's verify pass decides.

use std::path::{Path, PathBuf};

use nextcuda_core::HostBuf;

use super::*;
use crate::cpu;

/// A stage's window ring: the window, a block, and room
pub const DRING: usize = 256;

pub struct Drafter {
    pub path: PathBuf,
    w: Vec<Lw>,
    fc: Mat,
    enc_norm: DevBuf,
    norm: DevBuf,
    /// markov_w1 [vocab][rank] BF16, looked up on the host
    w1: Vec<u8>,
    w2: Mat,
    /// conf_proj [C + rank] and its bias
    conf: Vec<f32>,
    conf_b: f32,
    /// the target layers whose input the features are
    pub taps: Vec<usize>,
    /// rows a block has at most
    pub block: usize,
    pub mask: u32,
    rank: usize,
    window: usize,
    n_expert: usize,
    n_used: usize,
    scale: f32,
    clamp: Vec<f32>,
    clamp_shared: Vec<f32>,
    rope: Rope,
    /// every stage's gate, up and down experts, as the file has them
    experts: HostBuf,
    /// a stage's three tensors' places in `experts`, and an expert's bytes in each
    at: Vec<[usize; 3]>,
    per: [usize; 3],
    layout: cpu::Layout,
    pool: Arc<cpu::Pool>,
    /// bytes on the card, and on the host
    pub vram_bytes: u64,
    pub host_bytes: u64,
}

impl Drafter {
    pub fn load(path: &Path, g: &Arc<Gpu>, hp: &Hp, pool: Arc<cpu::Pool>, log: &mut dyn FnMut(String)) -> Result<Drafter> {
        let t0 = std::time::Instant::now();
        let meta = crate::model::Drafter::open(path)?;
        let f = Gguf::open(path).map_err(|x| e(x.0))?;
        let u = |k: &str| f.arch_meta(k).and_then(nextcuda_gguf::Value::as_u64).map(|v| v as usize);
        let fl = |k: &str| f.arch_meta(k).and_then(nextcuda_gguf::Value::as_f64).map(|v| v as f32);
        let fv = |k: &str| -> Vec<f32> {
            f.arch_meta(k).and_then(nextcuda_gguf::Value::as_array).map(|a| a.iter().filter_map(nextcuda_gguf::Value::as_f64).map(|v| v as f32).collect()).unwrap_or_default()
        };
        let shape = (u("embedding_length"), u("attention.head_count"), u("attention.key_length"), u("rope.dimension_count"), u("attention.q_lora_rank"));
        let want = (Some(hp.n_embd), Some(hp.n_head), Some(hp.head_dim), Some(hp.rope_dims), Some(hp.q_lora));
        if shape != want || meta.target_layers.is_empty() || meta.target_layers.iter().any(|&l| l == 0 || l >= hp.n_layer) || meta.blocks == 0 {
            return Err(e(format!("{}: not this model's drafter: width, heads, head, rope, q rank {shape:?} (want {want:?}), target layers {:?}", path.display(),
                                 meta.target_layers)));
        }
        if meta.expert_ty.code() as i32 != cpu::blocks::MXFP4 || meta.mask_token == 0 || meta.block_size == 0 {
            return Err(e(format!("{}: experts in {}, mask token {}, blocks of {}: not a drafter this engine takes", path.display(), meta.expert_ty.name(),
                                 meta.mask_token, meta.block_size)));
        }
        let mut stage = Vec::new();
        let mut w = Vec::with_capacity(meta.blocks);
        for il in 0..meta.blocks {
            w.push(layer_w(&f, g, il, (false, 0, false, false), &mut stage)?);
        }
        let fc = mat(&f, g, "fc.weight", &mut stage)?;
        let w2 = mat(&f, g, "markov_w2.weight", &mut stage)?;
        drop(stage);
        let t1 = f.tensor("markov_w1.weight").ok_or_else(|| e("the drafter: no markov_w1"))?;
        if t1.ty != GType::BF16 || w2.cols != t1.shape[1] as usize || w2.rows != hp.n_vocab {
            return Err(e(format!("the drafter: markov_w1 {} {:?}, markov_w2 {} x {}", t1.ty.name(), t1.shape, w2.rows, w2.cols)));
        }
        let w1 = f.read(t1).map_err(|x| e(x.0))?;
        let rank = w2.cols;
        let conf = host_f32(&f, "conf_proj.weight")?;
        let conf_b = if f.tensor("conf_proj.bias").is_some() { host_f32(&f, "conf_proj.bias")?[0] } else { 0.0 };
        if conf.len() != hp.n_embd + rank || fc.cols != meta.target_layers.len() * hp.n_embd {
            return Err(e(format!("the drafter: conf_proj of {}, fc of {} columns", conf.len(), fc.cols)));
        }
        // the experts into page-locked memory, each stage's three tensors one after another
        let ff = u("expert_feed_forward_length").unwrap_or(0);
        let mut ts = Vec::new();
        for il in 0..meta.blocks {
            for n in ["gate", "up", "down"] {
                ts.push(f.tensor(&format!("blk.{il}.ffn_{n}_exps.weight")).ok_or_else(|| e(format!("the drafter: no blk.{il}.ffn_{n}_exps")))?);
            }
        }
        let total: u64 = ts.iter().map(|t| t.bytes).sum();
        let mut experts = HostBuf::new(g, total as usize)?;
        let mut at = Vec::new();
        let mut off = 0usize;
        {
            let mem = experts.as_mut_slice();
            for (i, t) in ts.iter().enumerate() {
                if i % 3 == 0 {
                    at.push([0; 3]);
                }
                at.last_mut().expect("pushed above")[i % 3] = off;
                f.read_into(t, 0, &mut mem[off..off + t.bytes as usize]).map_err(|x| e(x.0))?;
                off += t.bytes as usize;
            }
        }
        let c = hp.n_embd;
        let rb = |cols: usize| cpu::blocks::row_bytes(cpu::blocks::MXFP4, cols);
        let per = [ff * rb(c), ff * rb(c), c * rb(ff)];
        let ne = meta.n_expert;
        if ts.iter().enumerate().any(|(i, t)| t.bytes as usize != ne * per[i % 3]) {
            return Err(e(format!("the drafter: experts of {ne} x {ff} do not fill their tensors")));
        }
        let layout = cpu::Layout { d: c, n_ff: ff, gu: cpu::blocks::MXFP4, down: cpu::blocks::MXFP4, clamp: 10.0 };
        let vram_bytes = f.tensors.iter().filter(|t| !t.name.contains("_exps") && t.name != "markov_w1.weight").map(|t| t.bytes).sum();
        let base = fl("rope.freq_base").unwrap_or(10000.0);
        let rope = Rope::new(hp.rope_dims, base, 1.0, 0.0, 1.0, hp.yarn_orig_ctx, hp.yarn_beta_fast, hp.yarn_beta_slow);
        let d = Drafter {
            path: path.to_path_buf(),
            w,
            fc,
            enc_norm: vecf(&f, g, "enc.output_norm.weight")?,
            norm: vecf(&f, g, "output_norm.weight")?,
            w1,
            w2,
            conf,
            conf_b,
            taps: meta.target_layers.clone(),
            block: meta.block_size,
            mask: meta.mask_token,
            rank,
            window: u("attention.sliding_window").unwrap_or(hp.window),
            n_expert: ne,
            n_used: meta.n_used,
            scale: fl("expert_weights_scale").unwrap_or(1.0),
            clamp: fv("swiglu_clamp_exp"),
            clamp_shared: fv("swiglu_clamp_shexp"),
            rope,
            experts,
            at,
            per,
            layout,
            pool,
            vram_bytes,
            host_bytes: total,
        };
        if d.clamp.len() < meta.blocks || d.clamp_shared.len() < meta.blocks || u("expert_gating_func") != Some(4) || ff == 0 {
            return Err(e("the drafter: clamps, gating (sqrt-softplus) or expert width not as DSpark has them"));
        }
        log(format!("drafter {}: {} stages, blocks of {} at most, {:.2} GiB on the card, {:.2} GiB of experts page-locked ({} host threads, {}) in {:.1} s",
                    path.display(), meta.blocks, d.block, vram_bytes as f64 / (1u64 << 30) as f64, total as f64 / (1u64 << 30) as f64, d.pool.threads(),
                    cpu::path(), t0.elapsed().as_secs_f64()));
        Ok(d)
    }

    pub fn stages(&self) -> usize {
        self.w.len()
    }

    /// markov_w1's row of `tok`
    fn w1_row(&self, tok: u32) -> Vec<f32> {
        let r = &self.w1[tok as usize * self.rank * 2..][..self.rank * 2];
        r.as_chunks::<2>().0.iter().map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)).collect()
    }
}

impl Model<'_> {
    /// Rows [T] of features (the streams' mean into the target layers) at pos0.. into every stage's window
    pub(super) fn inject(&self, d: &Drafter, s: &Sess, feats: &DevBuf, t: usize, pos0: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<()> {
        let (hp, c, hd) = (&self.hp, self.hp.n_embd, self.hp.head_dim);
        let mx = self.mm(&d.fc, feats, t)?;
        self.rms(&mx, Some(&d.enc_norm), &mx, t, c)?;
        self.tap(tap, "main_x", None, &mx)?;
        for (i, w) in d.w.iter().enumerate() {
            let kv = self.mm(&w.kv, &mx, t)?;
            self.rms(&kv, Some(&w.kv_norm), &kv, t, hd)?;
            self.rope_with(&d.rope, &kv, hd, t, 1, hd, hd - hp.rope_dims, pos0, 1, false)?;
            self.tap(tap, "kv_injected", Some(i), &kv)?;
            // (a pass longer than the ring: its last rows, the window's)
            let skip = t.saturating_sub(DRING - d.block);
            // SAFETY: T - skip rows of hd into the stage's ring of DRING rows.
            ffi::check(unsafe { (self.k.window_put)(self.raw(), kv.fp().add(skip * hd), s.dring[i].fp(), DRING as i64, (pos0 + skip) as i64, (t - skip) as i64, hd as i64) },
                       "window_put")?;
        }
        Ok(())
    }

    /// A block of `n` rows after `anchor` (committed at s.pos, not passed yet): each row's drafted token and confidence.
    /// The session's windows are not changed but for the drafter's ring past s.pos, which the next pass writes again
    pub fn draft(&self, s: &Sess, anchor: u32, n: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Vec<(u32, f32)>> {
        let d = self.draft.as_ref().ok_or_else(|| e("no drafter loaded"))?;
        let t0 = std::time::Instant::now();
        let (hp, ar) = (&self.hp, &self.arena);
        let (c, pos0) = (hp.n_embd, s.pos);
        if n == 0 || n > d.block || d.window + n > DRING {
            return Err(e(format!("a block of {n} rows (the drafter takes 1 to {})", d.block)));
        }
        ar.reset();
        let mut ids = vec![d.mask; n];
        ids[0] = anchor;
        let emb = self.embed_rows(&ids)?;
        let (x, x2) = (ar.f32(n * 4 * c)?, ar.f32(n * 4 * c)?);
        for h in 0..4 {
            x.copy_2d(h * c * 4, 4 * c * 4, &emb, 0, c * 4, c * 4, n)?;
        }
        self.tap(tap, "hc_init", None, &x)?;
        let small = |k: usize| ar.f32(n * k);
        let (pre_a, post_a, comb_a) = (small(4)?, small(4)?, small(16)?);
        let (pre_f, post_f, comb_f) = (small(4)?, small(4)?, small(16)?);
        // SAFETY: a constant.
        let part = ar.f32(n * unsafe { (self.k.hc_part)() } as usize)?;
        for (si, w) in d.w.iter().enumerate() {
            let mark = ar.mark();
            self.mix(&x, &w.hc_attn, &pre_a, &post_a, &comb_a, &part, n)?;
            let a_in = ar.f32(n * c)?;
            // the first stage's attention takes stream 0
            let wp = if si > 0 { pre_f.fp() as *const f32 } else { std::ptr::null() };
            // SAFETY: n rows of 4 streams of C.
            ffi::check(unsafe { (self.k.hc_pre)(self.raw(), x.fp(), wp, a_in.fp(), n as i64, c as i64) }, "hc_pre")?;
            self.tap(tap, "hc_attn_pre", Some(si), &a_in)?;
            let y = self.draft_attention(d, s, si, w, &a_in, n, pos0, tap)?;
            self.tap(tap, "attn_out", Some(si), &y)?;
            // SAFETY: n rows of the streams.
            ffi::check(unsafe { (self.k.hc_post)(self.raw(), y.fp(), x.fp(), post_a.fp(), comb_a.fp(), x2.fp(), n as i64, c as i64) }, "hc_post")?;
            self.tap(tap, "hc_attn_post", Some(si), &x2)?;
            self.mix(&x2, &w.hc_ffn, &pre_f, &post_f, &comb_f, &part, n)?;
            let f_in = ar.f32(n * c)?;
            // SAFETY: as above.
            ffi::check(unsafe { (self.k.hc_pre)(self.raw(), x2.fp(), pre_a.fp(), f_in.fp(), n as i64, c as i64) }, "hc_pre")?;
            self.tap(tap, "hc_ffn_pre", Some(si), &f_in)?;
            let z = self.draft_ffn(d, si, w, &f_in, n, tap)?;
            self.tap(tap, "ffn_out", Some(si), &z)?;
            // SAFETY: as above.
            ffi::check(unsafe { (self.k.hc_post)(self.raw(), z.fp(), x2.fp(), post_f.fp(), comb_f.fp(), x.fp(), n as i64, c as i64) }, "hc_post")?;
            self.tap(tap, "l_out", Some(si), &x)?;
            ar.rewind(mark);
        }
        let h = ar.f32(n * c)?;
        // SAFETY: as above: the last stage's FFN pre-mix.
        ffi::check(unsafe { (self.k.hc_pre)(self.raw(), x.fp(), pre_f.fp(), h.fp(), n as i64, c as i64) }, "hc_pre")?;
        self.tap(tap, "hc_out", None, &h)?;
        let hid = h.to_f32()?;
        self.rms(&h, Some(&d.norm), &h, n, c)?;
        self.tap(tap, "result_norm", None, &h)?;
        let v = hp.n_vocab;
        let lg = ar.f32(n * v)?;
        self.mv(&self.output, 0, v, h.fp(), c, lg.fp(), v, n)?;
        self.tap(tap, "result_output", None, &lg)?;
        let base = lg.to_f32()?;
        // the Markov head, one row after the other: greedy
        let eb = ar.f32(d.rank)?;
        let mut prev = anchor;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let ev = d.w1_row(prev);
            eb.write(0, bytes_of(&ev))?;
            let bias = self.mm(&d.w2, &eb, 1)?.to_f32()?;
            let (mut best, mut at) = (f32::NEG_INFINITY, 0usize);
            for (j, (b, m)) in base[i * v..(i + 1) * v].iter().zip(&bias).enumerate() {
                let y = b + m;
                if y > best {
                    (best, at) = (y, j);
                }
            }
            let hrow = &hid[i * c..(i + 1) * c];
            let z = d.conf[..c].iter().zip(hrow).chain(d.conf[c..].iter().zip(&ev)).fold(0f32, |a, (w, x)| a + w * x) + d.conf_b;
            out.push((at as u32, 1.0 / (1.0 + (-z).exp())));
            prev = at as u32;
        }
        let mut tm = self.times.lock().unwrap();
        tm.draft_s += t0.elapsed().as_secs_f64();
        tm.drafts += 1;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_attention(&self, d: &Drafter, s: &Sess, si: usize, w: &Lw, a_in: &DevBuf, n: usize, pos0: usize,
                       tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let (hp, ar) = (&self.hp, &self.arena);
        let (c, h, hd, rd) = (hp.n_embd, hp.n_head, hp.head_dim, hp.rope_dims);
        let a = ar.f32(n * c)?;
        self.rms(a_in, Some(&w.attn_norm), &a, n, c)?;
        self.tap(tap, "attn_norm", Some(si), &a)?;
        let qr = self.mm(&w.q_a, &a, n)?;
        self.rms(&qr, Some(&w.q_a_norm), &qr, n, hp.q_lora)?;
        self.tap(tap, "qr_norm", Some(si), &qr)?;
        let q = self.mm(&w.q_b, &qr, n)?;
        self.rope_with(&d.rope, &q, h * hd, n, h, hd, hd - rd, pos0, 1, false)?;
        self.tap(tap, "q", Some(si), &q)?;
        let kv = self.mm(&w.kv, &a, n)?;
        self.rms(&kv, Some(&w.kv_norm), &kv, n, hd)?;
        self.rope_with(&d.rope, &kv, hd, n, 1, hd, hd - rd, pos0, 1, false)?;
        self.tap(tap, "kv", Some(si), &kv)?;
        let ring = &s.dring[si];
        // SAFETY: n rows of hd into the ring of DRING rows.
        ffi::check(unsafe { (self.k.window_put)(self.raw(), kv.fp(), ring.fp(), DRING as i64, pos0 as i64, n as i64, hd as i64) }, "window_put")?;
        let out = ar.f32(n * h * hd)?;
        // every row as the block's last: the anchor's window (pos0 - window .. pos0 - 1) and the whole block
        let (last, keys) = (pos0 + n - 1, d.window + n);
        for r in 0..n {
            // SAFETY: row r of q [n][h][hd], of out; the ring; no compressed rows.
            ffi::check(unsafe {
                (self.k.attend)(self.raw(), q.fp().add(r * h * hd), ring.fp(), DRING as i64, std::ptr::null(), 0, std::ptr::null(), 0, w.sinks.fp(), out.fp().add(r * h * hd),
                                1, h as i64, hd as i64, last as i64, keys as i64, 1, 1.0 / (hd as f32).sqrt())
            }, "attend")?;
        }
        self.tap(tap, "attn_raw", Some(si), &out)?;
        self.rope_with(&d.rope, &out, h * hd, n, h, hd, hd - rd, pos0, 1, true)?;
        let (og, ol) = (hp.o_groups, hp.o_lora);
        let gw = h * hd / og;
        let oa = ar.f32(n * og * ol)?;
        for gi in 0..og {
            // SAFETY: group gi's columns of out, its rows of oa.
            self.mv(&w.o_a, gi * ol, ol, unsafe { out.fp().add(gi * gw) }, h * hd, unsafe { oa.fp().add(gi * ol) }, og * ol, n)?;
        }
        self.tap(tap, "attn_wo_a", Some(si), &oa)?;
        self.mm(&w.o_b, &oa, n)
    }

    fn draft_ffn(&self, d: &Drafter, si: usize, w: &Lw, f_in: &DevBuf, n: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let (hp, ar) = (&self.hp, &self.arena);
        let (c, ff) = (hp.n_embd, d.layout.n_ff);
        let fx = ar.f32(n * c)?;
        self.rms(f_in, Some(&w.ffn_norm), &fx, n, c)?;
        self.tap(tap, "ffn_norm", Some(si), &fx)?;
        let lg = self.mm(&w.gate_inp, &fx, n)?;
        self.tap(tap, "ffn_moe_logits", Some(si), &lg)?;
        let (ids, wts) = route(&lg.to_f32()?, &w.bias, d.n_expert, d.n_used, d.scale);
        // the routed experts on the host: one read of an expert for every row that takes it
        let t1 = std::time::Instant::now();
        let x = fx.to_f32()?;
        let base = d.experts.as_slice().as_ptr();
        let [g0, u0, d0] = d.at[si];
        let mut jobs: Vec<cpu::Job> = ids.iter().zip(&wts).enumerate().map(|(i, (&ex, &weight))| {
            // SAFETY: expert ex of the stage's tensors, inside `experts`.
            unsafe { cpu::Job { gate: base.add(g0 + ex * d.per[0]), up: base.add(u0 + ex * d.per[1]), down: base.add(d0 + ex * d.per[2]), weight, row: i / d.n_used } }
        }).collect();
        jobs.sort_by_key(|j| (j.gate as usize, j.row));
        let mut y = vec![0f32; n * c];
        let lay = cpu::Layout { clamp: d.clamp[si], ..d.layout };
        // SAFETY: whole experts of the page-locked copy, which lives as long as the drafter.
        unsafe { cpu::experts(&d.pool, &jobs, &lay, &x, &mut y) };
        self.times.lock().unwrap().draft_experts_s += t1.elapsed().as_secs_f64();
        let moe = ar.f32(n * c)?;
        moe.write(0, bytes_of(&y))?;
        self.tap(tap, "ffn_moe_out", Some(si), &moe)?;
        let sg = self.mm(&w.sh_gate, &fx, n)?;
        let su = self.mm(&w.sh_up, &fx, n)?;
        // SAFETY: n rows of ff.
        ffi::check(unsafe { (self.k.swiglu)(self.raw(), sg.fp(), su.fp(), sg.fp(), (n * ff) as i64, d.clamp_shared[si]) }, "swiglu")?;
        let sh = self.mm(&w.sh_down, &sg, n)?;
        self.tap(tap, "ffn_shexp", Some(si), &sh)?;
        // SAFETY: n rows of C.
        ffi::check(unsafe { (self.k.add)(self.raw(), moe.fp(), sh.fp(), (n * c) as i64) }, "add")?;
        Ok(moe)
    }
}

pub(crate) fn bytes_of(v: &[f32]) -> &[u8] {
    // SAFETY: plain floats as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}
