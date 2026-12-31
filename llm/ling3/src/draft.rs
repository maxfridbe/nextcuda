//! DSpark, the drafter that comes beside the model (inclusionAI's Ling-3.3-flash-dspark; its graph is read from the fork's src/models/dspark.cpp). Three
//! sliding-window MLA + MoE layers see the model's own hidden rows (what goes into layers 56, 64 and 72, brought to one row by `fc`) as context
//! and a block of five: the last token's embedding, then four mask tokens. The block's rows see each other. The model's head on them, plus a term
//! from the token before (`markov`), gives a chain of drafts; `conf` says how likely each is to be kept. A draft never decides a token: the
//! model's own pass checks it, and gives each row the bits it has alone.

use nextcuda_core::{DevBuf, HostBuf, Result};
use nextcuda_gguf::Gguf;

use crate::card::{run, Card, Mat, SMALL};
use crate::cpu::{blocks::half, q4k};
use crate::dense::Spec;
use crate::forward::Model;
use crate::model::Hp;
use crate::moe::{route, Router};
use crate::e;

/// The block the drafter is made for, and the context rows before it that its layers see
pub const BLOCK: usize = 5;
const WINDOW: usize = 2048;
/// Context rows a session keeps a layer: when they are full the last WINDOW go to the front
const KEPT: usize = 2 * WINDOW + 1024;
const ROW: usize = 2 * (512 + 64);
/// Bytes of VRAM a session's context takes
pub const CONTEXT: usize = 3 * (KEPT + SMALL) * ROW;
const MASK: u32 = 156_894;

struct Layer {
    m: Vec<Mat>,
    /// the addresses of each (row, head)'s k_b and v_b
    kt: DevBuf,
    vt: DevBuf,
    bias: Vec<f32>,
    experts: [q4k::Stack; 3],
}

const NAMES: [&str; 15] = ["attn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight", "attn_k_b.weight", "attn_v_b.weight",
    "attn_gate.weight", "attn_output.weight", "ffn_norm.weight", "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"];
const NORM: usize = 0;
const QA: usize = 1;
const QAN: usize = 2;
const QB: usize = 3;
const KVA: usize = 4;
const KVN: usize = 5;
const KB: usize = 6;
const VB: usize = 7;
const GATE: usize = 8;
const OUT: usize = 9;
const FNORM: usize = 10;
const ROUTE: usize = 11;
const SG: usize = 12;
const SU: usize = 13;
const SD: usize = 14;

pub struct Drafter {
    layers: Vec<Layer>,
    /// the features' projection, a matrix for each of the target's layers
    fc: Vec<Mat>,
    /// after how many of the model's layers each feature is taken
    pub taps: Vec<usize>,
    ctx_norm: DevBuf,
    out_norm: DevBuf,
    /// markov_w1's rows (Q8_0, 256 values)
    w1: Vec<u8>,
    w2: Mat,
    conf: Vec<f32>,
    conf_b: f32,
    router: Router,
    back: std::sync::Mutex<HostBuf>,
    pub ram: usize,
}

/// A session's context rows for the drafter: row i of `rows[layer]` is position base + i; those before `from` are not there
pub struct Context {
    rows: Vec<DevBuf>,
    base: usize,
    from: usize,
}

impl Context {
    pub fn reset(&mut self, pos: usize) {
        (self.base, self.from) = (pos, pos);
    }
    pub fn copy(&mut self, src: &Context) -> Result<()> {
        for (a, b) in self.rows.iter().zip(&src.rows) {
            a.copy_within(0, b, 0, b.len)?;
        }
        (self.base, self.from) = (src.base, src.from);
        Ok(())
    }
}

/// A row of a Q8_0 matrix
fn q8_row(w: &[u8], cols: usize, r: usize) -> Vec<f32> {
    let n = cols / 32 * 34;
    w[r * n..][..n].chunks_exact(34).flat_map(|b| {
        let s = half(u16::from_le_bytes([b[0], b[1]]));
        b[2..].iter().map(move |&v| v as i8 as f32 * s)
    }).collect()
}

impl Drafter {
    pub fn load(c: &Card, f: &Gguf, hp: &Hp) -> Result<Drafter> {
        let (g, spec) = (&c.gpu, Spec::default());
        let mut raw = Vec::new();
        let read = |n: &str| -> Result<Vec<u8>> { f.read(f.tensor(n).ok_or_else(|| e(format!("the drafter has no {n}")))?).map_err(|x| e(x.0)) };
        let floats = |n: &str| -> Result<Vec<f32>> { Ok(read(n)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()) };
        let shape = |n: &str| f.tensor(n).map(|t| (t.ty.code() as i32, t.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()));
        let (d, taps) = (hp.n_embd, vec![56usize, 64, 72]);
        // the shapes this file is written for
        let (fcs, fct) = (vec![d, 3 * d], 8);
        if shape("fc.weight") != Some((fct, fcs)) || shape("markov_w1.weight") != Some((8, vec![hp.n_vocab, 256])) || shape("blk.0.ffn_gate_exps.weight") != Some((12, vec![128, hp.ffn_expert, d]))
            || shape("blk.2.attn_kv_a_mqa.weight").is_none() || shape("blk.3.attn_norm.weight").is_some() || taps[2] != hp.n_layer || hp.kv_lora + hp.rot != 576 {
            return Err(e("not Ling-3.3-flash's DSpark drafter (three layers of 128 experts, fc in Q8_0)"));
        }
        let mut layers = Vec::new();
        let mut ram = 0;
        for l in 0..3 {
            let m: Vec<Mat> = NAMES.iter().map(|n| c.single(f, &format!("blk.{l}.{n}"), &spec, &mut raw)).collect::<Result<_>>()?;
            let table = |m: &Mat| -> Result<DevBuf> {
                let one = m.w.len / hp.n_head;
                let a: Vec<u64> = (0..SMALL * hp.n_head).map(|j| m.w.ptr() as u64 + (j % hp.n_head * one) as u64).collect();
                let t = DevBuf::new(g, a.len() * 8)?;
                t.write(0, crate::card::bytes(&a))?;
                Ok(t)
            };
            let stack = |n: &str| -> Result<q4k::Stack> {
                let n = format!("blk.{l}.{n}_exps.weight");
                let (ty, s) = shape(&n).ok_or_else(|| e(format!("the drafter has no {n}")))?;
                if q4k::block(ty).is_none() || s.len() != 3 {
                    return Err(e(format!("{n}: type {ty} is none of the drafter's (Q4_K, Q6_K)")));
                }
                Ok(q4k::Stack { ty, w: read(&n)?, rows: s[1], cols: s[2] })
            };
            let experts = [stack("ffn_gate")?, stack("ffn_up")?, stack("ffn_down")?];
            ram += experts.iter().map(|s| s.w.len()).sum::<usize>();
            layers.push(Layer { kt: table(&m[KB])?, vt: table(&m[VB])?, m, bias: floats(&format!("blk.{l}.exp_probs_b.bias"))?, experts });
        }
        // fc [d][3 d] in three: rows of 3 d / 32 blocks of 34 bytes, cut across
        let (all, n) = (read("fc.weight")?, d / 32 * 34);
        let fc = (0..3).map(|k| {
            let part: Vec<u8> = all.chunks_exact(3 * n).flat_map(|r| r[k * n..(k + 1) * n].iter().copied()).collect();
            let w = DevBuf::new(g, part.len())?;
            w.write(0, &part)?;
            Ok(Mat { w, ty: 8, rows: d, cols: d })
        }).collect::<Result<_>>()?;
        Ok(Drafter { layers, fc, taps, ctx_norm: c.single(f, "enc.output_norm.weight", &spec, &mut raw)?.w, out_norm: c.single(f, "output_norm.weight", &spec, &mut raw)?.w, w1: read("markov_w1.weight")?,
                     w2: c.single(f, "markov_w2.weight", &spec, &mut raw)?, conf: floats("conf_proj.weight")?, conf_b: floats("conf_proj.bias")?[0],
                     router: Router { groups: 8, groups_used: 4, used: 4, scale: 2.5 }, back: std::sync::Mutex::new(HostBuf::new(g, SMALL * (d + 128) * 4)?), ram })
    }

    pub fn context(&self, m: &Model) -> Result<Context> {
        Ok(Context { rows: (0..3).map(|_| DevBuf::new(m.gpu(), (KEPT + SMALL) * ROW)).collect::<Result<_>>()?, base: 0, from: 0 })
    }

    /// feat [t][C] += the part of the projection that layer rows x [t][C] (tap `k`) have in it
    pub fn take(&self, c: &Card, k: usize, x: &DevBuf, feat: &DevBuf, t: usize) -> Result<()> {
        let mark = c.arena.mark();
        let d = self.fc[k].rows;
        let y = c.mm(&self.fc[k], x, None, t)?;
        run!(c, add(feat.fp(), y.fp(), (t * d) as i64))?;
        c.arena.rewind(mark);
        Ok(())
    }

    /// The projected rows of positions pos .. pos + t into the session's context
    pub fn put(&self, m: &Model, s: &mut Context, feat: &DevBuf, pos: usize, t: usize) -> Result<()> {
        let (c, hp) = (&m.card, &m.hp);
        // (no more than the window is ever seen)
        let skip = t.saturating_sub(WINDOW);
        let (pos, t) = (pos + skip, t - skip);
        if skip > 0 || pos < s.base || pos > s.base + KEPT {
            s.reset(pos);
        } else if pos + t - s.base > KEPT {
            let keep = WINDOW.min(pos - s.base);
            for r in &s.rows {
                // (the two do not overlap: a context that is full has more than twice the window behind it, less at most one pass)
                let from = pos - keep - s.base;
                if from < keep {
                    let tmp = c.arena.bytes(keep * ROW)?;
                    tmp.copy_within(0, r, from * ROW, keep * ROW)?;
                    r.copy_within(0, &tmp, 0, keep * ROW)?;
                } else {
                    r.copy_within(0, r, from * ROW, keep * ROW)?;
                }
            }
            s.base = pos - keep;
            s.from = s.from.max(s.base);
        }
        for r in (0..t).step_by(crate::forward::CHUNK) {
            let n = crate::forward::CHUNK.min(t - r);
            let mark = c.arena.mark();
            let x = c.rms(&feat.view((skip + r) * hp.n_embd * 4, n * hp.n_embd * 4)?, &self.ctx_norm, n, hp.n_embd, hp.eps)?;
            let a = c.act(&x, n, hp.n_embd)?;
            for (l, rows) in self.layers.iter().zip(&s.rows) {
                let kv = c.mm(&l.m[KVA], &x, Some(&a), n)?;
                let to = rows.view((pos + r - s.base) * ROW, n * ROW)?;
                run!(c, cache_put(kv.fp(), l.m[KVN].w.fp(), to.ptr(), n as i64, (pos + r) as i64, hp.eps, hp.rope_base, i32::from(hp.halves)))?;
            }
            c.arena.rewind(mark);
        }
        Ok(())
    }

    /// Up to `max` drafts of what follows token `x` at position `pos`, while the chance that all so far are kept is at least `p_min`
    pub fn draft(&self, m: &Model, s: &Context, x: u32, pos: usize, max: usize, p_min: f32) -> Result<Vec<u32>> {
        let (c, hp) = (&m.card, &m.hp);
        let (d, h, t) = (hp.n_embd, hp.n_head, BLOCK);
        let (n, base, halves) = (t as i64, hp.rope_base, i32::from(hp.halves));
        let cur = m.embed(&[x, MASK, MASK, MASK, MASK])?;
        let m0 = c.arena.mark();
        let at = pos - s.base;
        let lo = at.saturating_sub(WINDOW).max(s.from - s.base);
        for (w, rows) in self.layers.iter().zip(&s.rows) {
            c.arena.rewind(m0);
            let xn = c.rms(&cur, &w.m[NORM].w, t, d, hp.eps)?;
            let a = c.act(&xn, t, d)?;
            let qr = c.rms(&c.mm(&w.m[QA], &xn, Some(&a), t)?, &w.m[QAN].w, t, hp.q_lora, hp.eps)?;
            let kv = c.mm(&w.m[KVA], &xn, Some(&a), t)?;
            run!(c, cache_put(kv.fp(), w.m[KVN].w.fp(), rows.view(at * ROW, t * ROW)?.ptr(), n, pos as i64, hp.eps, base, halves))?;
            let gate = c.mm(&w.m[GATE], &xn, Some(&a), t)?;
            let q = c.mm(&w.m[QB], &qr, None, t)?;
            let qn = c.arena.f32(t * h * hp.nope)?;
            qn.copy_2d(0, hp.nope * 4, &q, 0, (hp.nope + hp.rot) * 4, hp.nope * 4, t * h)?;
            let kq = m.heads(&w.m[KB], &w.kt, &qn, t)?;
            let qt = c.arena.f32(t * h * (hp.kv_lora + hp.rot))?;
            run!(c, query(q.fp(), kq.fp(), qt.fp(), n, h as i64, pos as i64, base, halves))?;
            let u = c.arena.f32(t * h * hp.kv_lora)?;
            // each of the block's rows sees the window and the whole block: a row at the block's last place each
            let seen = rows.view(lo * ROW, (at + t - lo) * ROW)?;
            for r in 0..t {
                run!(c, attend(qt.fp().wrapping_add(r * h * (hp.kv_lora + hp.rot)), seen.ptr(), u.fp().wrapping_add(r * h * hp.kv_lora), 1, h as i64, (at + t - 1 - lo) as i64,
                               1.0 / ((hp.nope + hp.rot) as f32).sqrt(), std::ptr::null(), std::ptr::null(), 0))?;
            }
            let o = m.heads(&w.m[VB], &w.vt, &u, t)?;
            run!(c, head_gate(o.fp(), gate.fp(), n, h as i64, hp.v_dim as i64))?;
            run!(c, add(cur.fp(), c.mm(&w.m[OUT], &o, None, t)?.fp(), (t * d) as i64))?;
            // the routed half: the rows and their scores to the host, whose the experts are
            let fx = c.arena.f32(t * (d + 128))?;
            let rows = fx.view(0, t * d * 4)?;
            c.rms_to(&cur, &w.m[FNORM].w, &rows, t, d, hp.eps)?;
            c.mul(&w.m[ROUTE], &rows, None, &fx.view(t * d * 4, t * 128 * 4)?, t)?;
            let mut back = self.back.lock().unwrap_or_else(|x| x.into_inner());
            c.fetch(&fx, &mut back.as_mut_slice()[..t * (d + 128) * 4])?;
            let ready = c.gpu.ticket()?;
            let a = c.act(&rows, t, d)?;
            let (g, up) = (c.mm(&w.m[SG], &rows, Some(&a), t)?, c.mm(&w.m[SU], &rows, Some(&a), t)?);
            run!(c, swiglu(g.fp(), up.fp(), g.fp(), (t * w.m[SG].rows) as i64, f32::INFINITY))?;
            let y = c.mm(&w.m[SD], &g, None, t)?;
            run!(c, add(cur.fp(), y.fp(), (t * d) as i64))?;
            if let Some(k) = ready {
                c.gpu.wait_ticket(k)?;
            }
            // SAFETY: page-locked memory starts on a page; any bits are a float.
            let all: &[f32] = unsafe { std::slice::from_raw_parts(back.as_slice().as_ptr().cast(), t * (d + 128)) };
            let (mut ids, mut wts) = (Vec::new(), Vec::new());
            route(&all[t * d..], &w.bias, &self.router, &mut ids, &mut wts);
            let uses: Vec<(usize, usize, f32)> = ids.iter().zip(&wts).enumerate().map(|(i, (&x, &p))| (i / self.router.used, x, p)).collect();
            let mut o = vec![0f32; t * d];
            q4k::experts(&m.pool, &w.experts, &uses, &all[..t * d], &mut o);
            drop(back);
            run!(c, add(cur.fp(), c.up(&o)?.fp(), (t * d) as i64))?;
        }
        c.arena.rewind(m0);
        let hs = c.rms(&cur, &self.out_norm, max, d, hp.eps)?;
        let logits = c.mm(&m.output, &hs, None, max)?;
        let hv = hs.to_f32()?;
        let best_id = c.arena.bytes(4)?;
        let (mut out, mut prev, mut p) = (Vec::with_capacity(max), x, 1f32);
        for (i, hr) in hv.chunks_exact(d).enumerate() {
            let w1 = q8_row(&self.w1, 256, prev as usize);
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |s, (a, b)| s + a * b);
            p /= 1.0 + (-(dot(hr, &self.conf[..d]) + dot(&w1, &self.conf[d..]) + self.conf_b)).exp();
            if p < p_min {
                break;
            }
            let row = logits.view(i * hp.n_vocab * 4, hp.n_vocab * 4)?;
            let mark = c.arena.mark();
            run!(c, add(row.fp(), c.mm(&self.w2, &c.up(&w1)?, None, 1)?.fp(), hp.n_vocab as i64))?;
            run!(c, argmax(row.fp(), best_id.ptr().cast(), 1, hp.n_vocab as i64))?;
            let mut id_bytes = [0u8; 4];
            best_id.read(0, &mut id_bytes)?;
            c.arena.rewind(mark);
            prev = u32::from_le_bytes(id_bytes);
            out.push(prev);
        }
        Ok(out)
    }
}
