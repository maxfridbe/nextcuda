//! `nextcuda kernels`: the engine's kernels against host arithmetic (docs/ports/ling33.md, "Checks"). The experts' int8 products against the host's own,
//! bit for bit, on the file's experts; the sparse attention's kernels against plain definitions in double precision on made-up inputs.

use std::path::Path;
use std::sync::Arc;

use nextcuda_core::{DevBuf, Gpu, Result};
use nextcuda_gguf::Gguf;

use crate::card::bytes;
use crate::ffi::{self, check, Api};
use crate::model::Hp;
use crate::{cpu, e};

/// A fixed pseudo-random input in [-1, 1)
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut st = seed | 1;
    (0..n).map(|_| {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }).collect()
}

struct T {
    g: Arc<Gpu>,
    k: &'static Api,
    bad: usize,
}

macro_rules! call {
    ($t:expr, $f:ident ( $($a:expr),* $(,)? )) => {
        // SAFETY: buffers of the sizes the kernel's declaration names, alive until the reads below.
        check(unsafe { ($t.k.$f)($t.g.raw(), $($a),*) }, stringify!($f))
    };
}

impl T {
    fn up(&self, v: &[f32]) -> Result<DevBuf> {
        DevBuf::from_f32(&self.g, v)
    }
    fn raw<V: Copy>(&self, v: &[V]) -> Result<DevBuf> {
        let b = DevBuf::new(&self.g, std::mem::size_of_val(v).max(4))?;
        b.write(0, bytes(v))?;
        Ok(b)
    }
    fn zeros(&self, n: usize) -> Result<DevBuf> {
        let b = DevBuf::f32(&self.g, n)?;
        b.fill(0)?;
        Ok(b)
    }
    fn line(&mut self, name: &str, what: String, ok: bool) {
        self.bad += usize::from(!ok);
        println!("{name:<58} {what}{}", if ok { "" } else { "  BAD" });
    }
    /// the largest difference over the largest value
    fn near(&mut self, name: &str, got: &[f32], want: &[f64], limit: f64) {
        let top = want.iter().fold(1e-30f64, |m, v| m.max(v.abs()));
        let off = got.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max) / top;
        self.line(name, format!("off by {off:.1e} of the largest value (at most {limit:.0e})"), got.len() == want.len() && off <= limit && off.is_finite());
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// x's R values turned at `pos`: pair i by pos base^(-i / (R / 2))
fn turned(x: &[f64], pos: usize, base: f64, halves: bool) -> Vec<f64> {
    let n = x.len() / 2;
    let mut y = x.to_vec();
    for i in 0..n {
        let (a, b) = if halves { (i, i + n) } else { (2 * i, 2 * i + 1) };
        let (s, c) = (pos as f64 * base.powf(-(i as f64) / n as f64)).sin_cos();
        y[a] = x[a] * c - x[b] * s;
        y[b] = x[b] * c + x[a] * s;
    }
    y
}

fn d(v: &[f32]) -> Vec<f64> {
    v.iter().map(|v| *v as f64).collect()
}

fn half(v: f64) -> f64 {
    // the nearest half: its 10 bits of mantissa (values here are normal halves or 0)
    if v == 0.0 {
        return 0.0;
    }
    let step = 2f64.powi((v.abs().log2().floor() as i32).max(-14) - 10);
    (v / step).round_ties_even() * step
}

pub fn run(model: &Path, gpu: usize) -> std::result::Result<(), String> {
    let f = Gguf::open(model).map_err(|x| x.0)?;
    let hp = Hp::of(&f).map_err(|x| x.0)?;
    let g = Gpu::open(gpu).map_err(|x| x.0)?;
    println!("gpu: {}; host: {}", g.name, cpu::path());
    let mut t = T { g, k: ffi::api().map_err(|x| x.0)?, bad: 0 };
    experts(&mut t, &f, &hp).map_err(|x| x.0)?;
    fixed(&mut t).map_err(|x| x.0)?;
    rows(&mut t).map_err(|x| x.0)?;
    blocks(&mut t).map_err(|x| x.0)?;
    for (tt, pos, picked) in [(5usize, 0usize, false), (3, 1021, false), (4, 6001, true), (2, 4099, true)] {
        attend(&mut t, tt, pos, picked).map_err(|x| x.0)?;
    }
    if let Some(s) = ffi::silo_on(gpu).map_err(|x| x.0)? {
        println!("silo: {}", s.path.display());
        silo_many(&mut t, s, &f).map_err(|x| x.0)?;
        for (tt, pos, picked) in [(9usize, 3usize, false), (12, 1500, false), (11, 6001, true)] {
            silo_attend(&mut t, s, tt, pos, picked).map_err(|x| x.0)?;
        }
    }
    if t.bad > 0 {
        return Err(format!("{} checks failed", t.bad));
    }
    println!("all checks passed");
    Ok(())
}

/// The file's experts of every pair of types: 3 rows through 5 experts on the card and on the host
fn experts(t: &mut T, f: &Gguf, hp: &Hp) -> Result<()> {
    let (c, ff) = (hp.n_embd, hp.ffn_expert);
    let mut seen = Vec::new();
    let pool = cpu::Pool::new(7);
    for il in hp.n_dense..hp.n_layer {
        let (gu, dn) = hp.expert_types(f, il)?;
        if seen.contains(&(gu, dn)) {
            continue;
        }
        seen.push((gu, dn));
        let read = |n: &str, x: usize| -> Result<Vec<u8>> {
            let ten = f.tensor(&format!("blk.{il}.ffn_{n}_exps.weight")).ok_or_else(|| e("an expert tensor is missing"))?;
            let one = ten.bytes as usize / hp.n_expert;
            let mut v = vec![0u8; one];
            f.read_into(ten, (x * one) as u64, &mut v).map_err(|x| e(x.0))?;
            Ok(v)
        };
        let ids = [0usize, 77, 200, 300, hp.n_expert - 1];
        let ex: Vec<[Vec<u8>; 3]> = ids.iter().map(|&x| Ok([read("gate", x)?, read("up", x)?, read("down", x)?])).collect::<Result<_>>()?;
        // rows of sizes as the model's, one with a value far above the others
        let mut x = noise(3 * c, 0x9E37_79B9 + il as u64);
        x.iter_mut().for_each(|v| *v *= 2.0);
        x[c + 700] = 60.0;
        let uses: Vec<(usize, usize)> = (0..5).flat_map(|k| (0..3).filter(move |r| (k + r) % 4 != 0).map(move |r| (k, r))).collect();
        let lay = cpu::Layout { d: c, n_ff: ff, gu: gu.code() as i32, down: dn.code() as i32, clamp: hp.clamp[il] };
        let jobs: Vec<cpu::Job> = uses.iter().map(|&(k, r)| cpu::Job { gate: ex[k][0].as_ptr(), up: ex[k][1].as_ptr(), down: ex[k][2].as_ptr(), weight: 1.0, row: r }).collect();
        let mut want = vec![0f32; uses.len() * c];
        // SAFETY: whole experts of this layout.
        unsafe { cpu::expert_rows(&pool, &jobs, &lay, &x, &mut want) };
        let dev: Vec<Vec<DevBuf>> = ex.iter().map(|m| m.iter().map(|b| t.raw(b)).collect::<Result<_>>()).collect::<Result<_>>()?;
        for tiled in [false, true] {
            let mut tiles: Vec<i32> = Vec::new();
            let mut most = 1;
            for (j, u) in uses.iter().enumerate() {
                if tiled && j > 0 && uses[j - 1].0 == u.0 {
                    if let Some(n) = tiles.last_mut() {
                        *n += 1;
                        most = most.max(*n);
                    }
                } else {
                    tiles.extend([j as i32, 1]);
                }
            }
            let n = uses.len();
            let p: Vec<DevBuf> = (0..3).map(|m| t.raw(&uses.iter().map(|u| dev[u.0][m].ptr() as u64).collect::<Vec<_>>())).collect::<Result<_>>()?;
            let (rb, tb, xb) = (t.raw(&uses.iter().map(|u| u.1 as i32).collect::<Vec<_>>())?, t.raw(&tiles)?, t.up(&x)?);
            let (nq, nf) = (c.next_multiple_of(512), ff.next_multiple_of(512));
            let (q, dd, qh, dh) = (t.zeros(2 * 3 * nq / 4)?, t.zeros(2 * 3 * nq / 256)?, t.zeros(2 * n * nf / 4)?, t.zeros(2 * n * nf / 256)?);
            let (gb, ub, out) = (t.zeros(n * ff)?, t.zeros(n * ff)?, t.zeros(n * c)?);
            let (tp, nt, rp) = (tb.ptr().cast_const().cast(), tiles.len() as i64 / 2, rb.ptr().cast_const().cast());
            call!(t, q8_act(xb.fp(), c as i64, 3, c as i64, cpu::LOSS, q.ptr(), dd.fp()))?;
            call!(t, q8_mv(lay.gu, p[0].ptr(), tp, nt, i64::from(most), rp, q.ptr(), dd.fp(), 3, gb.fp(), ff as i64, c as i64))?;
            call!(t, q8_mv(lay.gu, p[1].ptr(), tp, nt, i64::from(most), rp, q.ptr(), dd.fp(), 3, ub.fp(), ff as i64, c as i64))?;
            call!(t, q8_middle(gb.fp(), ub.fp(), gb.fp(), (n * ff) as i64, lay.clamp))?;
            call!(t, q8_act(gb.fp(), ff as i64, n as i64, ff as i64, cpu::LOSS_MIDDLE, qh.ptr(), dh.fp()))?;
            call!(t, q8_mv(lay.down, p[2].ptr(), tp, nt, i64::from(most), std::ptr::null(), qh.ptr(), dh.fp(), n as i64, out.fp(), c as i64, ff as i64))?;
            let got = out.to_f32()?;
            let off = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            t.line(&format!("layer {il}'s experts {}/{}{}, {n} uses", gu.name(), dn.name(), if tiled { ", in tiles" } else { "" }),
                   if off == 0 { "the host's bits".into() } else { format!("{off} of {} values differ from the host's", got.len()) }, off == 0);
        }
        // and the host's against the plain decoder in double
        let mul = |ty: i32, w: &[u8], x: &[f64]| -> Vec<f64> {
            let mut v = vec![0f32; w.len() / cpu::blocks::row_bytes(ty, x.len()) * x.len()];
            cpu::blocks::dequant(ty, w, &mut v);
            v.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
        };
        let (k, r) = uses[0];
        let xr = d(&x[r * c..(r + 1) * c]);
        let (gv, uv) = (mul(lay.gu, &ex[k][0], &xr), mul(lay.gu, &ex[k][1], &xr));
        let bound = lay.clamp as f64;
        let h: Vec<f64> = gv.iter().zip(&uv).map(|(g, u)| (g * sigmoid(*g)).min(bound) * u.clamp(-bound, bound)).collect();
        let y = mul(lay.down, &ex[k][2], &h);
        let (e2, w2) = want[..c].iter().zip(&y).fold((0f64, 0f64), |(a, b), (g, w)| (a + (*g as f64 - w).powi(2), b + w * w));
        t.line(&format!("  the host's expert {} against double precision", ids[k]), format!("relative error {:.1e} (int8 activations: at most 3e-2)", (e2 / w2).sqrt()), (e2 / w2).sqrt() < 0.03);
    }
    Ok(())
}

/// The fixed-point sums against the host's
fn fixed(t: &mut T) -> Result<()> {
    let (c, n) = (512usize, 6usize);
    let (out, w) = (noise(n * c, 5), noise(n, 6));
    // rows 3 and 1 of 5: uses 0, 2, 5 and 1, 3, 4
    let (rows, tp, ent) = ([3i32, 1], [0i32, 3, 6], [0i32, 2, 5, 1, 3, 4]);
    let wo: Vec<f32> = ent.iter().map(|&i| w[i as usize]).collect();
    let acc = t.zeros(5 * c * 2)?;
    let (ob, rb, tb, eb, wb) = (t.up(&out)?, t.raw(&rows)?, t.raw(&tp)?, t.raw(&ent)?, t.up(&wo)?);
    call!(t, acc(ob.fp(), rb.ptr().cast_const().cast(), tb.ptr().cast_const().cast(), eb.ptr().cast_const().cast(), wb.fp(), acc.ptr().cast(), 2, c as i64))?;
    let h: Vec<i64> = (0..2 * c as i64).map(|i| i * 1_000_003 - 7).collect();
    let hb = t.raw(&h)?;
    call!(t, acc_rows(hb.ptr().cast_const().cast(), rb.ptr().cast_const().cast(), acc.ptr().cast(), 2, c as i64))?;
    let y = t.zeros(5 * c)?;
    call!(t, acc_out(acc.ptr().cast_const().cast(), y.fp(), (5 * c) as i64))?;
    let got = y.to_f32()?;
    let mut want = vec![0i64; 5 * c];
    for (r, &row) in rows.iter().enumerate() {
        for i in 0..c {
            let s: i64 = (tp[r]..tp[r + 1]).map(|j| (w[ent[j as usize] as usize] as f64 * out[ent[j as usize] as usize * c + i] as f64 * cpu::FIX).round_ties_even() as i64).sum();
            want[row as usize * c + i] = s + h[r * c + i];
        }
    }
    let off = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != ((**b as f64 / cpu::FIX) as f32).to_bits() && !(**a == 0.0 && **b == 0)).count();
    t.line("a prompt's fixed-point sums", if off == 0 { "the host's bits".into() } else { format!("{off} values differ") }, off == 0);
    Ok(())
}

/// The cache's rows, the queries, the indexer's rotary, the gates
fn rows(t: &mut T) -> Result<()> {
    let base = 2e7f32;
    for halves in [true, false] {
        let (tt, pos) = (11usize, 70_001usize);
        let (kv, w) = (noise(tt * 576, 21), noise(512, 22));
        let (kb, wb, out) = (t.up(&kv)?, t.up(&w)?, t.zeros(tt * 288)?);
        call!(t, cache_put(kb.fp(), wb.fp(), out.ptr(), tt as i64, pos as i64, 1e-6, base, i32::from(halves)))?;
        let mut b = vec![0u8; tt * 1152];
        out.read(0, &mut b)?;
        let got: Vec<f32> = b.chunks_exact(2).map(|c| cpu::blocks::half(u16::from_le_bytes([c[0], c[1]]))).collect();
        let mut want = Vec::new();
        for r in 0..tt {
            let x = d(&kv[r * 576..(r + 1) * 576]);
            let inv = 1.0 / (x[..512].iter().map(|v| v * v).sum::<f64>() / 512.0 + 1e-6).sqrt();
            want.extend((0..512).map(|i| half(x[i] * inv * w[i] as f64)));
            want.extend(turned(&x[512..], pos + r, base as f64, halves));
        }
        // (a half's own rounding, and a float angle's at 70,000: 7e4 x 6e-8)
        t.near(&format!("cache rows, {}", if halves { "halves" } else { "pairs" }), &got, &want, 6e-3);
        let (h, tq) = (8usize, 3usize);
        let (q, kq) = (noise(tq * h * 192, 23), noise(tq * h * 512, 24));
        let (qb, kqb, o) = (t.up(&q)?, t.up(&kq)?, t.zeros(tq * h * 576)?);
        call!(t, query(qb.fp(), kqb.fp(), o.fp(), tq as i64, h as i64, 9_000, base, i32::from(halves)))?;
        let mut want = Vec::new();
        for r in 0..tq * h {
            want.extend(d(&kq[r * 512..(r + 1) * 512]));
            want.extend(turned(&d(&q[r * 192 + 128..(r + 1) * 192]), 9_000 + r / h, base as f64, halves));
        }
        t.near("  the queries", &o.to_f32()?, &want, 2e-3);
    }
    let x = noise(5 * 32 * 128, 25);
    let xb = t.up(&x)?;
    call!(t, rope(xb.fp(), 5, 32, 128, 64, 333, base, 0))?;
    let want: Vec<f64> = x.chunks(128).enumerate().flat_map(|(r, v)| {
        let v = d(v);
        let mut y = turned(&v[..64], 333 + r / 32, base as f64, false);
        y.extend(&v[64..]);
        y
    }).collect();
    t.near("the indexer's queries turned", &xb.to_f32()?, &want, 1e-4);
    let (o, gate) = (noise(3 * 8 * 128, 26), noise(3 * 8, 27));
    let (ob, gb) = (t.up(&o)?, t.up(&gate)?);
    call!(t, head_gate(ob.fp(), gb.fp(), 3, 8, 128))?;
    let want: Vec<f64> = o.iter().enumerate().map(|(i, v)| *v as f64 * sigmoid(gate[i / 128] as f64)).collect();
    t.near("the heads' gate", &ob.to_f32()?, &want, 1e-6);
    let (g, u): (Vec<f32>, Vec<f32>) = (noise(4096, 28).iter().map(|v| v * 20.0).collect(), noise(4096, 29).iter().map(|v| v * 20.0).collect());
    for c in [10.0f32, f32::INFINITY] {
        let (gb, ub, out) = (t.up(&g)?, t.up(&u)?, t.zeros(4096)?);
        call!(t, swiglu(gb.fp(), ub.fp(), out.fp(), 4096, c))?;
        let b = c as f64;
        let want: Vec<f64> = g.iter().zip(&u).map(|(g, u)| (*g as f64 * sigmoid(*g as f64)).min(b) * (*u as f64).clamp(-b, b)).collect();
        t.near(&format!("the gated middle, bound {c}"), &out.to_f32()?, &want, 1e-6);
    }
    Ok(())
}

/// The blocks' keys, fed in pieces of 1, 6, 9 and 30 rows, against the definition over all rows
fn blocks(t: &mut T) -> Result<()> {
    let (n, dm, base) = (46usize, 128usize, 2e7f32);
    let (ik, ig, ape, w, b) = (noise(n * dm, 31), noise(n * dm, 32), noise(4 * dm, 33), noise(dm, 34), noise(dm, 35));
    let (ring, keys) = (t.zeros(16 * dm)?, t.zeros((n / 4 + 1) * dm)?);
    let (ab, wb, bb) = (t.up(&ape)?, t.up(&w)?, t.up(&b)?);
    let mut pos = 0;
    for m in [1usize, 6, 9, 30] {
        let (kb, gb) = (t.up(&ik[pos * dm..(pos + m) * dm])?, t.up(&ig[pos * dm..(pos + m) * dm])?);
        call!(t, blocks(ring.fp(), kb.fp(), gb.fp(), ab.fp(), wb.fp(), bb.fp(), keys.fp(), pos as i64, m as i64, dm as i64, 64, 1e-6, base))?;
        pos += m;
        t.g.sync()?;
    }
    let mut want = Vec::new();
    for j in 0..n / 4 {
        let v: Vec<f64> = (0..dm).map(|c| {
            let l: Vec<f64> = (0..4).map(|m| (ig[(4 * j + m) * dm + c] as f64 + ape[m * dm + c] as f64).exp()).collect();
            (0..4).map(|m| l[m] * ik[(4 * j + m) * dm + c] as f64).sum::<f64>() / l.iter().sum::<f64>()
        }).collect();
        let mean = v.iter().sum::<f64>() / dm as f64;
        let var = v.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / dm as f64;
        let y: Vec<f64> = (0..dm).map(|c| (v[c] - mean) / (var + 1e-6).sqrt() * w[c] as f64 + b[c] as f64).collect();
        want.extend(turned(&y[..64], 4 * j, base as f64, false));
        want.extend(&y[64..]);
    }
    let got = keys.to_f32()?;
    t.near("the blocks' keys, their rows in four pieces", &got[..n / 4 * dm], &want, 2e-5);
    Ok(())
}

/// The attention over a cache of halves: every position, or 512 picked blocks and the unfinished one; each row alone the same bits
fn attend(t: &mut T, tt: usize, pos: usize, picked: bool) -> Result<()> {
    let (h, n, scale) = (8usize, pos + tt, 1.0 / 192f64.sqrt());
    let cells: Vec<f64> = noise(n * 576, 41).iter().map(|v| half(*v as f64)).collect();
    let hb: Vec<u8> = cells.iter().flat_map(|v| to_half(*v).to_le_bytes()).collect();
    let cache = t.raw(&hb)?;
    let q: Vec<f32> = noise(tt * h * 576, 42).iter().map(|v| v * 4.0).collect();
    let k = 512;
    // every row's own blocks, ascending: from a stride that differs by row
    let sel: Vec<i32> = (0..tt).flat_map(|r| { let seen = (pos + r + 1) / 4; (0..k).map(move |i| (i * seen / k) as i32) }).collect();
    let (qb, sb, cb, u) = (t.up(&q)?, t.raw(&sel)?, t.raw(&vec![k as i32; tt])?, t.zeros(tt * h * 512)?);
    let (sp, cp): (*const i32, *const i32) = if picked { (sb.ptr().cast_const().cast(), cb.ptr().cast_const().cast()) } else { (std::ptr::null(), std::ptr::null()) };
    call!(t, attend(qb.fp(), cache.ptr(), u.fp(), tt as i64, h as i64, pos as i64, scale as f32, sp, cp, k as i64))?;
    let got = u.to_f32()?;
    let mut want = Vec::new();
    for r in 0..tt {
        let p = pos + r;
        let at: Vec<usize> = if picked { sel[r * k..(r + 1) * k].iter().flat_map(|&b| (0..4).map(move |i| 4 * b as usize + i)).chain((p + 1) / 4 * 4..p + 1).collect() } else { (0..=p).collect() };
        for hh in 0..h {
            let qv = d(&q[(r * h + hh) * 576..(r * h + hh + 1) * 576]);
            let s: Vec<f64> = at.iter().map(|&c| qv.iter().zip(&cells[c * 576..]).map(|(a, b)| a * b).sum::<f64>() * scale).collect();
            let m = s.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
            let e: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
            let z: f64 = e.iter().sum();
            want.extend((0..512).map(|i| at.iter().zip(&e).map(|(&c, e)| cells[c * 576 + i] * e).sum::<f64>() / z));
        }
    }
    t.near(&format!("attention of {tt} rows at {pos}, {}", if picked { "512 blocks and the rest" } else { "every position" }), &got, &want, 2e-5);
    // the last row alone
    let r = tt - 1;
    let one = t.zeros(h * 512)?;
    let (sp, cp) = if picked { (sp.wrapping_add(r * k), cp.wrapping_add(r)) } else { (sp, cp) };
    call!(t, attend(qb.fp().wrapping_add(r * h * 576), cache.ptr(), one.fp(), 1, h as i64, (pos + r) as i64, scale as f32, sp, cp, k as i64))?;
    let same = one.to_f32()?.iter().zip(&got[r * h * 512..]).all(|(a, b)| a.to_bits() == b.to_bits());
    t.line("  its last row alone", if same { "the same bits".into() } else { "other bits".into() }, same);
    Ok(())
}

/// The silo's several products in a launch against one each, bit for bit: the file's Q8_0 projections, and made Q5_K and Q4_K
fn silo_many(t: &mut T, s: &ffi::Silo, f: &Gguf) -> Result<()> {
    let (rows, cols) = (8192usize, 4096usize);
    let q8: Vec<DevBuf> = ["attn_q", "ssm_f_a", "ssm_g_a"].iter().map(|n| {
        let ten = f.tensor(&format!("blk.8.{n}.weight")).ok_or_else(|| e("a projection is missing"))?;
        t.raw(&f.read(ten).map_err(|x| e(x.0))?)
    }).collect::<Result<_>>()?;
    for (ty, bytes) in [(8i32, 34 * 8), (13, 176), (12, 144)] {
        let m: Vec<DevBuf> = q8.iter().map(|q| {
            if ty == 8 {
                return q.view(0, q.len);
            }
            let to = DevBuf::new(&t.g, rows * cols / 256 * bytes)?;
            call!(t, requant(8, q.ptr(), std::ptr::null(), rows as i64, cols as i64, ty, to.ptr()))?;
            Ok(to)
        }).collect::<Result<_>>()?;
        for nc in [1usize, 2, 5, 8] {
            let x = t.up(&noise(nc * cols, 61 + nc as u64))?;
            // SAFETY: a size, from two numbers.
            let xq = DevBuf::new(&t.g, unsafe { (t.k.q8_1_bytes)(cols as i64, nc as i64) })?;
            call!(t, quantize(x.fp(), nc as i64, cols as i64, xq.ptr()))?;
            let (a, b) = (t.zeros(3 * nc * rows)?, t.zeros(3 * nc * rows)?);
            for (i, m) in m.iter().enumerate() {
                call!(t, mv(ty, m.ptr(), xq.ptr(), a.fp().wrapping_add(i * nc * rows), cols as i64, rows as i64, nc as i64, 1))?;
            }
            let w: Vec<*const std::ffi::c_void> = m.iter().map(|m| m.ptr().cast_const()).collect();
            let y: Vec<*mut f32> = (0..3).map(|i| b.fp().wrapping_add(i * nc * rows)).collect();
            // SAFETY: three matrices of the type, their outputs [nc][rows] each.
            check(unsafe { (s.mv_many)(t.g.raw(), ty, 3, w.as_ptr(), xq.ptr().cast_const(), y.as_ptr(), [rows as i64; 3].as_ptr(), cols as i64, nc as i64) }, "silo mv_many")?;
            let off = a.to_f32()?.iter().zip(&b.to_f32()?).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            // the clock: five of the layer's in turn, launched 40 times
            let clock = |many: bool| -> Result<f64> {
                t.g.sync()?;
                let t0 = std::time::Instant::now();
                for _ in 0..40 {
                    if many {
                        // SAFETY: as above.
                        check(unsafe { (s.mv_many)(t.g.raw(), ty, 3, w.as_ptr(), xq.ptr().cast_const(), y.as_ptr(), [rows as i64; 3].as_ptr(), cols as i64, nc as i64) }, "silo mv_many")?;
                    } else {
                        for (i, m) in m.iter().enumerate() {
                            call!(t, mv(ty, m.ptr(), xq.ptr(), a.fp().wrapping_add(i * nc * rows), cols as i64, rows as i64, nc as i64, 1))?;
                        }
                    }
                }
                t.g.sync()?;
                Ok(t0.elapsed().as_secs_f64() / 40.0)
            };
            let (one, many) = (clock(false)?, clock(true)?);
            let gb = 3.0 * (rows * cols / 256 * bytes) as f64 / 1e9;
            t.line(&format!("silo: three products at once, type {ty}, {nc} columns"),
                   format!("{} ({:.0} us at {:.0} GB/s, one by one {:.0} us at {:.0})", if off == 0 { "the same bits".into() } else { format!("{off} values differ") }, many * 1e6, gb / many, one * 1e6, gb / one), off == 0);
        }
    }
    Ok(())
}

/// The silo's attention for many rows against the plain one, relative to its rounding of the queries to halves
fn silo_attend(t: &mut T, s: &ffi::Silo, tt: usize, pos: usize, picked: bool) -> Result<()> {
    let (h, n, scale, k) = (64usize, pos + tt, 1.0 / 192f32.sqrt(), 512usize);
    let hb: Vec<u8> = noise(n * 576, 51).iter().flat_map(|v| to_half(half(*v as f64)).to_le_bytes()).collect();
    let cache = t.raw(&hb)?;
    let q: Vec<f32> = noise(tt * h * 576, 52).iter().map(|v| half(*v as f64 * 4.0) as f32).collect();
    let sel: Vec<i32> = (0..tt).flat_map(|r| { let seen = (pos + r + 1) / 4; (0..k).map(move |i| (i * seen / k) as i32) }).collect();
    let (qb, sb, cb, a, b) = (t.up(&q)?, t.raw(&sel)?, t.raw(&vec![k as i32; tt])?, t.zeros(tt * h * 512)?, t.zeros(tt * h * 512)?);
    let (sp, cp): (*const i32, *const i32) = if picked { (sb.ptr().cast_const().cast(), cb.ptr().cast_const().cast()) } else { (std::ptr::null(), std::ptr::null()) };
    call!(t, attend(qb.fp(), cache.ptr(), a.fp(), tt as i64, h as i64, pos as i64, scale, sp, cp, k as i64))?;
    // SAFETY: as the plain kernel's.
    check(unsafe { (s.attend)(t.g.raw(), qb.fp(), cache.ptr(), b.fp(), tt as i64, h as i64, pos as i64, scale, sp, cp, k as i64) }, "silo attend")?;
    let want = d(&a.to_f32()?);
    t.near(&format!("silo: attention of {tt} rows at {pos}, {}", if picked { "512 blocks and the rest" } else { "every position" }), &b.to_f32()?, &want, 2e-3);
    Ok(())
}

/// A value that is a half already, as its bits
fn to_half(v: f64) -> u16 {
    let b = (v as f32).to_bits();
    let (s, e, m) = ((b >> 16 & 0x8000) as u16, (b >> 23 & 255) as i32 - 112, b & 0x7f_ffff);
    if e >= 1 {
        return s | (e as u16) << 10 | (m >> 13) as u16;
    }
    // subnormal: units of 2^-24
    s | (v.abs() * 16_777_216.0) as u16
}
