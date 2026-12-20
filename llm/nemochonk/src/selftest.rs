//! `nextcuda kernels MODEL`: this engine's own kernels against the host. The experts' arithmetic (q8k, the act, the
//! int8 products from device and from pinned host memory, in tiles) must match `cpu` bit for bit; the router's picks
//! exactly; the streams, the delta products and the attention within float rounding of plain host loops.

use std::ffi::c_int;
use std::path::Path;

use nextcuda_core::{DevBuf, Gpu, HostBuf};
use nextcuda_gguf::Gguf;

use crate::{cpu, ffi};

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut r = seed | 1;
    (0..n)
        .map(|_| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            ((r >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        })
        .collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt() as f32
}

fn same_bits(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

pub fn kernels(model: &Path, gpu: usize) -> std::result::Result<(), String> {
    let er = |x: nextcuda_core::Error| x.0;
    let f = Gguf::open(model).map_err(|x| x.0)?;
    let g = Gpu::open(gpu).map_err(er)?;
    let k = ffi::api().map_err(er)?;
    println!("gpu: {}", g.name);
    let silo = ffi::silo_on(gpu).map_err(er)?;
    if let Some(sl) = silo {
        println!("silo: {}", sl.path.display());
    }
    let mut bad = 0usize;
    let mut verdict = |name: &str, ok: bool, what: String| {
        println!("{name:<28} {what}{}", if ok { "" } else { "  BAD" });
        bad += usize::from(!ok);
    };

    // the act over a sweep of values (and the specials)
    let mut xs: Vec<f32> = (-2000..6000).map(|i| i as f32 * 0.01).collect();
    xs.extend(noise(4096, 7).iter().map(|v| v * 20.0));
    xs.extend([0.0, -0.0, 1e-30, 1e30, f32::INFINITY, -f32::INFINITY, 3.999_999_8, 4.0]);
    let xd = DevBuf::from_f32(&g, &xs).map_err(er)?;
    // SAFETY: xs.len() floats in place.
    ffi::check(unsafe { (k.act)(g.raw(), xd.fp(), xs.len() as i64) }, "act").map_err(er)?;
    let got = xd.to_f32().map_err(er)?;
    let want: Vec<f32> = xs.iter().map(|v| cpu::act(*v)).collect();
    let d = same_bits(&got, &want);
    let truth: Vec<f32> = xs.iter().map(|v| if *v > 0.0 { let r = 16.0 * (*v as f64 / 16.0).tanh(); (r * r) as f32 } else { 0.0 }).collect();
    verdict("act", d == 0, format!("{d} of {} values differ from the host; {:.2e} from f64", xs.len(), rel(&want, &truth)));

    // the experts of the first MoE layer: expert 5's up and down, from the card's memory and from pinned host memory
    let l = (0..64).find(|l| f.tensor(&format!("blk.{l}.ffn_up_exps.weight")).is_some()).ok_or("no expert layer")?;
    for name in ["ffn_up_exps", "ffn_down_exps"] {
        let t = f.tensor(&format!("blk.{l}.{name}.weight")).ok_or("expert tensor")?;
        let n = t.shape.len();
        let (rows, cols) = (t.shape[n - 2] as usize, t.shape[n - 1] as usize);
        let ty = t.ty.code() as i32;
        let eb = rows * cols / 256 * cpu::block_bytes(ty);
        println!("{} shape {:?}: {} experts of {eb} bytes", t.name, t.shape, t.bytes as usize / eb);
        let ex = [5usize, 6];
        let mut raw = vec![0u8; 2 * eb];
        for (i, e) in ex.iter().enumerate() {
            f.read_into(t, (e * eb) as u64, &mut raw[i * eb..(i + 1) * eb]).map_err(|x| x.0)?;
        }
        let dev = DevBuf::new(&g, raw.len()).map_err(er)?;
        dev.write(0, &raw).map_err(er)?;
        let mut host = HostBuf::new(&g, raw.len()).map_err(er)?;
        host.as_mut_slice().copy_from_slice(&raw);
        let hv = host.device_view(0, raw.len()).map_err(er)?;
        // 11 activation rows: 9 entries of expert 5 (a tile of 8 and one of 1), 2 of expert 6
        let nt = 11usize;
        let x = noise(nt * cols, 0x9E37_79B9 ^ ty as u64);
        let xg = DevBuf::from_f32(&g, &x).map_err(er)?;
        let (qg, dg) = (DevBuf::new(&g, nt * cols).map_err(er)?, DevBuf::f32(&g, nt * cols / 256).map_err(er)?);
        // SAFETY: nt rows of cols floats, their int8 values and scales.
        ffi::check(unsafe { (k.q8k)(g.raw(), xg.fp(), qg.ptr().cast(), dg.fp(), nt as i64, cols as i64) }, "q8k").map_err(er)?;
        let (mut qh, mut dh) = (vec![0i8; nt * cols], vec![0f32; nt * cols / 256]);
        for r in 0..nt {
            cpu::q8k(&x[r * cols..(r + 1) * cols], &mut qh[r * cols..(r + 1) * cols], &mut dh[r * cols / 256..(r + 1) * cols / 256]);
        }
        let mut qb = vec![0u8; nt * cols];
        qg.read(0, &mut qb).map_err(er)?;
        let dgv = dg.to_f32().map_err(er)?;
        let qd = qb.iter().zip(&qh).filter(|(a, b)| **a as i8 != **b).count() + same_bits(&dgv, &dh);
        verdict(&format!("q8k {cols}"), qd == 0, format!("{qd} values or scales differ"));
        // entries: arow e = row e; tiles (0, 8), (8, 1), (9, 2)
        let ent_ex = [0usize, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1];
        let tiles: Vec<i32> = vec![0, 8, 8, 1, 9, 2];
        let arow: Vec<i32> = (0..nt as i32).collect();
        let want: Vec<f32> = (0..nt)
            .flat_map(|e| {
                let mut y = vec![0f32; rows];
                cpu::rows(ty, &raw[ent_ex[e] * eb..(ent_ex[e] + 1) * eb], cols, &qh[e * cols..(e + 1) * cols], &dh[e * cols / 256..(e + 1) * cols / 256], &mut y);
                y
            })
            .collect();
        // the host's AVX-512 rows (the CPU path for a pass's experts not on the card) against the scalar ones
        {
            let mut d = 0;
            let t0 = std::time::Instant::now();
            for e in 0..nt {
                let qe = &qh[e * cols..(e + 1) * cols];
                let mut s16 = vec![0i32; cols / 16];
                cpu::sums16(qe, &mut s16);
                let mut y = vec![0f32; rows];
                cpu::rows_fast(ty, &raw[ent_ex[e] * eb..(ent_ex[e] + 1) * eb], cols, qe, &dh[e * cols / 256..(e + 1) * cols / 256], &s16, 0, rows, &mut y);
                d += same_bits(&y, &want[e * rows..(e + 1) * rows]);
            }
            #[cfg(target_arch = "x86_64")]
            let simd = if cpu::x86::available() { "AVX-512 VNNI" } else { "scalar" };
            #[cfg(not(target_arch = "x86_64"))]
            let simd = "scalar";
            verdict(&format!("host rows ({simd})"), d == 0, format!("{d} values differ from the scalar rows ({:.2} ms for {nt} entries)", t0.elapsed().as_secs_f64() * 1e3));
        }
        // the float32 truth: the dequantized rows . the int8 activations
        for (label, base) in [("card", dev.ptr() as u64), ("pinned host", hv.ptr() as u64)] {
            let ptrs: Vec<u8> = ent_ex.iter().flat_map(|e| (base + (e * eb) as u64).to_le_bytes()).collect();
            let pd = DevBuf::new(&g, ptrs.len()).map_err(er)?;
            pd.write(0, &ptrs).map_err(er)?;
            let td = DevBuf::new(&g, 12 * 4).map_err(er)?;
            td.write(0, &tiles.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).map_err(er)?;
            let ad = DevBuf::new(&g, nt * 4).map_err(er)?;
            ad.write(0, &arow.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).map_err(er)?;
            let y = DevBuf::f32(&g, nt * rows).map_err(er)?;
            // SAFETY: nt entries' addresses, 3 tiles, rows, int8 activations, y [nt][rows].
            ffi::check(unsafe { (k.xmv)(g.raw(), ty as c_int, pd.ptr(), td.ptr().cast(), 3, ad.ptr().cast(), qg.ptr().cast(), dg.fp(), y.fp(), rows as i64, cols as i64) },
                       "xmv").map_err(er)?;
            let got = y.to_f32().map_err(er)?;
            let d = same_bits(&got, &want);
            verdict(&format!("xmv {} {rows}x{cols} {label}", t.ty.name()), d == 0, format!("{d} of {} values differ from the host", got.len()));
            if let Some(sl) = silo {
                for tm in [8i64, 2] {
                    // tile_max 2 with tiles of up to 2: the same entries cut finer
                    let tl: Vec<i32> = if tm == 8 { tiles.clone() } else { vec![0, 2, 2, 2, 4, 2, 6, 2, 8, 1, 9, 2] };
                    td.write(0, &tl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).map_err(er)?;
                    let y2 = DevBuf::f32(&g, nt * rows).map_err(er)?;
                    // SAFETY: as above, the silo's form.
                    ffi::check(unsafe { (sl.xmv)(g.raw(), ty as c_int, pd.ptr(), td.ptr().cast(), (tl.len() / 2) as i64, tm, ad.ptr().cast(), qg.ptr().cast(), dg.fp(), y2.fp(),
                                                 rows as i64, cols as i64) }, "silo xmv").map_err(er)?;
                    let d2 = same_bits(&y2.to_f32().map_err(er)?, &want);
                    verdict(&format!("  silo xmv tiles<={tm} {label}"), d2 == 0, format!("{d2} values differ from the host"));
                }
            }
        }
        // against float64 of the dequantized weights (nh's dequant) times the int8 rows: the products' own error
        let deq = DevBuf::new(&g, rows * cols * 2 * 2).map_err(er)?;
        // SAFETY: two experts' rows x cols values into halves.
        ffi::check(unsafe { (k.dequant_f16)(g.raw(), ty as c_int, dev.ptr(), 2 * (rows * cols) as i64, deq.ptr()) }, "dequant").map_err(er)?;
        let mut hb = vec![0u8; rows * cols * 4];
        deq.read(0, &mut hb).map_err(er)?;
        let wv: Vec<f32> = hb.chunks_exact(2).map(|c| cpu::half(u16::from_le_bytes([c[0], c[1]]))).collect();
        let truth: Vec<f32> = (0..nt)
            .flat_map(|e| {
                let w = &wv[ent_ex[e] * rows * cols..];
                (0..rows)
                    .map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * qh[e * cols + c] as f64 * dh[e * cols / 256 + c / 256] as f64).sum::<f64>() as f32)
                    .collect::<Vec<_>>()
            })
            .collect();
        println!("{:<28} {:.2e} (the int8 sums against float64 of the half weights)", "  error", rel(&want, &truth));
    }

    // the router: 512 sigmoid scores + bias, top 10
    {
        let (t, ne, kk) = (5usize, 512usize, 10usize);
        let lg = noise(t * ne, 11);
        let bias: Vec<f32> = noise(ne, 12).iter().map(|v| v * 0.1).collect();
        let (lgd, bd) = (DevBuf::from_f32(&g, &lg).map_err(er)?, DevBuf::from_f32(&g, &bias).map_err(er)?);
        let (ids, w) = (DevBuf::new(&g, t * kk * 4).map_err(er)?, DevBuf::f32(&g, t * kk).map_err(er)?);
        // SAFETY: logits [t][ne], bias [ne], ids and weights [t][kk].
        ffi::check(unsafe { (k.route)(g.raw(), lgd.fp(), bd.fp(), ids.ptr().cast(), w.fp(), t as i64, ne as i64, kk as i64, 3.16) }, "route").map_err(er)?;
        let mut ib = vec![0u8; t * kk * 4];
        ids.read(0, &mut ib).map_err(er)?;
        let gi: Vec<i32> = ib.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let gw = w.to_f32().map_err(er)?;
        let mut bad_ids = 0;
        let mut werr = 0f32;
        for r in 0..t {
            let p: Vec<f32> = lg[r * ne..(r + 1) * ne].iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut o: Vec<usize> = (0..ne).collect();
            o.sort_by(|&a, &b| (p[b] + bias[b]).total_cmp(&(p[a] + bias[a])).then(a.cmp(&b)));
            let sum: f64 = o[..kk].iter().map(|&i| p[i] as f64).sum();
            for j in 0..kk {
                bad_ids += usize::from(gi[r * kk + j] != o[j] as i32);
                werr = werr.max((gw[r * kk + j] - (p[o[j]] / sum as f32) * 3.16).abs());
            }
        }
        verdict("route", bad_ids == 0 && werr < 1e-5, format!("{bad_ids} picks differ, weights within {werr:.1e}"));
    }

    // the streams: a read and a write against the host's loops
    {
        let (t, c) = (3usize, 3072usize);
        let x = noise(t * c * 3, 21);
        let norm = noise(c, 22);
        let u = noise(t * c, 23);
        let (w, wr) = ([0.3f32, -1.2, 0.7], [0.5f32, 0.25, -0.75]);
        let mix = [0.9f32, 0.1, -0.2, 0.05, 1.1, 0.3, -0.4, 0.2, 0.8];
        let xd = DevBuf::from_f32(&g, &x).map_err(er)?;
        let (nd, ud, yd) = (DevBuf::from_f32(&g, &norm).map_err(er)?, DevBuf::from_f32(&g, &u).map_err(er)?, DevBuf::f32(&g, t * c).map_err(er)?);
        // SAFETY: x [t][c][3], y [t][c], norm c floats; then the write in place.
        unsafe {
            ffi::check((k.hc_read)(g.raw(), xd.fp(), w[0], w[1], w[2], nd.fp(), yd.fp(), t as i64, c as i64, 1e-5), "hc read").map_err(er)?;
            ffi::check((k.hc_write)(g.raw(), xd.fp(), mix.as_ptr(), wr[0], wr[1], wr[2], ud.fp(), t as i64, c as i64), "hc write").map_err(er)?;
        }
        let (gy, gx) = (yd.to_f32().map_err(er)?, xd.to_f32().map_err(er)?);
        let mut hy = vec![0f32; t * c];
        let mut hx = x.clone();
        for r in 0..t {
            let s: Vec<f32> = (0..c).map(|i| ((w[0] * x[(r * c + i) * 3]) as f64 + (w[1] * x[(r * c + i) * 3 + 1]) as f64 + (w[2] * x[(r * c + i) * 3 + 2]) as f64) as f32).collect();
            let ss: f64 = s.iter().map(|v| (v * v) as f64).sum();
            let sc = 1.0 / ((ss / c as f64) as f32 + 1e-5).sqrt();
            for i in 0..c {
                hy[r * c + i] = s[i] * sc * norm[i];
                let h: Vec<f32> = (0..3).map(|j| cpu::half(f16_bits(x[(r * c + i) * 3 + j]))).collect();
                for o in 0..3 {
                    let m = ((mix[3 * o] * h[0]) as f64 + (mix[3 * o + 1] * h[1]) as f64 + (mix[3 * o + 2] * h[2]) as f64) as f32;
                    hx[(r * c + i) * 3 + o] = m + wr[o] * u[r * c + i];
                }
            }
        }
        verdict("hc read", same_bits(&gy, &hy) == 0, format!("{} values differ ({:.1e})", same_bits(&gy, &hy), rel(&gy, &hy)));
        verdict("hc write", same_bits(&gx, &hx) == 0, format!("{} values differ ({:.1e})", same_bits(&gx, &hx), rel(&gx, &hx)));
    }

    // the delta-product scan over 5 rows against the host's
    {
        let (t, h) = (5usize, 2usize);
        let q = noise(t * h * 128, 31).iter().map(|v| v * 0.05).collect::<Vec<_>>();
        let kx = noise(t * 3 * h * 128, 32).iter().map(|v| v * 0.05).collect::<Vec<_>>();
        let v = noise(t * 3 * h * 64, 33);
        let beta: Vec<f32> = noise(t * 3 * h, 34).iter().map(|v| 0.5 + v * 0.1).collect();
        let gd: Vec<f32> = noise(t * h, 35).iter().map(|v| -0.1 + v * 0.02).collect();
        let s0 = noise(h * 64 * 128, 36).iter().map(|v| v * 0.1).collect::<Vec<_>>();
        let dv = |x: &[f32]| DevBuf::from_f32(&g, x);
        let (qd, kd, vd, bd, gdd, sd) = (dv(&q).map_err(er)?, dv(&kx).map_err(er)?, dv(&v).map_err(er)?, dv(&beta).map_err(er)?, dv(&gd).map_err(er)?, dv(&s0).map_err(er)?);
        let od = DevBuf::f32(&g, t * h * 64).map_err(er)?;
        // SAFETY: as documented in nc.h for t rows of h heads.
        ffi::check(unsafe { (k.gdp_scan)(g.raw(), qd.fp(), kd.fp(), vd.fp(), bd.fp(), gdd.fp(), sd.fp(), od.fp(), t as i64, h as i64) }, "gdp scan").map_err(er)?;
        let (go, gs) = (od.to_f32().map_err(er)?, sd.to_f32().map_err(er)?);
        let mut s = s0.clone();
        let mut o = vec![0f32; t * h * 64];
        for r in 0..t {
            for hh in 0..h {
                let dec = gd[r * h + hh].exp();
                for j in 0..64 {
                    let col = &mut s[(hh * 64 + j) * 128..(hh * 64 + j + 1) * 128];
                    col.iter_mut().for_each(|x| *x *= dec);
                    for u in 0..3 {
                        let kk = &kx[((r * 3 + u) * h + hh) * 128..][..128];
                        let dot: f32 = col.iter().zip(kk).map(|(a, b)| a * b).sum();
                        let delta = (v[((r * 3 + u) * h + hh) * 64 + j] - dot) * beta[(r * 3 + u) * h + hh];
                        col.iter_mut().zip(kk).for_each(|(a, b)| *a += b * delta);
                    }
                    let qq = &q[(r * h + hh) * 128..][..128];
                    o[(r * h + hh) * 64 + j] = col.iter().zip(qq).map(|(a, b)| a * b).sum::<f32>() * (1.0 / 128f32.sqrt());
                }
            }
        }
        let (eo, es) = (rel(&go, &o), rel(&gs, &s));
        verdict("gdp scan", eo < 1e-5 && es < 1e-5, format!("out {eo:.1e}, state {es:.1e}"));
    }

    // the attention: 4 rows at 37.. over 41 keys, all and a chosen 9
    {
        let (t, hn, d, p0, cap) = (4usize, 3usize, 256usize, 37usize, 64usize);
        let q = noise(t * hn * d, 41).iter().map(|v| v * 0.1).collect::<Vec<_>>();
        let kv = noise(cap * d, 42);
        let vv = noise(cap * d, 43);
        let half = |x: &[f32]| -> Vec<u8> { x.iter().flat_map(|v| f16_bits(*v).to_le_bytes()).collect() };
        let (kd, vd) = (DevBuf::new(&g, cap * d * 2).map_err(er)?, DevBuf::new(&g, cap * d * 2).map_err(er)?);
        kd.write(0, &half(&kv)).map_err(er)?;
        vd.write(0, &half(&vv)).map_err(er)?;
        let kh: Vec<f32> = kv.iter().map(|v| cpu::half(f16_bits(*v))).collect();
        let vh: Vec<f32> = vv.iter().map(|v| cpu::half(f16_bits(*v))).collect();
        let qd = DevBuf::from_f32(&g, &q).map_err(er)?;
        let sel: Vec<i32> = (0..t).flat_map(|r| [0, 3, 5, 8, 13, 21, 34, (p0 + r) as i32, 63]).collect();
        let sd = DevBuf::new(&g, sel.len() * 4).map_err(er)?;
        sd.write(0, &sel.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).map_err(er)?;
        for (label, use_sel) in [("attn all", false), ("attn chosen", true)] {
            let od = DevBuf::f32(&g, t * hn * d).map_err(er)?;
            let sp = if use_sel { sd.ptr().cast::<i32>() as *const i32 } else { std::ptr::null() };
            // SAFETY: q [t][hn][d], the half caches of cap rows, 9 places a row, out like q.
            ffi::check(unsafe { (k.attn)(g.raw(), qd.fp(), kd.ptr(), vd.ptr(), sp, 9, od.fp(), t as i64, hn as i64, d as i64, p0 as i64, 0.0625) }, "attn").map_err(er)?;
            let go = od.to_f32().map_err(er)?;
            let mut want = vec![0f32; t * hn * d];
            for r in 0..t {
                let keys: Vec<usize> = if use_sel { sel[r * 9..r * 9 + 9].iter().map(|v| *v as usize).filter(|&j| j <= p0 + r).collect() } else { (0..=p0 + r).collect() };
                for hh in 0..hn {
                    let qq = &q[(r * hn + hh) * d..][..d];
                    let sc: Vec<f64> = keys.iter().map(|&j| qq.iter().zip(&kh[j * d..(j + 1) * d]).map(|(a, b)| (*a * *b) as f64).sum::<f64>() * 0.0625).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let z: f64 = ex.iter().sum();
                    for i in 0..d {
                        want[(r * hn + hh) * d + i] = (keys.iter().zip(&ex).map(|(&j, p)| p * vh[j * d + i] as f64).sum::<f64>() / z) as f32;
                    }
                }
            }
            let er_ = rel(&go, &want);
            verdict(label, er_ < 1e-5, format!("{er_:.1e}"));
        }
    }

    if bad > 0 {
        return Err(format!("{bad} kernel checks failed"));
    }
    println!("all kernel checks passed");
    Ok(())
}

/// A float's nearest half (round to nearest even), as bits
pub fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 0xff {
        return s | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e2 = e - 127 + 15;
    if e2 >= 31 {
        return s | 0x7c00;
    }
    if e2 <= 0 {
        if e2 < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e2) as u32;
        let half_m = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let r = if rem > mid || (rem == mid && half_m & 1 == 1) { half_m + 1 } else { half_m };
        return s | r as u16;
    }
    let half_m = m >> 13;
    let rem = m & 0x1fff;
    let mut v = ((e2 as u32) << 10) | half_m;
    if rem > 0x1000 || (rem == 0x1000 && half_m & 1 == 1) {
        v += 1;
    }
    s | v as u16
}
