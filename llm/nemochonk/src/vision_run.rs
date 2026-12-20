//! The vision tower on the card (crate::vision has the host's side): a picture's rows from its patches, in float32, in
//! the engine's own arena (never the expert cache's slots). The weights are never kept on the card: each matrix is copied
//! from the host's copy (`Vision::weights`, held while pictures come) into the arena when it is used; cuBLAS's workspace
//! is the arena's too. After the deepseek41 engine's forward/vision.rs.
//!
//! ```text
//!   patches [n][3 * 14 * 14] -> the patch product -> rms (pre_ln) -> 30 blocks of
//!     x += out(attention(rope2d(q(rms(x))), rope2d(k(rms(x))), v(rms(x))))   (16 heads of 128, every patch sees every
//!                                                                              patch, a block of query rows at a time)
//!     x += down(silu(gate(rms(x))) * up(rms(x)))
//!   -> rms (mm.input_norm) -> 2 x 2 patches a row (F.unfold's order) -> the merger 8,192 -> 2,048
//!   -> mm.2(gelu(mm.1(.)))   (2,048 -> 3,072 -> 3,072; GELU's tanh form, ggml_gelu)
//! ```

use std::ffi::c_int;
use std::sync::Arc;

use nextcuda_core::{DevBuf, Result};

use crate::vision::{is_image, key_of, pos_of, Img, Slot, Vision, W, IMG_END};
use crate::{e, ffi, Nc};

/// cuBLAS's workspace
const WS: usize = 8 << 20;

impl Nc {
    /// The token a position embeds before its row is written over: a picture's [IMG_END] its own, its other positions 0
    pub(crate) fn token_of(&self, x: u32) -> Result<u32> {
        if !is_image(x) {
            return Ok(x);
        }
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's positions, and no vision projector (NS_NC_VISION)"))?;
        let img = vis.image(x)?;
        Ok(if img.plan.slot(pos_of(x)) == Slot::End { IMG_END } else { 0 })
    }

    /// The rows of the pictures `toks` names, made where they are not yet (the arena reset: at a pass's start)
    pub(crate) fn images_ready(&self, toks: &[u32]) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's positions, and no vision projector (NS_NC_VISION)"))?;
        let mut done: Vec<u32> = Vec::new();
        for &x in toks.iter().filter(|&&x| is_image(x)) {
            if done.contains(&key_of(x)) {
                continue;
            }
            done.push(key_of(x));
            let img = vis.image(x)?;
            if img.rows.lock().unwrap().is_none() {
                self.arena.reset();
                let r = self.image_rows(vis, &img);
                self.arena.reset();
                r?;
            }
        }
        Ok(())
    }

    /// The span positions among `toks` written over `emb`'s rows ([T][C]) with the projector's rows
    pub(crate) fn image_spans(&self, toks: &[u32], emb: &DevBuf) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's positions, and no vision projector (NS_NC_VISION)"))?;
        let d = self.g.n_embd;
        // (the token rows queued: done before their rows are written over)
        self.gpu.sync()?;
        let mut i = 0;
        while i < toks.len() {
            if !is_image(toks[i]) {
                i += 1;
                continue;
            }
            let key = key_of(toks[i]);
            let mut j = i;
            while j < toks.len() && is_image(toks[j]) && key_of(toks[j]) == key {
                j += 1;
            }
            let img = vis.image(toks[i])?;
            let rows = img.rows.lock().unwrap().clone();
            // runs of rows (the [IMG_END] position keeps its token row)
            let mut k = i;
            while k < j {
                if img.plan.slot(pos_of(toks[k])) == Slot::End {
                    k += 1;
                    continue;
                }
                let mut buf: Vec<f32> = Vec::new();
                let k0 = k;
                while k < j {
                    let pos = pos_of(toks[k]);
                    if pos >= img.plan.span() {
                        return Err(e(format!("a picture's position {pos} past its span of {}", img.plan.span())));
                    }
                    match img.plan.slot(pos) {
                        Slot::End => break,
                        Slot::Break => buf.extend_from_slice(&vis.brk),
                        Slot::Row(r) => buf.extend_from_slice(&rows.as_ref().ok_or_else(|| e("a picture's rows were not made"))?[r * d..(r + 1) * d]),
                    }
                    k += 1;
                }
                emb.write(k0 * d * 4, &f32_bytes(&buf))?;
            }
            i = j;
        }
        Ok(())
    }

    /// A picture's rows [lh * lw][n_embd]: the ViT, the merger and the projector on the card (kept with the picture)
    fn image_rows(&self, vis: &Vision, img: &Img) -> Result<Arc<Vec<f32>>> {
        let t0 = std::time::Instant::now();
        let v = ffi::vis()?;
        let (wts, read_s) = vis.weights()?;
        let px = img.patches.lock().unwrap().clone().ok_or_else(|| e("a picture without its patches"))?;
        let c = &vis.cfg;
        let pl = img.plan;
        let (n, d, nh, ff, pp) = (pl.vh * pl.vw, c.dim, c.heads, c.ff, 3 * c.patch * c.patch);
        let hd = d / nh;
        let ar = &self.arena;
        let g = self.raw();
        let room = ar.len().saturating_sub(ar.mark());
        // the ViT's lasting buffers (x, normed, q, k, v, att; kc in q's room is not possible: q is read after), three
        // matrices' room, the bf16 staging, cuBLAS's workspace
        let fixed = (6 * n * d + d * n + 3 * ff * d + 4 * d) * 4 + ff * d * 2 + WS + 64 * 256;
        let left = room.checked_sub(fixed).ok_or_else(|| e(format!("a picture of {n} patches needs {} MiB of the arena; it has {} MiB",
                                                                   fixed >> 20, room >> 20)))?;
        // the attention's scores a block of query rows at a time (at most 128 MiB), the MLP's rows with the rest
        let rb = ((left / 2).min(128 << 20) / (4 * nh * n)).clamp(1, n);
        let mb = ((left - rb * nh * n * 4) / (4 * 2 * ff)).clamp(1, n);
        let ws = ar.bytes(WS)?;
        let gemm = |bt: usize, m: usize, nn: usize, k: usize, x: (*const f32, usize, usize), w: (*const f32, usize, usize, bool), y: (*mut f32, usize, usize), beta: f32| -> Result<()> {
            // SAFETY: the callers' buffers hold the sizes named (row strides and batch strides in floats).
            ffi::check(unsafe {
                (v.gemm)(g, bt as i64, m as i64, nn as i64, k as i64, x.0, x.1 as i64, x.2 as i64, w.0, w.1 as i64, w.2 as i64, c_int::from(w.3), y.0, y.1 as i64,
                         y.2 as i64, 1.0, beta, ws.ptr(), WS as i64)
            }, "the vision tower's product")
        };
        // a weight into `dst` (float32): BF16 through `stage` (the copies wait for the stream's earlier work)
        let put = |dst: &DevBuf, w: &W, stage: &DevBuf, from: usize, count: usize| -> Result<()> {
            if w.bf16 {
                stage.write(0, &w.bytes[from * 2..(from + count) * 2])?;
                // SAFETY: count bf16 values into count floats.
                ffi::check(unsafe { (v.bf16)(g, stage.ptr(), dst.fp(), count as i64) }, "bf16 to float32")
            } else {
                dst.write(0, &w.bytes[from * 4..(from + count) * 4])
            }
        };
        let x = ar.f32(n * d)?;
        let normed = ar.f32(n * d)?;
        let q = ar.f32(n * d)?;
        let kx = ar.f32(n * d)?;
        let vx = ar.f32(n * d)?;
        let att = ar.f32(n * d)?;
        let kc = ar.f32(n * d)?;
        let stage = ar.bytes(ff * d * 2)?;
        let (wn1, wn2) = (ar.f32(d)?, ar.f32(d)?);
        let (w1, w2, w3) = (ar.f32(ff * d)?, ar.f32(ff * d)?, ar.f32(ff * d)?);
        let s = ar.f32(nh * rb * n)?;
        let gu = ar.f32(2 * mb * ff)?;
        let up = gu.view(mb * ff * 4, mb * ff * 4)?;
        let rms = |src: &DevBuf, w: &DevBuf, dst: &DevBuf, rows: usize| self.rms_eps(src, w, dst, rows, d, c.eps);
        let add = |dst: &DevBuf, src: &DevBuf| -> Result<()> {
            // SAFETY: n * d floats each.
            ffi::check(unsafe { (self.k.add2)(g, dst.fp(), src.fp(), dst.fp(), (n * d) as i64) }, "add")
        };
        {
            // the patch product: patches [n][pp] . W [d][pp]^T (its weight in w1's room), then pre_ln
            let xin = att.view(0, n * pp * 4).or_else(|_| ar.f32(n * pp))?;
            xin.write(0, &f32_bytes(&px))?;
            put(&w1, &wts.patch_w, &stage, 0, d * pp)?;
            gemm(1, n, d, pp, (xin.fp(), pp, 0), (w1.fp(), pp, 0, false), (normed.fp(), d, 0), 0.0)?;
            put(&wn1, &wts.pre_ln, &stage, 0, d)?;
            rms(&normed, &wn1, &x, n)?;
        }
        for b in &wts.blocks {
            put(&wn1, &b[0], &stage, 0, d)?;
            put(&wn2, &b[5], &stage, 0, d)?;
            rms(&x, &wn1, &normed, n)?;
            put(&w1, &b[1], &stage, 0, d * d)?;
            put(&w2, &b[2], &stage, 0, d * d)?;
            put(&w3, &b[3], &stage, 0, d * d)?;
            gemm(1, n, d, d, (normed.fp(), d, 0), (w1.fp(), d, 0, false), (q.fp(), d, 0), 0.0)?;
            gemm(1, n, d, d, (normed.fp(), d, 0), (w2.fp(), d, 0, false), (kx.fp(), d, 0), 0.0)?;
            gemm(1, n, d, d, (normed.fp(), d, 0), (w3.fp(), d, 0, false), (vx.fp(), d, 0), 0.0)?;
            // SAFETY: q, k [n][d], kc [nh][n][128].
            ffi::check(unsafe { (v.rope)(g, q.fp(), d as i64, kx.fp(), d as i64, kc.fp(), n as i64, nh as i64, pl.vw as i64, c.theta) }, "the ViT's rope")?;
            for r0 in (0..n).step_by(rb) {
                let r = rb.min(n - r0);
                // each head's scores q k^T [r][n], softmax / sqrt(128), then . v into att's rows (the head's columns)
                let qp = unsafe { q.fp().add(r0 * d) };
                gemm(nh, r, n, hd, (qp, d, hd), (kc.fp(), hd, n * hd, false), (s.fp(), n, r * n), 0.0)?;
                // SAFETY: nh * r rows of n.
                ffi::check(unsafe { (v.softmax)(g, s.fp(), (nh * r) as i64, n as i64, 1.0 / (hd as f32).sqrt()) }, "softmax")?;
                gemm(nh, r, hd, n, (s.fp(), n, r * n), (vx.fp(), d, hd, true), (unsafe { att.fp().add(r0 * d) }, d, hd), 0.0)?;
            }
            put(&w1, &b[4], &stage, 0, d * d)?;
            gemm(1, n, d, d, (att.fp(), d, 0), (w1.fp(), d, 0, false), (normed.fp(), d, 0), 0.0)?;
            add(&x, &normed)?;
            rms(&x, &wn2, &normed, n)?;
            put(&w1, &b[6], &stage, 0, ff * d)?;
            put(&w2, &b[7], &stage, 0, ff * d)?;
            put(&w3, &b[8], &stage, 0, d * ff)?;
            for r0 in (0..n).step_by(mb) {
                let r = mb.min(n - r0);
                let xi = unsafe { normed.fp().add(r0 * d) };
                gemm(1, r, ff, d, (xi, d, 0), (w1.fp(), d, 0, false), (gu.fp(), ff, 0), 0.0)?;
                gemm(1, r, ff, d, (xi, d, 0), (w2.fp(), d, 0, false), (up.fp(), ff, 0), 0.0)?;
                // SAFETY: r * ff each.
                ffi::check(unsafe { (v.silu_mul)(g, gu.fp(), up.fp(), (r * ff) as i64) }, "silu x up")?;
                gemm(1, r, d, ff, (gu.fp(), ff, 0), (w3.fp(), ff, 0, false), (unsafe { att.fp().add(r0 * d) }, d, 0), 0.0)?;
            }
            add(&x, &att)?;
        }
        let vit = x.to_f32()?;
        put(&wn1, &wts.in_norm, &stage, 0, d)?;
        rms(&x, &wn1, &normed, n)?;
        let vout = normed.to_f32()?;
        let vit_s = t0.elapsed().as_secs_f64();
        // the merger's input: [d, vh, vw] unfolded by 2 x 2 cells (a cell's features c-major: c r^2 + r ky + kx), a cell a
        // row in reading order
        let r = c.merge;
        let (lh, lw, kin, od) = (pl.lh, pl.lw, d * r * r, c.out);
        let l = lh * lw;
        let mut un = vec![0f32; l * kin];
        for bi in 0..lh {
            for bj in 0..lw {
                let row = &mut un[(bi * lw + bj) * kin..(bi * lw + bj + 1) * kin];
                for ky in 0..r {
                    for kx in 0..r {
                        let (y, xx) = (bi * r + ky, bj * r + kx);
                        for (ci, val) in vout[(y * pl.vw + xx) * d..(y * pl.vw + xx + 1) * d].iter().enumerate() {
                            row[ci * r * r + ky * r + kx] = *val;
                        }
                    }
                }
            }
        }
        ar.reset();
        let need = (l * kin + l * d + 2 * l * od + kin * d + kin * d / 2) * 4 + WS + 64 * 256;
        if need > ar.len() {
            return Err(e(format!("the merger of {l} rows needs {} MiB of the arena; it has {} MiB", need >> 20, ar.len() >> 20)));
        }
        let ws = ar.bytes(WS)?;
        let gemm2 = |m: usize, nn: usize, k: usize, x: *const f32, w: *const f32, y: *mut f32| -> Result<()> {
            // SAFETY: as gemm's.
            ffi::check(unsafe { (v.gemm)(g, 1, m as i64, nn as i64, k as i64, x, k as i64, 0, w, k as i64, 0, 0, y, nn as i64, 0, 1.0, 0.0, ws.ptr(), WS as i64) },
                       "the merger's product")
        };
        let ui = ar.f32(l * kin)?;
        ui.write(0, &f32_bytes(&un))?;
        let mg = ar.f32(l * d)?;
        let hid = ar.f32(l * od)?;
        let out = ar.f32(l * od)?;
        let wbuf = ar.f32(kin * d)?;
        let stg = ar.bytes(kin * d * 2)?;
        put(&wbuf, &wts.merger, &stg, 0, d * kin)?;
        gemm2(l, d, kin, ui.fp(), wbuf.fp(), mg.fp())?;
        put(&wbuf, &wts.mm1, &stg, 0, od * d)?;
        gemm2(l, od, d, mg.fp(), wbuf.fp(), hid.fp())?;
        // SAFETY: l rows of od.
        ffi::check(unsafe { (v.bias)(g, hid.fp(), std::ptr::null(), l as i64, od as i64, 2) }, "gelu")?;
        put(&wbuf, &wts.mm2, &stg, 0, od * od)?;
        gemm2(l, od, od, hid.fp(), wbuf.fp(), out.fp())?;
        let rows = Arc::new(out.to_f32()?);
        // NS_NC_VISION_DUMP=PREFIX: the patches, the ViT's output, the merger's input and the rows as raw float32 (a check
        // against the reference's: reference/nemochonk/nc-vis-ref.cpp)
        if let Ok(pre) = std::env::var("NS_NC_VISION_DUMP") {
            for (name, val) in [("patches", &px[..]), ("vit", &vit[..]), ("unfold", &un[..]), ("rows", &rows[..])] {
                std::fs::write(format!("{pre}.{name}.f32"), f32_bytes(val)).map_err(|x| e(format!("NS_NC_VISION_DUMP: {x}")))?;
            }
        }
        eprintln!("[nemochonk vision: a picture of {} x {} patches -> {lh} x {lw} rows in {:.2} s (ViT {:.2} s, weights read {:.2} s; query rows {rb} a block, \
                   MLP rows {mb}, arena {} MiB)]", pl.vw, pl.vh, t0.elapsed().as_secs_f64(), vit_s, read_s, ar.len() >> 20);
        *img.rows.lock().unwrap() = Some(rows.clone());
        *img.patches.lock().unwrap() = None;
        Ok(rows)
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
