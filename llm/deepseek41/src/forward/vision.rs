//! The vision tower on the card (crate::vision has the host's side): a picture's rows from its patches, in float32,
//! in the engine's arena. The weights are never kept on the card: each block's are copied from the host's copy
//! (`Vision::weights`, held while pictures come) into the arena, used and given back; the expert slots and the rest of
//! VRAM are untouched (cuBLAS's workspace is the arena's too).
//!
//! ```text
//!   patches [n][3 * 14 * 14] -> the patch product (+ bias) -> 32 blocks of
//!     x += out(attention(rope2d(qkv(rms(x)))))       (16 heads of 64, every patch sees every patch, a block of query rows
//!                                                      at a time)
//!     x += down(silu(gate(rms(x))) * up(rms(x)))
//!   -> rms (post_ln) -> the aligner: 3 x 3 patches a row (zero-padded, F.unfold's order), mm.2(gelu(mm.1(.)))
//! ```

use std::ffi::c_int;
use std::sync::Arc;

use nextcuda_core::{DevBuf, Result};

use crate::ffi;
use crate::vision::{is_image, key_of, pos_of, Img, Slot, Vision, W};
use crate::e;

use super::Model;

/// cuBLAS's workspace
const WS: usize = 8 << 20;

impl Model<'_> {
    /// The rows of the pictures `toks` names, made where they are not yet (the arena reset: at a pass's start)
    pub(super) fn images_ready(&self, toks: &[u32]) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's positions, and no vision projector (NS_DS41_VISION)"))?;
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
    pub(super) fn image_spans(&self, toks: &[u32], emb: &DevBuf) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's positions, and no vision projector (NS_DS41_VISION)"))?;
        let d = self.hp.n_embd;
        // (the embedding's expansion queued: done before its rows are written over)
        self.g.sync()?;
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
            let mut buf: Vec<f32> = Vec::with_capacity((j - i) * d);
            for &t in &toks[i..j] {
                let pos = pos_of(t);
                if pos >= img.plan.span() {
                    return Err(e(format!("a picture's position {pos} past its span of {}", img.plan.span())));
                }
                match img.plan.slot(pos) {
                    Slot::Start => buf.extend_from_slice(&vis.start),
                    Slot::End => buf.extend_from_slice(&vis.end),
                    Slot::Newline => buf.extend_from_slice(&vis.newline),
                    Slot::Row(k) => buf.extend_from_slice(&rows.as_ref().ok_or_else(|| e("a picture's rows were not made"))?[k * d..(k + 1) * d]),
                }
            }
            emb.write(i * d * 4, &f32_bytes(&buf))?;
            i = j;
        }
        Ok(())
    }

    /// A picture's rows [lh * lw][n_embd]: the ViT and the aligner on the card (kept with the picture)
    fn image_rows(&self, vis: &Vision, img: &Img) -> Result<Arc<Vec<f32>>> {
        let t0 = std::time::Instant::now();
        let v = ffi::vis()?;
        let (wts, read_s) = vis.weights()?;
        let px = img.patches.lock().unwrap().clone().ok_or_else(|| e("a picture without its patches"))?;
        let c = &vis.cfg;
        let pl = img.plan;
        let (n, d, nh, ff, pp) = (pl.vh * pl.vw, c.dim, c.heads, c.ff, 3 * c.patch * c.patch);
        let ar = &self.arena;
        let g = self.raw();
        let room = ar.len().saturating_sub(ar.mark());
        // the ViT's lasting buffers, a block's weights (and the largest one's bf16 staging), cuBLAS's workspace
        let fixed = (7 * n * d + 4 * d * d + 3 * ff * d + 8 * d) * 4 + 3 * d * d.max(ff) * 2 + WS + 64 * 256;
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
        // a weight into `dst` (float32): BF16 through `stage`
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
        let qkv = ar.f32(n * 3 * d)?;
        let kc = ar.f32(n * d)?;
        let att = ar.f32(n * d)?;
        let stage = ar.bytes(3 * d * d.max(ff) * 2)?;
        let (wn1, wqkv, wqb, wo, wob, wn2) = (ar.f32(d)?, ar.f32(3 * d * d)?, ar.f32(3 * d)?, ar.f32(d * d)?, ar.f32(d)?, ar.f32(d)?);
        let (wg, wu, wd) = (ar.f32(ff * d)?, ar.f32(ff * d)?, ar.f32(d * ff)?);
        let s = ar.f32(nh * rb * n)?;
        let gu = ar.f32(2 * mb * ff)?;
        let up = gu.view(mb * ff * 4, mb * ff * 4)?;
        // SAFETY (the kernels below): each buffer holds the rows and columns named.
        {
            // the patch product: patches [n][pp] . W [d][pp]^T + b (its F32 weight in the room of qkv's)
            let xin = qkv.view(0, n * pp * 4).or_else(|_| ar.f32(n * pp))?;
            xin.write(0, &f32_bytes(&px))?;
            let pw = wg.view(0, d * pp * 4)?;
            put(&pw, &wts.patch_w, &stage, 0, d * pp)?;
            put(&wob, &wts.patch_b, &stage, 0, d)?;
            gemm(1, n, d, pp, (xin.fp(), pp, 0), (pw.fp(), pp, 0, false), (x.fp(), d, 0), 0.0)?;
            ffi::check(unsafe { (v.bias)(g, x.fp(), wob.fp(), n as i64, d as i64, 0) }, "bias")?;
        }
        let rms = |src: &DevBuf, w: &DevBuf, dst: &DevBuf| ffi::check(unsafe { (self.k.rms_norm)(g, src.fp(), d as i64, w.fp(), dst.fp(), d as i64, n as i64, d as i64, c.eps) }, "rms");
        let add = |dst: &DevBuf, src: &DevBuf| ffi::check(unsafe { (self.k.add)(g, dst.fp(), src.fp(), (n * d) as i64) }, "add");
        for b in &wts.blocks {
            // (the last block's work done before its weights are written over: put's copies wait for the stream)
            put(&wn1, &b[0], &stage, 0, d)?;
            put(&wqkv, &b[1], &stage, 0, 3 * d * d)?;
            put(&wqb, &b[2], &stage, 0, 3 * d)?;
            put(&wo, &b[3], &stage, 0, d * d)?;
            put(&wob, &b[4], &stage, 0, d)?;
            put(&wn2, &b[5], &stage, 0, d)?;
            put(&wg, &b[6], &stage, 0, ff * d)?;
            put(&wu, &b[7], &stage, 0, ff * d)?;
            put(&wd, &b[8], &stage, 0, d * ff)?;
            rms(&x, &wn1, &normed)?;
            gemm(1, n, 3 * d, d, (normed.fp(), d, 0), (wqkv.fp(), d, 0, false), (qkv.fp(), 3 * d, 0), 0.0)?;
            ffi::check(unsafe { (v.bias)(g, qkv.fp(), wqb.fp(), n as i64, (3 * d) as i64, 0) }, "bias")?;
            ffi::check(unsafe { (v.rope)(g, qkv.fp(), kc.fp(), n as i64, nh as i64, pl.vw as i64, c.theta) }, "the ViT's rope")?;
            for r0 in (0..n).step_by(rb) {
                let r = rb.min(n - r0);
                // each head's scores q k^T [r][n], softmax / 8, then . v into att's rows (the head's 64 columns)
                let q = unsafe { qkv.fp().add(r0 * 3 * d) };
                gemm(nh, r, n, 64, (q, 3 * d, 64), (kc.fp(), 64, n * 64, false), (s.fp(), n, r * n), 0.0)?;
                ffi::check(unsafe { (v.softmax)(g, s.fp(), (nh * r) as i64, n as i64, 0.125) }, "softmax")?;
                let vv = unsafe { qkv.fp().add(2 * d) };
                gemm(nh, r, 64, n, (s.fp(), n, r * n), (vv, 3 * d, 64, true), (unsafe { att.fp().add(r0 * d) }, d, 64), 0.0)?;
            }
            gemm(1, n, d, d, (att.fp(), d, 0), (wo.fp(), d, 0, false), (normed.fp(), d, 0), 0.0)?;
            ffi::check(unsafe { (v.bias)(g, normed.fp(), wob.fp(), n as i64, d as i64, 0) }, "bias")?;
            add(&x, &normed)?;
            rms(&x, &wn2, &normed)?;
            for r0 in (0..n).step_by(mb) {
                let r = mb.min(n - r0);
                let xi = unsafe { normed.fp().add(r0 * d) };
                gemm(1, r, ff, d, (xi, d, 0), (wg.fp(), d, 0, false), (gu.fp(), ff, 0), 0.0)?;
                gemm(1, r, ff, d, (xi, d, 0), (wu.fp(), d, 0, false), (up.fp(), ff, 0), 0.0)?;
                ffi::check(unsafe { (v.silu_mul)(g, gu.fp(), up.fp(), (r * ff) as i64) }, "silu x up")?;
                gemm(1, r, d, ff, (gu.fp(), ff, 0), (wd.fp(), ff, 0, false), (unsafe { att.fp().add(r0 * d) }, d, 0), 0.0)?;
            }
            add(&x, &att)?;
        }
        put(&wn1, &wts.post_ln, &stage, 0, d)?;
        rms(&x, &wn1, &normed)?;
        let vout = normed.to_f32()?;
        let vit_s = t0.elapsed().as_secs_f64();
        // the aligner: [C, vh, vw] zero-padded to whole r x r cells, unfolded (a cell's features c-major: c r^2 + r ky + kx), a
        // cell a row in reading order
        let r = c.ratio;
        let (lh, lw, kin, od) = (pl.lh, pl.lw, d * r * r, c.out);
        let l = lh * lw;
        let mut un = vec![0f32; l * kin];
        for bi in 0..lh {
            for bj in 0..lw {
                let row = &mut un[(bi * lw + bj) * kin..(bi * lw + bj + 1) * kin];
                for ky in 0..r {
                    for kx in 0..r {
                        let (y, xx) = (bi * r + ky, bj * r + kx);
                        if y >= pl.vh || xx >= pl.vw {
                            continue;
                        }
                        for (ci, val) in vout[(y * pl.vw + xx) * d..(y * pl.vw + xx + 1) * d].iter().enumerate() {
                            row[ci * r * r + ky * r + kx] = *val;
                        }
                    }
                }
            }
        }
        ar.reset();
        let need = (l * kin + 2 * l * od + 2 * od + kin * 3 / 2) * 4 + WS + 64 * 256;
        if need > ar.len() {
            return Err(e(format!("the aligner of {l} rows needs {} MiB of the arena; it has {} MiB", need >> 20, ar.len() >> 20)));
        }
        let ws = ar.bytes(WS)?;
        let ui = ar.f32(l * kin)?;
        ui.write(0, &f32_bytes(&un))?;
        let hid = ar.f32(l * od)?;
        let out = ar.f32(l * od)?;
        let (b1, b2) = (ar.f32(od)?, ar.f32(od)?);
        let room = ar.len().saturating_sub(ar.mark());
        // the matrices a block of their rows at a time (float32 and its bf16 staging)
        let cr = (room.saturating_sub(64 * 256) / (kin * 6)).min(od);
        if cr == 0 {
            return Err(e(format!("the aligner: {} MiB of the arena left, a row of its matrix takes {} KiB", room >> 20, kin * 6 >> 10)));
        }
        let wbuf = ar.f32(cr * kin)?;
        let stg = ar.bytes(cr * kin * 2)?;
        let gemm2 = |m: usize, nn: usize, k: usize, x: *const f32, w: *const f32, y: *mut f32, ldy: usize| -> Result<()> {
            // SAFETY: as gemm's.
            ffi::check(unsafe { (v.gemm)(g, 1, m as i64, nn as i64, k as i64, x, k as i64, 0, w, k as i64, 0, 0, y, ldy as i64, 0, 1.0, 0.0, ws.ptr(), WS as i64) },
                       "the aligner's product")
        };
        for (wm, bm, k, src, dst, act) in [(&wts.mm1_w, &wts.mm1_b, kin, &ui, &hid, 1), (&wts.mm2_w, &wts.mm2_b, od, &hid, &out, 0)] {
            let bb = if act == 1 { &b1 } else { &b2 };
            put(bb, bm, &stg, 0, od)?;
            let per = (cr * kin / k).min(od);
            for o0 in (0..od).step_by(per) {
                let rows = per.min(od - o0);
                put(&wbuf, wm, &stg, o0 * k, rows * k)?;
                gemm2(l, rows, k, src.fp(), wbuf.fp(), unsafe { dst.fp().add(o0) }, od)?;
            }
            ffi::check(unsafe { (v.bias)(g, dst.fp(), bb.fp(), l as i64, od as i64, act) }, "bias")?;
        }
        let rows = Arc::new(out.to_f32()?);
        // NS_DS41_VISION_DUMP=PREFIX: the patches, the ViT's output and the rows as raw float32 (a check against the
        // reference's: reference/deepseek41/ds41-vis-ref.cpp)
        if let Ok(pre) = std::env::var("NS_DS41_VISION_DUMP") {
            for (name, val) in [("patches", &px[..]), ("vit", &vout[..]), ("rows", &rows[..])] {
                std::fs::write(format!("{pre}.{name}.f32"), f32_bytes(val)).map_err(|x| e(format!("NS_DS41_VISION_DUMP: {x}")))?;
            }
        }
        eprintln!("[deepseek41 vision: a picture of {} x {} patches -> {lh} x {lw} rows in {:.2} s (ViT {:.2} s, weights read {:.2} s; query rows {rb} a block, MLP rows {mb}, \
                   arena {} MiB)]", pl.vh, pl.vw, t0.elapsed().as_secs_f64(), vit_s, read_s, ar.len() >> 20);
        *img.rows.lock().unwrap() = Some(rows.clone());
        *img.patches.lock().unwrap() = None;
        Ok(rows)
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
