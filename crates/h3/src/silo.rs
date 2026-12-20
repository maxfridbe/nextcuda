//! H3's silo (`kernels/video/h3/silo/silo.h`, `dist/silo/libnextcuda-h3.so`): the denoiser block's costly kernels tuned
//! for this model alone - the k-quant matrices' expansion, the two sides of the int8 products, the attention
//! - behind the calls of `ops.rs`, which fall back to the shared diffusion kernels a call at a time (no silo built, NS_SILO=0, or a shape the
//! silo does not take).
//!
//! One silo for both engines that run this denoiser: each opens it for its cards (`nextcuda_core::silo_for("h3", gpu)`)
//! and gives it to `bind` before it opens a `Device` there.

use std::ffi::{c_int, c_void};
use std::sync::Mutex;

use crate::{Error, Result};

/// The silo's name (`kernels/video/h3/silo` -> `dist/silo/libnextcuda-h3.so`)
pub const NAME: &str = "h3";

type P = *const c_void;
type M = *mut c_void;

/// The silo's kernels, as `silo.h` declares them: 0 queued, 1 not taken (the caller's shared kernel runs), -1 failed
#[derive(Clone, Copy)]
#[allow(clippy::type_complexity)]
pub struct Kernels {
    pub expand: unsafe extern "C" fn(c_int, M, P, c_int, i64, M, c_int) -> c_int,
    /// dev, stream, x, dt, rows, K, group, q, scale
    pub rotate_quant: unsafe extern "C" fn(c_int, M, P, c_int, i64, i64, c_int, *mut i8, *mut f32) -> c_int,
    /// dev, stream, acc, rows, N, xs, ws, out, dt
    pub scale_out: unsafe extern "C" fn(c_int, M, *const i32, i64, i64, *const f32, *const f32, M, c_int) -> c_int,
    pub attention: unsafe extern "C" fn(c_int, M, P, P, P, c_int, i64, i64, i64, i64, i64, M) -> c_int,
    /// dev, stream, q, Sq, qstride, k, v, S, stride, dt, H, D, out
    pub attention_over: unsafe extern "C" fn(c_int, M, P, i64, i64, P, P, i64, i64, c_int, i64, i64, M) -> c_int,
}

static BOUND: Mutex<Vec<(usize, Option<Kernels>)>> = Mutex::new(Vec::new());

/// Gives card `gpu` its silo (None: the shared kernels); a `Device` opened there after this runs on it
pub fn bind(gpu: usize, lib: Option<&'static nextcuda_core::Silo>) -> Result<()> {
    let k = match lib {
        None => None,
        Some(lib) => {
            let sym = |n: &str| -> Result<*mut c_void> {
                let p = lib.symbol(n);
                if p.is_null() { Err(Error(format!("{}: no {n} (kernels/build.sh builds it)", lib.path.display()))) } else { Ok(p) }
            };
            // SAFETY: the symbols are declared in silo.h with the fields' signatures; a silo stays open for the process.
            Some(unsafe {
                Kernels {
                    expand: std::mem::transmute::<*mut c_void, _>(sym("ns_video_h3_silo_expand")?),
                    rotate_quant: std::mem::transmute::<*mut c_void, _>(sym("ns_video_h3_silo_rotate_quant")?),
                    scale_out: std::mem::transmute::<*mut c_void, _>(sym("ns_video_h3_silo_scale_out")?),
                    attention: std::mem::transmute::<*mut c_void, _>(sym("ns_video_h3_silo_attention")?),
                    attention_over: std::mem::transmute::<*mut c_void, _>(sym("ns_video_h3_silo_attention_over")?),
                }
            })
        }
    };
    let mut b = BOUND.lock().unwrap_or_else(|e| e.into_inner());
    b.retain(|(g, _)| *g != gpu);
    b.push((gpu, k));
    Ok(())
}

/// The silo bound for card `gpu`
pub(crate) fn bound(gpu: usize) -> Option<Kernels> {
    BOUND.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(g, _)| *g == gpu).and_then(|(_, k)| *k)
}
