//! Cosmos3's own kernels (`kernels/diffusion/cosmos3.h`, in every kind's library), bound by name, with checked wrappers
//! on raw device pointers. 16-bit buffers are bfloat16.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

use nextcuda_core::{Error, Gpu, Result};

type G = *mut c_void;
type M = *mut c_void;
type P = *const c_void;

pub struct Api {
    pub flash: unsafe extern "C" fn(G, P, i64, i64, P, P, i64, i64, i64, i64, c_int, i64, M) -> c_int,
    pub relu2: unsafe extern "C" fn(G, M, i64) -> c_int,
    pub add_vec: unsafe extern "C" fn(G, M, i64, i64, i64, *const f32) -> c_int,
    pub rms_ch: unsafe extern "C" fn(G, P, i64, i64, *const f32, c_int, M) -> c_int,
    pub pad_hw: unsafe extern "C" fn(G, P, i64, i64, i64, i64, i64, i64, i64, i64, M) -> c_int,
    pub up2: unsafe extern "C" fn(G, P, i64, i64, i64, i64, M) -> c_int,
    pub time_split: unsafe extern "C" fn(G, P, i64, i64, i64, i64, M) -> c_int,
    pub avg_down: unsafe extern "C" fn(G, P, i64, i64, i64, i64, i64, i64, i64, M) -> c_int,
    pub dup_up: unsafe extern "C" fn(G, P, i64, i64, i64, i64, i64, i64, i64, i64, M) -> c_int,
    pub add: unsafe extern "C" fn(G, M, P, i64) -> c_int,
    pub to_f32: unsafe extern "C" fn(G, P, *mut f32, i64) -> c_int,
    pub to_bf16: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

pub fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextcuda_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (rebuilt: kernels/build.sh)", $name));
                }
                // SAFETY: the symbol is declared in cosmos3.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            flash: sym!("ns_cosmos3_flash"),
            relu2: sym!("ns_cosmos3_relu2"),
            add_vec: sym!("ns_cosmos3_add_vec"),
            rms_ch: sym!("ns_cosmos3_rms_ch"),
            pad_hw: sym!("ns_cosmos3_pad_hw"),
            up2: sym!("ns_cosmos3_up2"),
            time_split: sym!("ns_cosmos3_time_split"),
            avg_down: sym!("ns_cosmos3_avg_down"),
            dup_up: sym!("ns_cosmos3_dup_up"),
            add: sym!("ns_cosmos3_add"),
            to_f32: sym!("ns_cosmos3_to_f32"),
            to_bf16: sym!("ns_cosmos3_to_bf16"),
        })
    })
    .as_ref()
    .map_err(|e| Error(e.clone()))
}

/// A call's return code as a result (the reason from the library)
pub fn check(rc: c_int, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let why = nextcuda_core::api().map(|a| a.error()).unwrap_or_default();
    Err(Error(format!("{what}: {why}")))
}

/// Attention, head size 128, bfloat16: out [sq, hq * 128] (see cosmos3.h)
#[allow(clippy::too_many_arguments)]
pub fn flash(g: &Gpu, q: P, sq: usize, qs: usize, k: P, v: P, skv: usize, kvs: usize, hq: usize, hkv: usize, causal: bool, row0: usize, out: M) -> Result<()> {
    let a = api()?;
    // SAFETY: the caller's buffers hold the rows its strides and counts name.
    check(unsafe { (a.flash)(g.raw(), q, sq as i64, qs as i64, k, v, skv as i64, kvs as i64, hq as i64, hkv as i64, causal as c_int, row0 as i64, out) }, "attention")
}

pub fn relu2(g: &Gpu, x: M, n: usize) -> Result<()> {
    let a = api()?;
    // SAFETY: x holds n bfloat16 values.
    check(unsafe { (a.relu2)(g.raw(), x, n as i64) }, "relu2")
}

pub fn add_vec(g: &Gpu, x: M, c: usize, row0: usize, rows: usize, vec: *const f32) -> Result<()> {
    let a = api()?;
    // SAFETY: x holds at least (row0 + rows) rows of c values; vec c floats.
    check(unsafe { (a.add_vec)(g.raw(), x, c as i64, row0 as i64, rows as i64, vec) }, "add_vec")
}

pub fn rms_ch(g: &Gpu, x: P, m: usize, c: usize, gamma: *const f32, silu: bool, out: M) -> Result<()> {
    let a = api()?;
    // SAFETY: x, out [m, c]; gamma c floats.
    check(unsafe { (a.rms_ch)(g.raw(), x, m as i64, c as i64, gamma, silu as c_int, out) }, "rms_ch")
}

#[allow(clippy::too_many_arguments)]
pub fn pad_hw(g: &Gpu, x: P, t: usize, h: usize, w: usize, c: usize, top: usize, bottom: usize, left: usize, right: usize, out: M) -> Result<()> {
    let a = api()?;
    // SAFETY: x [t, h, w, c], out the padded volume.
    check(unsafe { (a.pad_hw)(g.raw(), x, t as i64, h as i64, w as i64, c as i64, top as i64, bottom as i64, left as i64, right as i64, out) }, "pad")
}

pub fn up2(g: &Gpu, x: P, n: usize, h: usize, w: usize, c: usize, out: M) -> Result<()> {
    let a = api()?;
    // SAFETY: x [n, h, w, c], out [n, 2h, 2w, c].
    check(unsafe { (a.up2)(g.raw(), x, n as i64, h as i64, w as i64, c as i64, out) }, "up2")
}

pub fn time_split(g: &Gpu, x: P, t: usize, h: usize, w: usize, c: usize, out: M) -> Result<()> {
    let a = api()?;
    // SAFETY: x [t, h, w, 2c], out [2t, h, w, c].
    check(unsafe { (a.time_split)(g.raw(), x, t as i64, h as i64, w as i64, c as i64, out) }, "time_split")
}

#[allow(clippy::too_many_arguments)]
pub fn avg_down(g: &Gpu, x: P, t: usize, h: usize, w: usize, ci: usize, ft: usize, fs: usize, co: usize, out: M) -> Result<()> {
    let a = api()?;
    // SAFETY: x [t, h, w, ci], out [t/ft, h/fs, w/fs, co].
    check(unsafe { (a.avg_down)(g.raw(), x, t as i64, h as i64, w as i64, ci as i64, ft as i64, fs as i64, co as i64, out) }, "avg_down")
}

#[allow(clippy::too_many_arguments)]
pub fn dup_up(g: &Gpu, x: P, t: usize, h: usize, w: usize, ci: usize, ft: usize, fs: usize, co: usize, drop: usize, out: M) -> Result<()> {
    let a = api()?;
    // SAFETY: x [t, h, w, ci], out [t ft - drop, h fs, w fs, co].
    check(unsafe { (a.dup_up)(g.raw(), x, t as i64, h as i64, w as i64, ci as i64, ft as i64, fs as i64, co as i64, drop as i64, out) }, "dup_up")
}

pub fn add(g: &Gpu, x: M, y: P, n: usize) -> Result<()> {
    let a = api()?;
    // SAFETY: n bfloat16 values each.
    check(unsafe { (a.add)(g.raw(), x, y, n as i64) }, "add")
}

pub fn to_f32(g: &Gpu, x: P, out: *mut f32, n: usize) -> Result<()> {
    let a = api()?;
    // SAFETY: n values each.
    check(unsafe { (a.to_f32)(g.raw(), x, out, n as i64) }, "to_f32")
}

pub fn to_bf16(g: &Gpu, x: *const f32, out: M, n: usize) -> Result<()> {
    let a = api()?;
    // SAFETY: n values each.
    check(unsafe { (a.to_bf16)(g.raw(), x, out, n as i64) }, "to_bf16")
}

/// The model's silo (`dist/silo/libnextcuda-cosmos3.so`: kernels/video/cosmos3/silo), when it is built and NS_SILO is
/// not 0: the VAE's convolutions as an implicit GEMM (conv.cu), the shared nsd_conv3d_ex otherwise
pub struct Silo {
    /// conv3d_takes(Ci, Co): 1 when conv3d takes the shape
    pub conv3d_takes: unsafe extern "C" fn(i64, i64) -> c_int,
    /// conv3d_weights(gpu, w, Co, Ci, kt, kh, kw, out): [Co, Ci, kt, kh, kw] -> [Co, kt, kh, kw, Ci]
    pub conv3d_weights: unsafe extern "C" fn(G, P, i64, i64, i64, i64, i64, M) -> c_int,
    /// conv3d(gpu, x, T, H, W, Ci, w, Co, kt, kh, kw, st, sh, sw, bias, out): nsd_conv3d_ex's contract, its weights
    /// reordered by conv3d_weights
    #[allow(clippy::type_complexity)]
    pub conv3d: unsafe extern "C" fn(G, P, i64, i64, i64, i64, P, i64, i64, i64, i64, i64, i64, i64, *const f32, M) -> c_int,
}

// SAFETY: function pointers into a library that stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo library its engine opened (video/cosmos3 and image/cosmos3 call `bind_silo` at load, rule 5: the engine
/// owns its silo); unbound - a load that has not run, or no silo - the shared kernels
static LIB: OnceLock<Option<&'static nextcuda_core::Silo>> = OnceLock::new();

/// The engine's silo, `nextcuda_core::silo("cosmos3")`, before the model loads (the first binding is kept)
pub fn bind_silo(lib: Option<&'static nextcuda_core::Silo>) {
    let _ = LIB.set(lib);
}

pub fn silo() -> Option<&'static Silo> {
    static S: OnceLock<Option<Silo>> = OnceLock::new();
    S.get_or_init(|| {
        let lib = (*LIB.get()?)?;
        let (t, w, c) = (lib.symbol("ns_video_cosmos3_silo_conv3d_takes"), lib.symbol("ns_video_cosmos3_silo_conv3d_weights"), lib.symbol("ns_video_cosmos3_silo_conv3d"));
        if t.is_null() || w.is_null() || c.is_null() {
            return None;
        }
        // SAFETY: declared in the silo's conv.cu with these signatures.
        #[allow(clippy::missing_transmute_annotations)]
        Some(unsafe { Silo { conv3d_takes: std::mem::transmute(t), conv3d_weights: std::mem::transmute(w), conv3d: std::mem::transmute(c) } })
    })
    .as_ref()
}
