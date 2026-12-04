//! This engine's own kernels (`kernels/image/propainter/pp.h`), bound from the image kernel library by name.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

use nextcuda_core::{Error, Gpu, Result};

type G = *mut c_void;
type F = *mut f32;
type C = *const f32;

pub struct Api {
    pub im2col: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, c_int, i64, i64, i64, i64, c_int, *mut c_void) -> c_int,
    pub act: unsafe extern "C" fn(G, F, i64, i64, C, c_int, f32) -> c_int,
    pub instnorm: unsafe extern "C" fn(G, F, i64, i64, i64, f32, c_int) -> c_int,
    pub copy_ch: unsafe extern "C" fn(G, F, i64, i64, C, i64, i64, i64, i64) -> c_int,
    pub ew: unsafe extern "C" fn(G, c_int, C, C, C, f32, i64, F) -> c_int,
    pub imgprop: unsafe extern "C" fn(G, C, C, C, C, C, i64, F, F) -> c_int,
    pub mask_mix: unsafe extern "C" fn(G, C, C, C, i64, i64, c_int, F) -> c_int,
    pub resize: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, i64, c_int, c_int, F) -> c_int,
    pub warp: unsafe extern "C" fn(G, C, i64, i64, i64, i64, C, c_int, F) -> c_int,
    pub fbcheck: unsafe extern "C" fn(G, C, C, i64, i64, i64, F) -> c_int,
    pub maxpool: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, F) -> c_int,
    pub avgpool2: unsafe extern "C" fn(G, C, i64, i64, i64, F) -> c_int,
    pub corr_lookup: unsafe extern "C" fn(G, C, C, C, C, *const i64, i64, i64, C, i64, F) -> c_int,
    pub convex_up: unsafe extern "C" fn(G, C, C, i64, i64, F) -> c_int,
    pub offsets: unsafe extern "C" fn(G, C, i64, i64, f32, C, F, F) -> c_int,
    pub deform_cols: unsafe extern "C" fn(G, C, i64, i64, i64, i64, C, C, i64, i64, c_int, *mut c_void) -> c_int,
    pub to_half: unsafe extern "C" fn(G, C, i64, *mut c_void) -> c_int,
    pub to_float: unsafe extern "C" fn(G, *const c_void, i64, F) -> c_int,
    pub win_attn: unsafe extern "C" fn(G, C, C, C, i64, i64, i64, i64, i64, F) -> c_int,
    pub tcols: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, F) -> c_int,
    pub fold: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, F) -> c_int,
    pub fold_unfold: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, F) -> c_int,
    pub pad: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, i64, c_int, F) -> c_int,
    pub dwpool: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, C, C, F) -> c_int,
    pub windows: unsafe extern "C" fn(G, C, i64, i64, i64, i64, i64, i64, c_int, F) -> c_int,
    pub window_keys: unsafe extern "C" fn(G, C, C, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, *const i32, i64, F) -> c_int,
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
                    return Err(format!("{} is not in the kernel library (the image library, rebuilt: kernels/build.sh)", $name));
                }
                // SAFETY: the symbol is declared in pp.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            im2col: sym!("ns_image_pp_im2col"),
            act: sym!("ns_image_pp_act"),
            instnorm: sym!("ns_image_pp_instnorm"),
            copy_ch: sym!("ns_image_pp_copy_ch"),
            ew: sym!("ns_image_pp_ew"),
            imgprop: sym!("ns_image_pp_imgprop"),
            mask_mix: sym!("ns_image_pp_mask_mix"),
            resize: sym!("ns_image_pp_resize"),
            warp: sym!("ns_image_pp_warp"),
            fbcheck: sym!("ns_image_pp_fbcheck"),
            maxpool: sym!("ns_image_pp_maxpool"),
            avgpool2: sym!("ns_image_pp_avgpool2"),
            corr_lookup: sym!("ns_image_pp_corr_lookup"),
            convex_up: sym!("ns_image_pp_convex_up"),
            offsets: sym!("ns_image_pp_offsets"),
            deform_cols: sym!("ns_image_pp_deform_cols"),
            to_half: sym!("ns_image_pp_to_half"),
            to_float: sym!("ns_image_pp_to_float"),
            win_attn: sym!("ns_image_pp_win_attn"),
            tcols: sym!("ns_image_pp_tcols"),
            fold: sym!("ns_image_pp_fold"),
            fold_unfold: sym!("ns_image_pp_fold_unfold"),
            pad: sym!("ns_image_pp_pad"),
            dwpool: sym!("ns_image_pp_dwpool"),
            windows: sym!("ns_image_pp_windows"),
            window_keys: sym!("ns_image_pp_window_keys"),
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

/// The GPU handle the kernels take
pub fn g(gpu: &Gpu) -> G {
    gpu.raw()
}
