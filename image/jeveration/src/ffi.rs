//! This engine's own kernels (`kernels/image/jeveration/jv.h`) and the shared vision kernel it adds with
//! (`kernels/diffusion/vision.h`), bound from the image kernel library by name.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

use nextcuda_image::{Error, Result};

type G = *mut c_void;

pub struct Api {
    pub quick_gelu: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
    pub unpatch_conv: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *const f32, *mut u8) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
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
                // SAFETY: the symbol is declared in jv.h / vision.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api { quick_gelu: sym!("ns_image_jv_quick_gelu"), unpatch_conv: sym!("ns_image_jv_unpatch_conv"), add: sym!("ns_vision_add") })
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
