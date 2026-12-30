//! The kernels this engine launches, bound by name from the llm kernel library: its own (`kernels/llm/glm5next/glm.h`) and
//! the products on GGUF blocks and half matrices of the nemotronh engine (`kernels/llm/nemotronh/nh.h`).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;
type F = *const f32;
type FM = *mut f32;
type I = *const i32;

macro_rules! api {
    ($($f:ident = $name:literal ( $($a:ty),* );)*) => {
        pub struct Api { $(pub $f: unsafe extern "C" fn(G, $($a),*) -> c_int,)* pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize }
        impl Api {
            fn bind() -> std::result::Result<Api, String> {
                let lib = nextcuda_core::api().map_err(|e| e.0)?;
                let sym = |name: &str| {
                    let p = lib.symbol(name);
                    if p.is_null() { Err(format!("{name} is not in the kernel library (the llm library, rebuilt: kernels/build.sh)")) } else { Ok(p) }
                };
                // SAFETY: each symbol is declared in glm.h / nh.h with its field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe { Ok(Api { $($f: std::mem::transmute::<*mut c_void, _>(sym($name)?),)* q8_1_bytes: std::mem::transmute::<*mut c_void, _>(sym("ns_nh_q8_1_bytes")?) }) }
            }
        }
    };
}

api! {
    hc_pre = "ns_llm_glm5next_hc_pre"(F, P, F, F, F, FM, FM, FM, FM, i64, i64, f32, f32, c_int);
    hc_post = "ns_llm_glm5next_hc_post"(F, F, F, F, FM, i64, i64);
    hc_mean = "ns_llm_glm5next_hc_mean"(F, FM, i64, i64);
    gemv_half = "ns_llm_glm5next_gemv_half"(P, F, FM, i64, i64, i64);
    layer_norm = "ns_llm_glm5next_layer_norm"(F, F, F, FM, i64, i64, f32);
    conv = "ns_llm_glm5next_conv"(F, i64, F, F, FM, FM, i64, i64, c_int);
    l2_norm = "ns_llm_glm5next_l2_norm"(FM, i64, i64, f32);
    kda_gate = "ns_llm_glm5next_kda_gate"(FM, F, F, FM, i64, i64, i64, f32);
    kda_scan = "ns_llm_glm5next_kda_scan"(F, F, F, F, F, F, FM, FM, i64, i64);
    kda_out = "ns_llm_glm5next_kda_out"(F, F, F, FM, i64, i64, i64, f32);
    swiglu = "ns_llm_glm5next_swiglu"(F, F, FM, i64, f32);
    swiglu_half = "ns_llm_glm5next_swiglu_half"(F, F, M, i64, f32);
    latent_put = "ns_llm_glm5next_latent_put"(F, M, i64);
    attend = "ns_llm_glm5next_attend"(F, P, FM, i64, i64, i64, f32, I, I, i64);
    attend_many = "ns_llm_glm5next_attend_many"(F, P, FM, i64, i64, i64, f32, I, I, i64);
    idx_pool = "ns_llm_glm5next_idx_pool"(FM, F, F, P, FM, i64, i64, i64);
    idx_score = "ns_llm_glm5next_idx_score"(F, F, F, FM, i64, i64, i64, i64, i64, i64);
    topk = "ns_llm_glm5next_topk"(F, *mut i32, i64, i64, i64, i64);
    gemm_f32 = "ns_llm_glm5next_gemm_f32"(F, F, FM, i64, i64, i64);
    heads = "ns_llm_glm5next_heads"(P, P, FM, i64, i64, i64, i64);
    requant = "ns_llm_glm5next_requant"(c_int, P, F, i64, i64, c_int, M);
    combine = "ns_llm_glm5next_combine"(FM, F, I, I, F, i64, i64);
    rms_norm = "ns_nh_rms_norm"(F, F, FM, i64, i64, f32);
    add = "ns_nh_add"(FM, F, i64);
    gemv_f32 = "ns_nh_gemv_f32"(F, F, FM, i64, i64, i64);
    gather_half = "ns_nh_gather_half"(F, I, M, i64, i64);
    to_half = "ns_nh_to_half"(F, M, i64);
    gemm_f16 = "ns_nh_gemm_f16"(P, P, FM, i64, i64, i64);
    dequant_f16 = "ns_nh_dequant_f16"(c_int, P, i64, M);
    dequant_f32 = "ns_nh_dequant_f32"(c_int, P, i64, FM);
    quantize = "ns_nh_quantize"(F, i64, i64, M);
    mmvq = "ns_nh_mmvq"(c_int, P, P, FM, i64, i64, i64);
    mmvq_ptrs = "ns_nh_mmvq_ptrs"(c_int, P, I, P, FM, i64, i64, i64);
    mv = "ns_llm_glm5next_mv"(c_int, P, P, FM, i64, i64, i64, c_int);
    mv_ptrs = "ns_llm_glm5next_mv_ptrs"(c_int, P, I, P, FM, i64, i64, i64);
}

pub fn api() -> nextcuda_core::Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(Api::bind).as_ref().map_err(|e| nextcuda_core::Error(e.clone()))
}

/// A kernel's status as an error naming what it was doing
pub fn check(r: c_int, what: &str) -> nextcuda_core::Result<()> {
    if r == 0 {
        return Ok(());
    }
    let msg = nextcuda_core::api().map(|a| a.error()).unwrap_or_default();
    Err(nextcuda_core::Error(format!("{what}: {msg}")))
}
