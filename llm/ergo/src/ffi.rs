//! The kernels this engine launches, bound by name from the llm kernel library: its own (`kernels/llm/ergo/ergo.h`) and the
//! products on GGUF blocks of the nemotronh engine (`kernels/llm/nemotronh/nh.h`).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;
type F = *const f32;
type FM = *mut f32;

pub struct Api {
    pub rope: unsafe extern "C" fn(G, FM, i64, i64, i64, F, i64) -> c_int,
    pub attn: unsafe extern "C" fn(G, F, P, P, i64, i64, i64, i64, i64, i64, i64, FM) -> c_int,
    pub resid: unsafe extern "C" fn(G, F, F, F, F, FM, i64, i64, f32) -> c_int,
    pub moe_combine: unsafe extern "C" fn(G, FM, F, *const i32, *const i32, *const i32, F, F, i64, i64, f32, c_int) -> c_int,
    pub relu2: unsafe extern "C" fn(G, FM, i64) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, F, i64, F, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    pub rms_norm: unsafe extern "C" fn(G, F, F, FM, i64, i64, f32) -> c_int,
    pub add: unsafe extern "C" fn(G, FM, F, i64) -> c_int,
    pub gemv_f32: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64) -> c_int,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub dequant_f32: unsafe extern "C" fn(G, c_int, P, i64, FM) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize: unsafe extern "C" fn(G, F, i64, i64, M) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, FM, i64, i64, i64) -> c_int,
    pub requant: unsafe extern "C" fn(G, c_int, P, F, i64, i64, c_int, M) -> c_int,
    pub parts: unsafe extern "C" fn(G, F, i64, i64, M, M) -> c_int,
    pub middle: unsafe extern "C" fn(G, FM, F, FM, i64, i64) -> c_int,
    pub unlevel: unsafe extern "C" fn(G, FM, F, F, i64, i64) -> c_int,
    pub experts_many: unsafe extern "C" fn(G, c_int, *const u64, *const i32, *const i32, P, FM, i64, i64, i64) -> c_int,
    pub kv_row_bytes: unsafe extern "C" fn(c_int, i64) -> i64,
    pub kv_store_q: unsafe extern "C" fn(G, c_int, c_int, F, i64, F, i64, i64, i64, i64, i64, i64, M, M, F) -> c_int,
    pub kv_mean: unsafe extern "C" fn(G, F, i64, i64, i64, i64, FM) -> c_int,
    pub attn_q: unsafe extern "C" fn(G, c_int, c_int, F, P, P, i64, i64, i64, i64, i64, i64, i64, FM) -> c_int,
    pub moe_combine_fixed: unsafe extern "C" fn(G, M, F, *const i32, *const i32, *const i32, F, F, i64, i64, f32) -> c_int,
    pub fixed_add: unsafe extern "C" fn(G, FM, P, i64) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

pub fn api() -> nextcuda_core::Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextcuda_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (the llm library, rebuilt: kernels/build.sh)", $name));
                }
                // SAFETY: the symbol is declared in ergo.h / nh.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            rope: sym!("ns_llm_ergo_rope"),
            attn: sym!("ns_llm_ergo_attn"),
            resid: sym!("ns_llm_ergo_resid"),
            moe_combine: sym!("ns_llm_ergo_moe_combine"),
            relu2: sym!("ns_nh_relu2"),
            kv_store: sym!("ns_llm_ergo_kv_store"),
            rms_norm: sym!("ns_nh_rms_norm"),
            add: sym!("ns_nh_add"),
            gemv_f32: sym!("ns_nh_gemv_f32"),
            mmvq_supported: sym!("ns_nh_mmvq_supported"),
            dequant_f32: sym!("ns_nh_dequant_f32"),
            q8_1_bytes: sym!("ns_nh_q8_1_bytes"),
            quantize: sym!("ns_nh_quantize"),
            mmvq: sym!("ns_nh_mmvq"),
            requant: sym!("ns_llm_ergo_requant"),
            parts: sym!("ns_llm_ergo_parts"),
            middle: sym!("ns_llm_ergo_middle"),
            unlevel: sym!("ns_llm_ergo_unlevel"),
            experts_many: sym!("ns_llm_ergo_experts_many"),
            kv_row_bytes: sym!("ns_llm_ergo_kv_row_bytes"),
            kv_store_q: sym!("ns_llm_ergo_kv_store_q"),
            kv_mean: sym!("ns_llm_ergo_kv_mean"),
            attn_q: sym!("ns_llm_ergo_attn_q"),
            moe_combine_fixed: sym!("ns_llm_ergo_moe_combine_fixed"),
            fixed_add: sym!("ns_llm_ergo_fixed_add"),
        })
    })
    .as_ref()
    .map_err(|e| nextcuda_core::Error(e.clone()))
}

/// A kernel's status as an error naming what it was doing
pub fn check(r: c_int, what: &str) -> nextcuda_core::Result<()> {
    if r == 0 {
        return Ok(());
    }
    let msg = nextcuda_core::api().map(|a| a.error()).unwrap_or_default();
    Err(nextcuda_core::Error(format!("{what}: {msg}")))
}
