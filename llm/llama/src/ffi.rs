//! The kernels this engine runs, bound from the llm kernel library by name: its own (`kernels/llm/llama/llama.h`: the
//! rotary positions on adjacent pairs), the nemotronh engine's (`nh.h`: the token rows, RMS norm, add, the decode
//! products and their Q8_1 rows, the half cache's store) and the qwen35 engine's (`q35.h`: the prompt products, SwiGLU,
//! the split attention for heads of 128, the argmax).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;
type F = *const f32;
type FM = *mut f32;

#[allow(clippy::type_complexity)]
pub struct Api {
    // llama.h
    pub rope: unsafe extern "C" fn(G, FM, i64, i64, FM, i64, i64, i64, i64, i64, f32, i64) -> c_int,
    pub attn_dec_scratch: unsafe extern "C" fn(i64, i64, i64, i64) -> i64,
    pub attn_dec: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, FM, FM) -> c_int,
    // nh.h
    pub embed: unsafe extern "C" fn(G, c_int, P, i64, *const i32, i64, i64, FM) -> c_int,
    pub rms_norm: unsafe extern "C" fn(G, F, F, FM, i64, i64, f32) -> c_int,
    pub add: unsafe extern "C" fn(G, FM, F, i64) -> c_int,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize: unsafe extern "C" fn(G, F, i64, i64, M) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, FM, i64, i64, i64) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, F, i64, F, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    // q35.h
    pub swiglu: unsafe extern "C" fn(G, F, F, FM, i64, f32) -> c_int,
    pub mmq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub mmq_reserve: unsafe extern "C" fn(G) -> c_int,
    pub mmq_layout: unsafe extern "C" fn(c_int) -> c_int,
    pub mmq_q8_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmq_quantize: unsafe extern "C" fn(G, c_int, F, i64, i64, M) -> c_int,
    pub mmq: unsafe extern "C" fn(G, c_int, P, i64, i64, P, i64, FM) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, FM, FM) -> c_int,
    /// (logits, rows, n, out): GPU argmax per row (4 bytes read back instead of full vocab logits)
    pub argmax: unsafe extern "C" fn(G, F, i64, i64, *mut i32) -> c_int,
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
                // SAFETY: the symbol is declared in llama.h / nh.h / q35.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            rope: sym!("ns_llama_rope"),
            attn_dec_scratch: sym!("ns_llama_attn_scratch"),
            attn_dec: sym!("ns_llama_attn_decode"),
            embed: sym!("ns_nh_embed"),
            rms_norm: sym!("ns_nh_rms_norm"),
            add: sym!("ns_nh_add"),
            mmvq_supported: sym!("ns_nh_mmvq_supported"),
            q8_1_bytes: sym!("ns_nh_q8_1_bytes"),
            quantize: sym!("ns_nh_quantize"),
            mmvq: sym!("ns_nh_mmvq"),
            kv_store: sym!("ns_nh_kv_store"),
            swiglu: sym!("ns_q35_swiglu"),
            mmq_supported: sym!("ns_q35_mmq_supported"),
            mmq_reserve: sym!("ns_q35_mmq_reserve"),
            mmq_layout: sym!("ns_q35_mmq_layout"),
            mmq_q8_bytes: sym!("ns_q35_mmq_q8_bytes"),
            mmq_quantize: sym!("ns_q35_mmq_quantize"),
            mmq: sym!("ns_q35_mmq"),
            attn_scratch: sym!("ns_q35_dsp_attn_scratch"),
            attn: sym!("ns_q35_dsp_attn"),
            argmax: sym!("ns_q35_argmax"),
        })
    })
    .as_ref()
    .map_err(|e| nextcuda_core::Error(e.clone()))
}

/// A call's return code as a result (the reason from the library)
pub fn check(rc: c_int, what: &str) -> nextcuda_core::Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let why = nextcuda_core::api().map(|a| a.error()).unwrap_or_default();
    Err(nextcuda_core::Error(format!("{what}: {why}")))
}
