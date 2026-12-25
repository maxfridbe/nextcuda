//! The kernels this engine runs, bound from the llm kernel library by name: its own (`kernels/llm/museglimmer/mg.h`:
//! the per-head norms with the rotation, the gate, the post norms, the soft cap, the attention), the nemotronh engine's
//! (`nh.h`: the token rows, RMS norm, add, the decode products and their Q8_1 rows, argmax), the qwen35 engine's (`q35.h`:
//! the prompt products, SwiGLU, top-k), the ergo engine's (`ergo.h`: the half cache's ring store) and the nemochonk
//! engine's DFlash2 steps (`nc.h`: the drafter's convolution, NeoX rotation, its ring rows; its block attention is mg.h's).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;
type F = *const f32;
type FM = *mut f32;

#[allow(clippy::type_complexity)]
pub struct Api {
    // mg.h
    pub qk_norm_rope: unsafe extern "C" fn(G, FM, i64, i64, i64, F, f32, c_int, f32, i64, *const i32) -> c_int,
    pub gate: unsafe extern "C" fn(G, FM, F, i64) -> c_int,
    pub quant_fused: unsafe extern "C" fn(G, c_int, F, F, FM, i64, i64, f32, M) -> c_int,
    pub qkv_prep: unsafe extern "C" fn(G, FM, i64, i64, F, FM, i64, F, i64, i64, F, i64, f32, c_int, f32, i64, *const i32, i64, M, M) -> c_int,
    pub post_add: unsafe extern "C" fn(G, FM, F, F, i64, i64, f32) -> c_int,
    pub rms_plain: unsafe extern "C" fn(G, F, FM, i64, i64, f32) -> c_int,
    pub post_rms: unsafe extern "C" fn(G, FM, F, F, F, FM, i64, i64, f32, f32) -> c_int,
    pub post_rms_q: unsafe extern "C" fn(G, FM, F, F, F, FM, i64, i64, f32, f32, M) -> c_int,
    pub softcap: unsafe extern "C" fn(G, FM, i64, f32, f32) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, *const i32, *const u32, FM, FM) -> c_int,
    #[allow(dead_code)] // the tree verify's compaction (a later phase)
    pub kv_keep: unsafe extern "C" fn(G, M, M, i64, i64, i64, *const i32, i64) -> c_int,
    pub pick: unsafe extern "C" fn(G, F, *const i32, FM, i64, i64, i64) -> c_int,
    pub dfa_scratch: unsafe extern "C" fn(i64, i64, i64) -> i64,
    pub top_scratch: unsafe extern "C" fn(i64) -> i64,
    pub entropy: unsafe extern "C" fn(G, F, i64, i64, f32, FM) -> c_int,
    pub mmq_q5k: unsafe extern "C" fn(G, P, i64, i64, P, i64, FM) -> c_int,
    pub top: unsafe extern "C" fn(G, F, i64, i64, i64, f32, *mut i32, FM, FM, M) -> c_int,
    pub dfa: unsafe extern "C" fn(G, F, P, P, i64, i64, i64, F, F, FM, i64, i64, i64, f32, FM) -> c_int,
    pub dfa_tc: unsafe extern "C" fn(G, F, P, P, i64, i64, i64, F, F, FM, i64, i64, i64, f32, FM) -> c_int,
    pub dtop_scratch: unsafe extern "C" fn(i64, i64) -> i64,
    pub dtop: unsafe extern "C" fn(G, F, i64, i64, i64, *mut i32, FM, FM) -> c_int,
    // nh.h
    pub embed: unsafe extern "C" fn(G, c_int, P, i64, *const i32, i64, i64, FM) -> c_int,
    pub rms_norm: unsafe extern "C" fn(G, F, F, FM, i64, i64, f32) -> c_int,
    pub add: unsafe extern "C" fn(G, FM, F, i64) -> c_int,
    pub argmax: unsafe extern "C" fn(G, F, *mut i32, i64, i64) -> c_int,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize: unsafe extern "C" fn(G, F, i64, i64, M) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, FM, i64, i64, i64) -> c_int,
    pub mmvq_one: unsafe extern "C" fn(G, c_int, P, P, FM, i64, i64, i64) -> c_int,
    // q35.h
    pub swiglu: unsafe extern "C" fn(G, F, F, FM, i64, f32) -> c_int,
    pub mmq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub mmq_reserve: unsafe extern "C" fn(G) -> c_int,
    pub tiles_options: unsafe extern "C" fn(c_int) -> c_int,
    pub mmq_layout: unsafe extern "C" fn(c_int) -> c_int,
    pub mmq_q8_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmq_quantize: unsafe extern "C" fn(G, c_int, F, i64, i64, M) -> c_int,
    pub mmq: unsafe extern "C" fn(G, c_int, P, i64, i64, P, i64, FM) -> c_int,
    pub mmq4: unsafe extern "C" fn(G, c_int, *const c_int, *const P, *const i64, i64, P, i64, *const FM, *mut c_int) -> c_int,
    pub topk_scratch: unsafe extern "C" fn(i64, i64) -> i64,
    pub topk: unsafe extern "C" fn(G, F, i64, i64, i64, *mut i32, FM) -> c_int,
    // ergo.h
    pub kv_store: unsafe extern "C" fn(G, F, i64, F, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    // nc.h (the DFlash2 drafter's steps)
    pub df_conv: unsafe extern "C" fn(G, F, F, i64, F, c_int, FM, i64, i64, i64, i64) -> c_int,
    pub df_rope: unsafe extern "C" fn(G, FM, i64, i64, i64, i64, f32) -> c_int,
    pub df_put: unsafe extern "C" fn(G, F, M, i64, i64, i64, i64) -> c_int,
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
                // SAFETY: the symbol is declared in mg.h / nh.h / q35.h / ergo.h / nc.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            qk_norm_rope: sym!("ns_mg_qk_norm_rope"),
            gate: sym!("ns_mg_gate"),
            quant_fused: sym!("ns_mg_quant_fused"),
            qkv_prep: sym!("ns_mg_qkv_prep"),
            post_add: sym!("ns_mg_post_add"),
            rms_plain: sym!("ns_mg_rms_plain"),
            post_rms: sym!("ns_mg_post_rms"),
            post_rms_q: sym!("ns_mg_post_rms_q"),
            softcap: sym!("ns_mg_softcap"),
            attn_scratch: sym!("ns_mg_attn_scratch"),
            attn: sym!("ns_mg_attn"),
            kv_keep: sym!("ns_mg_kv_keep"),
            pick: sym!("ns_mg_pick"),
            dfa_scratch: sym!("ns_mg_df_attn_scratch"),
            top_scratch: sym!("ns_mg_top_scratch"),
            entropy: sym!("ns_mg_entropy"),
            mmq_q5k: sym!("ns_q35_tiles_mmq_q5k"),
            top: sym!("ns_mg_top"),
            dfa: sym!("ns_mg_df_attn"),
            dfa_tc: sym!("ns_mg_df_attn_tc"),
            dtop_scratch: sym!("ns_mg_dtop_scratch"),
            dtop: sym!("ns_mg_dtop"),
            embed: sym!("ns_nh_embed"),
            rms_norm: sym!("ns_nh_rms_norm"),
            add: sym!("ns_nh_add"),
            argmax: sym!("ns_nh_argmax"),
            mmvq_supported: sym!("ns_nh_mmvq_supported"),
            q8_1_bytes: sym!("ns_nh_q8_1_bytes"),
            quantize: sym!("ns_nh_quantize"),
            mmvq: sym!("ns_nh_mmvq"),
            mmvq_one: sym!("ns_nh_mmvq_one"),
            swiglu: sym!("ns_q35_swiglu"),
            mmq_supported: sym!("ns_q35_mmq_supported"),
            mmq_reserve: sym!("ns_q35_mmq_reserve"),
            tiles_options: sym!("ns_q35_tiles_options"),
            mmq_layout: sym!("ns_q35_mmq_layout"),
            mmq_q8_bytes: sym!("ns_q35_mmq_q8_bytes"),
            mmq_quantize: sym!("ns_q35_mmq_quantize"),
            mmq: sym!("ns_q35_mmq"),
            mmq4: sym!("ns_q35_tiles_mmq4"),
            topk_scratch: sym!("ns_q35_dsp_topk_scratch"),
            topk: sym!("ns_q35_dsp_topk"),
            kv_store: sym!("ns_llm_ergo_kv_store"),
            df_conv: sym!("ns_llm_nemochonk_df_conv"),
            df_rope: sym!("ns_llm_nemochonk_df_rope"),
            df_put: sym!("ns_llm_nemochonk_df_put"),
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
