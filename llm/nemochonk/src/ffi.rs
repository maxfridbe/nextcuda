//! The kernels this engine runs, bound from the llm kernel library by name: its own (`kernels/llm/nemochonk/nc.h`: the
//! hyper-connection streams, the gated delta products, the one-head attention and its indexer, the router, the experts'
//! int8 products), the nemotronh engine's (`nh.h`: token rows, RMS norm, the decode products and their Q8_1 rows, the
//! half expansions and cuBLAS's half product, the router's float product), the qwen35 engine's tile products for the
//! types they take (`q35.h`) and the glm5next engine's layer norm and top-k (`glm.h`).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;
type F = *const f32;
type FM = *mut f32;
type I = *const i32;
type IM = *mut i32;

#[allow(clippy::type_complexity)]
pub struct Api {
    // nc.h
    pub hc_init: unsafe extern "C" fn(G, F, FM, i64, i64) -> c_int,
    pub hc_read: unsafe extern "C" fn(G, F, f32, f32, f32, F, FM, i64, i64, f32) -> c_int,
    pub hc_write: unsafe extern "C" fn(G, FM, F, f32, f32, f32, F, i64, i64) -> c_int,
    pub conv: unsafe extern "C" fn(G, F, F, F, FM, F, FM, i64, i64, i64, i64) -> c_int,
    pub conv_snap: unsafe extern "C" fn(G, F, F, F, FM, F, FM, i64, i64, i64, i64, *const FM) -> c_int,
    pub gdp_prep: unsafe extern "C" fn(G, F, F, F, F, F, FM, FM, FM, FM, FM, i64, i64, f32) -> c_int,
    pub gdp_scan: unsafe extern "C" fn(G, F, F, F, F, F, FM, FM, i64, i64) -> c_int,
    pub gdp_scan_snap: unsafe extern "C" fn(G, F, F, F, F, F, FM, FM, i64, i64, *const FM) -> c_int,
    pub gdp_out: unsafe extern "C" fn(G, F, F, F, FM, i64, i64, i64, f32) -> c_int,
    pub cache_put: unsafe extern "C" fn(G, F, i64, M, i64, i64, i64, i64) -> c_int,
    pub attn: unsafe extern "C" fn(G, F, P, P, I, i64, FM, i64, i64, i64, i64, f32) -> c_int,
    pub idx_score: unsafe extern "C" fn(G, F, F, f32, P, FM, i64, i64, i64, i64, i64, i64) -> c_int,
    pub attn_staged: unsafe extern "C" fn(G, F, P, P, I, i64, FM, i64, i64, i64, i64, f32) -> c_int,
    pub kv_gather: unsafe extern "C" fn(G, I, i64, i64, P, P, i64, i64, P, P, M, M, i64) -> c_int,
    pub attn_sparse: unsafe extern "C" fn(G, F, I, i64, P, P, i64, i64, P, P, FM, i64, i64, i64, i64, f32) -> c_int,
    pub idx_score4: unsafe extern "C" fn(G, F, F, f32, P, FM, i64, i64, i64, i64) -> c_int,
    pub topk_big_scratch: unsafe extern "C" fn(i64) -> i64,
    pub topk_big: unsafe extern "C" fn(G, F, IM, i64, i64, i64, i64, M) -> c_int,
    pub route: unsafe extern "C" fn(G, F, F, IM, FM, i64, i64, i64, f32) -> c_int,
    pub act: unsafe extern "C" fn(G, FM, i64) -> c_int,
    pub q8k: unsafe extern "C" fn(G, F, *mut i8, FM, i64, i64) -> c_int,
    pub xmv: unsafe extern "C" fn(G, c_int, P, I, i64, I, *const i8, F, FM, i64, i64) -> c_int,
    pub combine: unsafe extern "C" fn(G, F, I, F, FM, i64, i64, i64) -> c_int,
    pub add2: unsafe extern "C" fn(G, F, F, FM, i64) -> c_int,
    pub i2f: unsafe extern "C" fn(G, I, FM, i64) -> c_int,
    pub rows_put: unsafe extern "C" fn(G, F, I, i64, i64, FM) -> c_int,
    pub mm_f32: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64) -> c_int,
    pub att_soft: unsafe extern "C" fn(G, F, M, i64, i64, i64, i64, i64, I, i64, f32) -> c_int,
    pub tr_h: unsafe extern "C" fn(G, P, M, i64, i64, i64) -> c_int,
    pub idx_red: unsafe extern "C" fn(G, F, F, f32, FM, i64, i64, i64, i64, i64) -> c_int,
    // nh.h
    pub embed: unsafe extern "C" fn(G, c_int, P, i64, I, i64, i64, FM) -> c_int,
    pub rms_norm: unsafe extern "C" fn(G, F, F, FM, i64, i64, f32) -> c_int,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize: unsafe extern "C" fn(G, F, i64, i64, M) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, FM, i64, i64, i64) -> c_int,
    pub mmvq_one: unsafe extern "C" fn(G, c_int, P, P, FM, i64, i64, i64) -> c_int,
    pub gemv_f32: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64) -> c_int,
    pub to_half: unsafe extern "C" fn(G, F, M, i64) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, M) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(G, P, P, FM, i64, i64, i64) -> c_int,
    pub argmax: unsafe extern "C" fn(G, F, IM, i64, i64) -> c_int,
    // q35.h
    pub mmq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub mmq_reserve: unsafe extern "C" fn(G) -> c_int,
    pub mmq_layout: unsafe extern "C" fn(c_int) -> c_int,
    pub mmq_q8_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmq_quantize: unsafe extern "C" fn(G, c_int, F, i64, i64, M) -> c_int,
    pub mmq: unsafe extern "C" fn(G, c_int, P, i64, i64, P, i64, FM) -> c_int,
    // glm.h
    pub layer_norm: unsafe extern "C" fn(G, F, F, F, FM, i64, i64, f32) -> c_int,
    pub topk: unsafe extern "C" fn(G, F, IM, i64, i64, i64, i64) -> c_int,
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
                // SAFETY: the symbol is declared in nc.h / nh.h / q35.h / glm.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            hc_init: sym!("ns_llm_nemochonk_hc_init"),
            hc_read: sym!("ns_llm_nemochonk_hc_read"),
            hc_write: sym!("ns_llm_nemochonk_hc_write"),
            conv: sym!("ns_llm_nemochonk_conv"),
            conv_snap: sym!("ns_llm_nemochonk_conv_snap"),
            gdp_prep: sym!("ns_llm_nemochonk_gdp_prep"),
            gdp_scan: sym!("ns_llm_nemochonk_gdp_scan"),
            gdp_scan_snap: sym!("ns_llm_nemochonk_gdp_scan_snap"),
            gdp_out: sym!("ns_llm_nemochonk_gdp_out"),
            cache_put: sym!("ns_llm_nemochonk_cache_put"),
            attn: sym!("ns_llm_nemochonk_attn"),
            idx_score: sym!("ns_llm_nemochonk_idx_score"),
            attn_staged: sym!("ns_llm_nemochonk_attn_staged"),
            kv_gather: sym!("ns_llm_nemochonk_kv_gather"),
            attn_sparse: sym!("ns_llm_nemochonk_attn_sparse"),
            idx_score4: sym!("ns_llm_nemochonk_idx_score4"),
            topk_big_scratch: sym!("ns_llm_nemochonk_topk_big_scratch"),
            topk_big: sym!("ns_llm_nemochonk_topk_big"),
            route: sym!("ns_llm_nemochonk_route"),
            act: sym!("ns_llm_nemochonk_act"),
            q8k: sym!("ns_llm_nemochonk_q8k"),
            xmv: sym!("ns_llm_nemochonk_xmv"),
            combine: sym!("ns_llm_nemochonk_combine"),
            add2: sym!("ns_llm_nemochonk_add2"),
            i2f: sym!("ns_llm_nemochonk_i2f"),
            rows_put: sym!("ns_llm_nemochonk_rows_put"),
            mm_f32: sym!("ns_llm_nemochonk_mm_f32"),
            att_soft: sym!("ns_llm_nemochonk_att_soft"),
            tr_h: sym!("ns_llm_nemochonk_tr_h"),
            idx_red: sym!("ns_llm_nemochonk_idx_red"),
            embed: sym!("ns_nh_embed"),
            rms_norm: sym!("ns_nh_rms_norm"),
            mmvq_supported: sym!("ns_nh_mmvq_supported"),
            q8_1_bytes: sym!("ns_nh_q8_1_bytes"),
            quantize: sym!("ns_nh_quantize"),
            mmvq: sym!("ns_nh_mmvq"),
            mmvq_one: sym!("ns_nh_mmvq_one"),
            gemv_f32: sym!("ns_nh_gemv_f32"),
            to_half: sym!("ns_nh_to_half"),
            dequant_f16: sym!("ns_nh_dequant_f16"),
            gemm_f16: sym!("ns_nh_gemm_f16"),
            argmax: sym!("ns_nh_argmax"),
            mmq_supported: sym!("ns_q35_mmq_supported"),
            mmq_reserve: sym!("ns_q35_mmq_reserve"),
            mmq_layout: sym!("ns_q35_mmq_layout"),
            mmq_q8_bytes: sym!("ns_q35_mmq_q8_bytes"),
            mmq_quantize: sym!("ns_q35_mmq_quantize"),
            mmq: sym!("ns_q35_mmq"),
            layer_norm: sym!("ns_llm_glm5next_layer_norm"),
            topk: sym!("ns_llm_glm5next_topk"),
        })
    })
    .as_ref()
    .map_err(|e| nextcuda_core::Error(e.clone()))
}

/// A call's return code as a result (the reason from the library)
/// calls checked (about one a kernel launch: NS_NC_TIMES prints them a pass)
pub static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn check(rc: c_int, what: &str) -> nextcuda_core::Result<()> {
    CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if rc == 0 {
        return Ok(());
    }
    let why = nextcuda_core::api().map(|a| a.error()).unwrap_or_default();
    Err(nextcuda_core::Error(format!("{what}: {why}")))
}

/// The silo's kernels (kernels/llm/nemochonk/silo/silo.h, dist/silo/libnextcuda-nemochonk.so), when it is there
pub struct Silo {
    pub path: std::path::PathBuf,
    pub xmv_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub xmv: unsafe extern "C" fn(G, c_int, P, I, i64, i64, I, *const i8, F, FM, i64, i64) -> c_int,
    pub moe_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> usize,
    #[allow(clippy::type_complexity)]
    pub moe: unsafe extern "C" fn(G, c_int, c_int, *const u64, *const u64, I, i64, I, F, i64, i64, i64, M, usize, FM) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo's library (named after the engine's directory)
pub const SILO: &str = "nemochonk";

/// GPU `gpu`'s silo (None: NS_SILO=0, or not built - this engine's own kernels for everything)
pub fn silo_on(gpu: usize) -> nextcuda_core::Result<Option<&'static Silo>> {
    static BOUND: std::sync::Mutex<Vec<(usize, &'static Silo)>> = std::sync::Mutex::new(Vec::new());
    let Some(lib) = nextcuda_core::silo_for(SILO, gpu)? else { return Ok(None) };
    let key = lib as *const _ as usize;
    let mut m = BOUND.lock().unwrap();
    if let Some((_, s)) = m.iter().find(|(k, _)| *k == key) {
        return Ok(Some(*s));
    }
    let sym = |name: &str| {
        let p = lib.symbol(name);
        if p.is_null() { Err(nextcuda_core::Error(format!("{}: no {name} (rebuild it: kernels/build.sh)", lib.path.display()))) } else { Ok(p) }
    };
    // SAFETY: each symbol is declared in silo.h with its field's signature.
    #[allow(clippy::missing_transmute_annotations)]
    let s = unsafe {
        Silo {
            path: lib.path.clone(),
            xmv_supported: std::mem::transmute::<*mut c_void, _>(sym("ns_ncs_xmv_supported")?),
            xmv: std::mem::transmute::<*mut c_void, _>(sym("ns_ncs_xmv")?),
            moe_scratch: std::mem::transmute::<*mut c_void, _>(sym("ns_ncs_moe_scratch")?),
            moe: std::mem::transmute::<*mut c_void, _>(sym("ns_ncs_moe")?),
        }
    };
    let s: &'static Silo = Box::leak(Box::new(s));
    m.push((key, s));
    Ok(Some(s))
}

/// The vision tower's kernels (kernels/llm/nemochonk/vision.cu), bound when a picture first comes: an engine without
/// pictures never needs them
#[allow(clippy::type_complexity)]
pub struct Vis {
    pub gemm: unsafe extern "C" fn(G, i64, i64, i64, i64, F, i64, i64, F, i64, i64, c_int, FM, i64, i64, f32, f32, M, i64) -> c_int,
    pub bf16: unsafe extern "C" fn(G, P, FM, i64) -> c_int,
    pub bias: unsafe extern "C" fn(G, FM, F, i64, i64, c_int) -> c_int,
    pub rope: unsafe extern "C" fn(G, FM, i64, F, i64, FM, i64, i64, i64, f32) -> c_int,
    pub softmax: unsafe extern "C" fn(G, FM, i64, i64, f32) -> c_int,
    pub silu_mul: unsafe extern "C" fn(G, FM, F, i64) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Vis {}
unsafe impl Sync for Vis {}

pub fn vis() -> nextcuda_core::Result<&'static Vis> {
    static V: OnceLock<std::result::Result<Vis, String>> = OnceLock::new();
    V.get_or_init(|| {
        let lib = nextcuda_core::api().map_err(|e| e.0)?;
        let sym = |name: &str| {
            let p = lib.symbol(name);
            if p.is_null() { Err(format!("{name} is not in the kernel library (the llm library, rebuilt: kernels/build.sh)")) } else { Ok(p) }
        };
        // SAFETY: each symbol is declared in nc.h with its field's signature.
        #[allow(clippy::missing_transmute_annotations)]
        unsafe {
            Ok(Vis {
                gemm: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_v_gemm")?),
                bf16: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_v_bf16")?),
                bias: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_v_bias")?),
                rope: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_v_rope")?),
                softmax: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_v_softmax")?),
                silu_mul: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_v_silu_mul")?),
            })
        }
    })
    .as_ref()
    .map_err(|m| nextcuda_core::Error(m.clone()))
}

/// The DFlash2 drafter's kernels (kernels/llm/nemochonk/dflash.cu), bound when the drafter loads
#[allow(clippy::type_complexity)]
pub struct Dfk {
    pub tap: unsafe extern "C" fn(G, F, f32, f32, f32, FM, i64, i64) -> c_int,
    pub conv: unsafe extern "C" fn(G, F, F, i64, F, c_int, FM, i64, i64, i64, i64) -> c_int,
    pub rope: unsafe extern "C" fn(G, FM, i64, i64, i64, i64, f32) -> c_int,
    pub put: unsafe extern "C" fn(G, F, M, i64, i64, i64, i64) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, F, P, P, i64, i64, i64, F, F, FM, i64, i64, i64, f32, FM, i64) -> c_int,
    pub silu_mul: unsafe extern "C" fn(G, FM, F, i64) -> c_int,
    pub gate: unsafe extern "C" fn(G, *const c_void, u32) -> c_int,
    pub gemv_h: unsafe extern "C" fn(G, P, F, FM, i64, i64, i64) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Dfk {}
unsafe impl Sync for Dfk {}

pub fn dfk() -> nextcuda_core::Result<&'static Dfk> {
    static V: OnceLock<std::result::Result<Dfk, String>> = OnceLock::new();
    V.get_or_init(|| {
        let lib = nextcuda_core::api().map_err(|e| e.0)?;
        let sym = |name: &str| {
            let p = lib.symbol(name);
            if p.is_null() { Err(format!("{name} is not in the kernel library (the llm library, rebuilt: kernels/build.sh)")) } else { Ok(p) }
        };
        // SAFETY: each symbol is declared in nc.h with its field's signature.
        #[allow(clippy::missing_transmute_annotations)]
        unsafe {
            Ok(Dfk {
                tap: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_df_tap")?),
                conv: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_df_conv")?),
                rope: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_df_rope")?),
                put: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_df_put")?),
                attn_scratch: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_df_attn_scratch")?),
                attn: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_df_attn")?),
                silu_mul: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_v_silu_mul")?),
                gate: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_gate")?),
                gemv_h: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_nemochonk_gemv_h")?),
            })
        }
    })
    .as_ref()
    .map_err(|m| nextcuda_core::Error(m.clone()))
}
