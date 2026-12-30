//! The engine's kernels (`kernels/llm/nemotronh/nh.h`), bound from the llm kernel library by name.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;
type F = *const f32;
type FM = *mut f32;

pub struct Api {
    pub conv: unsafe extern "C" fn(G, F, i64, FM, F, F, FM, i64, i64, c_int) -> c_int,
    pub ssm: unsafe extern "C" fn(G, F, i64, F, i64, F, F, F, FM, FM, i64, i64, i64, i64, i64) -> c_int,
    pub gated_norm: unsafe extern "C" fn(G, F, F, i64, F, FM, i64, i64, i64, f32) -> c_int,
    pub relu2: unsafe extern "C" fn(G, FM, i64) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, F, i64, F, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    pub attn_max_keys: unsafe extern "C" fn() -> i64,
    pub attn: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, FM) -> c_int,
    pub rms_norm: unsafe extern "C" fn(G, F, F, FM, i64, i64, f32) -> c_int,
    pub add: unsafe extern "C" fn(G, FM, F, i64) -> c_int,
    pub argmax: unsafe extern "C" fn(G, F, *mut i32, i64, i64) -> c_int,
    pub add_rms: unsafe extern "C" fn(G, FM, F, F, FM, i64, i64, f32) -> c_int,
    pub rms_norm_wide: unsafe extern "C" fn(G, F, F, FM, i64, i64, f32) -> c_int,
    pub gemv_f32: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64) -> c_int,
    pub moe_combine: unsafe extern "C" fn(G, FM, F, *const i32, F, i64, i64) -> c_int,
    pub gather_rows: unsafe extern "C" fn(G, P, *const i32, M, i64, i64) -> c_int,
    pub moe_combine_ids: unsafe extern "C" fn(G, FM, F, *const i32, *const i32, F, i64, i64) -> c_int,
    /// route(gpu, logits, bias, fold, up_scale, T, E, K, w_norm, w_scale, up_base, up_stride, down_base, down_stride,
    /// up_ptrs, down_ptrs, rows, seq, ws, us, tp): the router's choice on the device (nh.h)
    #[allow(clippy::type_complexity)]
    pub route: unsafe extern "C" fn(G, F, F, F, F, i64, i64, i64, c_int, f32, P, i64, P, i64, *mut u64, *mut u64, *mut i32, *mut i32, FM, FM, *mut i32) -> c_int,
    pub to_half: unsafe extern "C" fn(G, F, M, i64) -> c_int,
    pub relu2_half: unsafe extern "C" fn(G, F, M, i64) -> c_int,
    pub gather_half: unsafe extern "C" fn(G, F, *const i32, M, i64, i64) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(G, P, P, FM, i64, i64, i64) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, M) -> c_int,
    pub row_bytes: unsafe extern "C" fn(c_int, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub dequant_f32: unsafe extern "C" fn(G, c_int, P, i64, FM) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize: unsafe extern "C" fn(G, F, i64, i64, M) -> c_int,
    pub quantize_relu2: unsafe extern "C" fn(G, F, i64, i64, M) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, FM, i64, i64, i64) -> c_int,
    pub mmvq_ptrs: unsafe extern "C" fn(G, c_int, P, *const i32, P, FM, i64, i64, i64) -> c_int,
    pub embed: unsafe extern "C" fn(G, c_int, P, i64, *const i32, i64, i64, FM) -> c_int,
    /// a decode pass's layers as one CUDA graph: capture, then launch (the instantiated graph kept and updated), or abort
    pub capture_begin: unsafe extern "C" fn(G) -> c_int,
    pub capture_launch_keep: unsafe extern "C" fn(G, *mut *mut c_void) -> c_int,
    pub capture_abort: unsafe extern "C" fn(G) -> c_int,
    pub graph_launch: unsafe extern "C" fn(G, *mut c_void) -> c_int,
    pub capture_drop: unsafe extern "C" fn(G, *mut c_void) -> c_int,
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
                // SAFETY: the symbol is declared in nh.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            conv: sym!("ns_nh_conv"),
            ssm: sym!("ns_nh_ssm"),
            gated_norm: sym!("ns_nh_gated_norm"),
            relu2: sym!("ns_nh_relu2"),
            kv_store: sym!("ns_nh_kv_store"),
            attn_max_keys: sym!("ns_nh_attn_max_keys"),
            attn: sym!("ns_nh_attn"),
            rms_norm: sym!("ns_nh_rms_norm"),
            add: sym!("ns_nh_add"),
            argmax: sym!("ns_nh_argmax"),
            add_rms: sym!("ns_nh_add_rms"),
            rms_norm_wide: sym!("ns_nh_rms_norm_wide"),
            gemv_f32: sym!("ns_nh_gemv_f32"),
            moe_combine: sym!("ns_nh_moe_combine"),
            gather_rows: sym!("ns_nh_gather_rows"),
            moe_combine_ids: sym!("ns_nh_moe_combine_ids"),
            route: sym!("ns_nh_route"),
            to_half: sym!("ns_nh_to_half"),
            relu2_half: sym!("ns_nh_relu2_half"),
            gather_half: sym!("ns_nh_gather_half"),
            gemm_f16: sym!("ns_nh_gemm_f16"),
            dequant_f16: sym!("ns_nh_dequant_f16"),
            row_bytes: sym!("ns_nh_row_bytes"),
            mmvq_supported: sym!("ns_nh_mmvq_supported"),
            dequant_f32: sym!("ns_nh_dequant_f32"),
            q8_1_bytes: sym!("ns_nh_q8_1_bytes"),
            quantize: sym!("ns_nh_quantize"),
            quantize_relu2: sym!("ns_nh_quantize_relu2"),
            mmvq: sym!("ns_nh_mmvq"),
            mmvq_ptrs: sym!("ns_nh_mmvq_ptrs"),
            embed: sym!("ns_nh_embed"),
            capture_begin: sym!("ns_capture_begin"),
            capture_launch_keep: sym!("ns_capture_launch_keep"),
            capture_abort: sym!("ns_capture_abort"),
            graph_launch: sym!("ns_graph_launch"),
            capture_drop: sym!("ns_capture_drop"),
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

/// The silo's kernels (`kernels/llm/nemotronh/silo/silo.h`: dist/silo/libnextcuda-nemotronh.so), when it is there
pub struct Silo {
    /// (gpu, T, Hkv, kv): the key splits of an attention pass
    pub attn_splits: unsafe extern "C" fn(G, i64, i64, i64) -> i64,
    /// (T, Hq, D, splits): its scratch bytes
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64) -> usize,
    /// (gpu, q, qs, kc, vc, T, Hq, Hkv, D, cap, p0, out, scratch, splits): attention of any length
    #[allow(clippy::type_complexity)]
    pub attn: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, FM, M, i64) -> c_int,
    /// (gpu, q, k, v, kc, vc, Hq, Hkv, D, cap, p0_dev, out, scratch, splits): single-token decode KV store + attention reading *p0_dev
    #[allow(clippy::type_complexity)]
    pub attn_dec_pos: Option<unsafe extern "C" fn(G, F, F, F, M, M, i64, i64, i64, i64, *const i64, FM, M, i64) -> c_int>,
    /// (type, N, K): non-zero if grouped prompt MoE GEMM supports this type and shape
    pub moe_prompt_supported: Option<unsafe extern "C" fn(c_int, i64, i64) -> c_int>,
    /// (gpu, type, wptrs, N, K, x_f16, y_f32, tiles, ntiles): grouped tensor-core prompt MoE GEMM
    #[allow(clippy::type_complexity)]
    pub moe_prompt: Option<unsafe extern "C" fn(G, c_int, *const u64, i64, i64, P, FM, *const i32, i64) -> c_int>,
}

pub const SILO: &str = "nemotronh";

/// GPU `gpu`'s silo when it has one (None: the engine's own kernels; NS_SILO=0 turns it off)
pub fn silo_on(gpu: &nextcuda_core::Gpu) -> nextcuda_core::Result<Option<&'static Silo>> {
    static BOUND: std::sync::Mutex<Vec<(usize, &'static Silo)>> = std::sync::Mutex::new(Vec::new());
    let Some(lib) = nextcuda_core::silo_for(SILO, gpu.index)? else { return Ok(None) };
    let key = lib as *const _ as usize;
    let mut m = BOUND.lock().unwrap();
    if let Some((_, s)) = m.iter().find(|(k, _)| *k == key) {
        return Ok(Some(*s));
    }
    macro_rules! sym {
        ($name:literal) => {{
            let p = lib.symbol($name);
            if p.is_null() {
                return Err(nextcuda_core::Error(format!("{}: no {} (rebuild it: kernels/build.sh)", lib.path.display(), $name)));
            }
            // SAFETY: the symbol is declared in silo.h with the field's signature.
            #[allow(clippy::missing_transmute_annotations)]
            unsafe {
                std::mem::transmute::<*mut c_void, _>(p)
            }
        }};
    }
    macro_rules! opt_sym {
        ($name:literal) => {{
            let p = lib.symbol($name);
            if p.is_null() {
                None
            } else {
                // SAFETY: the symbol is declared in silo.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                Some(unsafe { std::mem::transmute::<*mut c_void, _>(p) })
            }
        }};
    }
    let s: &'static Silo = Box::leak(Box::new(Silo {
        attn_splits: sym!("ns_nhs_attn_splits"),
        attn_scratch: sym!("ns_nhs_attn_scratch"),
        attn: sym!("ns_nhs_attn"),
        attn_dec_pos: opt_sym!("ns_nhs_attn_dec_pos"),
        moe_prompt_supported: opt_sym!("ns_nhs_moe_prompt_supported"),
        moe_prompt: opt_sym!("ns_nhs_moe_prompt"),
    }));
    m.push((key, s));
    Ok(Some(s))
}
