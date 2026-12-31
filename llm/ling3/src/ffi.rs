//! The kernels this engine launches, bound by name from the llm kernel library: its own (`kernels/llm/ling3/ling.h`); what Ling shares with
//! GLM-5.3-Flash (`kernels/llm/glm5next/glm.h`); the products on GGUF blocks and half matrices of nemotronh (`kernels/llm/nemotronh/nh.h`)
//! and deepseek41's exact float product (`ds41.h`: the router's and the indexer's BF16 matrices).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;
type F = *const f32;
type FM = *mut f32;
type I = *const i32;
type IM = *mut i32;

macro_rules! api {
    ($($f:ident = $name:literal ( $($a:ty),* );)*) => {
        pub struct Api { $(pub $f: unsafe extern "C" fn(G, $($a),*) -> c_int,)* pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize, pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int }
        impl Api {
            fn bind() -> std::result::Result<Api, String> {
                let lib = nextcuda_core::api().map_err(|e| e.0)?;
                let sym = |name: &str| {
                    let p = lib.symbol(name);
                    if p.is_null() { Err(format!("{name} is not in the kernel library (the llm library, rebuilt: kernels/build.sh)")) } else { Ok(p) }
                };
                // SAFETY: each symbol is declared in ling.h, glm.h, nh.h or ds41.h with its field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    Ok(Api { $($f: std::mem::transmute::<*mut c_void, _>(sym($name)?),)* q8_1_bytes: std::mem::transmute::<*mut c_void, _>(sym("ns_nh_q8_1_bytes")?),
                             mmvq_supported: std::mem::transmute::<*mut c_void, _>(sym("ns_nh_mmvq_supported")?) })
                }
            }
        }
    };
}

api! {
    cache_put = "ns_llm_ling3_cache_put"(F, F, M, i64, i64, f32, f32, c_int);
    query = "ns_llm_ling3_query"(F, F, FM, i64, i64, i64, f32, c_int);
    rope = "ns_llm_ling3_rope"(FM, i64, i64, i64, i64, i64, f32, c_int);
    blocks = "ns_llm_ling3_blocks"(FM, F, F, F, F, F, FM, i64, i64, i64, i64, f32, f32);
    attend = "ns_llm_ling3_attend"(F, P, FM, i64, i64, i64, f32, I, I, i64);
    head_gate = "ns_llm_ling3_head_gate"(FM, F, i64, i64, i64);
    swiglu = "ns_llm_ling3_swiglu"(F, F, FM, i64, f32);
    q8_act = "ns_llm_ling3_q8_act"(F, i64, i64, i64, f32, M, FM);
    q8_mv = "ns_llm_ling3_q8_mv"(c_int, P, I, i64, i64, I, P, F, i64, FM, i64, i64);
    q8_middle = "ns_llm_ling3_q8_middle"(F, F, FM, i64, f32);
    combine = "ns_llm_ling3_combine"(F, I, F, FM, i64, i64, i64, c_int);
    acc = "ns_llm_ling3_acc"(F, I, I, I, F, *mut i64, i64, i64);
    acc_rows = "ns_llm_ling3_acc_rows"(*const i64, I, *mut i64, i64, i64);
    acc_out = "ns_llm_ling3_acc_out"(*const i64, FM, i64);
    conv = "ns_llm_glm5next_conv"(F, i64, F, F, FM, FM, i64, i64, c_int);
    l2_norm = "ns_llm_glm5next_l2_norm"(FM, i64, i64, f32);
    kda_gate = "ns_llm_glm5next_kda_gate"(FM, F, F, FM, i64, i64, i64, f32);
    kda_scan = "ns_llm_glm5next_kda_scan"(F, F, F, F, F, F, FM, FM, i64, i64);
    kda_out = "ns_llm_glm5next_kda_out"(F, F, F, FM, i64, i64, i64, f32);
    idx_score = "ns_llm_glm5next_idx_score"(F, F, F, FM, i64, i64, i64, i64, i64, i64);
    topk = "ns_llm_glm5next_topk"(F, IM, i64, i64, i64, i64);
    heads = "ns_llm_glm5next_heads"(P, P, FM, i64, i64, i64, i64);
    requant = "ns_llm_glm5next_requant"(c_int, P, F, i64, i64, c_int, M);
    mv = "ns_llm_glm5next_mv"(c_int, P, P, FM, i64, i64, i64, c_int);
    mv_ptrs = "ns_llm_glm5next_mv_ptrs"(c_int, P, I, P, FM, i64, i64, i64);
    fmv = "ns_llm_deepseek41_mv"(c_int, P, F, i64, FM, i64, i64, i64, i64);
    rms_norm = "ns_nh_rms_norm"(F, F, FM, i64, i64, f32);
    add = "ns_nh_add"(FM, F, i64);
    argmax = "ns_nh_argmax"(F, IM, i64, i64);
    to_half = "ns_nh_to_half"(F, M, i64);
    gemm_f16 = "ns_nh_gemm_f16"(P, P, FM, i64, i64, i64);
    dequant_f16 = "ns_nh_dequant_f16"(c_int, P, i64, M);
    dequant_f32 = "ns_nh_dequant_f32"(c_int, P, i64, FM);
    quantize = "ns_nh_quantize"(F, i64, i64, M);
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

/// The silo's kernels (kernels/llm/ling3/silo/silo.h, dist/silo/libnextcuda-ling3.so), when it is there
pub struct Silo {
    pub path: std::path::PathBuf,
    pub attend_supported: unsafe extern "C" fn(i64, i64) -> c_int,
    pub attend: unsafe extern "C" fn(G, F, P, FM, i64, i64, i64, f32, I, I, i64) -> c_int,
    pub q8_mm_supported: unsafe extern "C" fn(c_int, i64, i64) -> c_int,
    pub q8_mm: unsafe extern "C" fn(G, c_int, P, I, i64, I, P, F, i64, FM, i64, i64) -> c_int,
}

/// silo.h's NS_LINGS_Q8_TILE: uses of an expert `q8_mm` takes a tile
pub const Q8_TILE: i32 = 32;

/// The silo's library (named after the engine's directory)
pub const SILO: &str = "ling3";

/// GPU `gpu`'s silo (None: NS_SILO=0, or not built - this engine's own kernels for everything)
pub fn silo_on(gpu: usize) -> nextcuda_core::Result<Option<&'static Silo>> {
    static BOUND: std::sync::Mutex<Vec<(usize, &'static Silo)>> = std::sync::Mutex::new(Vec::new());
    let Some(lib) = nextcuda_core::silo_for(SILO, gpu)? else { return Ok(None) };
    let key = lib as *const _ as usize;
    let mut m = BOUND.lock().unwrap_or_else(|x| x.into_inner());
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
            attend_supported: std::mem::transmute::<*mut c_void, _>(sym("ns_lings_attend_supported")?),
            attend: std::mem::transmute::<*mut c_void, _>(sym("ns_lings_attend")?),
            q8_mm_supported: std::mem::transmute::<*mut c_void, _>(sym("ns_lings_q8_mm_supported")?),
            q8_mm: std::mem::transmute::<*mut c_void, _>(sym("ns_lings_q8_mm")?),
        }
    };
    let s: &'static Silo = Box::leak(Box::new(s));
    m.push((key, s));
    Ok(Some(s))
}
