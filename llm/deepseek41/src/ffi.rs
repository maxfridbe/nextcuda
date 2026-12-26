//! The kernels this engine launches, bound by name from the llm kernel library: its own (`kernels/llm/deepseek41/ds41.h`).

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
        // (the forward pass, phase 2, launches the ones `nextcuda kernels` does not)
        #[allow(dead_code)]
        pub struct Api {
            $(pub $f: unsafe extern "C" fn(G, $($a),*) -> c_int,)*
            pub supported: unsafe extern "C" fn(c_int, i64) -> c_int,
            pub row_bytes: unsafe extern "C" fn(c_int, i64) -> usize,
            pub hc_part: unsafe extern "C" fn() -> i64,
        }
        impl Api {
            fn bind() -> std::result::Result<Api, String> {
                let lib = nextcuda_core::api().map_err(|e| e.0)?;
                let sym = |name: &str| {
                    let p = lib.symbol(name);
                    if p.is_null() { Err(format!("{name} is not in the kernel library (the llm library, rebuilt: kernels/build.sh)")) } else { Ok(p) }
                };
                // SAFETY: each symbol is declared in ds41.h with its field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    Ok(Api {
                        $($f: std::mem::transmute::<*mut c_void, _>(sym($name)?),)*
                        supported: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_std_supported")?),
                        row_bytes: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_row_bytes")?),
                        hc_part: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_hc_part")?),
                    })
                }
            }
        }
    };
}

api! {
    mv = "ns_llm_deepseek41_mv"(c_int, P, F, i64, FM, i64, i64, i64, i64);
    mv_ptrs = "ns_llm_deepseek41_mv_ptrs"(c_int, P, I, F, FM, i64, i64, i64);
    dequant = "ns_llm_deepseek41_dequant"(c_int, P, i64, i64, M, c_int);
    rms_norm = "ns_llm_deepseek41_rms_norm"(F, i64, F, FM, i64, i64, i64, f32);
    add = "ns_llm_deepseek41_add"(FM, F, i64);
    combine = "ns_llm_deepseek41_combine"(F, F, FM, i64, i64, i64);
    combine_at = "ns_llm_deepseek41_combine_at"(F, I, F, FM, i64, i64, i64);
    q8_act = "ns_llm_deepseek41_q8_act"(F, i64, i64, i64, f32, M, FM);
    q8_mv = "ns_llm_deepseek41_q8_mv"(c_int, P, I, i64, i64, I, P, F, i64, FM, i64, i64);
    q8_middle = "ns_llm_deepseek41_q8_middle"(F, F, FM, i64, f32);
    swiglu = "ns_llm_deepseek41_swiglu"(F, F, FM, i64, f32);
    scale = "ns_llm_deepseek41_scale"(FM, i64, f32);
    hc_mix = "ns_llm_deepseek41_hc_mix"(F, F, F, F, FM, FM, FM, FM, i64, i64, f32, f32, c_int);
    hc_pre = "ns_llm_deepseek41_hc_pre"(F, F, FM, i64, i64);
    hc_post = "ns_llm_deepseek41_hc_post"(F, F, F, F, FM, i64, i64);
    hc_mean = "ns_llm_deepseek41_hc_mean"(F, FM, i64, i64);
    rope = "ns_llm_deepseek41_rope"(FM, i64, i64, i64, i64, i64, i64, i64, i64, f32, f32, f32, f32, f32, f32, c_int);
    window_put = "ns_llm_deepseek41_window_put"(F, FM, i64, i64, i64, i64);
    comp_pool = "ns_llm_deepseek41_comp_pool"(F, F, FM, i64, i64, i64);
    idx_score = "ns_llm_deepseek41_idx_score"(F, F, F, i64, i64, FM, i64, i64, i64, i64, i64, i64, i64, I, i64, i64);
    block_max = "ns_llm_deepseek41_block_max"(F, FM, i64, i64, i64, i64, i64, i64, i64);
    topk = "ns_llm_deepseek41_topk"(F, IM, i64, i64, i64, i64);
    attend = "ns_llm_deepseek41_attend"(F, F, i64, F, i64, I, i64, F, FM, i64, i64, i64, i64, i64, i64, f32);
    engram = "ns_llm_deepseek41_engram"(FM, F, F, i64, i64, f32);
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

/// The silo's kernels (kernels/llm/deepseek41/silo/silo.h, dist/silo/libnextcuda-deepseek41.so), when it is there
pub struct Silo {
    pub path: std::path::PathBuf,
    pub mm_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub mm: unsafe extern "C" fn(G, c_int, P, i64, F, i64, FM, i64, i64, i64, i64) -> c_int,
    pub mv1_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub mv1: unsafe extern "C" fn(G, c_int, P, i64, F, FM, i64, i64) -> c_int,
    pub mv1_many: unsafe extern "C" fn(G, c_int, c_int, *const P, *const i64, *const F, *const FM, *const i64, i64) -> c_int,
    /// ns_ds41s_idx_score(_supported) (an older silo without them: None)
    #[allow(clippy::type_complexity)]
    pub idx_score: Option<(unsafe extern "C" fn(i64, i64, i64, i64) -> c_int, unsafe extern "C" fn(G, F, F, F, i64, i64, FM, i64, i64, i64, i64, i64, i64, i64, I, i64, i64) -> c_int)>,
    /// ns_ds41s_qkv_norm and ns_ds41s_qkv_rope (an older silo without them: None)
    #[allow(clippy::type_complexity)]
    pub qkv: Option<(unsafe extern "C" fn(G, FM, F, i64, FM, F, i64, i64, f32) -> c_int,
                     unsafe extern "C" fn(G, FM, i64, FM, FM, i64, i64, i64, i64, i64, f32, f32, f32, f32, f32, f32) -> c_int)>,
    /// ns_ds41s_attend_cfg, for NS_DS41_MV_BENCH (an older silo without it: None)
    #[allow(clippy::type_complexity)]
    pub attend_cfg: Option<unsafe extern "C" fn(G, c_int, F, F, i64, F, i64, I, i64, F, FM, i64, i64, i64, i64, i64, i64, f32) -> c_int>,
    /// ns_ds41s_attend_rope (an older silo without it: None)
    #[allow(clippy::type_complexity)]
    pub attend_rope: Option<unsafe extern "C" fn(G, c_int, F, F, i64, F, i64, I, i64, F, FM, i64, i64, i64, i64, i64, i64, f32, i64, f32, f32, f32, f32, f32, f32) -> c_int>,
    /// ns_ds41s_mvn_many: a draft's check's products, 2 to 8 columns (an older silo without it: None)
    #[allow(clippy::type_complexity)]
    pub mvn_many: Option<unsafe extern "C" fn(G, c_int, c_int, *const P, *const i64, *const F, *const i64, *const FM, *const i64, *const i64, i64, i64) -> c_int>,
    /// ns_ds41s_mv1_cfg, for NS_DS41_MV_BENCH (an older silo without it: None)
    pub mv1_cfg: Option<unsafe extern "C" fn(G, c_int, c_int, c_int, *const P, *const i64, *const F, *const FM, *const i64, i64) -> c_int>,
    /// ns_ds41s_read_wait (an older silo without it: None)
    pub read_wait: Option<unsafe extern "C" fn(G, *mut c_void, *const c_void, usize, c_int) -> c_int>,
    /// ns_ds41s_read_hybrid (an older silo without it: None)
    pub read_hybrid: Option<unsafe extern "C" fn(G, *mut c_void, *const c_void, usize, i64) -> c_int>,
    pub attend_supported: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub attend: unsafe extern "C" fn(G, F, F, i64, F, i64, I, i64, F, FM, i64, i64, i64, i64, i64, i64, f32) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo's library (named after the engine's directory)
pub const SILO: &str = "deepseek41";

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
            mm_supported: std::mem::transmute::<*mut c_void, _>(sym("ns_ds41s_mm_supported")?),
            mm: std::mem::transmute::<*mut c_void, _>(sym("ns_ds41s_mm")?),
            mv1_supported: std::mem::transmute::<*mut c_void, _>(sym("ns_ds41s_mv1_supported")?),
            mv1: std::mem::transmute::<*mut c_void, _>(sym("ns_ds41s_mv1")?),
            mv1_many: std::mem::transmute::<*mut c_void, _>(sym("ns_ds41s_mv1_many")?),
            mv1_cfg: sym("ns_ds41s_mv1_cfg").ok().map(|p| std::mem::transmute::<*mut c_void, _>(p)),
            mvn_many: sym("ns_ds41s_mvn_many").ok().map(|p| std::mem::transmute::<*mut c_void, _>(p)),
            idx_score: match (sym("ns_ds41s_idx_score_supported"), sym("ns_ds41s_idx_score")) {
                (Ok(a), Ok(b)) => Some((std::mem::transmute::<*mut c_void, _>(a), std::mem::transmute::<*mut c_void, _>(b))),
                _ => None,
            },
            qkv: match (sym("ns_ds41s_qkv_norm"), sym("ns_ds41s_qkv_rope")) {
                (Ok(a), Ok(b)) => Some((std::mem::transmute::<*mut c_void, _>(a), std::mem::transmute::<*mut c_void, _>(b))),
                _ => None,
            },
            attend_cfg: sym("ns_ds41s_attend_cfg").ok().map(|p| std::mem::transmute::<*mut c_void, _>(p)),
            attend_rope: sym("ns_ds41s_attend_rope").ok().map(|p| std::mem::transmute::<*mut c_void, _>(p)),
            read_wait: sym("ns_ds41s_read_wait").ok().map(|p| std::mem::transmute::<*mut c_void, _>(p)),
            read_hybrid: sym("ns_ds41s_read_hybrid").ok().map(|p| std::mem::transmute::<*mut c_void, _>(p)),
            attend_supported: std::mem::transmute::<*mut c_void, _>(sym("ns_ds41s_attend_supported")?),
            attend: std::mem::transmute::<*mut c_void, _>(sym("ns_ds41s_attend")?),
        }
    };
    let s: &'static Silo = Box::leak(Box::new(s));
    m.push((key, s));
    Ok(Some(s))
}

/// The vision tower's kernels (kernels/llm/deepseek41/vision.cu), bound when a picture first comes: an engine without
/// pictures never needs them
#[allow(clippy::type_complexity)]
pub struct Vis {
    pub gemm: unsafe extern "C" fn(G, i64, i64, i64, i64, F, i64, i64, F, i64, i64, c_int, FM, i64, i64, f32, f32, M, i64) -> c_int,
    pub bf16: unsafe extern "C" fn(G, P, FM, i64) -> c_int,
    pub bias: unsafe extern "C" fn(G, FM, F, i64, i64, c_int) -> c_int,
    pub rope: unsafe extern "C" fn(G, FM, FM, i64, i64, i64, f32) -> c_int,
    pub softmax: unsafe extern "C" fn(G, FM, i64, i64, f32) -> c_int,
    pub silu_mul: unsafe extern "C" fn(G, FM, F, i64) -> c_int,
}

pub fn vis() -> nextcuda_core::Result<&'static Vis> {
    static V: OnceLock<std::result::Result<Vis, String>> = OnceLock::new();
    V.get_or_init(|| {
        let lib = nextcuda_core::api().map_err(|e| e.0)?;
        let sym = |name: &str| {
            let p = lib.symbol(name);
            if p.is_null() { Err(format!("{name} is not in the kernel library (the llm library, rebuilt: kernels/build.sh)")) } else { Ok(p) }
        };
        // SAFETY: each symbol is declared in ds41.h with its field's signature.
        #[allow(clippy::missing_transmute_annotations)]
        unsafe {
            Ok(Vis {
                gemm: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_v_gemm")?),
                bf16: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_v_bf16")?),
                bias: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_v_bias")?),
                rope: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_v_rope")?),
                softmax: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_v_softmax")?),
                silu_mul: std::mem::transmute::<*mut c_void, _>(sym("ns_llm_deepseek41_v_silu_mul")?),
            })
        }
    }).as_ref().map_err(|x| nextcuda_core::Error(x.clone()))
}
