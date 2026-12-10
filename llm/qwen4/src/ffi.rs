//! The kernels this engine runs, bound from the llm kernel library by name: its own (`kernels/llm/qwen4/qw4.h`: the
//! hyper-connections, the n-gram embedding's gate and convolution, the router, the NVFP4 experts through a table of
//! addresses, the DeltaNet's sigmoid gate, the QSA indexer), the qwen35 engine's (`q35.h`: the gated DeltaNet's
//! convolution, norms, gates and scan, the rotary q / k norm, the half cache and its attention, the prompt products on
//! the int8 tensor cores, SwiGLU), the nemotronh engine's (`nh.h`: token rows, the decode products of the k-quants on
//! Q8_1 rows, the expansions to half and cuBLAS's half GEMM) and the inkling2 engine's (`ink.h`: products of F32 / Q8_0 /
//! BF16 / NVFP4 matrices with float32 rows, the expansions to float32 and half, cuBLAS's float32 GEMM).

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
    // qw4.h
    pub qmv_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub qmv: unsafe extern "C" fn(G, c_int, P, F, FM, i64, i64, i64) -> c_int,
    pub qmv_ep: unsafe extern "C" fn(G, c_int, P, F, FM, i64, i64, i64, i64, f32) -> c_int,
    pub hc_upmix: unsafe extern "C" fn(G, c_int, P, F, F, FM, i64, i64, i64) -> c_int,
    pub gdn_prep: unsafe extern "C" fn(G, F, i64, FM, FM, FM, i64, i64, i64, i64, f32) -> c_int,
    pub rms_groups: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64, f32) -> c_int,
    pub act: unsafe extern "C" fn(G, FM, i64, c_int, f32) -> c_int,
    pub repeat: unsafe extern "C" fn(G, F, FM, i64, i64, i64) -> c_int,
    pub hc_mix: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64) -> c_int,
    pub hc_add: unsafe extern "C" fn(G, FM, F, F, i64, i64, i64) -> c_int,
    pub gdn_out: unsafe extern "C" fn(G, F, F, i64, F, FM, i64, i64, i64, f32, c_int) -> c_int,
    pub route: unsafe extern "C" fn(G, F, IM, FM, i64, i64, i64, c_int) -> c_int,
    pub moe_pairs: unsafe extern "C" fn(G, I, *const u64, *mut P, IM, IM, IM, IM, i64, i64, IM) -> c_int,
    pub moe_gate_up: unsafe extern "C" fn(G, *const P, I, I, I, I, i64, F, FM, i64, i64, i64, i64) -> c_int,
    pub moe_down: unsafe extern "C" fn(G, *const P, I, I, I, i64, F, FM, i64, i64, i64, i64) -> c_int,
    pub swiglu_rows_half: unsafe extern "C" fn(G, F, M, i64, i64) -> c_int,
    pub scatter_rows: unsafe extern "C" fn(G, F, I, FM, i64, i64) -> c_int,
    pub ptr_offset: unsafe extern "C" fn(G, *const u64, *mut u64, i64, i64) -> c_int,
    /// (x, e, w, sh, shg, inj, extra, has: a device i32, 0 = no extra this time, or null, T, K, G, C)
    pub moe_finish: unsafe extern "C" fn(G, FM, F, F, F, F, F, F, *const i32, i64, i64, i64, i64) -> c_int,
    /// the CPU's experts' ring: (ids, w, x, dst pinned, n, nx, posted, seq) and (done, abort, seq, has)
    pub ring_post: unsafe extern "C" fn(G, *const i32, F, F, P, i64, i64, *mut u32, u32) -> c_int,
    pub ring_wait: unsafe extern "C" fn(G, *const u32, *const u32, u32, *mut i32) -> c_int,
    pub ple_gate: unsafe extern "C" fn(G, F, F, F, FM, i64, i64, i64) -> c_int,
    pub ple_conv: unsafe extern "C" fn(G, FM, F, F, FM, FM, F, i64, i64, c_int, c_int) -> c_int,
    pub ple_state: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64) -> c_int,
    pub add_bcast: unsafe extern "C" fn(G, FM, F, i64, i64, i64) -> c_int,
    pub argmax: unsafe extern "C" fn(G, F, i64, i64, IM) -> c_int,
    pub idx_compress: unsafe extern "C" fn(G, F, FM, F, i64, i64, i64, i64, f32, i64, f32) -> c_int,
    pub idx_compress_pos: unsafe extern "C" fn(G, F, FM, F, i64, i64, i64, i64, f32, i64, f32, I) -> c_int,
    pub idx_scores: unsafe extern "C" fn(G, F, i64, F, FM, i64, i64, i64, i64, i64, i64) -> c_int,
    pub idx_select: unsafe extern "C" fn(G, F, IM, IM, i64, i64, i64, i64, i64, i64, M) -> c_int,
    pub sparse_attn: unsafe extern "C" fn(G, F, i64, P, P, I, I, i64, FM, i64, i64, i64, i64, i64) -> c_int,
    // q35.h
    pub qk_norm_rope: unsafe extern "C" fn(G, F, i64, i64, FM, i64, i64, i64, i64, F, f32, i64, f32, i64) -> c_int,
    pub qk_norm_mrope: unsafe extern "C" fn(G, F, i64, i64, FM, i64, i64, i64, i64, F, f32, i64, f32, I) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, F, i64, F, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, FM, FM) -> c_int,
    pub gate_mul: unsafe extern "C" fn(G, FM, F, i64, i64, i64, i64) -> c_int,
    pub gdn_gates: unsafe extern "C" fn(G, F, FM, F, F, FM, i64, i64, i64) -> c_int,
    pub expand: unsafe extern "C" fn(G, F, i64, FM, i64, i64, i64, i64) -> c_int,
    pub conv_silu: unsafe extern "C" fn(G, F, FM, F, FM, i64, i64, c_int, FM) -> c_int,
    pub l2_norm: unsafe extern "C" fn(G, FM, i64, i64, f32) -> c_int,
    pub kda_scan: unsafe extern "C" fn(G, F, F, F, F, F, FM, FM, i64, i64, i64, FM) -> c_int,
    pub swiglu: unsafe extern "C" fn(G, F, F, FM, i64, f32) -> c_int,
    pub mmq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub mmq_reserve: unsafe extern "C" fn(G) -> c_int,
    pub mmq_q8_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmq_quantize: unsafe extern "C" fn(G, c_int, F, i64, i64, M) -> c_int,
    pub mmq: unsafe extern "C" fn(G, c_int, P, i64, i64, P, i64, FM) -> c_int,
    // nh.h
    pub embed: unsafe extern "C" fn(G, c_int, P, i64, I, i64, i64, FM) -> c_int,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize: unsafe extern "C" fn(G, F, i64, i64, M) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, FM, i64, i64, i64) -> c_int,
    pub mmvq_ptrs: unsafe extern "C" fn(G, c_int, P, I, P, FM, i64, i64, i64) -> c_int,
    pub dequant_f32: unsafe extern "C" fn(G, c_int, P, i64, FM) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, M) -> c_int,
    pub to_half: unsafe extern "C" fn(G, F, M, i64) -> c_int,
    pub gather_half: unsafe extern "C" fn(G, F, I, M, i64, i64) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(G, P, P, FM, i64, i64, i64) -> c_int,
    // ink.h
    pub mv_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub mv: unsafe extern "C" fn(G, c_int, P, F, FM, i64, i64, i64) -> c_int,
    pub gemm: unsafe extern "C" fn(G, i64, i64, i64, F, i64, F, FM, i64, c_int) -> c_int,
    pub ink_dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, M) -> c_int,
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
                // SAFETY: the symbol is declared in qw4.h / q35.h / nh.h / ink.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            qmv_supported: sym!("ns_qw4_mv_supported"),
            qmv: sym!("ns_qw4_mv"),
            qmv_ep: sym!("ns_qw4_mv_ep"),
            hc_upmix: sym!("ns_qw4_hc_upmix"),
            gdn_prep: sym!("ns_qw4_gdn_prep"),
            rms_groups: sym!("ns_qw4_rms_groups"),
            act: sym!("ns_qw4_act"),
            repeat: sym!("ns_qw4_repeat"),
            hc_mix: sym!("ns_qw4_hc_mix"),
            hc_add: sym!("ns_qw4_hc_add"),
            gdn_out: sym!("ns_qw4_gdn_out"),
            route: sym!("ns_qw4_route"),
            moe_pairs: sym!("ns_qw4_moe_pairs"),
            moe_gate_up: sym!("ns_qw4_moe_gate_up"),
            moe_down: sym!("ns_qw4_moe_down"),
            swiglu_rows_half: sym!("ns_qw4_swiglu_rows_half"),
            scatter_rows: sym!("ns_qw4_scatter_rows"),
            ptr_offset: sym!("ns_qw4_ptr_offset"),
            moe_finish: sym!("ns_qw4_moe_finish"),
            ring_post: sym!("ns_qw4_ring_post"),
            ring_wait: sym!("ns_qw4_ring_wait"),
            ple_gate: sym!("ns_qw4_ple_gate"),
            ple_conv: sym!("ns_qw4_ple_conv"),
            ple_state: sym!("ns_qw4_ple_state"),
            add_bcast: sym!("ns_qw4_add_bcast"),
            argmax: sym!("ns_qw4_argmax"),
            idx_compress: sym!("ns_qw4_idx_compress"),
            idx_compress_pos: sym!("ns_qw4_idx_compress_pos"),
            idx_scores: sym!("ns_qw4_idx_scores"),
            idx_select: sym!("ns_qw4_idx_select"),
            sparse_attn: sym!("ns_qw4_sparse_attn"),
            qk_norm_rope: sym!("ns_q35_qk_norm_rope"),
            qk_norm_mrope: sym!("ns_q35_qk_norm_mrope"),
            kv_store: sym!("ns_q35_kv_store"),
            attn_scratch: sym!("ns_q35_attn_scratch"),
            attn: sym!("ns_q35_attn"),
            gate_mul: sym!("ns_q35_gate_mul"),
            gdn_gates: sym!("ns_q35_gdn_gates"),
            expand: sym!("ns_q35_expand"),
            conv_silu: sym!("ns_q35_conv_silu"),
            l2_norm: sym!("ns_q35_l2_norm"),
            kda_scan: sym!("ns_q35_kda_scan"),
            swiglu: sym!("ns_q35_swiglu"),
            mmq_supported: sym!("ns_q35_mmq_supported"),
            mmq_reserve: sym!("ns_q35_mmq_reserve"),
            mmq_q8_bytes: sym!("ns_q35_mmq_q8_bytes"),
            mmq_quantize: sym!("ns_q35_mmq_quantize"),
            mmq: sym!("ns_q35_mmq"),
            embed: sym!("ns_nh_embed"),
            mmvq_supported: sym!("ns_nh_mmvq_supported"),
            q8_1_bytes: sym!("ns_nh_q8_1_bytes"),
            quantize: sym!("ns_nh_quantize"),
            mmvq: sym!("ns_nh_mmvq"),
            mmvq_ptrs: sym!("ns_nh_mmvq_ptrs"),
            dequant_f32: sym!("ns_nh_dequant_f32"),
            dequant_f16: sym!("ns_nh_dequant_f16"),
            to_half: sym!("ns_nh_to_half"),
            gather_half: sym!("ns_nh_gather_half"),
            gemm_f16: sym!("ns_nh_gemm_f16"),
            mv_supported: sym!("ns_ink2_type_supported"),
            mv: sym!("ns_ink2_mv"),
            gemm: sym!("ns_ink2_gemm"),
            ink_dequant_f16: sym!("ns_ink2_dequant_f16"),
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

/// The qwen4 silo (kernels/llm/qwen4/silo/silo.h, dist/silo/libnextcuda-qwen4.so): a prompt pass's routed NVFP4 experts
/// on Blackwell's FP4 tensor cores
pub struct Silo {
    pub path: std::path::PathBuf,
    /// (gpu) 1 when this GPU runs them
    pub fp4_ok: unsafe extern "C" fn(G) -> c_int,
    /// (T, R, n, d, ff) the scratch bytes
    pub fp4_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> usize,
    /// (gpu, blobs [n], bounds [n + 1], tok [R], slot [R], n, R, x [T][d], T, d, ff, down_off, tail_off, scratch, act [R][ff], eo)
    #[allow(clippy::type_complexity)]
    pub fp4_moe: unsafe extern "C" fn(G, P, P, P, P, i64, i64, *const f32, i64, i64, i64, usize, usize, M, *mut f32, *mut f32) -> c_int,
}

pub const SILO: &str = "qwen4";

/// GPU `gpu`'s silo when it has one and the GPU runs its FP4 products (None: this engine's own kernels for everything)
pub fn silo_on(gpu: &nextcuda_core::Gpu) -> nextcuda_core::Result<Option<&'static Silo>> {
    static BOUND: std::sync::Mutex<Vec<(usize, &'static Silo)>> = std::sync::Mutex::new(Vec::new());
    let Some(lib) = nextcuda_core::silo_for(SILO, gpu.index)? else { return Ok(None) };
    let key = lib as *const _ as usize;
    let s = {
        let mut m = BOUND.lock().unwrap();
        match m.iter().find(|(k, _)| *k == key) {
            Some((_, s)) => *s,
            None => {
                let symbol = |n: &str| lib.symbol(n);
                macro_rules! sym {
                    ($name:literal) => {{
                        let p = symbol($name);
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
                let s: &'static Silo = Box::leak(Box::new(Silo { path: lib.path.clone(), fp4_ok: sym!("ns_qw4s_fp4_ok"), fp4_scratch: sym!("ns_qw4s_fp4_scratch"),
                                                                  fp4_moe: sym!("ns_qw4s_fp4_moe") }));
                m.push((key, s));
                s
            }
        }
    };
    // SAFETY: the GPU's handle.
    Ok((unsafe { (s.fp4_ok)(gpu.raw()) } == 1).then_some(s))
}
