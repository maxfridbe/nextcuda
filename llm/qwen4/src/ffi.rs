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
    pub qmv_ep_sl: unsafe extern "C" fn(G, c_int, P, F, FM, i64, i64, i64, i64, f32) -> c_int,
    pub hc_upmix: unsafe extern "C" fn(G, c_int, P, F, F, FM, i64, i64, i64) -> c_int,
    pub hc_read2: unsafe extern "C" fn(G, P, P, F, F, FM, i64, FM, i64, FM, i64, FM, i64, i64, i64, f32, f32) -> c_int,
    pub hc_read_fused: unsafe extern "C" fn(G, P, P, F, F, FM, FM, FM, M, i64, i64, i64, i64, i64, i64, f32, f32) -> c_int,
    pub hc_upmix_rows: unsafe extern "C" fn(G, c_int, P, F, i64, F, i64, FM, i64, i64, i64, i64, i64) -> c_int,
    pub gdn_prep: unsafe extern "C" fn(G, F, i64, FM, FM, FM, i64, i64, i64, i64, f32) -> c_int,
    pub rms_groups: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64, f32) -> c_int,
    pub act: unsafe extern "C" fn(G, FM, i64, c_int, f32) -> c_int,
    pub repeat: unsafe extern "C" fn(G, F, FM, i64, i64, i64) -> c_int,
    pub hc_mix: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64) -> c_int,
    pub hc_add: unsafe extern "C" fn(G, FM, F, F, i64, i64, i64) -> c_int,
    pub gdn_out: unsafe extern "C" fn(G, F, F, i64, F, FM, i64, i64, i64, f32, c_int) -> c_int,
    pub route: unsafe extern "C" fn(G, F, IM, FM, i64, i64, i64, c_int) -> c_int,
    pub moe_pairs: unsafe extern "C" fn(G, I, *const u64, *mut P, IM, IM, IM, IM, i64, i64, IM) -> c_int,
    pub moe_pairs_ud: unsafe extern "C" fn(G, I, *const u64, *mut P, IM, IM, IM, IM, i64, i64, IM, M, i64, M, i64) -> c_int,
    pub moe_gate_up: unsafe extern "C" fn(G, *const P, I, I, I, I, i64, F, FM, i64, i64, i64, i64) -> c_int,
    pub moe_down: unsafe extern "C" fn(G, *const P, I, I, I, i64, F, FM, i64, i64, i64, i64) -> c_int,
    pub swiglu_rows_half: unsafe extern "C" fn(G, F, M, i64, i64) -> c_int,
    pub scatter_rows: unsafe extern "C" fn(G, F, I, FM, i64, i64) -> c_int,
    pub ptr_offset: unsafe extern "C" fn(G, *const u64, *mut u64, i64, i64) -> c_int,
    /// (x, e, w, sh, shg, inj, extra, has: a device i32, 0 = no extra this time, or null, T, K, G, C)
    pub moe_finish: unsafe extern "C" fn(G, FM, F, F, F, F, F, F, *const i32, i64, i64, i64, i64) -> c_int,
    /// the CPU's experts' ring: (ids, w, x, dst pinned, n, nx, posted, seq) and (done, abort, seq, has)
    pub ring_post: unsafe extern "C" fn(G, *const i32, F, F, P, i64, i64, *mut u32, *const u32) -> c_int,
    pub ring_wait: unsafe extern "C" fn(G, *const u32, *const u32, *const u32, *mut i32) -> c_int,
    pub ple_gate: unsafe extern "C" fn(G, F, F, F, FM, i64, i64, i64) -> c_int,
    pub ple_conv: unsafe extern "C" fn(G, FM, F, F, FM, FM, F, i64, i64, c_int, c_int) -> c_int,
    pub ple_state: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64) -> c_int,
    pub add_bcast: unsafe extern "C" fn(G, FM, F, i64, i64, i64) -> c_int,
    pub argmax: unsafe extern "C" fn(G, F, i64, i64, IM) -> c_int,
    /// each row's draw: temperature, top-p, a uniform a position from the seed (inkling2's ns_ink2_sample's draw, its row passes over many blocks)
    pub sample: unsafe extern "C" fn(G, F, IM, i64, i64, f32, f32, u64, i64) -> c_int,
    pub argmax_p: unsafe extern "C" fn(G, F, i64, IM) -> c_int,
    pub eh_concat: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64, c_int) -> c_int,
    pub q4_0_cols: unsafe extern "C" fn(G, F, i64, *const i32, i64, *mut c_void, i64, i64) -> c_int,
    pub draft_head_q4_0: unsafe extern "C" fn(G, c_int, P, i64, *const i32, i64, *mut c_void) -> c_int,
    pub idx_compress: unsafe extern "C" fn(G, F, M, F, i64, i64, i64, i64, f32, i64, f32) -> c_int,
    pub idx_compress_pos: unsafe extern "C" fn(G, F, M, F, i64, i64, i64, i64, f32, i64, f32, i64, I) -> c_int,
    pub idx_scores: unsafe extern "C" fn(G, F, i64, P, FM, i64, i64, i64, i64, i64, i64) -> c_int,
    pub idx_select: unsafe extern "C" fn(G, F, IM, IM, i64, i64, i64, i64, i64, i64, M) -> c_int,
    pub sparse_attn: unsafe extern "C" fn(G, F, i64, P, P, I, I, i64, FM, i64, i64, i64, i64, i64) -> c_int,
    pub qsa_mask: unsafe extern "C" fn(G, I, I, i64, i64, i64, *mut u32, IM, IM) -> c_int,
    pub attn_masked: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, FM, *const u32, i64, I, I, i64) -> c_int,
    pub attn_masked_packed: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, FM, *const u32, i64, I, I, i64) -> c_int,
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
    pub gdn_scan: unsafe extern "C" fn(G, F, F, F, F, F, FM, FM, i64, i64, i64) -> c_int,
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
    pub mmvq_ptrs_swiglu: unsafe extern "C" fn(G, c_int, P, P, I, P, FM, i64, i64, i64) -> c_int,
    pub dequant_f32: unsafe extern "C" fn(G, c_int, P, i64, FM) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, M) -> c_int,
    /// a matrix [rows][cols] of any type the products take, to half / float32 (an AI+ type turned back from its rotation)
    pub dequant_f16_2d: unsafe extern "C" fn(G, c_int, P, i64, i64, M) -> c_int,
    pub dequant_f32_2d: unsafe extern "C" fn(G, c_int, P, i64, i64, FM) -> c_int,
    /// rows made Q8_1 for a product with a type (rotated first for an AI+ type)
    pub quantize_for: unsafe extern "C" fn(G, c_int, F, i64, i64, M) -> c_int,
    /// AI+ routed experts on the tensor cores: activations made int8 a 256 (bytes for C x T), then the experts
    /// (1: not a shape they take)
    pub ait_prep_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    /// a decode pass as one CUDA graph: capture, then launch (the instantiated graph kept and updated), or abort
    pub capture_begin: unsafe extern "C" fn(G) -> c_int,
    /// the decode kernels' scratch, made at load
    pub decode_scratch: unsafe extern "C" fn(G) -> c_int,
    pub capture_launch_keep: unsafe extern "C" fn(G, *mut *mut c_void) -> c_int,
    pub capture_launch_keep_drop: unsafe extern "C" fn(G, *mut *mut c_void, *mut c_void) -> c_int,
    pub capture_drop: unsafe extern "C" fn(G, *mut c_void) -> c_int,
    pub aux_begin: unsafe extern "C" fn(G) -> c_int,
    pub aux_end: unsafe extern "C" fn(G) -> c_int,
    pub aux_wait: unsafe extern "C" fn(G) -> c_int,
    pub gdn_unpack: unsafe extern "C" fn(G, F, i64, F, i64, FM, FM, FM, F, F, i64, i64, i64, i64) -> c_int,
    pub capture_abort: unsafe extern "C" fn(G) -> c_int,
    pub graph_launch: unsafe extern "C" fn(G, *mut c_void) -> c_int,
    pub capture_status: unsafe extern "C" fn(G) -> c_int,
    // the device-position variants (a graph replayed as it is): the position read from *p0d
    pub set_i64: unsafe extern "C" fn(G, *mut i64, i64) -> c_int,
    pub copy_bytes: unsafe extern "C" fn(G, *mut c_void, *const c_void, i64) -> c_int,
    pub copy_at: unsafe extern "C" fn(G, FM, F, i64, i64, *const i64) -> c_int,
    pub copy_ring: unsafe extern "C" fn(G, FM, F, i64, i64, i64, i64, *const i64) -> c_int,
    pub idx_compress_ring: unsafe extern "C" fn(G, F, M, F, i64, i64, i64, i64, i64, f32, i64, f32, i64, *const i64) -> c_int,
    pub sj_rot: unsafe extern "C" fn(G, FM, i64, i64, i64) -> c_int,
    pub sparse_attn_sj: unsafe extern "C" fn(G, F, i64, I, I, i64, FM, i64, i64, i64, P, P, P, P, P, I, i64, P, M, IM, IM, IM, IM, i64) -> c_int,
    pub attn_masked_sj: unsafe extern "C" fn(G, F, i64, i64, i64, i64, i64, FM, *const u32, i64, I, I, i64, P, P, P, P, P, I, i64) -> c_int,
    pub sj_tiles: unsafe extern "C" fn(G, I, I, i64, i64, i64, IM, IM, IM) -> c_int,
    pub sparse_rows: unsafe extern "C" fn(G, F, i64, P, P, I, I, i64, FM, i64, i64, i64, i64, i64) -> c_int,
    pub sj_union: unsafe extern "C" fn(G, I, I, i64, i64, i64, *mut u32, IM, IM, IM) -> c_int,
    pub sj_gather_union: unsafe extern "C" fn(G, P, P, P, i64, P, P, I, i64, *const u32, I, i64, i64, i64, M, M) -> c_int,
    pub sj_gather_tiles: unsafe extern "C" fn(G, P, P, P, i64, P, P, I, i64, I, I, i64, i64, M, M) -> c_int,
    pub attn_masked_map: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, FM, *const u32, i64, I, I, i64, I) -> c_int,
    pub sj_seal: unsafe extern "C" fn(G, P, P, i64, M, i64, IM, i64, i64, *const i64, i64, i64, M, IM) -> c_int,
    pub sj_store: unsafe extern "C" fn(G, F, i64, F, i64, i64, i64, i64, i64, i64, *const i64, M, M, M, M) -> c_int,
    pub sj_gather: unsafe extern "C" fn(G, P, P, P, i64, P, P, I, i64, I, I, i64, i64, *mut u32, i64, i64, M, M) -> c_int,
    pub idx_compress_dp: unsafe extern "C" fn(G, F, M, F, i64, i64, i64, f32, i64, f32, *const i64) -> c_int,
    pub idx_scores_dp: unsafe extern "C" fn(G, F, i64, P, FM, i64, i64, i64, i64, i64, *const i64) -> c_int,
    pub idx_select_dp: unsafe extern "C" fn(G, F, IM, IM, i64, i64, i64, i64, i64, *const i64) -> c_int,
    pub qk_norm_rope_dp: unsafe extern "C" fn(G, F, i64, i64, FM, i64, i64, i64, i64, F, f32, i64, f32, i64, *const i64) -> c_int,
    pub kv_store_dp: unsafe extern "C" fn(G, F, i64, F, i64, i64, i64, i64, i64, *const i64, M, M) -> c_int,
    pub attn_dp: unsafe extern "C" fn(G, F, i64, P, P, i64, i64, i64, i64, i64, i64, *const i64, FM, FM) -> c_int,
    pub ait_prep: unsafe extern "C" fn(G, F, i64, i64, M) -> c_int,
    pub ait_moe: unsafe extern "C" fn(G, c_int, c_int, P, i64, *const i32, P, i64, FM, i64, i64, i64) -> c_int,
    pub ait_moe_tiles: unsafe extern "C" fn(G, I, i64, i64, IM, IM, IM, i64) -> c_int,
    pub ait_moe_gemm: unsafe extern "C" fn(G, c_int, c_int, P, i64, I, I, I, i64, i64, P, i64, FM, i64, i64) -> c_int,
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
            qmv_ep_sl: sym!("ns_qw4_mv_ep_sl"),
            hc_upmix: sym!("ns_qw4_hc_upmix"),
            hc_read2: sym!("ns_qw4_hc_read2"),
            hc_read_fused: sym!("ns_qw4_hc_read_fused"),
            hc_upmix_rows: sym!("ns_qw4_hc_upmix_rows"),
            gdn_prep: sym!("ns_qw4_gdn_prep"),
            rms_groups: sym!("ns_qw4_rms_groups"),
            act: sym!("ns_qw4_act"),
            repeat: sym!("ns_qw4_repeat"),
            hc_mix: sym!("ns_qw4_hc_mix"),
            hc_add: sym!("ns_qw4_hc_add"),
            gdn_out: sym!("ns_qw4_gdn_out"),
            route: sym!("ns_qw4_route"),
            moe_pairs: sym!("ns_qw4_moe_pairs"),
            moe_pairs_ud: sym!("ns_qw4_moe_pairs_ud"),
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
            sample: sym!("ns_qw4_sample"),
            argmax_p: sym!("ns_qw4_argmax_p"),
            eh_concat: sym!("ns_qw4_eh_concat"),
            q4_0_cols: sym!("ns_qw4_q4_0_cols"),
            draft_head_q4_0: sym!("ns_qw4_draft_head_q4_0"),
            idx_compress: sym!("ns_qw4_idx_compress"),
            idx_compress_pos: sym!("ns_qw4_idx_compress_pos"),
            idx_scores: sym!("ns_qw4_idx_scores"),
            idx_select: sym!("ns_qw4_idx_select"),
            sparse_attn: sym!("ns_qw4_sparse_attn"),
            qsa_mask: sym!("ns_qw4_qsa_mask"),
            attn_masked_packed: sym!("ns_q35_attn_masked_packed"),
            attn_masked: sym!("ns_q35_attn_masked"),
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
            gdn_scan: sym!("ns_qw4_gdn_scan"),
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
            mmvq_ptrs_swiglu: sym!("ns_nh_mmvq_ptrs_swiglu"),
            dequant_f32: sym!("ns_nh_dequant_f32"),
            dequant_f16: sym!("ns_nh_dequant_f16"),
            dequant_f16_2d: sym!("ns_nh_dequant_f16_2d"),
            dequant_f32_2d: sym!("ns_nh_dequant_f32_2d"),
            quantize_for: sym!("ns_nh_quantize_for"),
            ait_prep_bytes: sym!("ns_nh_ait_prep_bytes"),
            capture_begin: sym!("ns_capture_begin"),
            decode_scratch: sym!("ns_qw4_decode_scratch"),
            capture_launch_keep: sym!("ns_capture_launch_keep"),
            capture_launch_keep_drop: sym!("ns_capture_launch_keep_drop"),
            capture_drop: sym!("ns_capture_drop"),
            aux_begin: sym!("ns_aux_begin"),
            aux_end: sym!("ns_aux_end"),
            aux_wait: sym!("ns_aux_wait"),
            gdn_unpack: sym!("ns_qw4_gdn_unpack"),
            capture_abort: sym!("ns_capture_abort"),
            graph_launch: sym!("ns_graph_launch"),
            capture_status: sym!("ns_capture_status"),
            set_i64: sym!("ns_qw4_set_i64"),
            copy_bytes: sym!("ns_qw4_copy_bytes"),
            copy_at: sym!("ns_qw4_copy_at"),
            copy_ring: sym!("ns_qw4_copy_ring"),
            idx_compress_ring: sym!("ns_qw4_idx_compress_ring"),
            sj_rot: sym!("ns_qw4_sj_rot"),
            sparse_attn_sj: sym!("ns_qw4_sparse_attn_sj"),
            attn_masked_sj: sym!("ns_q35_attn_masked_sj"),
            sj_tiles: sym!("ns_qw4_sj_tiles"),
            sparse_rows: sym!("ns_qw4_sparse_rows"),
            sj_union: sym!("ns_qw4_sj_union"),
            sj_gather_union: sym!("ns_qw4_sj_gather_union"),
            sj_gather_tiles: sym!("ns_qw4_sj_gather_tiles"),
            attn_masked_map: sym!("ns_q35_attn_masked_map"),
            sj_seal: sym!("ns_qw4_sj_seal"),
            sj_store: sym!("ns_qw4_sj_store"),
            sj_gather: sym!("ns_qw4_sj_gather"),
            idx_compress_dp: sym!("ns_qw4_idx_compress_dp"),
            idx_scores_dp: sym!("ns_qw4_idx_scores_dp"),
            idx_select_dp: sym!("ns_qw4_idx_select_dp"),
            qk_norm_rope_dp: sym!("ns_q35_qk_norm_rope_dp"),
            kv_store_dp: sym!("ns_q35_kv_store_dp"),
            attn_dp: sym!("ns_q35_attn_dp"),
            ait_prep: sym!("ns_nh_ait_prep"),
            ait_moe: sym!("ns_nh_ait_moe"),
            ait_moe_tiles: sym!("ns_nh_ait_moe_tiles"),
            ait_moe_gemm: sym!("ns_nh_ait_moe_gemm"),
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
    /// fp4_moe with the blobs' host addresses too (after them): Basalt's TMA products where they fit
    #[allow(clippy::type_complexity)]
    pub fp4_moe_host: unsafe extern "C" fn(G, P, P, P, P, P, i64, i64, *const f32, i64, i64, i64, usize, usize, M, *mut f32, *mut f32, *const f32) -> c_int,
    /// a prompt's dense products on the int8 tensor cores (i8gemm.cu): rows to two int8 terms, a half matrix to int8 rows,
    /// the product
    pub i8_norm_rows: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, *const f32, i64, i64, i64, f32, *mut f32, M, M, *mut f32) -> c_int,
    pub i8_rows: unsafe extern "C" fn(G, *const c_void, c_int, i64, i64, M, M, *mut f32) -> c_int,
    pub i8_weights: unsafe extern "C" fn(G, *const c_void, i64, i64, M, *mut f32) -> c_int,
    pub i8_gemm: unsafe extern "C" fn(G, *const c_void, *const c_void, *const f32, *const c_void, *const f32, *mut f32, i64, i64, i64, i64) -> c_int,
    pub i8_weights_hc: unsafe extern "C" fn(G, *const c_void, i64, i64, i64, M, *mut f32) -> c_int,
    pub i8_gemm_mix: unsafe extern "C" fn(G, *const c_void, *const c_void, *const f32, *const c_void, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int,
    /// the experts and their end into the streams (ns_qw4s_fp4_moe_fin)
    pub fp4_moe_fin: unsafe extern "C" fn(G, P, P, P, P, P, i64, i64, *const f32, i64, i64, i64, usize, usize, M, *mut f32, *mut f32, *const f32, i64,
                                          *mut f32, *const f32, *const f32, *const f32, i64) -> c_int,
    /// whether this silo's GPU runs the FP4 products (fp4_ok)
    pub fp4: bool,
    /// (T, H) the decode experts' scratch bytes
    pub dec_scratch: unsafe extern "C" fn(i64, i64) -> usize,
    /// (gpu, ptrs, beg, cnt, tok, slot, n_entries, x [T][H], T, act, y, H, F, up_off, down_off, scale_off, scratch): the decode
    /// pass's routed experts on the integer units (decmoe.cu)
    #[allow(clippy::type_complexity)]
    pub dec_moe: unsafe extern "C" fn(G, P, P, P, P, P, i64, *const f32, i64, *mut f32, *mut f32, i64, i64, i64, i64, i64, M) -> c_int,
    /// (T, HV) the chunked DeltaNet's work bytes
    pub gdn_work: unsafe extern "C" fn(i64, i64) -> usize,
    /// (gpu, state, conv, qkv [T][ch], conv_w, alpha [T][HV], beta [T][HV], dt, a, eps, work, y [T][HV][d], T, HK, HV, d, taps):
    /// a prompt pass's gated DeltaNet in 16-token chunks on the tensor cores (gdnchunk.cu)
    #[allow(clippy::type_complexity)]
    pub gdn_prompt: unsafe extern "C" fn(G, *mut f32, *mut f32, *const f32, *const f32, *const f32, *const f32, *const f32, *const f32, f32, M,
                                         *mut f32, i64, i64, i64, i64, i64) -> c_int,
}

pub const SILO: &str = "qwen4";

/// GPU `gpu`'s silo when it has one (None: this engine's own kernels for everything); its `fp4` whether the GPU runs the FP4
/// products (Blackwell), its decode experts on any
pub fn silo_on(gpu: &nextcuda_core::Gpu) -> nextcuda_core::Result<Option<&'static Silo>> {
    static BOUND: std::sync::Mutex<Vec<(usize, &'static Silo)>> = std::sync::Mutex::new(Vec::new());
    let Some(lib) = nextcuda_core::silo_for(SILO, gpu.index)? else { return Ok(None) };
    let key = lib as *const _ as usize;
    // (a silo a GPU: whether it runs the FP4 products is the GPU's)
    let key = key ^ (gpu.index << 48);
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
                let fp4_ok: unsafe extern "C" fn(G) -> c_int = sym!("ns_qw4s_fp4_ok");
                // SAFETY: the GPU's handle.
                let fp4 = unsafe { fp4_ok(gpu.raw()) } == 1;
                let s: &'static Silo = Box::leak(Box::new(Silo { path: lib.path.clone(), fp4_ok, fp4_scratch: sym!("ns_qw4s_fp4_scratch"),
                                                                  fp4_moe: sym!("ns_qw4s_fp4_moe"), fp4_moe_host: sym!("ns_qw4s_fp4_moe_host"), fp4_moe_fin: sym!("ns_qw4s_fp4_moe_fin"), fp4, dec_scratch: sym!("ns_qw4s_dec_scratch"),
                                                                  dec_moe: sym!("ns_qw4s_dec_moe"), gdn_work: sym!("ns_qw4s_gdn_work"),
                                                                  gdn_prompt: sym!("ns_qw4s_gdn_prompt"), i8_rows: sym!("ns_qw4s_i8_rows"), i8_norm_rows: sym!("ns_qw4s_i8_norm_rows"),
                                                                  i8_weights: sym!("ns_qw4s_i8_weights"), i8_gemm: sym!("ns_qw4s_i8_gemm"),
                                                                  i8_weights_hc: sym!("ns_qw4s_i8_weights_hc"), i8_gemm_mix: sym!("ns_qw4s_i8_gemm_mix") }));
                m.push((key, s));
                s
            }
        }
    };
    Ok(Some(s))
}
