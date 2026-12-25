/* mg.h: the museglimmer engine's own kernels (Meta's Muse Glimmer 30B: gated attention over sliding windows and full
 * layers, q / k RMS norms, post norms, a soft-capped head; llama.cpp's src/models/muse-glimmer.cpp) and their C ABI,
 * bound by its crate by name (llm/museglimmer/src/ffi.rs). What the shared kernels do not have: the per-head norms with
 * the rotation on adjacent pairs, the attention gate, the post norm into the residual, the plain norm of the token rows,
 * the soft cap, and the attention over a ring (windowed layers) or the whole context (full ones) whose rows may see the
 * pass's own keys through a mask (a tree of drafts: rows at depths, not in order). The products, RMS norm, SwiGLU,
 * the token rows and the half cache's store are the nemotronh / qwen35 / ergo engines'. Float32, row-major, queued on
 * the GPU's stream; 0, or -1 with the reason in ns_last_error. */
#ifndef NS_LLM_MUSEGLIMMER_H
#define NS_LLM_MUSEGLIMMER_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* In place, for each row t and head h of x [T][H x 128] (xs floats apart): x = rms_norm(x) * w (w [128], eps), then,
 * when rope, the adjacent pairs (2i, 2i+1) turned by the angle p_t * theta^(-2i / 128), p_t = pos ? pos[t] : p0 + t
 * (pos on the device) */
int ns_mg_qk_norm_rope(ns_gpu* g, float* x, int64_t xs, int64_t T, int64_t H, const float* w, float eps, int rope, float theta, int64_t p0,
                       const int32_t* pos);
/* the query and key heads' norms and turns (as ns_mg_qk_norm_rope on each) and the keys and values into the half cache
   (as ns_llm_ergo_kv_store) in one launch */
int ns_mg_qkv_prep(ns_gpu* g, float* q, int64_t qs, int64_t Hq, const float* wq, float* k, int64_t ks, const float* v, int64_t vs, int64_t Hkv,
                   const float* wk, int64_t T, float eps, int rope, float theta, int64_t p0, const int32_t* pos, int64_t cap, void* kc, void* vc);
/* a [n] *= sigmoid(gate [n]) */
int ns_mg_gate(ns_gpu* g, float* a, const float* gate, int64_t n);
/* the SwiGLU (op 0: a gate, b up, limit as ns_q35_swiglu's) or the attention gate (op 1: a times the sigmoid of b, also
   into out when not null) of x [T][K], quantized as ns_q35_mmq_quantize does for a 256-value block type (layout 2) */
int ns_mg_quant_fused(ns_gpu* g, int op, const float* a, const float* b, float* out, int64_t T, int64_t K, float limit, void* xq);
/* x [T][C] += rms_norm(y [T][C], eps) * w (a post norm into the residual) */
int ns_mg_post_add(ns_gpu* g, float* x, const float* y, const float* w, int64_t T, int64_t C, float eps);
/* ns_mg_post_add then ns_nh_rms_norm in one launch, the same bits: x [T][C] += rms_norm(y, ep) * wp; h [T][C] =
 * rms_norm(x, en) * wn (C <= 8192) */
int ns_mg_post_rms(ns_gpu* g, float* x, const float* y, const float* wp, const float* wn, float* h, int64_t T, int64_t C, float ep, float en);
/* ns_mg_post_rms, and h quantized for the tile products (layout 2, ns_q35_mmq_quantize's bytes, rows padded as it pads
 * them) into xq in the same launch. C a multiple of 256 */
int ns_mg_post_rms_q(ns_gpu* g, float* x, const float* y, const float* wp, const float* wn, float* h, int64_t T, int64_t C, float ep, float en,
                     void* xq);
/* y [T][C] = x * rsqrt(mean(x^2) + eps) (no weight; in place allowed) */
int ns_mg_rms_plain(ns_gpu* g, const float* x, float* y, int64_t T, int64_t C, float eps);
/* x [n] = cap * tanh(x * scale / cap) (cap <= 0: x * scale) */
int ns_mg_softcap(ns_gpu* g, float* x, int64_t n, float scale, float cap);

/* Floats of scratch ns_mg_attn needs for T rows of Hq heads whose keys reach position `hi` (exclusive) */
int64_t ns_mg_attn_scratch(int64_t T, int64_t Hq, int64_t hi);
/* Attention, scale 1/sqrt(128), heads of 128, Hq / Hkv <= 16: rows q [T][Hq x 128] (qs floats apart) against the half
 * cache kc / vc [Hkv][cap][128] (a position p in slot p % cap), the pass's own keys stored first at positions p0 ..
 * p0 + T - 1. Row t sees: a key at p < p0 when rp_t - p < window (window 0: all; rp_t = rpos ? rpos[t] : p0 + t), and
 * the pass's key p0 + j when j <= t; with a mask (only with T <= 32) its keys past p0 are its path's: at p0 + j the
 * pass key of the j-th set bit of mask[t] (a row's ancestors and itself, one a depth), so a row sums as a pass of its
 * path alone would. out [T][Hq x 128].
 * T <= 32: the keys split at fixed positions (multiples of 512) and merged in order - a row's result the same bits
 * whatever rows share the pass. T > 32: no split (a prompt's rows). Scratch: ns_mg_attn_scratch floats */
int ns_mg_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0,
               int64_t window, const int32_t* rpos, const uint32_t* mask, float* out, float* scratch);
/* Floats of scratch ns_mg_df_attn needs for T rows of Hq heads over nctx context keys */
int64_t ns_mg_df_attn_scratch(int64_t T, int64_t Hq, int64_t nctx);
/* The DFlash2 drafter's block attention, not causal: rows q [T][Hq x 128] against the ring kc / vc [cap][Hkv][128]
 * half (position j at slot j % cap) over [lo, hi) and the block's own keys kb / vb [T][Hkv][128] float; out
 * [T][Hq x 128]. Scratch: ns_mg_df_attn_scratch floats */
int ns_mg_df_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t cap, int64_t lo, int64_t hi, const float* kb, const float* vb,
                  float* out, int64_t T, int64_t Hq, int64_t Hkv, float scale, float* scratch);
/* ns_mg_df_attn on the tensor cores (f16 queries and weights, f32 sums), the same scratch: the drafts only */
int ns_mg_df_attn_tc(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t cap, int64_t lo, int64_t hi, const float* kb, const float* vb,
                     float* out, int64_t T, int64_t Hq, int64_t Hkv, float scale, float* scratch);
/* Floats of scratch ns_mg_dtop needs */
int64_t ns_mg_dtop_scratch(int64_t rows, int64_t n);
/* Each row's K (1..32) largest of x [rows][n] (n at most 262,144), higher first and the lower index first among equals
 * (ns_q35_dsp_topk's result): idx [rows][K] int32, their values val [rows][K]. Scratch: ns_mg_dtop_scratch floats */
int ns_mg_dtop(ns_gpu* g, const float* x, int64_t rows, int64_t n, int64_t K, int32_t* idx, float* val, float* scratch);
/* Each row's K largest of x [T][n] in the float total order (f32::total_cmp: -0 below +0; the lower index first
 * among equals), in index order: idx [T][K] int32 and their values val [T][K]; with ent (and heat > 0) each row's
 * entropy of softmax(x / heat) [T]. Scratch: ns_mg_top_scratch(T) bytes */
int64_t ns_mg_top_scratch(int64_t T);
/* each row's entropy of softmax(x / heat) [T], x [T][n] */
int ns_mg_entropy(ns_gpu* g, const float* x, int64_t T, int64_t n, float heat, float* ent);
int ns_mg_top(ns_gpu* g, const float* x, int64_t T, int64_t n, int64_t K, float heat, int32_t* idx, float* val, float* ent, void* scratch);
/* out [rows][K] = x [rows][n] at idx [rows][K] (int32) */
int ns_mg_pick(ns_gpu* g, const float* x, const int32_t* idx, float* out, int64_t rows, int64_t n, int64_t K);
/* The cache's slots p0 + src[i] moved to p0 + i, i < n (src ascending, src[i] >= i; n <= 32): a tree's accepted path
 * made a line */
int ns_mg_kv_keep(ns_gpu* g, void* kc, void* vc, int64_t Hkv, int64_t cap, int64_t p0, const int32_t* src, int64_t n);

#ifdef __cplusplus
}
#endif
#endif
