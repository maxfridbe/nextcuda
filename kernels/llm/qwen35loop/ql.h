/* ql.h: the qwen35loop engine's own kernels - what Looped Qwen3.8 adds to the frozen Qwen3.8-27B between and inside its
 * loop's passes (the gated workspace entry, the cross-pass mixers, LoopCD-Hidden, the per-pass LoRAs), in float32 as
 * the reference computes the entry and the mixers (looped_qwen38.py: WorkspaceEntry, CrossPassMixer, LoRALinear,
 * _apply_loop_cd). The plain path for every row count; the silo (kernels/llm/qwen35loop/silo) has the decode rows'
 * fused forms. Every function queues its work on the GPU's stream and returns 0, or -1 with the reason (ns_last_error). */
#ifndef NS_QL_H
#define NS_QL_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* RMS norm of each row: y [T, n] (rows ldy apart) = x [T, n] / sqrt(mean(x^2) + eps) * w (w null: no weight) */
int ns_ql_rms(ns_gpu* g, const float* x, const float* w, float* y, int64_t T, int64_t n, int64_t ldy, float eps);

/* y [T, N] = x [T, K] (rows ldx apart) . W [N, K]^T, or y += it (acc 1). Up to 8 rows (decode, verify): float32 sums,
 * the same order for a row whatever the other rows (a verify row is its one-row pass); more (a prompt): cuBLAS on the
 * TF32 tensor cores */
int ns_ql_mm(ns_gpu* g, const float* x, int64_t ldx, const float* w, float* y, int64_t T, int64_t N, int64_t K, int acc);

/* the workspace entry's end: s_hat = ns * rms(anchor) / rms(ns) (each sqrt(mean of squares + 1e-6)), then
 * x = anchor + gs (s_hat - anchor) + gm delta, every row [n]; gs (already tanh'd) and gm [n] */
int ns_ql_entry(ns_gpu* g, const float* anchor, const float* ns, int64_t ldns, const float* delta, const float* gs, const float* gm, float* x, int64_t T,
                int64_t n);

/* the cross-pass mixer's end: x += dk x + gam delta (dk, gam [n]) */
int ns_ql_mix(ns_gpu* g, float* x, const float* delta, const float* dk, const float* gam, int64_t T, int64_t n);

/* LoopCD-Hidden: h = x + omega (x - prev), then (match) h * rms(x) / rms(h) (eps 1e-6 each); x = h */
int ns_ql_loopcd(ns_gpu* g, float* x, const float* prev, int64_t T, int64_t n, float omega, int match);

#ifdef __cplusplus
}
#endif
#endif
