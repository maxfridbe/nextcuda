/* silo.h: the qwen35loop engine's silo - Looped Qwen3.8's adapter for decode and verify rows (at most
 * ns_qls_rows_max()), fused (dist/silo/libnextcuda-qwen35loop.so, one library for every card, opened by the engine at
 * load; without it the engine runs ql.h's plain kernels). Started as copies of ql.cu's ns_ql_rms / ns_ql_mm / ns_ql_mix,
 * then fused: a decode token runs ~350 adapter products through the loop's two extra passes and the coda, each a
 * couple of tiny launches in the plain path. Here the LoRAs that read one input (q k v; qkv beta alpha; gate up) take
 * two launches together - their ranks, then their outputs - and a mixer takes two (the norm folded into its rank's sums,
 * the element-wise end into its output's). A row's sums are in the same order whatever rows share its pass. */
#ifndef NS_QLS_SILO_H
#define NS_QLS_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* the most rows a call takes (a verify pass's: 8) */
int64_t ns_qls_rows_max(void);

/* m (1..4) LoRAs of one rank r (<= 32) on one input x [T, k] (rows ldx apart): y_i [T, n_i] += (x . A_i^T) . B_i^T,
 * A_i [r, k], B_i [n_i, r] (the scale and the pass's rank gate in B); mid: scratch [T, m r] */
int ns_qls_lora_many(ns_gpu* g, int m, const float* x, int64_t ldx, const float* const* a, const float* const* b, float* const* y, const int64_t* n,
                     int64_t T, int64_t k, int64_t r, float* mid);

/* a cross-pass mixer: x [T, n] += dk x + gam (B . A . (prev / rms(prev) * w)) with rms over n (+ eps), A [r, n],
 * B [n, r] (r <= 256); mid: scratch [T, r] */
int ns_qls_mixer(ns_gpu* g, float* x, const float* prev, const float* w, const float* a, const float* b, const float* dk, const float* gam, int64_t T,
                 int64_t n, int64_t r, float eps, float* mid);

#ifdef __cplusplus
}
#endif
#endif
