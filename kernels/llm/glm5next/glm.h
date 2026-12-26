/* glm.h: the glm5next engine's kernels (GLM-5.3-Flash; docs/ports/glm5next.md) and their C ABI, bound by its crate by name
 * (llm/glm5next/src/ffi.rs). Float32 activations, row-major, queued on the GPU's stream; 0, or -1 with the reason in
 * ns_last_error. After nextsycl's kernels/llm/glm5next/glm.cpp. The products from stored blocks, the activations' Q8_1 and
 * the half GEMM are nemotronh's (nh.h: ns_nh_mmvq, _mmvq_ptrs, _quantize, _dequant_f16, _gemm_f16, _gemv_f32, _rms_norm). */
#ifndef NS_GLM_H
#define NS_GLM_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* The hyper-connections before a half, rows x [T][4][C]: the mixes m [24] = fn [24][4 C] (half) . rms(x), from them
 * pre = sigmoid(m[0..4] scale[0] + base) + hc_eps, post [T][4] = 2 sigmoid(m[4..8] scale[1] + base) and comb [T][16]
 * (comb[dst + 4 src]: softmax over dst, then `iters` Sinkhorn rounds); normed [T][C] = rms_norm(sum_s pre[s] x[s]) * nw.
 * part: scratch of T * ns_llm_glm5next_hc_part() floats */
int64_t ns_llm_glm5next_hc_part(void);
int ns_llm_glm5next_hc_pre(ns_gpu* g, const float* x, const void* fn, const float* scale, const float* base, const float* nw, float* normed, float* post,
                           float* comb, float* part, int64_t T, int64_t C, float eps, float hc_eps, int iters);
/* And after it: out [T][4][C], out[d] = post[d] y + sum_s comb[d + 4 s] x[s] (out not x) */
int ns_llm_glm5next_hc_post(ns_gpu* g, const float* y, const float* x, const float* post, const float* comb, float* out, int64_t T, int64_t C);
/* y [T][C] = the mean of x [T][4][C] over the streams */
int ns_llm_glm5next_hc_mean(ns_gpu* g, const float* x, float* y, int64_t T, int64_t C);

/* y [T][R] = x [T][C] . W [R][C]^T with W half; T up to 8, C a multiple of 4 */
int ns_llm_glm5next_gemv_half(ns_gpu* g, const void* W, const float* x, float* y, int64_t T, int64_t R, int64_t C);
/* y [T][R] = x [T][C] . W [R][C]^T in float32, for many rows; C a multiple of 32 */
int ns_llm_glm5next_gemm_f32(ns_gpu* g, const float* W, const float* x, float* y, int64_t T, int64_t R, int64_t C);
/* y [T][H][R]: each head h's row x [t][h][C] times its own W [h][R][C]^T, both half; C a multiple of 8 */
int ns_llm_glm5next_heads(ns_gpu* g, const void* W, const void* x, float* y, int64_t T, int64_t H, int64_t R, int64_t C);
/* y = x normalized to mean 0 and variance 1 (eps inside the root) * w + b, rows of C */
int ns_llm_glm5next_layer_norm(ns_gpu* g, const float* x, const float* w, const float* b, float* y, int64_t T, int64_t C, float eps);

/* KDA. The short convolutions of q, k and v at once, then silu: x [3][T][D], their k-1 inputs before state [3][k-1][D] (oldest
 * first), w [3][D][k], out [3][T][D] (null: the state only); state_out: the last k-1 inputs after these rows (not state) */
int ns_llm_glm5next_conv(ns_gpu* g, const float* x, int64_t xt, const float* state, const float* w, float* out, float* state_out, int64_t T, int64_t D, int k);
/* x [rows][n] /= sqrt(sum x^2 + eps) */
int ns_llm_glm5next_l2_norm(ns_gpu* g, float* x, int64_t rows, int64_t n, float eps);
/* In place: gate [T][H][D] = exp(low * sigmoid(-(gate + dt_bias) A[h])), the decays the scan takes; beta [T][H] = sigmoid(beta) */
int ns_llm_glm5next_kda_gate(ns_gpu* g, float* gate, const float* dt_bias, const float* A, float* beta, int64_t T, int64_t H, int64_t D, float low);
/* The recurrence, rows in order, per head over S [H][128 keys][128 values]: S *= decay (per key), S += beta k (v - k.S)^T, then
 * o = q.S / sqrt(128). S_out (may be S_in) the state after the T rows; o null: the state only */
int ns_llm_glm5next_kda_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* decay, const float* beta, const float* S_in, float* S_out,
                             float* o, int64_t T, int64_t H);
/* y [T][H][D] = rms_norm(o) * w * sigmoid(gate), normalized per head */
int ns_llm_glm5next_kda_out(ns_gpu* g, const float* o, const float* gate, const float* w, float* y, int64_t T, int64_t H, int64_t D, float eps);

/* out [n] = silu(min(gate, c)) * clamp(up, -c, c), float32 or half */
int ns_llm_glm5next_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float c);
int ns_llm_glm5next_swiglu_half(ns_gpu* g, const float* gate, const float* up, void* out, int64_t n, float c);

/* Latent attention. The cache's rows: 512 values as 16 half scales (a block of 32 values) and 512 int8 */
int64_t ns_llm_glm5next_latent_bytes(void);
int ns_llm_glm5next_latent_put(ns_gpu* g, const float* x, void* rows, int64_t n);
/* u [T][H][512] = sum over the row's cells of softmax(qa . c * scale) c. Row t at position pos0 + t sees, with cnt[t] < 0 (or cnt
 * null), every position up to its own (at most ns_llm_glm5next_attend_max()); else the 4 positions of each pool sel[t][0 .. cnt[t])
 * (sel rows K apart) and those of its unfinished pool. H a multiple of 4. A row's bits do not depend on its neighbours */
int64_t ns_llm_glm5next_attend_max(void);
int ns_llm_glm5next_attend(ns_gpu* g, const float* qa, const void* cache, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                           const int32_t* cnt, int64_t K);
/* The same for a prompt's many rows, the operands rounded to half: H a multiple of 64, any number of positions */
int ns_llm_glm5next_attend_many(ns_gpu* g, const float* qa, const void* cache, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                                const int32_t* cnt, int64_t K);

/* The indexer. pooled [j][D] for each pool of 4 positions that rows pos0 .. pos0 + T - 1 finish: their keys ik weighted by
 * softmax(ig + ape [4][D] (half)) per value; ring [8][2 D] holds the last 8 positions' ik | ig, before and after */
int ns_llm_glm5next_idx_pool(ns_gpu* g, float* ring, const float* ik, const float* ig, const void* ape, float* pooled, int64_t pos0, int64_t T, int64_t D);
/* score [T][ld], the pools 0 .. n: sum over heads of max(iq [T][H][D] . pooled[j], 0) * w [T][H]; -inf for a pool the row does not see
 * whole. H D up to 4096 */
int ns_llm_glm5next_idx_score(ns_gpu* g, const float* iq, const float* w, const float* pooled, float* score, int64_t T, int64_t H, int64_t D, int64_t n,
                              int64_t ld, int64_t pos0);
/* sel [T][K]: the places of each row's K largest of score [T][n] (rows ld apart; n > K), ascending, ties by place */
int ns_llm_glm5next_topk(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K);

/* y [T][C] += sum over j in [tp[t], tp[t+1]) of w[j] * rows[ent[j]] */
int ns_llm_glm5next_combine(ns_gpu* g, float* y, const float* rows, const int32_t* tp, const int32_t* ent, const float* w, int64_t T, int64_t C);

/* Decode products with fewer, wider loads (glm_mv.cu; NS_GLM_MV): y [ncols][n_out] = W [n_out][n_in] . xq [ncols], the same bits as
 * ns_nh_mmvq (one: ns_nh_mmvq_one, each column the bits of a product of its own). Q8_0 and Q4_K here, other types through those */
int ns_llm_glm5next_mv(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols, int one);
/* ns_nh_mmvq_ptrs's products, the same bits: Q8_0 rows of up to 16 blocks with all of a warp's lanes busy (the heads of latent attention) */
int ns_llm_glm5next_mv_ptrs(ns_gpu* g, int type, const void* wptrs, const int32_t* xrow, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t n_entries);

/* A matrix [rows][cols] of Q8_0 or Q6_K blocks (from: 8, 14) to Q4_K or Q5_K (to: 12, 13): each value's squared error weighted
 * by its column's entry of imatrix [cols] (null: all alike). src and dst on the device, cols a multiple of 256 */
int ns_llm_glm5next_requant(ns_gpu* g, int from, const void* src, const float* imatrix, int64_t rows, int64_t cols, int to, void* dst);

#ifdef __cplusplus
}
#endif
#endif
