/* ling.h: the ling3 engine's kernels (Ling-3.3-flash, `bailingmoe3`; docs/ports/ling33.md) and their C ABI, bound by its
 * crate by name (llm/ling3/src/ffi.rs). Float32 activations, row-major, queued on the GPU's stream; 0, or -1 with the reason
 * in ns_last_error. What Ling has in common with GLM-5.3-Flash (the KDA convolution, scan and output, the L2 norm, the
 * indexer's scores and top-k, the re-quantizer) is glm5next's (glm.h); the products from stored blocks, the activations' Q8_1 and
 * the half GEMM nemotronh's (nh.h). Here: the compressed sparse attention's cache, queries, block keys and attention, and the experts'
 * int8 products with IQ2_S beside IQ2_XXS and IQ2_XS. */
#ifndef NS_LLM_LING3_H
#define NS_LLM_LING3_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* ---- compressed sparse attention (ling.cu) ---- */
/* Rotary everywhere: R values are R / 2 pairs, pair i turned by pos * base^(-i / (R / 2)); `halves` 1: pair i is values (i, i + R / 2),
 * 0: values (2 i, 2 i + 1) */

/* a cache row: 576 halves, the latent's 512 and the rotated key's 64 */
int64_t ns_llm_ling3_row_bytes(void);
/* rows [T][576 half] = rms_norm(kv [T][576] first 512 values) * w | rope(its last 64) at positions pos0 .. */
int ns_llm_ling3_cache_put(ns_gpu* g, const float* kv, const float* w, void* rows, int64_t T, int64_t pos0, float eps, float base, int halves);
/* out [T][H][576] = kq [T][H][512] | rope(q [T][H][192]'s last 64) at positions pos0 .. */
int ns_llm_ling3_query(ns_gpu* g, const float* q, const float* kq, float* out, int64_t T, int64_t H, int64_t pos0, float base, int halves);
/* x [T][H][D] in place: the first R values of each rotated, row t at pos0 + t (the indexer's queries) */
int ns_llm_ling3_rope(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t D, int64_t R, int64_t pos0, float base, int halves);
/* The keys of the blocks of 4 positions that rows pos0 .. pos0 + T - 1 finish: key [j][D] = rope(layer_norm(sum_m ik_m softmax_m(ig_m + ape
 * [m]) per value) * w + b) at position 4 j, the first R values rotated (adjacent pairs). ring [8][2 D] holds the last 8 positions' ik |
 * ig, before and after. D 128 */
int ns_llm_ling3_blocks(ns_gpu* g, float* ring, const float* ik, const float* ig, const float* ape, const float* w, const float* b, float* keys, int64_t pos0,
                        int64_t T, int64_t D, int64_t R, float eps, float base);
/* u [T][H][512] = sum over the row's cells of softmax(q [T][H][576] . cell * scale) cell[0 .. 512). Row t at p = pos0 + t reads, with cnt
 * null or cnt[t] < 0, every position up to its own (at most ns_llm_ling3_attend_max()); else the 4 positions of each block sel[t][0 ..
 * cnt[t]) (sel rows K apart) and those of its unfinished block. H a multiple of 4. A row's bits do not depend on its neighbours */
int64_t ns_llm_ling3_attend_max(void);
int ns_llm_ling3_attend(ns_gpu* g, const float* q, const void* cache, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                        const int32_t* cnt, int64_t K);
/* o [T][H][D] *= sigmoid(gate [T][H]) */
int ns_llm_ling3_head_gate(ns_gpu* g, float* o, const float* gate, int64_t T, int64_t H, int64_t D);

/* ---- the gated middle, Ling's bound: out [n] = min(silu(gate), c) * clamp(up, -c, c) (c infinite: none) ---- */
int ns_llm_ling3_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float c);

/* ---- the experts' int8 products (ling_q8.cu), the host's (llm/ling3/src/cpu) bit for bit ----
 * As ns_llm_deepseek41_q8_* (ds41.h, whose copy they are), with IQ2_S and Ling's middle: the activation T rows of n floats (n a multiple of 256
 * up to 8192) -> q [2][T][nq] int8 and d [2][T][nq / 256] (nq: n up to a multiple of 512); y [entries][rows] = the matrix [rows][cols] at
 * wptrs[e] . activation row arow[e] (arow null: row e); tiles: ntiles pairs (first entry, count up to tile_max <= 8) of entries that
 * share their matrix. Types IQ2_XXS (16), IQ2_XS (17), IQ2_S (22) */
int ns_llm_ling3_q8_supported(int type);
int ns_llm_ling3_q8_act(ns_gpu* g, const float* x, int64_t xs, int64_t T, int64_t n, float loss, int8_t* q, float* d);
int ns_llm_ling3_q8_mv(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, int64_t tile_max, const int32_t* arow, const int8_t* q,
                       const float* d, int64_t T, float* y, int64_t rows, int64_t cols);
int ns_llm_ling3_q8_middle(ns_gpu* g, const float* gate, const float* up, float* h, int64_t n, float c);
/* y [T][C] (+)= sum over k < K of w[t K + k] d[at[t K + k]] (d rows of C; at < 0: none), k in order; add 0: y is written, 1: added to */
int ns_llm_ling3_combine(ns_gpu* g, const float* d, const int32_t* at, const float* w, float* y, int64_t T, int64_t K, int64_t C, int add);
/* A prompt's experts come to the card in parts, in an order that depends on where each is: their weighted outputs are summed in fixed point (int64,
 * units of 2^-36), so that the sum does not. acc row rows[r] += sum over j in [tp[r], tp[r + 1]) of w[j] d[ent[j]] (r < nr, the rows all
 * different; d rows of C); acc row rows[r] += h row r (the host's part, in the same units); y [n] += acc [n] as floats */
int ns_llm_ling3_acc(ns_gpu* g, const float* d, const int32_t* rows, const int32_t* tp, const int32_t* ent, const float* w, int64_t* acc, int64_t nr, int64_t C);
int ns_llm_ling3_acc_rows(ns_gpu* g, const int64_t* h, const int32_t* rows, int64_t* acc, int64_t nr, int64_t C);
int ns_llm_ling3_acc_out(ns_gpu* g, const int64_t* acc, float* y, int64_t n);

#ifdef __cplusplus
}
#endif
#endif
