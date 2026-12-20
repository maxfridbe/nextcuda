/* ergo.h: the Ergo engine's kernels (docs/ports/ergo.md) and their C ABI, bound by its crate by name
 * (llm/ergo/src/ffi.rs). Float32 activations, row-major, queued on the GPU's stream; 0, or -1 with the reason in
 * ns_last_error. The products from stored blocks, the activations' Q8_1 and the plain passes are nemotronh's
 * (nh.h: ns_nh_mmvq, _mmvq_ptrs, _quantize, _relu2, _rms_norm, _gemv_f32). */
#ifndef NS_ERGO_H
#define NS_ERGO_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* Rotary positions in place: x [T][H][D], pairs (x[2i], x[2i+1]) -> (a c - b s, a s + b c), row t at position p0 + t;
 * cs [positions][D/2][2] (cos, sin) on the device, made from float64 angles by the caller */
int ns_llm_ergo_rope(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t D, const float* cs, int64_t p0);
/* The half cache kc / vc [Hkv][cap][D]: rows k [T][Hkv][D] (ks floats apart) and v (vs apart) at positions p0.., a
 * position p in slot p % cap (a sliding layer needs only cap >= window + the rows a pass may take back or add - 1;
 * with cap the whole context this is ns_nh_kv_store). T up to cap */
int ns_llm_ergo_kv_store(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap,
                         int64_t p0, void* kc, void* vc);
/* Attention of rows q [T][Hq][D] at positions p0.. against that cache (rows stored first), scale 1/sqrt(D): position p
 * sees the keys max(0, p - window + 1) ..= p, window 0: all. Any number of keys. D 128. out [T][Hq][D]. A row's result does not
 * depend on the rows beside it */
int ns_llm_ergo_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                     int64_t window, float* out);
/* The smaller caches (ergo_kv.cu, NS_ERGO_KV): keys and values each in a form of its own, kt / vt: 0 half (ns_llm_ergo_kv_store's),
 * 1 q8_0 (int8 and a half scale each 32), 2 turbo4, 3 turbo3, 4 turbo5, 5 turbo6 (the row turned by a fixed random
 * Walsh-Hadamard rotation, each coordinate one of 16 / 8 / 32 / 64 Lloyd-Max points, a scale that keeps the norm). The cache [Hkv][cap] rows of
 * ns_llm_ergo_kv_row_bytes(form, D) bytes (-1: no such form); otherwise as ns_llm_ergo_kv_store and ns_llm_ergo_attn (D 128) */
int64_t ns_llm_ergo_kv_row_bytes(int type, int64_t D);
int ns_llm_ergo_kv_store_q(ns_gpu* g, int kt, int vt, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap,
                           int64_t p0, void* kc, void* vc, const float* kmu);
/* kmu [Hkv][D] (null: none): the keys are stored less it. Attention needs nothing back: q . (k - mu) moves every score of a row
 * by the same q . mu, which the softmax does not see; the keys of a conversation share a large part (in Ergo's global layers
 * 53-76 % of their mean square), which the rounding then does not have to carry. ns_llm_ergo_kv_mean: mu = the mean of T
 * rows of k (ks floats apart) */
int ns_llm_ergo_kv_mean(ns_gpu* g, const float* k, int64_t ks, int64_t T, int64_t Hkv, int64_t D, float* mu);
int ns_llm_ergo_attn_q(ns_gpu* g, int kt, int vt, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap,
                       int64_t p0, int64_t window, float* out);
/* out [T][C] = w * a / sqrt(mean(a^2) + eps) + s * h; out may be a or h */
int ns_llm_ergo_resid(ns_gpu* g, const float* a, const float* w, const float* h, const float* s, float* out, int64_t T, int64_t C, float eps);
/* out[t][C] (added to with `add`) = sum over e in [tp[t], tp[t+1]), j = ids[e], of w[j] * en[xs[j]] * rms_norm(dn[j]): each
 * expert's output normalized on its own, times its norm's row (en [experts][C]), then its routing weight */
int ns_llm_ergo_moe_combine(ns_gpu* g, float* out, const float* dn, const int32_t* tp, const int32_t* ids, const int32_t* xs, const float* w, const float* en,
                            int64_t T, int64_t C, float eps, int add);
/* ns_llm_ergo_moe_combine's sum (always added) into acc [T][C], int64 in units of 2^-32: the same bits in any order of calls;
 * ns_llm_ergo_fixed_add then out [n] += acc as floats */
int ns_llm_ergo_moe_combine_fixed(ns_gpu* g, int64_t* acc, const float* dn, const int32_t* tp, const int32_t* ids, const int32_t* xs, const float* w,
                                  const float* en, int64_t T, int64_t C, float eps);
int ns_llm_ergo_fixed_add(ns_gpu* g, float* out, const int64_t* acc, int64_t n);
/* The products of a layer's experts, each read once for all the rows that take it: group e's matrix [n_out][n_in] of
 * `type` (a GGUF type ns_nh_mmvq takes) at wptrs[e], on the device, times rows xrow[first[e]] .. xrow[first[e + 1] - 1]
 * of xq (Q8_1, ns_nh_quantize; xrow null: row j for entry j, as for a middle vector an entry): y [entries][n_out].
 * most: the largest count of rows of a group, up to 8 (a longer group goes as several with the same pointer). The arrays are
 * the device's. Rows give the same bits alone and together */
int ns_llm_ergo_experts(ns_gpu* g, int type, const void* wptrs, const int32_t* first, const int32_t* xrow, const void* xq, float* y, int64_t n_in,
                        int64_t n_out, int64_t groups, int most);
/* The same for a prompt's rows, any number an expert: entry j in first[e] .. first[e + 1] - 1 is row xrow[j] (null: row j) of xq
 * (Q8_1) times the matrix at wptrs[e], into y[j]. Each weight block is decoded once for 64 rows and multiplied on the int8 tensor
 * cores; the values are ns_nh_mmvq_ptrs's up to the order of the sums, a row's the same bits whatever its neighbours.
 * wptrs [groups] (device addresses) and first [groups + 1] are HOST arrays, read before the call returns; xrow is on the device */
int ns_llm_ergo_experts_many(ns_gpu* g, int type, const uint64_t* wptrs, const int32_t* first, const int32_t* xrow, const void* xq, float* y,
                             int64_t n_in, int64_t n_out, int64_t groups);
/* x [T][C] as Q8_1 rows in two parts (a, b: ns_nh_q8_1_bytes each) whose products add up: a as ns_nh_quantize's, b what a
 * leaves of the values, and of their sum what its 16 bits leave. A block of 32 with one large value keeps its small ones */
int ns_llm_ergo_parts(ns_gpu* g, const float* x, int64_t T, int64_t C, void* a, void* b);
/* u [n][C] += y, the products of both parts, then the middle activation max(u, 0)^2, each row times the power of two that
 * brings its largest value to 512 .. 1024 (into level [n]): Q8_1 blocks keep their scale in 16 bits, which the squares of small
 * values fall out of */
int ns_llm_ergo_middle(ns_gpu* g, float* u, const float* y, float* level, int64_t n, int64_t C);
/* x [n][C] = (x + y) / level [n], what ns_llm_ergo_middle's rows gave */
int ns_llm_ergo_unlevel(ns_gpu* g, float* x, const float* y, const float* level, int64_t n, int64_t C);
/* A matrix [rows][cols] of Q8_0 or Q6_K blocks (from: 8, 14) to Q4_K or Q5_K (to: 12, 13) for the card: each value's
 * squared error weighted by its column's entry of imatrix [cols] (mean squares of the activations; null: all alike).
 * src and dst on the device, cols a multiple of 256 */
int ns_llm_ergo_requant(ns_gpu* g, int from, const void* src, const float* imatrix, int64_t rows, int64_t cols, int to, void* dst);

#ifdef __cplusplus
}
#endif
#endif
