/* ds41.h: the deepseek41 engine's kernels (DeepSeek-V4.1-Flash in llama.cpp's GGUF form; docs/ports/deepseek41.md) and
 * their C ABI, bound by its crate by name (llm/deepseek41/src/ffi.rs). Plain and exact first: every reduction in a fixed
 * order, so a row gives the same bits alone and beside others. Origin: nextsycl's kernels/llm/deepseek41 (silo/std.cpp,
 * k41.cpp, attn.cpp) and nextcuda's glm5next (glm.cu: the hyper-connections, the radix top-k), written for this model;
 * the arithmetic is llama.cpp's src/models/deepseek41.cpp at a10292098. Float32 activations, row-major, queued on the
 * GPU's stream; 0, or -1 with the reason in ns_last_error. Types are ggml's codes: 0 F32, 8 Q8_0, 10 Q2_K, 11 Q3_K,
 * 13 Q5_K, 14 Q6_K, 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 19 IQ1_S, 21 IQ3_S, 22 IQ2_S, 29 IQ1_M, 30 BF16, 39 MXFP4. */
#ifndef NS_LLM_DEEPSEEK41_H
#define NS_LLM_DEEPSEEK41_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* ---- weights (ds41_std.cu): ggml's row types read as ggml's dequantize_row_* reads them, bit for bit ---- */
/* whether the type is read here with rows of `cols` values (a multiple of 256) */
int ns_llm_deepseek41_std_supported(int type, int64_t cols);
/* a row's bytes (0: not supported) */
size_t ns_llm_deepseek41_row_bytes(int type, int64_t cols);
/* y [ncols] rows ys apart, y[c][r] = W [rows][cols] row r . x row c (x rows xs floats apart, xs a multiple of 4, x 16-byte
 * aligned); a row's sum the same for any ncols */
int ns_llm_deepseek41_mv(ns_gpu* g, int type, const void* w, const float* x, int64_t xs, float* y, int64_t ys, int64_t rows, int64_t cols, int64_t ncols);
/* the experts' products: entry e multiplies the matrix [rows][cols] at wptrs[e] (a device array of addresses) by x row
 * xrow[e] (xrow null: row e; rows of cols floats): y [entries][rows] */
int ns_llm_deepseek41_mv_ptrs(ns_gpu* g, int type, const void* wptrs, const int32_t* xrow, const float* x, float* y, int64_t rows, int64_t cols, int64_t entries);
/* the experts' int8 products, the host's (llm/deepseek41/src/cpu) bit for bit, so that an expert gives the same bits on
 * either side: the activation T rows of n floats (rows xs apart, n a multiple of 256 up to 8192) -> q [2][T][nq] int8 and
 * d [2][T][nq / 256] (nq: n up to a multiple of 512; part 1 the second parts, 0 where a block has none) as cpu::Act::new
 * makes it with `loss`; then y [entries][rows] = the matrix [rows][cols] at wptrs[e] . activation row arow[e] (arow null:
 * row e); tiles: ntiles pairs (first entry, count up to tile_max <= 8) of entries that share their matrix, each weight
 * read once for them (null: an entry a tile, tile_max 1); the middle h = silu(min(g, c)) * clamp(u, -c, c) with the host's exponential. Types IQ2_XXS, IQ2_XS, IQ1_M */
int ns_llm_deepseek41_q8_supported(int type);
int ns_llm_deepseek41_q8_act(ns_gpu* g, const float* x, int64_t xs, int64_t T, int64_t n, float loss, int8_t* q, float* d);
int ns_llm_deepseek41_q8_mv(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, int64_t tile_max, const int32_t* arow, const int8_t* q,
                            const float* d, int64_t T, float* y, int64_t rows, int64_t cols);
int ns_llm_deepseek41_q8_middle(ns_gpu* g, const float* gate, const float* up, float* h, int64_t n, float c);
/* the matrix [rows][cols] to float32 (f16 0) or half (f16 1) */
int ns_llm_deepseek41_dequant(ns_gpu* g, int type, const void* src, int64_t rows, int64_t cols, void* out, int f16);

/* ---- norms, sums ---- */
/* y row t = x row t * rsqrt(mean(x^2) + eps) * w (w null: no weight); rows of C, x rows xs and y rows ys floats apart
 * (y may be x) */
int ns_llm_deepseek41_rms_norm(ns_gpu* g, const float* x, int64_t xs, const float* w, float* y, int64_t ys, int64_t T, int64_t C, float eps);
/* y += x (n floats) */
int ns_llm_deepseek41_add(ns_gpu* g, float* y, const float* x, int64_t n);
/* y [T][C] = sum over k < K of w[t K + k] d[t K + k] (d [T K][C]), k in order */
int ns_llm_deepseek41_combine(ns_gpu* g, const float* d, const float* w, float* y, int64_t T, int64_t K, int64_t C);
/* the same with entry e's row of d at row at[e] (the routed experts some on the card, some on the host) */
int ns_llm_deepseek41_combine_at(ns_gpu* g, const float* d, const int32_t* at, const float* w, float* y, int64_t T, int64_t K, int64_t C);
/* x [n] *= s */
int ns_llm_deepseek41_scale(ns_gpu* g, float* x, int64_t n, float s);
/* out [n] = silu(min(gate, c)) * clamp(up, -c, c) */
int ns_llm_deepseek41_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float c);

/* ---- hyper-connections (4 streams) ---- */
/* floats of scratch a row hc_mix takes */
int64_t ns_llm_deepseek41_hc_part(void);
/* The mixes of rows x [T][4][C]: m [24] = fn [24][4 C] (float32) . rms_norm(x row, no weight, eps); pre [T][4] =
 * sigmoid(m[h] scale[0] + base[h]) + hc_eps, post [T][4] = 2 sigmoid(m[4 + h] scale[1] + base[4 + h]), comb [T][16]
 * (comb[d + 4 s] = m[8 + 4 s + d] scale[2] + base[8 + 4 s + d], a softmax over d + hc_eps, then the columns normalized
 * and `iters` - 1 rounds of rows then columns, each divided by its sum + hc_eps). part: T * hc_part() floats */
int ns_llm_deepseek41_hc_mix(ns_gpu* g, const float* x, const float* fn, const float* scale, const float* base, float* pre, float* post, float* comb,
                             float* part, int64_t T, int64_t C, float eps, float hc_eps, int iters);
/* y [T][C] = sum_h w[t][h] x[t][h] (w null: stream 0) */
int ns_llm_deepseek41_hc_pre(ns_gpu* g, const float* x, const float* w, float* y, int64_t T, int64_t C);
/* out [T][4][C], out[d] = post[d] y + sum_s comb[d + 4 s] x[s] (out not x) */
int ns_llm_deepseek41_hc_post(ns_gpu* g, const float* y, const float* x, const float* post, const float* comb, float* out, int64_t T, int64_t C);
/* y [T][C] = the mean of x [T][4][C] over the streams (the drafter's features) */
int ns_llm_deepseek41_hc_mean(ns_gpu* g, const float* x, float* y, int64_t T, int64_t C);

/* ---- positions ---- */
/* ggml's rope in NORM mode (adjacent pairs) with YaRN, in place on dims [off, off + n_dims) of each of the H heads of
 * each row (heads hs floats apart, rows rs apart): row t at position pos0 + t pstep, pair i at theta = pos theta_scale^i
 * (the power by repeated products, as ggml), blended with theta freq_scale by ggml's ramp over (corr0, corr1) when
 * ext_factor != 0; cos and sin times mscale. inverse 1: the rotation back (sin negated) */
int ns_llm_deepseek41_rope(ns_gpu* g, float* x, int64_t rs, int64_t T, int64_t H, int64_t hs, int64_t off, int64_t n_dims, int64_t pos0, int64_t pstep,
                           float theta_scale, float freq_scale, float ext_factor, float corr0, float corr1, float mscale, int inverse);

/* ---- attention ---- */
/* the raw window's ring [cap][D] float32: rows x [T][D] at positions pos0 .. (slot pos % cap) */
int ns_llm_deepseek41_window_put(ns_gpu* g, const float* x, float* ring, int64_t cap, int64_t pos0, int64_t T, int64_t D);
/* the compressor's pooling: out [nb][D], block b = sum over its `ratio` rows j of kv[b ratio + j] softmax_j(sc[b ratio +
 * j]) per channel (sc null: ratio 1, the row itself) */
int ns_llm_deepseek41_comp_pool(ns_gpu* g, const float* kv, const float* sc, float* out, int64_t nb, int64_t ratio, int64_t D);
/* the indexer's scores: score [T][ld], key j (dims [koff, koff + D) of row j of keys, rows ks floats apart) for row t:
 * sum_h max(iq[t][h] . key, 0) w[t][h], -inf where j >= (pos0 + t + 1) / ratio, and where cand (null: none) is given
 * and key j's block (j / blk) is not among the row's nc candidate blocks (cand [T][nc]). H D up to 4096 */
int ns_llm_deepseek41_idx_score(ns_gpu* g, const float* iq, const float* w, const float* keys, int64_t ks, int64_t koff, float* score, int64_t T, int64_t H,
                                int64_t D, int64_t n, int64_t ld, int64_t pos0, int64_t ratio, const int32_t* cand, int64_t nc, int64_t blk);
/* the candidate blocks' scores: bs [T][nbld], block b = the max of score [T][ld] over [b blk, b blk + blk) (n keys; -inf
 * past n), + 1e30 on the block of the row's newest visible key ((pos0 + t + 1) / ratio - 1), when it has one */
int ns_llm_deepseek41_block_max(ns_gpu* g, const float* score, float* bs, int64_t T, int64_t n, int64_t ld, int64_t blk, int64_t nbld, int64_t pos0,
                                int64_t ratio);
/* sel [T][K]: the places of each row's K largest of score [T][n] (rows ld apart; n >= K), ascending, ties by place */
int ns_llm_deepseek41_topk(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K);
/* out [T][H][D] = softmax(q . k * scale | sink[h]) over the row's keys, times the keys (K = V): the raw window (positions
 * max(0, p - window + 1) .. p of ring [cap][D], p = pos0 + t), then the compressed rows sel[t][0 .. K) of comp (rows cs
 * floats apart, their first D values) that are visible to the row (0 <= j < (p + 1) / ratio; comp / sel null: none).
 * The sink is a logit with no value. D 512 */
int ns_llm_deepseek41_attend(ns_gpu* g, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                             const float* sinks, float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale);

/* ---- Engram ---- */
/* in place on x [T][4][C]: kv [T][5 C] (4 keys, then the value); dot_h = sum_c rms(x_h)[c] rms(key_h)[c] gate[h][c] /
 * sqrt(C) (no-weight norms, eps), g_h = sigmoid(sign(dot_h) sqrt(max(|dot_h|, 1e-6))) (sign(0) = 1), x_h += value g_h */
int ns_llm_deepseek41_engram(ns_gpu* g, float* x, const float* kv, const float* gate, int64_t T, int64_t C, float eps);

/* ---- the vision tower (vision.cu): float32, the products cuBLAS's (no TF32) in the workspace handed in ---- */
/* y [M][N] (rows ldy apart) = alpha x [M][K] . W^T + beta y: W [N][K] (wt 0) or [K][N] (wt 1), rows ldw apart; batch b
 * at x + b sx, W + b sw, y + b sy */
int ns_llm_deepseek41_v_gemm(ns_gpu* g, int64_t batch, int64_t M, int64_t N, int64_t K, const float* x, int64_t ldx, int64_t sx, const float* w,
                             int64_t ldw, int64_t sw, int wt, float* y, int64_t ldy, int64_t sy, float alpha, float beta, void* ws, int64_t ws_bytes);
int ns_llm_deepseek41_v_bf16(ns_gpu* g, const void* s, float* d, int64_t n);
int ns_llm_deepseek41_v_bias(ns_gpu* g, float* y, const float* b, int64_t rows, int64_t c, int act);
int ns_llm_deepseek41_v_rope(ns_gpu* g, float* qkv, float* kc, int64_t N, int64_t H, int64_t n_w, float theta);
int ns_llm_deepseek41_v_softmax(ns_gpu* g, float* s, int64_t rows, int64_t n, float scale);
int ns_llm_deepseek41_v_silu_mul(ns_gpu* g, float* gate, const float* up, int64_t n);

#ifdef __cplusplus
}
#endif
#endif
