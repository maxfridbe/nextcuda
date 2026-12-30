/* q35.h: the qwen35 engine's own kernels (dense Qwen3.5 / Qwen3.8: gated DeltaNet and gated full attention), its C
 * ABI, bound by its crate by name (crates/qwen35/src/ffi.rs). After nextsycl's kernels/llm/qwen35/q35.h and the generic
 * ones of its glm5next engine (glm.h: conv + SiLU, L2 norm, the delta-rule scan, SwiGLU) - the same names and arguments
 * (glm.h's under an ns_q35_ prefix here). The products, dequantizers, embedding, RMS norm, add and GEMM are the
 * nemotronh engine's (nh.h; Q2_K added to them for this model's file). Float32 activations, row-major, all queued on
 * the GPU's stream (each entry selects the GPU's device: an engine over two cards calls them from either); 0, or -1
 * with the reason in ns_last_error. */
#ifndef NS_Q35_H
#define NS_Q35_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* ---- q35.h (nextsycl's) */

/* Per (row t, head h): x = src[t * ss + h * hs .. + D] RMS-normed (weight w [D], eps), then rotate-half rotary positions
 * on its first n_rot features (pairs i, i + n_rot/2; angle (p0 + t) * theta^(-2i / n_rot)); into dst [t * ds + h * D] */
int ns_q35_qk_norm_rope(ns_gpu* g, const float* src, int64_t ss, int64_t hs, float* dst, int64_t ds, int64_t T, int64_t H, int64_t D,
                        const float* w, float eps, int64_t n_rot, float theta, int64_t p0);
/* As ns_q35_qk_norm_rope with each row's own positions: pos3 [3][T] int32 on the GPU, (temporal, row, column) - a
 * picture's tokens. Qwen3.8's interleaved M-RoPE (llama.cpp's IMROPE, sections 11 / 11 / 10): rotary pair k turns by
 * position section k % 3. A text row's three are equal (= ns_q35_qk_norm_rope at that position) */
int ns_q35_qk_norm_mrope(ns_gpu* g, const float* src, int64_t ss, int64_t hs, float* dst, int64_t ds, int64_t T, int64_t H, int64_t D,
                         const float* w, float eps, int64_t n_rot, float theta, const int32_t* pos3);
/* The cache [Hkv][cap][D] half: rows k [T, Hkv x D] (ks floats apart) and v (vs apart) at positions p0.. */
/* Device-position variants (a graph replayed as it is): the position *p0d (+ p0); the attention's grid and scratch
   sized for kvb keys at most (decode/verify rows T <= 16, f16 / q8 / q4 caches). */
int ns_q35_qk_norm_rope_dp(ns_gpu* g, const float* src, int64_t ss, int64_t hs, float* dst, int64_t ds, int64_t T, int64_t H, int64_t D,
                           const float* w, float eps, int64_t n_rot, float theta, int64_t p0, const int64_t* p0d);
int ns_q35_kv_store_dp(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap, const int64_t* p0d,
                       void* kc, void* vc);
int ns_q35_kv_store_q8_dp(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap, const int64_t* p0d,
                          void* kc, void* vc);
int ns_q35_kv_store_q4_dp(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap, const int64_t* p0d,
                          void* kc, void* vc);
int ns_q35_attn_dp(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                   int64_t cap, int64_t kvb, const int64_t* p0d, float* out, float* scratch);
int ns_q35_attn_q8_dp(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                      int64_t cap, int64_t kvb, const int64_t* p0d, float* out, float* scratch);
int ns_q35_attn_q4_dp(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                      int64_t cap, int64_t kvb, const int64_t* p0d, float* out, float* scratch);
int ns_q35_kv_store(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                    void* kc, void* vc);
/* As ns_q35_kv_store into a q8_0 cache (llama.cpp's cache-type q8_0; D 256): a row [Hkv][cap] is the 256 features
 * as int8 then the 8 half scales of its blocks of 32 (272 bytes; d = amax / 127, q = round(x / d)) */
int ns_q35_kv_store_q8(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                       void* kc, void* vc);
/* As ns_q35_kv_store into a q4_0 cache (ggml's blocks of 32 as nibbles: byte j of a block value j low, j + 16 high;
 * the row's 128 bytes then its 8 half scales - 144 bytes; m the block's value of largest magnitude, d = m / -8) */
int ns_q35_kv_store_q4(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                       void* kc, void* vc);
/* A normalized 32-value Walsh-Hadamard transform (its own inverse) on each block of 32 of x [rows][n], rows stride floats
 * apart, in place: a rotated cache (keys and queries alike keep their products; the values' output turned back) */
int ns_q35_fwht32(ns_gpu* g, float* x, int64_t rows, int64_t n, int64_t stride);
/* Floats of scratch ns_q35_attn needs for T rows of Hq heads (Hkv key heads) x D at positions p0.. (0: none; only
 * T <= 16 needs any) */
int64_t ns_q35_attn_scratch(int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t p0);
/* Causal attention (scale 1/sqrt(D)) of rows q [T, Hq x D] (qs floats apart) at positions p0.. against the cache (D 256,
 * Hq / Hkv 1, 2, 4, 6 or 8; any length up to cap): out [T, Hq x D] (contiguous). One or two rows (decode): float32, the keys
 * split over blocks. 3 rows and more (verify passes, prompt chunks): the tensor cores (half products, float32 sums; tiles of
 * 16 rows x the group's heads against 32 keys), the keys split when the grid is small - 8 query heads a key head:
 * float32 (splits up to 16 rows, tiles past). Scratch: ns_q35_attn_scratch (0 when the pass has one split) */
int ns_q35_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                int64_t cap, int64_t p0, float* out, float* scratch);
/* As ns_q35_attn against a q8_0 cache (ns_q35_kv_store_q8's rows; each key and value widened to half as it is read) */
int ns_q35_attn_q8(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                   int64_t cap, int64_t p0, float* out, float* scratch);
/* As ns_q35_attn against a q4_0 cache (ns_q35_kv_store_q4's rows) */
int ns_q35_attn_q4(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                   int64_t cap, int64_t p0, float* out, float* scratch);
/* y [rows][n_out] = W [n_out][n_in] (Q8_0 blocks) . x [rows][n_in] (float32, kept so: no Q8_1 rounding), 1..8 rows
 * (q35_q8f.cu: a decode product for a model whose decisions move with the activations' rounding - Haru-4B) */
int ns_q35_gemv_q8f(ns_gpu* g, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows);
/* The attention's output gate: out [T, H x D] *= sigmoid(gate), the gate at q_full[t * gs + h * 2D + D + d] */
int ns_q35_gate_mul(ns_gpu* g, float* out, const float* q_full, int64_t gs, int64_t T, int64_t H, int64_t D);
/* DeltaNet's per-head gates: eg [T, H, d] = exp(softplus(alpha + dt) * a) (each head's d copies), beta = sigmoid(beta);
 * alpha / beta [T, H] (as rows as apart) */
int ns_q35_gdn_gates(ns_gpu* g, const float* alpha, float* beta, const float* dt, const float* a, float* eg, int64_t T, int64_t H, int64_t d);
/* q / k heads to the value heads: dst [T, Hv, d] = src[t * ss + (h % Hk) * d ..] */
int ns_q35_expand(ns_gpu* g, const float* src, int64_t ss, float* dst, int64_t T, int64_t Hk, int64_t Hv, int64_t d);
/* DeltaNet's output: y [T, H, d] = rms_norm(o) * w * silu(z), per head; z rows zs floats apart */
int ns_q35_gdn_out(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps);
/* The index of each row's largest value (the lowest on a tie): x [rows, n] -> out [rows] */
int ns_q35_argmax(ns_gpu* g, const float* x, int64_t rows, int64_t n, int32_t* out);

/* ---- glm.h's generic ones (nextsycl kernels/llm/glm5next/glm.h), ns_q35_ prefixed */

/* The causal depthwise conv + SiLU: rows x [T][D] after the k-1 rows before them (state [k-1][D], oldest first; updated
 * to the last k-1), w [D][k]: out [T][D] = silu(sum_j in[t + j][c] * w[c][j]). snap (nullable): the state after each
 * row but the last, [T-1][k-1][D] (speculative rollback) */
int ns_q35_conv_silu(ns_gpu* g, const float* x, float* state, const float* w, float* out, int64_t T, int64_t D, int k, float* snap);
/* x [rows][n] /= sqrt(sum x^2 + eps) per row - in place (eps inside the root, as glm.cpp) */
int ns_q35_l2_norm(ns_gpu* g, float* x, int64_t rows, int64_t n, float eps);
/* The gated delta rule (KDA's scan, per-feature decay; d 128 only): per row t and head h, with q, k, v [T][H][d], gate
 * [T][H][d] (the decay factors, multiplied in), beta [T][H]: S = diag(gate) S;  S += k (beta (v - S^T k))^T;
 * o = S^T q / sqrt(d) (the scale is the kernel's).  S [H][d][d] (value index first: S[h][j][i] is key i, value j;
 * glm.cpp's is key first - a warp reads a value column whole), updated; o [T][H][d]. snap
 * (nullable): S after each row but the last, [T-1][H][d][d] */
int ns_q35_kda_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* S, float* o,
                    int64_t T, int64_t H, int64_t d, float* snap);
/* out [n] = silu(min(gate, limit)) * clamp(up, -limit, limit) (always clamped: +inf for none); out may be gate */
int ns_q35_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float limit);

/* ---- the prompt products (q35_mmq.cu's entry points over q35_tiles.cu; ggml-cuda's MMQ until 2026-11-14): x quantized
 * into the tile products' layout, the matrix's blocks on the int8 tensor cores. Types: Q2_K Q4_K Q6_K IQ2_XXS IQ2_XS IQ2_S
 * IQ3_XXS IQ3_S IQ4_XS, Q8_0 (the DSpine draft's layers) */
int ns_q35_mmq_supported(int type);
/* the products' room on the GPU allocated now (none later: a CUDA graph's capture cannot allocate) */
int ns_q35_mmq_reserve(ns_gpu* g);
/* the layout ns_q35_mmq_quantize makes for a type (-1: none): products of the same layout share x's */
int ns_q35_mmq_layout(int type);
/* bytes of x [T][K] quantized for ns_q35_mmq */
size_t ns_q35_mmq_q8_bytes(int64_t K, int64_t T);
/* x [T][K] float32 -> xq, in the layout a matrix of `type` reads */
int ns_q35_mmq_quantize(ns_gpu* g, int type, const float* x, int64_t T, int64_t K, void* xq);
/* y [T][n_out] = x . W^T, W [n_out][K] in `type`'s blocks, x as ns_q35_mmq_quantize made it (for that type) */
int ns_q35_mmq(ns_gpu* g, int type, const void* w, int64_t n_out, int64_t K, const void* xq, int64_t T, float* y);

/* ---- the decode / verify rows' products under qwen35's name: nh's ns_nh_mmvq (ggml-cuda's MMVQ until 2026-11-14) - xq its
 * Q8_1 rows (ns_nh_quantize), 1..8 of them. Types: Q4_0 .. Q8_0, IQ4_NL, the K quants, IQ1_S / M, IQ2_*, IQ3_*, IQ4_XS */
int ns_q35_mmvq_supported(int type);
int ns_q35_mmvq(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);

/* ---- the verify passes' products (q35_vq8.cu): y [ncols][n_out] = W [n_out][n_in] . xq [ncols], 1..8 input rows (xq: their
 * Q8_1 rows as for ns_q35_mmvq), each weight block decoded once and multiplied with every row on the int8 tensor cores (mma
 * m16n8k32); the decode products' sums block by block. Types: IQ3_S IQ3_XXS IQ4_XS; n_out a multiple of 16, n_in of 256 */
int ns_q35_vq8_supported(int type);
int ns_q35_vq8(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);

/* ---- nextcuda's own tile products (q35_tiles.cu), behind ns_q35_mmq_* (the prompt products): x for
 * the prompt products in their own layout (32 bytes and a float4 of scales a piece of 32 of a row: tiles_q8_bytes),
 * the verify products' x the Q8_1 rows */
/* x's layout for a type (2: the chunk products', 1: the tile products', -1: none) */
int ns_q35_tiles_layout(int type);
/* the split products' room on the GPU (32 MiB), allocated now: a graph's capture cannot */
int ns_q35_tiles_reserve(ns_gpu* g);
/* the tile products' options for this process, the same bits either way (bit 0: the last wave's rows over every slot;
   bit 1: IQ2_S's codebook in shared memory; bit 2: one input row of a wide IQ3_S / IQ3_XXS / IQ2_S / Q4_K matrix on a
   warp-a-row kernel with the tiles' arithmetic, stream-k parts included; bit 4: 2..32 input rows of Q4_K, IQ3_XXS and split
   IQ3_S matrices with the weights decoded into the mma fragments); returns the ones before */
int ns_q35_tiles_options(int o);
size_t ns_q35_tiles_q8_bytes(int64_t K, int64_t T);
int ns_q35_tiles_quantize(ns_gpu* g, int type, const float* x, int64_t T, int64_t K, void* xq);
int ns_q35_tiles_mmq(ns_gpu* g, int type, const void* w, int64_t n_out, int64_t K, const void* xq, int64_t T, float* y);
/* 2..4 products of one x in one launch (2..32 input rows; the first n - 1 Q4_K, the last IQ3_XXS or IQ3_S), the bits of
   ns_q35_tiles_mmq a matrix (option bit 4); *done 0 when it launched nothing (other types or shapes, the option off) */
int ns_q35_tiles_mmq4(ns_gpu* g, int n, const int* types, const void* const* w, const int64_t* n_outs, int64_t K, const void* xq, int64_t T, float* const* ys,
                      int* done);
/* Q5_K's chunk products (x from ns_q35_tiles_quantize as for Q4_K); not in ns_q35_mmq_supported */
int ns_q35_tiles_mmq_q5k(ns_gpu* g, const void* w, int64_t n_out, int64_t K, const void* xq, int64_t T, float* y);
int ns_q35_tiles_vq8(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);

/* ---- the DSpine draft (dspine.cu; crates/qwen35/src/dspine.rs): row-wise steps over at most 8 rows.
 * bridge_norm: y = x / (rms + eps), rms[r] = sqrt(max(mean x^2, tiny)) of each row [rows, C].
 * codes: row 0 = anchor_code (sqrt(C) x the anchor token's codebook row), row r > 0 = sqrt_c x proj / (|proj| + eps).
 * message: packed [rows, 3R] = (q | s | v) rows: msg[0] = 0, msg[i] = sigmoid(q[i] + s[i-1] + bias) x v[i-1].
 * write: out[0] = raw[0], out[i] = raw[i] + rms[i] x delta[i]. */
int ns_q35_dsp_bridge_norm(ns_gpu* g, const float* x, float* y, float* rms, int64_t rows, int64_t C, float eps);
int ns_q35_dsp_codes(ns_gpu* g, const float* proj, const float* anchor_code, float* codes, int64_t rows, int64_t C, float sqrt_c, float eps);
int ns_q35_dsp_message(ns_gpu* g, const float* packed, const float* gate_bias, float* msg, int64_t rows, int64_t R);
int ns_q35_dsp_write(ns_gpu* g, const float* raw, const float* delta, const float* rms, float* out, int64_t rows, int64_t H);
/* The refinement (n draft rows, K candidates each): base[r][k] = (raw[r] . norm_w) . head row of candidate k (rows_f16
 * [n][K][H] half); pick: for each (row r, sender k) - its sender's tsv row tsv [n][K][2R] (the anchor's for row 0, else
 * row r - 1's candidate k's) - the candidate k2 of row r with the best base[r][k2] + rms[r] x (m . tg[r][k2]),
 * m = sigmoid(q[r] + tsv[r][k][:R] + bias) x tsv[r][k][R:] (tg [n][K][R] float32: the candidates' head rows through the
 * last write matrix): idx[r][k] */
int ns_q35_dsp_base(ns_gpu* g, const float* raw, const float* norm_w, const void* rows_f16, float* base, int64_t n, int64_t K, int64_t H);
int ns_q35_dsp_pick(ns_gpu* g, const float* base, const float* rms, const float* q, int64_t qs, const float* tsv, const float* tg, const float* gate_bias,
                    int32_t* idx, int64_t n, int64_t K, int64_t R);
/* Each row's K (at most 32) largest of x [rows, n] (n at most 262,144), descending (the lower index first on a tie):
 * out [rows, K] int32. Scratch: ns_q35_dsp_topk_scratch floats */
int64_t ns_q35_dsp_topk_scratch(int64_t rows, int64_t K);
int ns_q35_dsp_topk(ns_gpu* g, const float* x, int64_t rows, int64_t n, int64_t K, int32_t* out, float* scratch);
/* Causal attention for heads of 128 (the draft's; scale 1/sqrt(128)): rows q [T, Hq x 128] (qs floats apart) against
 * keys [0, pa + T) of a half cache [Hkv][cap][128] (kc / vc point at the first key read), row t seeing keys [0, pa + t]:
 * out [T, Hq x 128]. At most 32 query rows a key head (Hq / Hkv x T). Scratch: ns_q35_dsp_attn_scratch floats */
int64_t ns_q35_dsp_attn_scratch(int64_t T, int64_t Hq, int64_t Hkv, int64_t pa);
int ns_q35_dsp_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap,
                    int64_t pa, float* out, float* scratch);

int ns_q35_attn_masked_sj(ns_gpu* g, const float* q, int64_t qs, int64_t T, int64_t Hq, int64_t Hkv, int64_t p0, float* out, const uint32_t* mask, int64_t mw,
                          const int32_t* live, const int32_t* nlive, int64_t lstride, const void* rec, const void* rk, const void* rv, const void* sk,
                          const void* sv, const int32_t* sealed, int64_t R);
int ns_q35_attn_masked_packed(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                              int64_t cap, int64_t p0, float* out, const uint32_t* mask, int64_t mw, const int32_t* live, const int32_t* nlive, int64_t lstride);
int ns_q35_attn_masked_map(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                           int64_t cap, int64_t p0, float* out, const uint32_t* mask, int64_t mw, const int32_t* live, const int32_t* nlive, int64_t lstride,
                           const int32_t* kmap);
#ifdef __cplusplus
}
#endif
#endif
