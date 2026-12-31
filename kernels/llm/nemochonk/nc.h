/* nc.h: the nemochonk engine's kernels (Mistral NemoChonk: gated delta-product layers, MQA with a lightning indexer,
 * a latent MoE, three static hyper-connection streams; llama.cpp's src/models/nemochonk.cpp at c6d7b7c1b) and their C ABI,
 * bound by its crate by name (llm/nemochonk/src/ffi.rs). Plain kernels first: one block a unit of work, no tiling. The
 * dense products are the nemotronh engine's (nh.h: Q8_1 products, half expansions for cuBLAS); the routed experts are
 * this file's own int8 products, the host's (llm/nemochonk/src/cpu) bit for bit, so that where an expert is multiplied
 * does not change the answer. Float32 activations, row-major, queued on the GPU's stream; 0, or -1 with the reason in
 * ns_last_error. Types are ggml's codes: 11 Q3_K, 12 Q4_K. */
#ifndef NS_LLM_NEMOCHONK_H
#define NS_LLM_NEMOCHONK_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* ---- hyper-connections: 3 streams, rows x [T][C][3] (a channel's three values together, ggml's layout) ---- */
/* x[t][c][s] = e[t][c] */
int ns_llm_nemochonk_hc_init(ns_gpu* g, const float* e, float* x, int64_t T, int64_t C);
/* y [T][C] = rms_norm(sum_s w_s x[s]) * norm (the sum as ggml's dot of 3: float products, a double sum) */
int ns_llm_nemochonk_hc_read(ns_gpu* g, const float* x, float w0, float w1, float w2, const float* norm, float* y, int64_t T, int64_t C, float eps);
/* x[s] = sum_i mix[3 s + i] half(x[i]) + w_s u (mix: the F16 matrix's values; float products, a double sum, as ggml's
 * F16 product, which rounds its float operand to half) */
int ns_llm_nemochonk_hc_write(ns_gpu* g, float* x, const float* mix9, float w0, float w1, float w2, const float* u, int64_t T, int64_t C);

/* ---- the gated delta-product layers (H heads, keys of 128, values of 64, 3 updates a token) ---- */
/* the short conv + silu over the channels of three row sets (xq [T][cq], xk [T][ck], xv [T][cv], one after the other):
 * y [T][cq+ck+cv] = silu(sum_j w[c][j] in[t + j][c]) after the 3 rows of state [3][C] (oldest first; updated to the last 3) */
int ns_llm_nemochonk_conv(ns_gpu* g, const float* xq, const float* xk, const float* xv, float* state, const float* w, float* y, int64_t T, int64_t cq,
                          int64_t ck, int64_t cv);
/* as conv for 2..8 rows, also writing the state after each row r < T - 1 into snaps[r] (host array of T - 1 device pointers) */
int ns_llm_nemochonk_conv_snap(ns_gpu* g, const float* xq, const float* xk, const float* xv, float* state, const float* w, float* y, int64_t T, int64_t cq,
                               int64_t ck, int64_t cv, float* const* snaps);
/* from the conv's rows y [T][H 128 | 3 H 128 | 3 H 64]: q [T][H][128] and k [T][3][H][128] L2-normalized (eps inside the
 * root), v [T][3][H][64]; beta [T][3][H] = sigmoid(braw [T][3 H]); gdec [T][H] = softplus(alpha [T][H] + dtb) * a */
int ns_llm_nemochonk_gdp_prep(ns_gpu* g, const float* y, const float* alpha, const float* braw, const float* dtb, const float* a, float* q, float* k,
                              float* v, float* beta, float* gdec, int64_t T, int64_t H, float eps);
/* the scan: S [H][64][128] (a value column's 128 key weights together), per token: S *= exp(gdec); for u < 3:
 * S_j += k_u ((v_u[j] - S_j . k_u) beta_u); then o [T][H][64] = (S_j . q) / sqrt(128) */
int ns_llm_nemochonk_gdp_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* beta, const float* gdec, float* S, float* o,
                              int64_t T, int64_t H);
/* as gdp_scan for 2..8 rows, also writing S after each row r < T - 1 into snaps[r] (host array of T - 1 device pointers) */
int ns_llm_nemochonk_gdp_scan_snap(ns_gpu* g, const float* q, const float* k, const float* v, const float* beta, const float* gdec, float* S, float* o,
                                   int64_t T, int64_t H, float* const* snaps);
/* y [T][H][D] = rms_norm(o * silu(gate)) over each head's D values * w [H D] */
int ns_llm_nemochonk_gdp_out(ns_gpu* g, const float* o, const float* gate, const float* w, float* y, int64_t T, int64_t H, int64_t D, float eps);

/* ---- attention (one key / value head, no positions) and the lightning indexer ---- */
/* rows x [T][D] (xs floats apart) at positions p0.. into the half cache [cap][D] */
int ns_llm_nemochonk_cache_put(ns_gpu* g, const float* x, int64_t xs, void* cache, int64_t cap, int64_t p0, int64_t T, int64_t D);
/* out [T][H][D] = softmax(q . k scale) v over the keys row t (position p0 + t) sees: all of 0 .. p0 + t, or (sel not
 * null) the places sel[t][0 .. K) that are at most p0 + t. Caches half [cap][D]; D 256 */
int ns_llm_nemochonk_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, const int32_t* sel, int64_t K, float* out, int64_t T, int64_t H,
                          int64_t D, int64_t p0, float scale);
/* the same as attn with the selected rows gathered: row t's j-th key and value at ks / vs [t K + j][D] (sel still says
 * which are seen) */
int ns_llm_nemochonk_attn_staged(ns_gpu* g, const float* q, const void* ks, const void* vs, const int32_t* sel, int64_t K, float* out, int64_t T,
                                 int64_t H, int64_t D, int64_t p0, float scale);
/* a long context: key / value p in the ring kr, vr [M][256] at p % M when p >= split, else in the host's rows kh, vh
 * [p][256] (mapped). Into ks, vs [T][K][256]: the rows sel [T][K] names (those at most p0 + t) */
int ns_llm_nemochonk_kv_gather(ns_gpu* g, const int32_t* sel, int64_t K, int64_t T, const void* kr, const void* vr, int64_t M, int64_t split,
                               const void* kh, const void* vh, void* ks, void* vs, int64_t p0);
/* a prompt's attention over its selected keys (as attn with sel, another order of sums), rows where kv_gather finds
 * them; 16 heads of 256 */
int ns_llm_nemochonk_attn_sparse(ns_gpu* g, const float* q, const int32_t* sel, int64_t K, const void* kr, const void* vr, int64_t M, int64_t split,
                                 const void* kh, const void* vh, float* out, int64_t T, int64_t H, int64_t D, int64_t p0, float scale);
/* glm5next's top-k (sel [T][K]: the places of each row's K largest of score [T][n], rows ld apart, the lowest place first
 * among equals, written by place) for a few long rows: each row over many blocks. scratch: topk_big_scratch(T) bytes */
int64_t ns_llm_nemochonk_topk_big_scratch(int64_t T);
int ns_llm_nemochonk_topk_big(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K, void* scratch);
/* idx_score for long rows, 4 heads of 128 (four lanes a key: another order of sums) */
int ns_llm_nemochonk_idx_score4(ns_gpu* g, const float* q, const float* w, float ws, const void* keys, float* score, int64_t T, int64_t n, int64_t ld,
                                int64_t p0);
/* score [T][n] (rows ld apart) = sum_h max(q[t][h] . key j, 0) (w[t][h] ws) over the half keys [n][D]; -inf past p0 + t */
int ns_llm_nemochonk_idx_score(ns_gpu* g, const float* q, const float* w, float ws, const void* keys, float* score, int64_t T, int64_t H, int64_t D,
                               int64_t n, int64_t ld, int64_t p0);

/* ---- the MoE ---- */
/* logits [T][E] -> ids [T][K], w [T][K]: p = sigmoid(logit); the K largest of p + bias (the lower index on a tie);
 * w = p / max(sum of the K p, 6.103515625e-5) * scale. E up to 1024, K up to 32 */
int ns_llm_nemochonk_route(ns_gpu* g, const float* logits, const float* bias, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K, float scale);
/* x [n] = relu(16 tanh(x / 16))^2 in place, the host's tanh (cpu::act) bit for bit */
int ns_llm_nemochonk_act(ns_gpu* g, float* x, int64_t n);
/* rows x [T][n] (n a multiple of 256) as int8 a block of 256: d = amax / 127, q = rint(x 127 / amax) (0 where amax is 0) */
int ns_llm_nemochonk_q8k(ns_gpu* g, const float* x, int8_t* q, float* d, int64_t T, int64_t n);
/* the experts' int8 products (types Q3_K, Q4_K): tile i = (first entry, count up to 8) of entries that share a matrix,
 * read once for them; entry e multiplies the matrix [rows][cols] at wptrs[e] (a device array of addresses) by int8
 * activation row arow[e] of q / d (rows of cols, cols / 256 scales): y [entries][rows]. A block's sum in integers,
 * then d_a (d_w isum) for Q3_K, d_a (d_w isc - dmin_w imin) for Q4_K, the blocks added in order: the host's bits */
int ns_llm_nemochonk_xmv(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, const int32_t* arow, const int8_t* q,
                         const float* d, float* y, int64_t rows, int64_t cols);
/* out [T][C] = sum over k < K of w[t K + k] y[at[t K + k]] (rows of C), k in order */
int ns_llm_nemochonk_combine(ns_gpu* g, const float* y, const int32_t* at, const float* w, float* out, int64_t T, int64_t K, int64_t C);
/* a prompt pass's attention through products. P [R][ld] half = softmax(S [R][ld] scale) by row, row r a head of token
 * r / H at position pos0 + r / H: keys past it, at n.. and (sel [R/H][K] nullable) not selected are 0 */
int ns_llm_nemochonk_att_soft(ns_gpu* g, const float* S, void* P, int64_t R, int64_t H, int64_t n, int64_t ld, int64_t pos0, const int32_t* sel, int64_t K,
                              float scale);
/* dst [D][ld] half = src [n][D]^T, zeros at columns n..ld */
int ns_llm_nemochonk_tr_h(ns_gpu* g, const void* src, void* dst, int64_t n, int64_t D, int64_t ld);
/* score [T][ld] = sum_h relu(S [T][H][ld]) (w [T][H] ws); -inf at n.. and past each row's position pos0 + t */
int ns_llm_nemochonk_idx_red(ns_gpu* g, const float* S, const float* w, float ws, float* score, int64_t T, int64_t H, int64_t n, int64_t ld, int64_t pos0);
/* y [T][R] = x [T][C] W^T, W [R][C] float32 (cuBLAS, float32 sums): a prompt pass's router */
int ns_llm_nemochonk_mm_f32(ns_gpu* g, const float* W, const float* x, float* y, int64_t T, int64_t R, int64_t C);
/* dst row pos[k] = src row k, n rows of D floats (src may be mapped host memory) */
/* y [T][R] = W [R][C] (halves) . x [T][C] float, T at most 8 (NS_NC_ROUTER=f16) */
int ns_llm_nemochonk_gemv_h(ns_gpu* g, const void* W, const float* x, float* y, int64_t T, int64_t R, int64_t C);
int ns_llm_nemochonk_rows_put(ns_gpu* g, const float* src, const int32_t* pos, int64_t n, int64_t D, float* dst);
/* y [n] = float(x [n]) (an int32 table tapped as floats) */
int ns_llm_nemochonk_i2f(ns_gpu* g, const int32_t* x, float* y, int64_t n);
/* y [n] = a [n] + b [n] */
int ns_llm_nemochonk_add2(ns_gpu* g, const float* a, const float* b, float* y, int64_t n);

/* vision.cu: the vision tower (Pixtral, float32). y [M][N] (rows ldy apart) = alpha x [M][K] . W^T + beta y, W [N][K]
 * (wt 0) or [K][N] (wt 1); batch b at x + b sx, W + b sw, y + b sy (floats); cuBLAS float32 with the workspace ws */
int ns_llm_nemochonk_v_gemm(ns_gpu* g, int64_t batch, int64_t M, int64_t N, int64_t K, const float* x, int64_t ldx, int64_t sx, const float* w,
                            int64_t ldw, int64_t sw, int wt, float* y, int64_t ldy, int64_t sy, float alpha, float beta, void* ws, int64_t ws_bytes);
/* d [n] = s [n] (bfloat16) as float32 */
int ns_llm_nemochonk_v_bf16(ns_gpu* g, const void* s, float* d, int64_t n);
/* y [rows][c] += b (nullable); act 1: GELU (erf), 2: GELU (tanh) */
int ns_llm_nemochonk_v_bias(ns_gpu* g, float* y, const float* b, int64_t rows, int64_t c, int act);
/* Pixtral's 2D rotation of q [N][ldq] in place and k [N][ldk] into kc [H][N][128]; patch n at row n / n_w, column n % n_w */
int ns_llm_nemochonk_v_rope(ns_gpu* g, float* q, int64_t ldq, const float* k, int64_t ldk, float* kc, int64_t N, int64_t H, int64_t n_w, float theta);
/* s [rows][n] = softmax(s * scale) by row */
int ns_llm_nemochonk_v_softmax(ns_gpu* g, float* s, int64_t rows, int64_t n, float scale);
/* gate [n] = silu(gate) * up */
int ns_llm_nemochonk_v_silu_mul(ns_gpu* g, float* gate, const float* up, int64_t n);

/* the DFlash2 drafter (dflash.cu): drafts only */
/* y [T][C] = w0 x[..][0] + w1 x[..][1] + w2 x[..][2] of the streams x [T][C][3] */
int ns_llm_nemochonk_df_tap(ns_gpu* g, const float* x, float w0, float w1, float w2, float* y, int64_t T, int64_t C);
/* out[t][c] = sum over taps k < K, k <= t of (base[side][k][c] + dyn[t][side][k][c / G]) * in[t - k][c] (one block of T rows) */
int ns_llm_nemochonk_df_conv(ns_gpu* g, const float* in, const float* dyn, int64_t dld, const float* base, int side, float* out, int64_t T, int64_t C,
                             int64_t G, int64_t K);
/* NeoX rotation of x [T][H][D] in place at positions p0 + t */
int ns_llm_nemochonk_df_rope(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t D, int64_t p0, float theta);
/* rows x [T][D] into the half ring cache [cap][D] at (p0 + t) % cap */
int ns_llm_nemochonk_df_put(ns_gpu* g, const float* x, void* cache, int64_t cap, int64_t p0, int64_t T, int64_t D);
int64_t ns_llm_nemochonk_df_attn_scratch(int64_t T, int64_t H, int64_t KVH, int64_t nctx, int64_t chunk);
/* q [T][H][128] against the cache's rows lo..hi (ring of cap, [cap][KVH][128] half) and the block's own kb, vb [T][KVH][128], not causal */
int ns_llm_nemochonk_df_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t cap, int64_t lo, int64_t hi, const float* kb,
                             const float* vb, float* out, int64_t T, int64_t H, int64_t KVH, float scale, float* scratch, int64_t chunk);
/* (measurement) the stream waits until the mapped host word flag (device view) holds seq */
int ns_llm_nemochonk_gate(ns_gpu* g, const void* flag, uint32_t seq);

#ifdef __cplusplus
}
#endif
#endif
