/* silo.h: the deepseek41 engine's silo - kernels tuned for DeepSeek-V4.1's prompt passes (dist/silo/libnextcuda-deepseek41.so,
 * one library for every card, opened by the engine at load; without it, or with NS_SILO=0, the engine runs on its own
 * kernels in the llm library, ds41.h).
 *
 * pgemm.cu: a prompt pass's dense products on the tensor cores. The quants go to the MMA as half, exactly (Q8_0's
 * int8, Q5_K's 0..31), and each 32 of a row's inputs keeps its scale (and Q5_K its minimum) in float32, applied to the
 * float32 sums of that 32; the activations go as two halves, the value rounded and what that left (about 22 bits of
 * the float32). Not the same bits as ds41.h's products (those sum in another order): for passes of many rows only - a
 * decode step and a draft's check stay on the engine's own kernels' arithmetic, so that they agree with each other bit for
 * bit. */
#ifndef NS_DS41S_SILO_H
#define NS_DS41S_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* whether ns_ds41s_mm takes a matrix type (8 Q8_0, 13 Q5_K) of `cols` columns */
int ns_ds41s_mm_supported(int type, int64_t cols);
/* y [T][ys] (rows of `rows` written) = the matrix w [rows][cols] (rows rowb bytes apart) . x [T][xs] (cols read);
 * x 16-byte aligned rows */
int ns_ds41s_mm(ns_gpu* g, int type, const void* w, int64_t rowb, const float* x, int64_t xs, float* y, int64_t ys, int64_t rows, int64_t cols, int64_t T);

/* dec.cu: a one-row pass's product, the same bits as the engine's (ds41.h ns_llm_deepseek41_mv with one column), the
 * weights' bytes read in words. Whether it takes a type (0 F32, 8 Q8_0, 13 Q5_K) of `cols` columns */
int ns_ds41s_mv1_supported(int type, int64_t cols);
/* y[r] = w[r] . x, r < rows (rows rowb bytes apart); w and x 16-byte aligned */
int ns_ds41s_mv1(ns_gpu* g, int type, const void* w, int64_t rowb, const float* x, float* y, int64_t rows, int64_t cols);
/* n (1 to NS_DS41S_MANY) such products of one type and column count in one launch: product i the matrix w[i] (rows[i]
 * rows rowb[i] bytes apart) . x[i] into y[i] - a decode layer's o_a groups, its q_a and kv, its shared expert's gate
 * and up */
#define NS_DS41S_MANY 8
int ns_ds41s_mv1_many(ns_gpu* g, int type, int n, const void* const* w, const int64_t* rowb, const float* const* x, float* const* y, const int64_t* rows, int64_t cols);
/* a few rows (a draft's check: 2 to 8 columns): n (1 to NS_DS41S_MANY) products as ns_ds41s_mv1_many's, each with ncols
 * columns - y[i][c * ys[i] + r] = w[i][r] . x[i][c * xs[i] + :] - every (row, column) the same bits as ns_ds41s_mv1 and
 * as ns_llm_deepseek41_mv; the weights decoded once for the columns. Types and alignment as ns_ds41s_mv1 (xs a multiple of 4).
 * NS_DS41S_MVN_U: pieces of a row read ahead (default 1, or 2); NS_DS41S_MVN_R: rows a warp (1, 2 or 4; default by the columns);
 * NS_DS41S_MVN_SMEM: the fewest columns whose activations go through shared memory, a block's 8 warps reading them once (default 0: never) */
int ns_ds41s_mvn_many(ns_gpu* g, int type, int n, const void* const* w, const int64_t* rowb, const float* const* x, const int64_t* xs, float* const* y,
                      const int64_t* ys, const int64_t* rows, int64_t cols, int64_t ncols);
/* ns_ds41s_mv1_many in one of its variants, the same bits (for NS_DS41_MV_BENCH): cfg = U | R << 4 | W << 8 | S << 12 - a
 * warp R rows, U pieces loaded ahead, W warps a block, S Q8_0 through shared memory; 0 the default */
int ns_ds41s_mv1_cfg(ns_gpu* g, int cfg, int type, int n, const void* const* w, const int64_t* rowb, const float* const* x, float* const* y, const int64_t* rows, int64_t cols);

/* attn.cu: the attention of a pass of a few rows (1 to 15: a decode step, a draft's check), the same bits as ds41.h's
 * ns_llm_deepseek41_attend (its attend_k), the same arguments; 512 threads a row's head in place of 128 */
int ns_ds41s_attend_supported(int64_t T, int64_t H, int64_t D, int64_t window, int64_t K);
int ns_ds41s_attend(ns_gpu* g, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K, const float* sinks,
                    float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale);

/* ns_ds41s_attend in one of its variants, the same bits (for NS_DS41_MV_BENCH): cfg = HG | E << 4 | L << 8 - HG heads a
 * block, E the exponentials by all the threads first, L the keys read as global loads; 0 the default */
int ns_ds41s_attend_cfg(ns_gpu* g, int cfg, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                        const float* sinks, float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale);

/* ns_ds41s_attend_cfg's variant hg (1, 2 or 4 heads a block; 4: window + K at most 1024) with the output's inverse rope folded in: the same bits as
 * the attention and then ns_llm_deepseek41_rope (inverse, dims [D - n_dims, D) of each head, positions pos0 + t); D 512 */
int ns_ds41s_attend_rope(ns_gpu* g, int hg, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                         const float* sinks, float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale, int64_t n_dims,
                         float theta_scale, float freq_scale, float ext_factor, float corr0, float corr1, float mscale);

/* idx.cu: the indexer's scores of a pass of a few rows (1 to 15), the same bits as ds41.h's ns_llm_deepseek41_idx_score
 * (its idx_score_k) and its arguments; a warp a key, a lane a head (H <= 32, D <= 128) */
int ns_ds41s_idx_score_supported(int64_t T, int64_t H, int64_t D, int64_t blk);
int ns_ds41s_idx_score(ns_gpu* g, const float* iq, const float* w, const float* keys, int64_t ks, int64_t koff, float* score, int64_t T, int64_t H, int64_t D,
                       int64_t n, int64_t ld, int64_t pos0, int64_t ratio, const int32_t* cand, int64_t nc, int64_t blk);

/* prep.cu: the attention projections' small steps of a pass of a few rows (1 to 15), the same bits as the engine's
 * launches they replace. qkv_norm: ns_llm_deepseek41_rms_norm in place on qr [T][cq] (weights wq) and on kv [T][d]
 * (weights wkv), one launch. qkv_rope: ns_llm_deepseek41_rope on q [T][H][D] and kv [T][D] (dims [D - n_dims, D) of
 * each head, positions pos0 + t, not inverse) and then ns_llm_deepseek41_window_put of kv into ring [cap][D], one launch */
int ns_ds41s_qkv_norm(ns_gpu* g, float* qr, const float* wq, int64_t cq, float* kv, const float* wkv, int64_t d, int64_t T, float eps);
int ns_ds41s_qkv_rope(ns_gpu* g, float* q, int64_t H, float* kv, float* ring, int64_t cap, int64_t T, int64_t D, int64_t n_dims, int64_t pos0, float theta_scale,
                      float freq_scale, float ext_factor, float corr0, float corr1, float mscale);

/* d2h.cu: bytes from the card (src) into pinned host memory (dst_pinned) on the GPU's stream, then waited for: blocking 0
 * by cudaStreamSynchronize (as ns_copy_from and ns_sync), 1 by an event made with cudaEventBlockingSync (the thread
 * sleeps). An error leaves the copy perhaps queued: the caller syncs the GPU before the memory is used again */
int ns_ds41s_read_wait(ns_gpu* g, void* dst_pinned, const void* src, size_t bytes, int blocking);
/* d2h.cu: as ns_ds41s_read_wait, but asleep for sleep_ns from the call's start (CLOCK_MONOTONIC, the calling thread's timer
 * slack set to 1 ns) unless the copy is done already, then spinning (cudaEventSynchronize of an ordinary event) */
int ns_ds41s_read_hybrid(ns_gpu* g, void* dst_pinned, const void* src, size_t bytes, int64_t sleep_ns);

#ifdef __cplusplus
}
#endif
#endif
