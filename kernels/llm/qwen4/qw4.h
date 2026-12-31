/* qw4.h: the qwen4 engine's own kernels (qw4.cu), bound by name by llm/qwen4/src/ffi.rs - Qwen4-35B-A3B
 * (transformers' qwen4_moe, the Qwen4-Exp architecture): the hyper-connections (four residual streams read through a
 * low-rank gate and written back with per-stream weights), the per-layer n-gram embedding (PLE), the softmax router
 * and its NVFP4 experts read through a table of addresses (VRAM or mapped host memory), the gated DeltaNet's sigmoid
 * output gate and the QSA indexer's compressed keys and selection. The rest (the delta-rule scan, the attention, the
 * products of the stored blocks) are the qwen35, nemotronh and inkling2 engines'. Float32 activations, row-major,
 * every launch on the GPU's stream; 0, or -1 with the reason in ns_last_error. */
#ifndef NS_QW4_H
#define NS_QW4_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* ---- decode products ---- */
/* y [T][n_out] = W [n_out][n_in] . x [T][n_in] for T at most 16 float32 rows (the inputs not rounded): F32 (0), BF16 (30)
 * Q8_0 (8) or Q6_K (14); a warp a row, or a block a row for a short, wide matrix */
int ns_qw4_mv_supported(int type, int64_t n_in);
int ns_qw4_mv(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T);

/* the same with an epilogue (split >= 0): rows below split silu(s v), the others 2 sigmoid(s v) */
int ns_qw4_mv_ep(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split, float s);
/* a hyper-connection read's end for one row: out [C] = mean over s of sigmoid(W[s C + c] . low) x nrm[s C + c], W [G C][rank] */
int ns_qw4_hc_upmix(ns_gpu* g, int type, const void* w, const float* low, const float* nrm, float* out, int64_t C, int64_t rank, int64_t G);
/* the DeltaNet's q / k / v of rows cv [T][2 Hk d + Hv d] (cs floats apart): q, k L2-normalized (eps inside the root)
 * and expanded to the value heads (h reads h % Hk), v copied - qx, kx, vx [T][Hv][d] */
int ns_qw4_gdn_unpack(ns_gpu* g, const float* y, int64_t ys, const float* bab, int64_t bs, float* q2, float* b2, float* eg, const float* dt, const float* a,
                      int64_t T, int64_t ch, int64_t hv, int64_t d);
int ns_qw4_gdn_prep(ns_gpu* g, const float* cv, int64_t cs, float* qx, float* kx, float* vx, int64_t T, int64_t Hk, int64_t Hv, int64_t d, float eps);

/* ---- element-wise and norms ---- */
/* y [rows][G][C] = x / rms(x over each group of C) * w[g * C + c] (w nullable: 1); y may be x */
int ns_qw4_rms_groups(ns_gpu* g, const float* x, const float* w, float* y, int64_t rows, int64_t G, int64_t C, float eps);
/* x [n] in place: mode 0 silu(s x), 1 sigmoid(s x), 2 2 sigmoid(s x) */
int ns_qw4_act(ns_gpu* g, float* x, int64_t n, int mode, float s);
/* dst [T][G][C] = src [T][C] repeated G times */
int ns_qw4_repeat(ns_gpu* g, const float* src, float* dst, int64_t T, int64_t G, int64_t C);

/* ---- hyper-connections ---- */
/* the read: out [T][C] = mean over s of sigmoid(u[t][s][c]) x nrm[t][s][c] */
int ns_qw4_hc_mix(ns_gpu* g, const float* u, const float* nrm, float* out, int64_t T, int64_t G, int64_t C);
/* the write: x [T][G][C] += o [T][C] x inj [T][G] */
int ns_qw4_hc_add(ns_gpu* g, float* x, const float* o, const float* inj, int64_t T, int64_t G, int64_t C);

/* ---- gated DeltaNet ---- */
/* y [T][H][d] = rms_norm(o) * w * act(z), per head (z rows zs floats apart); act sigmoid (mode 1) or silu (mode 0) */
int ns_qw4_gdn_out(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps,
                   int mode);

/* ---- the MoE ---- */
/* logits [T][E] -> each row's K largest (the lowest index on a tie): ids [T][K]; w [T][K] their softmax probabilities,
 * divided by the K's sum when norm (E at most 1024) */
int ns_qw4_route(ns_gpu* g, const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K, int norm);
/* NVFP4 experts (ggml's NVFP4 blocks: 64 values, four UE4M3 scales then 32 bytes of E2M1 codes) through a table of
 * addresses. Entry j: an expert's blob at ptrs[j] (device or mapped host memory) - its gate rows [F][H] at 0, up rows
 * at up_off, down rows [H][F] at down_off, the FP32 matrix scales {gate, up, down} at scale_off - and its rows: cnt[j]
 * (at most 16) of x's rows tok[beg[j] + i], written to slot[beg[j] + i].
 * gate_up: act [slots][F] = silu(s_gate W_gate . x) * (s_up W_up . x)
 * down:    y [slots][H] = s_down W_down . act[slot] */
int ns_qw4_moe_gate_up(ns_gpu* g, const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* tok, const int32_t* slot,
                       int64_t n_entries, const float* x, float* act, int64_t H, int64_t F, int64_t up_off, int64_t scale_off);
int ns_qw4_moe_down(ns_gpu* g, const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* slot, int64_t n_entries,
                    const float* act, float* y, int64_t H, int64_t F, int64_t down_off, int64_t scale_off);
/* the entries of a few rows without the host: pair p = t K + k is entry p - expert ids[p]'s blob table[ids[p]] (table:
 * E device addresses), row t, slot p; counts (nullable) [E] += 1 for each pair (the expert profile) */
int ns_qw4_moe_pairs_ud(ns_gpu* g, const int32_t* ids, const uint64_t* table, const void** ptrs, int32_t* beg, int32_t* cnt, int32_t* tok, int32_t* slot,
                        int64_t T, int64_t K, int32_t* counts, uint64_t* pu, int64_t up_off, uint64_t* pd, int64_t down_off);
int ns_qw4_moe_pairs(ns_gpu* g, const int32_t* ids, const uint64_t* table, const void** ptrs, int32_t* beg, int32_t* cnt, int32_t* tok, int32_t* slot,
                     int64_t T, int64_t K, int32_t* counts);
/* a grouped expert's rows: y [n][2F] (gate | up) -> half silu(gate) x up [n][F] */
int ns_qw4_swiglu_rows_half(ns_gpu* g, const float* y, void* out, int64_t n, int64_t F);
/* dst row slot[i] = src row i (rows of C floats) */
int ns_qw4_scatter_rows(ns_gpu* g, const float* src, const int32_t* slot, float* dst, int64_t n, int64_t C);
/* dst [n] = src [n] + off: a table of addresses moved to another matrix of the same blobs */
int ns_qw4_ptr_offset(ns_gpu* g, const uint64_t* src, uint64_t* dst, int64_t n, int64_t off);
/* the layer's output into the streams: v = sum_k w[t][k] e[t K + k] + sigmoid(shg[t]) sh[t] (sh nullable: no shared
 * expert) + extra[t] (nullable: the experts the CPU computed, weighted); x [T][G][C] += v x inj [T][G] */
int ns_qw4_moe_finish(ns_gpu* g, float* x, const float* e, const float* w, const float* sh, const float* shg, const float* inj, const float* extra, const int32_t* has, int64_t T,
                      int64_t K, int64_t G, int64_t C);
/* the CPU's experts through a ring: ids [n], weights [n] and rows [nx] into pinned dst (its device address), then
 * *posted = seq; and a one-thread wait until *done >> 1 == seq (or *abort, or ~10 s), *has = done & 1 (device memory) */
/* seqp: the pass's number, read when the kernel runs (pinned host memory the host sets before a launch: a kept graph's
 * replay posts the pass it runs for) */
int ns_qw4_ring_post(ns_gpu* g, const int32_t* ids, const float* w, const float* x, void* dst, int64_t n, int64_t nx, uint32_t* posted, const uint32_t* seqp);
int ns_qw4_ring_wait(ns_gpu* g, const uint32_t* done, const uint32_t* abort, const uint32_t* seqp, int32_t* has);

/* ---- the per-layer n-gram embedding ---- */
/* gv [T][G][C] = sigmoid(sgn(a) sqrt(max(|a|, 1e-6))) v[t] with a = (kn[t][s] . qn[t][s]) / sqrt(C) */
int ns_qw4_ple_gate(ns_gpu* g, const float* kn, const float* qn, const float* v, float* gv, int64_t T, int64_t G, int64_t C);
/* the dilated causal short convolution: x [T][D] += gv + silu(sum_j w[c][j] in[t - (k - 1 - j) dil]) over in = gvn
 * after the state (state [(k - 1) dil][D], oldest first, updated to the last rows; old: as many floats of scratch);
 * w [D][k] */
int ns_qw4_ple_state(ns_gpu* g, const float* gvn, const float* old, float* state, int64_t T, int64_t D, int64_t L);
int ns_qw4_add_bcast(ns_gpu* g, float* x, const float* e, int64_t T, int64_t G, int64_t C);
/* each row's draw (temperature, top-p, a uniform a position from the seed: inkling2's ns_ink2_sample's), the row passes over many blocks */
/* The DeltaNet scan of a prompt pass (ns_q35_kda_scan's contract with one decay a head - gate [T][H][d], each head's d
 * copies - and no snapshots): the next row's operands fetched during this row, four columns' warp sums at once.
 * S [H][d][d] value first, updated; o [T][H][d]. d 128 */
int ns_qw4_gdn_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* eg, const float* beta, float* S, float* o,
                     int64_t T, int64_t H, int64_t d);
int ns_qw4_sample(ns_gpu* g, const float* x, int32_t* out, int64_t T, int64_t n, float temp, float top_p, uint64_t seed, int64_t pos0);
int ns_qw4_argmax(ns_gpu* g, const float* x, int64_t T, int64_t n, int* out);
int ns_qw4_ple_conv(ns_gpu* g, float* x, const float* gv, const float* gvn, float* state, float* old, const float* w, int64_t T, int64_t D, int k,
                    int dil);

/* ---- the QSA indexer ---- */
/* compressed keys of the groups [g0, g1): ck [g][d] = rope(rms_norm(mean of the group's raw keys) * w) at the group's
 * first position; raw [pos][d] float32; rotate-half over the first n_rot features (theta) */
int ns_qw4_idx_compress(ns_gpu* g, const float* raw, void* ck, const float* w, int64_t g0, int64_t g1, int64_t gsz, int64_t d, float eps,
                        int64_t n_rot, float theta);
/* As ns_qw4_idx_compress with each group's rotation at its first cell's M-RoPE position (a picture's cells): ppos
 * [3][g1 - g0] int32 on the GPU, pair k by section k % 3 (Qwen4's interleaved sections 11 / 11 / 10); ring > 0: the raw
 * keys a ring of that many rows (NS_QW4_KV=sjk4, as ns_qw4_idx_compress_ring) */
int ns_qw4_idx_compress_pos(ns_gpu* g, const float* raw, void* ck, const float* w, int64_t g0, int64_t g1, int64_t gsz, int64_t d, float eps,
                            int64_t n_rot, float theta, int64_t ring, const int32_t* ppos);
/* the scores of rows q [T][Hi][d] (qs floats apart) against the compressed keys ck [ng][d]: s [T][ng] = sum over heads
 * of relu(q . ck) / sqrt(d), the groups row t cannot see (complete groups only: g < (p0 + t + 1) / gsz) -inf */
int ns_qw4_idx_scores(ns_gpu* g, const float* q, int64_t qs, const void* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t p0,
                      int64_t gsz);
/* each row's selection: the k largest finite scores of s [T][ng] (the lower index on a tie), expanded to their tokens,
 * then the row's own unfinished group: idx [T][cap_idx] ascending token positions, n [T] how many (cap_idx at least
 * k gsz + gsz - 1); scratch: ns_qw4_idx_select_scratch bytes */
size_t ns_qw4_idx_select_scratch(int64_t T, int64_t ng);
int ns_qw4_idx_select(ns_gpu* g, const float* s, int32_t* idx, int32_t* n, int64_t T, int64_t ng, int64_t k, int64_t p0, int64_t gsz, int64_t cap_idx,
                      void* scratch);
/* attention of rows q [T][Hq][D] (qs floats apart) over the keys each row selected (idx / n as ns_qw4_idx_select made
 * them) of a half cache [Hkv][cap][D]: out [T][Hq][D], scale 1/sqrt(D) */
int ns_qw4_sparse_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* idx, const int32_t* n, int64_t cap_idx,
                       float* out, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap);

/* The device-position variants (a decode pass's graph replayed as it is, the position in *p0d): the indexer's steps
   (ng: a bucket's groups, the scores' stride), a copy into row *p0d, and *p = v in stream order. */
int ns_qw4_idx_compress_dp(ns_gpu* g, const float* raw, void* ck, const float* w, int64_t T, int64_t gsz, int64_t d, float eps, int64_t n_rot,
                           float theta, const int64_t* p0d);
int ns_qw4_idx_scores_dp(ns_gpu* g, const float* q, int64_t qs, const void* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t gsz,
                         const int64_t* p0d);
int ns_qw4_idx_select_dp(ns_gpu* g, const float* s, int32_t* idx, int32_t* n, int64_t T, int64_t ng, int64_t k, int64_t gsz, int64_t cap_idx,
                         const int64_t* p0d);
int ns_qw4_copy_at(ns_gpu* g, float* dst, const float* src, int64_t n, int64_t row, const int64_t* p0d);
int ns_qw4_set_i64(ns_gpu* g, int64_t* p, int64_t v);
/* n bytes src -> dst by a kernel (src may be mapped host memory: no copy engine), both 16-byte aligned */
int ns_qw4_copy_bytes(ns_gpu* g, void* dst, const void* src, int64_t n);
int ns_qw4_mv_ep_sl(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split, float s);
int ns_qw4_hc_read2(ns_gpu* g, const void* gw, const void* uw, const float* x, const float* nw, float* low, int64_t ls, float* ip, int64_t ni, float* mixed,
                    int64_t os, float* scratch, int64_t n_out, int64_t T, int64_t split, float s, float eps);
int ns_qw4_hc_read_fused(ns_gpu* g, const void* gw, const void* uw, const float* x, const float* nw, float* low, float* mixed, float* scratch,
                         unsigned* cnt, int64_t n_out, int64_t T, int64_t G, int64_t C, int64_t rank, int64_t split, float s, float eps);
int ns_qw4_hc_upmix_rows(ns_gpu* g, int type, const void* w, const float* low, int64_t ls, const float* nrm, int64_t ns, float* out, int64_t os,
                         int64_t T, int64_t C, int64_t rank, int64_t G);
int ns_qw4_argmax_p(ns_gpu* g, const float* x, int64_t n, int* out);
int ns_qw4_q4_0_cols(ns_gpu* g, const float* cols, int64_t n_rows, const int* ids, int64_t n_sel, void* out, int64_t row_bytes, int64_t cb);
int ns_qw4_draft_head_q4_0(ns_gpu* g, int ty, const void* head, int64_t cols, const int* ids, int64_t n_sel, void* out);
int ns_qw4_eh_concat(ns_gpu* g, const float* a, const float* b, float* out, int64_t T, int64_t G, int64_t C, int swap);
int64_t ns_qw4_sj_rec_bytes(void);
int ns_qw4_sj_seal(ns_gpu* g, const void* rk, const void* rv, int64_t R, void* rec, int64_t ngmax, int32_t* sealed, int64_t Hkv, int64_t p0, const int64_t* p0d,
                   int64_t maxg, int64_t tail, void* hdr, int32_t* pmap);
int ns_qw4_sj_store(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t R, int64_t p0, const int64_t* p0d,
                    void* rk, void* rv, void* sk, void* sv);
int ns_qw4_sj_gather(ns_gpu* g, const void* rec, const void* rk, const void* rv, int64_t R, const void* sk, const void* sv, const int32_t* sealed, int64_t Hkv,
                     const int32_t* idx, const int32_t* nsel, int64_t cap_idx, int64_t T, uint32_t* bits, int64_t n, int64_t cap, void* ok, void* ov);
int ns_qw4_copy_ring(ns_gpu* g, float* dst, const float* src, int64_t n, int64_t row, int64_t ring, int64_t p0, const int64_t* p0d);
int ns_qw4_idx_compress_ring(ns_gpu* g, const float* raw, void* ck, const float* w, int64_t g0, int64_t g1, int64_t T, int64_t gsz, int64_t d, float eps,
                             int64_t n_rot, float theta, int64_t ring, const int64_t* p0d);
int ns_qw4_sj_rot(ns_gpu* g, float* x, int64_t rs, int64_t T, int64_t H);
int ns_qw4_sparse_attn_sj(ns_gpu* g, const float* q, int64_t qs, const int32_t* idx, const int32_t* n, int64_t cap_idx, float* out, int64_t T, int64_t Hq,
                          int64_t Hkv, const void* rec, const void* rk, const void* rv, const void* sk, const void* sv, const int32_t* sealed, int64_t R,
                          const void* hdr, void* pool, int32_t* pmap, int32_t* owner, int32_t* stamp, int32_t* st, int64_t P);
int ns_qw4_sparse_rows(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* idx, const int32_t* n, int64_t cap_idx, float* out,
                       int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap);
int ns_qw4_sj_union(ns_gpu* g, const int32_t* idx, const int32_t* nsel, int64_t cap_idx, int64_t T, int64_t n, uint32_t* u, int32_t* cbase, int32_t* count,
                    int32_t* idx2);
int ns_qw4_sj_gather_union(ns_gpu* g, const void* rec, const void* rk, const void* rv, int64_t R, const void* sk, const void* sv, const int32_t* sealed,
                           int64_t Hkv, const uint32_t* u, const int32_t* cbase, int64_t n, int64_t C, int64_t cap, void* ok, void* ov);
int ns_qw4_sj_tiles(ns_gpu* g, const int32_t* idx, const int32_t* nsel, int64_t cap_idx, int64_t T, int64_t n, int32_t* tflag, int32_t* kmap, int32_t* count);
int ns_qw4_sj_gather_tiles(ns_gpu* g, const void* rec, const void* rk, const void* rv, int64_t R, const void* sk, const void* sv, const int32_t* sealed,
                           int64_t Hkv, const int32_t* tflag, const int32_t* kmap, int64_t n, int64_t cap, void* ok, void* ov);
#ifdef __cplusplus
}
#endif
#endif
