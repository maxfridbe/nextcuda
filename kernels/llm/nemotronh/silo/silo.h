/* silo.h: the nemotronh engine's silo (dist/silo/libnextcuda-nemotronh.so, one library for every card, opened by the
 * engine at load for each GPU; without it the engine runs on its own kernels in the kind's library, nh.h). What it has:
 * attention of any length (the shared kernel keeps a row's scores in shared memory: 12,288 keys at most), first tuned
 * for Nemotron-Labs Cascade-3 (Nemotron 3 Nano's 30B-A3B: 32 query heads over 2 key heads of 128). */
#ifndef NS_NHS_SILO_H
#define NS_NHS_SILO_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* The key splits a pass of T rows over kv keys takes (a decode row's keys split so the card is busy; a prompt's rows
 * one split each when there are enough of them), and the scratch they take (bytes) */
int64_t ns_nhs_attn_splits(ns_gpu* g, int64_t T, int64_t Hkv, int64_t kv);
size_t ns_nhs_attn_scratch(int64_t T, int64_t Hq, int64_t D, int64_t splits);
/* Causal attention, no positions (nh.h's ns_nh_attn: the same arguments and layout - q [T][qs] the rows' query heads,
 * kc / vc [Hkv][cap][D] half with the rows already stored at p0.., out [T][Hq][D]; scaled by 1/sqrt(D)), for any number
 * of keys: a block a (row, key head, split) takes the query heads of its key head together, the keys in tiles through
 * shared memory, the softmax online; the splits merged after. scratch: ns_nhs_attn_scratch's bytes. */
int ns_nhs_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D,
                int64_t cap, int64_t p0, float* out, void* scratch, int64_t splits);

/* Single-token decode KV store + split attention reading p0 from device memory (*p0_dev), so the entire decode pass
 * can replay a static CUDA graph without re-capturing on every token. */
int ns_nhs_attn_dec_pos(ns_gpu* g, const float* q, const float* k, const float* v, void* kc, void* vc, int64_t Hq, int64_t Hkv, int64_t D,
                        int64_t cap, const int64_t* p0_dev, float* out, void* scratch, int64_t splits);

/* Grouped tensor-core prompt MoE GEMM: all experts' tiles in one launch, decoding weights straight into shared memory
 * as half. wptrs[gi] -> expert weight matrix [N][K] in GGUF `type`; x [m][K] half; y [m][N] float32; tiles [ntiles][3]
 * holding (group_idx, first_row, n_rows) with n_rows <= 64. */
int ns_nhs_moe_prompt_supported(int type, int64_t N, int64_t K);
int ns_nhs_moe_prompt(ns_gpu* g, int type, const unsigned long long* wptrs, int64_t N, int64_t K, const void* x, float* y, const int32_t* tiles,
                      int64_t ntiles);

#ifdef __cplusplus
}
#endif
#endif
