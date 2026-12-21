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

#ifdef __cplusplus
}
#endif
#endif
