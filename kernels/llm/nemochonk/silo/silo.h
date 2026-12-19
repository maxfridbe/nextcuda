/* silo.h: the nemochonk engine's silo - its kernels tuned (dist/silo/libnextcuda-nemochonk.so, one library for every
 * card, opened by the engine at load; without it, or with NS_SILO=0, the engine runs on its own kernels, nc.h).
 *
 * xmv.cu: the routed experts' int8 products, the same bits as nc.h's ns_llm_nemochonk_xmv (the same per-block integer
 * sums and floats, the blocks added in order), the tile's entry count and the row's block count known to the kernel so
 * that a decode pass (one entry a tile) does not run the loops of eight. */
#ifndef NS_NCS_SILO_H
#define NS_NCS_SILO_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* whether ns_ncs_xmv takes a type (11 Q3_K, 12 Q4_K) of `cols` columns */
int ns_ncs_xmv_supported(int type, int64_t cols);
/* ns_llm_nemochonk_xmv's arguments, and tile_max: no tile has more entries (1 to 8) */
int ns_ncs_xmv(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, int64_t tile_max, const int32_t* arow, const int8_t* q,
               const float* d, float* y, int64_t rows, int64_t cols);

/* moe.cu: a prompt pass's routed experts on the tensor cores (half activations: not xmv's bits; for many rows only).
 * The experts' blocks at up_addrs[j] / down_addrs[j] (host arrays of device addresses, n experts), entry rows
 * [bounds[j], bounds[j+1]) (a host array, n + 1) of expert j, entry r reading latent row tok[r] (a device array) of
 * x [T][d]; y [R][d] float32 = down(act(up(x row))) by entry. 0 done, 1 not taken (a type or shape, too little
 * scratch), -1 an error. The scratch: ns_ncs_moe_scratch bytes for `batch` experts expanded at a time */
size_t ns_ncs_moe_scratch(int64_t T, int64_t R, int64_t n, int64_t d, int64_t ff, int64_t batch);
int ns_ncs_moe(ns_gpu* g, int type_up, int type_down, const uint64_t* up_addrs, const uint64_t* down_addrs, const int32_t* bounds, int64_t n,
               const int32_t* tok, const float* x, int64_t T, int64_t d, int64_t ff, void* scratch, size_t scratch_bytes, float* y);

#ifdef __cplusplus
}
#endif
#endif
