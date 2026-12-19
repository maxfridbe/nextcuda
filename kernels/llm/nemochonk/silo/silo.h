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

#ifdef __cplusplus
}
#endif
#endif
