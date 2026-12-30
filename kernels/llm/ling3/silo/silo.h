/* silo.h: Ling-3.3-flash's kernels tuned for it alone (dist/silo/libnextcuda-ling3.so, opened by llm/ling3 at load; NS_SILO=0: the engine's own,
 * ling.h, for everything). Each op says which shapes it takes (`_supported`); the engine asks and falls back. docs/ports/ling33.md */
#ifndef NS_LINGS_H
#define NS_LINGS_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ns_gpu ns_gpu;

/* ns_llm_ling3_attend for a prompt's many rows, on the tensor cores: the operands halves (the queries rounded, the cache as it is), the sums float32;
 * H a multiple of 64, any number of positions. Not the plain kernel's bits: never a decode step's or a draft's check */
int ns_lings_attend_supported(int64_t T, int64_t H);
int ns_lings_attend(ns_gpu* g, const float* q, const void* cache, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel, const int32_t* cnt,
                    int64_t K);

/* q8mm.cu: ns_llm_ling3_q8_mv for tiles of uses on the tensor cores, the same bits: tiles [ntiles][2] (first entry, count up to NS_LINGS_Q8_TILE) of entries that share
 * their matrix [rows][cols] at wptrs[first]; activation row arow[e] (null: row e) of q, d (T rows, as ns_llm_ling3_q8_act makes them); y [entries][rows].
 * Types IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), rows a multiple of 16 */
#define NS_LINGS_Q8_TILE 32
int ns_lings_q8_mm_supported(int type, int64_t rows, int64_t cols);
int ns_lings_q8_mm(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, const int32_t* arow, const int8_t* q, const float* d, int64_t T,
                   float* y, int64_t rows, int64_t cols);

#ifdef __cplusplus
}
#endif
#endif
