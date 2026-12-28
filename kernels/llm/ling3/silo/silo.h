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

/* dec.cu: a decode step's (or a draft's check's: up to 8 columns) dense products of matrices that take the same activations - KDA's five projections -
 * in one launch: y[i] [ncols][rows[i]] = w[i] [rows[i]][n_in] . xq [ncols] (Q8_1), the bits of a product each of the engine's own. Types Q8_0 (8),
 * Q4_K (12) and Q5_K (13), no fewer rows than columns, each matrix 16-byte aligned */
#define NS_LINGS_MANY 6
int ns_lings_mv_many_supported(int type, int64_t n_in, int64_t rows);
int ns_lings_mv_many(ns_gpu* g, int type, int n, const void* const* w, const void* xq, float* const* y, const int64_t* rows, int64_t n_in, int64_t ncols);

#ifdef __cplusplus
}
#endif
#endif
