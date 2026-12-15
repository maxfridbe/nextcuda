/* silo.h: the deepseek41 engine's silo - kernels tuned for DeepSeek-V4.1's prompt passes (dist/silo/libnextcuda-deepseek41.so,
 * one library for every card, opened by the engine at load; without it, or with NS_SILO=0, the engine runs on its own
 * kernels in the llm library, ds41.h).
 *
 * pgemm.cu: a prompt pass's dense products on the tensor cores. The quants go to the MMA as half, exactly (Q8_0's
 * int8, Q5_K's 0..31), and each 32 of a row's inputs keeps its scale (and Q5_K its minimum) in float32, applied to the
 * float32 sums of that 32; the activations go as two halves, the value rounded and what that left (about 22 bits of
 * the float32). Not the same bits as ds41.h's products (those sum in another order): for passes of many rows only - a
 * decode step and a draft's check stay on the engine's own kernels, so that they agree with each other bit for bit. */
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

#ifdef __cplusplus
}
#endif
#endif
