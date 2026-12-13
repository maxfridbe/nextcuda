// ergo_experts.cu: the routed experts on the card: a layer's matrices in one launch, a pointer each, every matrix decoded once
// for all the rows (a pass's tokens) that take its expert. The blocks are read by nh_blocks.cuh, its products rounded step by
// step, so a row's sum does not depend on the rows beside it.
#include "ns.h"
#include "ns_internal.hpp"
#include "ergo.h"
#include "nh_blocks.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <string>

namespace {

using nsq::Fmt;
using nsq::Q8_1;
using nsq::Sub;

// a warp R rows of one expert's matrix, a lane a piece of 32 of each at a time
template<int T, int NC, int R>
__global__ void __launch_bounds__(128) experts_k(const unsigned long long* __restrict__ wp, const int32_t* __restrict__ first, const int32_t* __restrict__ xrow,
                                                 const Q8_1* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int e = blockIdx.y, row0 = (blockIdx.x * 4 + threadIdx.y) * R;
    if (row0 >= n_out) return;
    constexpr int spb = Fmt<T>::qk / 32;
    const int nsub = n_in / 32, f = first[e], n = first[e + 1] - f;
    const size_t rb = (size_t) (n_in / Fmt<T>::qk) * Fmt<T>::bytes;
    const uint8_t* w = (const uint8_t*) wp[e] + (size_t) row0 * rb;
    const Q8_1* xs[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) xs[c] = x + (size_t) (c < n ? (xrow ? xrow[f + c] : f + c) : 0) * nsub;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.f;
    for (int j = threadIdx.x; j < nsub; j += 32) {
        Sub s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) nsq::sub<T>(w + (size_t) r * rb + (size_t) (j / spb) * Fmt<T>::bytes, j % spb, s[r]);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < n) {
                const Q8_1 xb = xs[c][j];
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r][c] = nsq::acc_add(acc[r][c], nsq::dot<T>(s[r], xb));
            }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[r][c];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (threadIdx.x == 0 && c < n) y[(size_t) (f + c) * n_out + row0 + r] = v;
        }
}

// matrix rows a warp: 4 was as fast or faster than 1 and 2 at every count of input rows (A5000 laptop, test/bench_dense.cpp)
constexpr int WR = 4;

template<int T, int NC>
void go(const unsigned long long* wp, const int32_t* first, const int32_t* xrow, const Q8_1* x, float* y, int n_in, int n_out, int groups, cudaStream_t q) {
    const dim3 grid((unsigned) ((n_out + 4 * WR - 1) / (4 * WR)), (unsigned) groups), block(32, 4);
    experts_k<T, NC, WR><<<grid, block, 0, q>>>(wp, first, xrow, x, y, n_in, n_out);
}

__global__ void __launch_bounds__(256) rest_k(const float* __restrict__ x, const Q8_1* __restrict__ q, int64_t n, float* __restrict__ out) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) {
        const Q8_1& b = q[i / 32];
        out[i] = __fmaf_rn(-__half2float(__low2half(b.ds)), (float) b.qs[i & 31], x[i]);
    }
}

__global__ void __launch_bounds__(256) relu2_sum_k(float* __restrict__ x, const float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256) {
        const float v = __fadd_rn(x[i], y[i]);
        x[i] = v > 0.f ? v * v : 0.f;
    }
}

unsigned grid_of(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 1 << 16); }

}  // namespace

extern "C" int ns_llm_ergo_rest(ns_gpu* g, const float* x, const void* q, int64_t T, int64_t C, float* out) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (C % 32 != 0) return ns_fail("ns_llm_ergo_rest: the columns a multiple of 32");
    if (T * C > 0) rest_k<<<grid_of(T * C), 256, 0, g->q>>>(x, (const Q8_1*) q, T * C, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

extern "C" int ns_llm_ergo_relu2_sum(ns_gpu* g, float* x, const float* y, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) relu2_sum_k<<<grid_of(n), 256, 0, g->q>>>(x, y, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

extern "C" int ns_llm_ergo_experts(ns_gpu* g, int type, const void* wptrs, const int32_t* first, const int32_t* xrow, const void* xq, float* y, int64_t n_in,
                                   int64_t n_out, int64_t groups, int most) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (groups <= 0) return 0;
    if (most < 1 || most > 8 || n_in % 256 != 0 || n_out % 4 != 0) return ns_fail("ns_llm_ergo_experts: 1 to 8 rows a group, whole blocks, rows by 4");
    const auto* wp = (const unsigned long long*) wptrs;
    const auto* x = (const Q8_1*) xq;
    const int i = (int) n_in, o = (int) n_out, n = (int) groups;
    switch (type) {
#define ERGO_T(T) case T: \
        if (most == 1) go<T, 1>(wp, first, xrow, x, y, i, o, n, g->q); \
        else if (most == 2) go<T, 2>(wp, first, xrow, x, y, i, o, n, g->q); \
        else if (most <= 4) go<T, 4>(wp, first, xrow, x, y, i, o, n, g->q); \
        else go<T, 8>(wp, first, xrow, x, y, i, o, n, g->q); \
        break;
        ERGO_T(nsq::IQ1_M)
        ERGO_T(nsq::IQ2_XXS)
        ERGO_T(nsq::IQ1_S)
#undef ERGO_T
        default: return ns_fail("ns_llm_ergo_experts: experts of IQ1_M, IQ1_S or IQ2_XXS, not type " + std::to_string(type));
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}
