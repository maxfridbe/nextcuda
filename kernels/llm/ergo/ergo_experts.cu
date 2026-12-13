// ergo_experts.cu: the routed experts on the card: a layer's matrices in one launch, a pointer each, every matrix decoded once
// for all the rows (a pass's tokens) that take its expert. The blocks are read by nh_blocks.cuh, its products rounded step by
// step, so a row's sum does not depend on the rows beside it.
#include "ns.h"
#include "ns_internal.hpp"
#include "ergo.h"
#include "nh_blocks.cuh"

#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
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

// rows a warp: NS_ERGO_EXPERT_R forces 1, 2 or 4
int rows_a_warp(int nc) {
    static const int over = [] { const char* v = std::getenv("NS_ERGO_EXPERT_R"); return v ? std::atoi(v) : 0; }();
    return over ? over : nc <= 2 ? 2 : 4;
}

template<int T, int NC>
void go(const unsigned long long* wp, const int32_t* first, const int32_t* xrow, const Q8_1* x, float* y, int n_in, int n_out, int groups, cudaStream_t q) {
    const int R = rows_a_warp(NC);
    const dim3 grid((unsigned) ((n_out + 4 * R - 1) / (4 * R)), (unsigned) groups), block(32, 4);
    if (R == 1) experts_k<T, NC, 1><<<grid, block, 0, q>>>(wp, first, xrow, x, y, n_in, n_out);
    else if (R == 2) experts_k<T, NC, 2><<<grid, block, 0, q>>>(wp, first, xrow, x, y, n_in, n_out);
    else experts_k<T, NC, 4><<<grid, block, 0, q>>>(wp, first, xrow, x, y, n_in, n_out);
}

}  // namespace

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
