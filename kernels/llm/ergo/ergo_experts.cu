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

// a warp a block of 32
__global__ void __launch_bounds__(256) parts_k(const float* __restrict__ x, Q8_1* __restrict__ a, Q8_1* __restrict__ b, int64_t nblk) {
    const int lane = threadIdx.x & 31;
    for (int64_t k = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5); k < nblk; k += (int64_t) gridDim.x * 8) {
        float v = x[k * 32 + lane], sum = v;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            Q8_1& to = part ? b[k] : a[k];
            float top = fabsf(v);
            for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
            // (rounded to the 16 bits first, so that what is left is against the scale the products use)
            const __half2 ds = __floats2half2_rn(top / 127.f, sum);
            const float d = __half2float(__low2half(ds));
            const int q = d > 0.f ? (int) fminf(fmaxf(roundf(v / d), -127.f), 127.f) : 0;
            to.qs[lane] = (int8_t) q;
            if (lane == 0) to.ds = ds;
            v = __fmaf_rn(-d, (float) q, v);
            sum -= __half2float(__high2half(ds));
        }
    }
}

// a block a row
__global__ void __launch_bounds__(256) middle_k(float* __restrict__ u, const float* __restrict__ y, float* __restrict__ level, int C) {
    __shared__ float top[8];
    u += (size_t) blockIdx.x * C;
    y += (size_t) blockIdx.x * C;
    float m = 0.f;
    for (int i = threadIdx.x; i < C; i += 256) {
        const float v = fmaxf(__fadd_rn(u[i], y[i]), 0.f);
        u[i] = __fmul_rn(v, v);
        m = fmaxf(m, u[i]);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) top[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, top[i]);
    int e = 0;
    if (m > 0.f && isfinite(m)) frexpf(m, &e);
    // (m in [2^(e-1), 2^e))
    const float k = m > 0.f && isfinite(m) ? ldexpf(1.f, min(max(10 - e, -100), 100)) : 1.f;
    if (threadIdx.x == 0) level[blockIdx.x] = k;
    for (int i = threadIdx.x; i < C; i += 256) u[i] *= k;
}

__global__ void __launch_bounds__(256) unlevel_k(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ level, int C) {
    const size_t at = (size_t) blockIdx.x * C;
    const float k = 1.f / level[blockIdx.x];
    for (int i = threadIdx.x; i < C; i += 256) x[at + i] = __fadd_rn(x[at + i], y[at + i]) * k;
}

unsigned grid_of(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 1 << 16); }

}  // namespace

extern "C" int ns_llm_ergo_parts(ns_gpu* g, const float* x, int64_t T, int64_t C, void* a, void* b) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (C % 32 != 0) return ns_fail("ns_llm_ergo_parts: the columns a multiple of 32");
    if (T * C > 0) parts_k<<<grid_of(T * C), 256, 0, g->q>>>(x, (Q8_1*) a, (Q8_1*) b, T * C / 32);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

extern "C" int ns_llm_ergo_middle(ns_gpu* g, float* u, const float* y, float* level, int64_t n, int64_t C) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) middle_k<<<(unsigned) n, 256, 0, g->q>>>(u, y, level, (int) C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

extern "C" int ns_llm_ergo_unlevel(ns_gpu* g, float* x, const float* y, const float* level, int64_t n, int64_t C) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) unlevel_k<<<(unsigned) n, 256, 0, g->q>>>(x, y, level, (int) C);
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
