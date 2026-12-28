// dec.cu: a decode step's dense products (silo.h: ns_lings_mv_many) - several matrices of one type and width that take the same activations in
// one launch, the same bits as a launch each of the engine's own (nemotronh's ns_nh_mmvq_one through glm5next's ns_llm_glm5next_mv). Origin:
// nextcuda's kernels/llm/glm5next/glm_mv.cu (the block readers with fewer, wider loads), Q5_K's reader this silo's.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cuda_fp16.h>
#include <cstdint>

#include "nh_blocks.cuh"

namespace {

using nsq::Q8_1;
using nsq::Sub;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// piece j (32 values) of a row
template<int T> __device__ __forceinline__ void piece(const uint8_t* row, int j, Sub& o);

template<> __device__ __forceinline__ void piece<nsq::Q8_0>(const uint8_t* row, int j, Sub& o) {
    const uint8_t* b = row + 34 * j;
    const uint32_t* p = (const uint32_t*) ((uintptr_t) b & ~(uintptr_t) 3);
    const bool odd = ((uintptr_t) b & 2) != 0;
    uint32_t w[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) w[i] = __ldg(p + i);
    const uint32_t hb = odd ? w[0] >> 16 : w[0] & 0xffffu;
    o.s0 = o.s1 = __half2float(__ushort_as_half((unsigned short) hb));
    o.m0 = o.m1 = 0.f;
    const uint32_t sh = odd ? 32u : 16u;
#pragma unroll
    for (int i = 0; i < 8; ++i) o.v[i] = (int) __funnelshift_rc(w[i], w[i + 1], sh);
}

// the K-quants' head: half d, half dmin, the 6-bit scale and minimum of piece s
__device__ __forceinline__ void head(const uint4& h, int s, Sub& o) {
    const int k = (s & 3) * 8;
    int sc, m;
    if (s < 4) {
        sc = (h.y >> k) & 63;
        m = (h.z >> k) & 63;
    } else {
        sc = ((h.w >> k) & 15) | (((h.y >> k) >> 6 & 3) << 4);
        m = ((h.w >> k) >> 4 & 15) | (((h.z >> k) >> 6 & 3) << 4);
    }
    o.s0 = o.s1 = __half2float(__ushort_as_half((unsigned short) (h.x & 0xffffu))) * (float) sc;
    o.m0 = o.m1 = -__half2float(__ushort_as_half((unsigned short) (h.x >> 16))) * (float) m;
}

template<> __device__ __forceinline__ void piece<nsq::Q4_K>(const uint8_t* row, int j, Sub& o) {
    const uint8_t* b = row + 144 * (j >> 3);
    const int s = j & 7;
    const uint4* qp = (const uint4*) (b + 16 + 32 * (s >> 1));
    const uint4 h = __ldg((const uint4*) b), qa = __ldg(qp), qb = __ldg(qp + 1);
    head(h, s, o);
    const uint32_t q[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) o.v[i] = (int) ((q[i] >> (4 * (s & 1))) & 0x0f0f0f0fu);
}

template<> __device__ __forceinline__ void piece<nsq::Q5_K>(const uint8_t* row, int j, Sub& o) {
    const uint8_t* b = row + 176 * (j >> 3);
    const int s = j & 7;
    const uint4* qp = (const uint4*) (b + 48 + 32 * (s >> 1));
    const uint4 h = __ldg((const uint4*) b), ha = __ldg((const uint4*) (b + 16)), hb = __ldg((const uint4*) (b + 32)), qa = __ldg(qp), qb = __ldg(qp + 1);
    head(h, s, o);
    const uint32_t q[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w}, f[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) o.v[i] = (int) (((q[i] >> (4 * (s & 1))) & 0x0f0f0f0fu) | (((f[i] >> s) & 0x01010101u) << 4));
}

constexpr int WARPS = 4;

struct Many {
    const uint8_t* w[NS_LINGS_MANY];
    float* y[NS_LINGS_MANY];
    int end[NS_LINGS_MANY];   // the rows of matrices 0 .. i
};

// a warp a row, the matrices' rows one behind the other: lane L takes pieces L, L + 32 ... (the k-split of one, as a product of more rows than
// columns has there), column c of the activations
template<int T, int NC>
__global__ void __launch_bounds__(32 * WARPS) many_k(const Many m, size_t rb, const Q8_1* __restrict__ x, int nsub, int ncols) {
    int row = blockIdx.x * WARPS + threadIdx.y, i = 0;
    while (i < NS_LINGS_MANY && row >= m.end[i]) ++i;
    if (i == NS_LINGS_MANY) return;
    const int first = i ? m.end[i - 1] : 0, rows = m.end[i] - first;
    row -= first;
    const uint8_t* w = m.w[i] + (size_t) row * rb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    for (int j = threadIdx.x; j < nsub; j += 32) {
        Sub s;
        piece<T>(w, j, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < ncols) acc[c] = nsq::acc_add(acc[c], nsq::dot<T>(s, x[(size_t) c * nsub + j]));
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum(acc[c]);
        if (threadIdx.x == 0 && c < ncols) m.y[i][(size_t) c * rows + row] = v;
    }
}

template<int T>
int go(ns_gpu* g, const Many& m, const Q8_1* x, int n_in, int total, int nc) {
    const size_t rb = (size_t) (n_in / nsq::Fmt<T>::qk) * nsq::Fmt<T>::bytes;
    const dim3 grid((unsigned) ((total + WARPS - 1) / WARPS)), block(32, WARPS);
    if (nc == 1) many_k<T, 1><<<grid, block, 0, g->q>>>(m, rb, x, n_in / 32, nc);
    else if (nc <= 2) many_k<T, 2><<<grid, block, 0, g->q>>>(m, rb, x, n_in / 32, nc);
    else if (nc <= 4) many_k<T, 4><<<grid, block, 0, g->q>>>(m, rb, x, n_in / 32, nc);
    else many_k<T, 8><<<grid, block, 0, g->q>>>(m, rb, x, n_in / 32, nc);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // namespace

extern "C" {

int ns_lings_mv_many_supported(int type, int64_t n_in, int64_t rows) {
    // (a product of fewer rows than columns has another k-split there: other bits)
    return (type == nsq::Q8_0 || type == nsq::Q4_K || type == nsq::Q5_K) && n_in > 0 && n_in % 256 == 0 && n_in <= rows;
}

int ns_lings_mv_many(ns_gpu* g, int type, int n, const void* const* w, const void* xq, float* const* y, const int64_t* rows, int64_t n_in, int64_t ncols) {
    NS_TRY
    if (n <= 0 || ncols <= 0) return 0;
    if (n > NS_LINGS_MANY || ncols > 8) return ns_fail("ns_lings_mv_many: up to " + std::to_string(NS_LINGS_MANY) + " matrices, 8 columns");
    Many m{};
    int64_t total = 0;
    for (int i = 0; i < NS_LINGS_MANY; ++i) {
        if (i < n) {
            if (!ns_lings_mv_many_supported(type, n_in, rows[i]) || ((uintptr_t) w[i] & 15)) return ns_fail("ns_lings_mv_many: a type, shape or alignment it does not take");
            m.w[i] = (const uint8_t*) w[i];
            m.y[i] = y[i];
            total += rows[i];
        }
        m.end[i] = (int) total;
    }
    NS_CU(cudaSetDevice(g->dev));
    const Q8_1* x = (const Q8_1*) xq;
    if (type == nsq::Q8_0) return go<nsq::Q8_0>(g, m, x, (int) n_in, (int) total, (int) ncols);
    if (type == nsq::Q4_K) return go<nsq::Q4_K>(g, m, x, (int) n_in, (int) total, (int) ncols);
    return go<nsq::Q5_K>(g, m, x, (int) n_in, (int) total, (int) ncols);
    NS_CATCH
}

}  // extern "C"
