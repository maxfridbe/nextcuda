// glm_mv.cu: the decode products of glm5next's Q8_0 and Q4_K matrices (NS_GLM_MV, off by default), the same bits as
// nemotronh's ns_nh_mmvq gives one column (nh_iq.cu: mmvq_k with that column's k-split) and with fewer, wider loads.
//
// A row's sum there: lane L of split ks (of KS) adds the dots of pieces j = L + 32 ks + 32 KS i in order, the warp's 32 sums
// by the xor butterfly, then 0 + the splits' sums in order. Here every lane adds the same pieces in the same order and the
// sums meet the same way; only how a piece's bytes reach its lane differs, and how many rows a warp takes:
//  - Q8_0 (34-byte blocks, 2-byte aligned): mmvq_k reads a block as 17 two-byte loads. Here nine aligned words, the block's
//    scale and its 32 values cut out with funnel shifts (a block starts 0 or 2 bytes into a word).
//  - Q4_K (144-byte blocks, 16-byte aligned in a row of whole blocks): its 16-byte head (d, dmin, the 12 bytes of scales
//    and mins) as one load instead of eight two-byte ones; the values as before, two 16-byte loads.
// Columns (up to 8) each have their own sums, so a launch of several columns gives each the bits of a launch of its own.
//
// GLM_MV_KERNELS: the kernels alone (a test program's include), without the C ABI.
#include <cuda_fp16.h>
#include <stdint.h>

#include "nh_blocks.cuh"

namespace glmmv {

using nsq::Q8_1;
using nsq::Sub;

__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// piece j of a row (rows 4-byte aligned) of type T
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

template<> __device__ __forceinline__ void piece<nsq::Q4_K>(const uint8_t* row, int j, Sub& o) {
    const uint8_t* b = row + 144 * (j >> 3);
    const int s = j & 7;
    const uint4 h = __ldg((const uint4*) b);
    const uint4* qp = (const uint4*) (b + 16 + 32 * (s >> 1));
    const uint4 qa = __ldg(qp), qb = __ldg(qp + 1);
    // (nsq::scale_min_k4 on the words at 4, 8, 12)
    const uint32_t w0 = h.y, w1 = h.z, w2 = h.w;
    const int k = (s & 3) * 8;
    int sc, m;
    if (s < 4) {
        sc = (w0 >> k) & 63;
        m = (w1 >> k) & 63;
    } else {
        sc = ((w2 >> k) & 15) | (((w0 >> k) >> 6 & 3) << 4);
        m = ((w2 >> k) >> 4 & 15) | (((w1 >> k) >> 6 & 3) << 4);
    }
    const float d = __half2float(__ushort_as_half((unsigned short) (h.x & 0xffffu)));
    const float dmin = __half2float(__ushort_as_half((unsigned short) (h.x >> 16)));
    o.s0 = o.s1 = d * (float) sc;
    o.m0 = o.m1 = -dmin * (float) m;
    const uint32_t q[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const int sh = 4 * (s & 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) o.v[i] = (int) ((q[i] >> sh) & 0x0f0f0f0fu);
}

// y [c][n_out] = row . x column c (c < ncols <= NC): R rows a group of KS warps (4 warps a block), the group splitting K
// as mmvq_k<T, NC, R, KS> does
template<int T, int NC, int R, int KS>
__global__ void __launch_bounds__(128) mv_k(const uint8_t* __restrict__ w, size_t rb, const Q8_1* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                                            int ncols) {
    const int ks = threadIdx.y % KS;
    const int row0 = (blockIdx.x * (4 / KS) + threadIdx.y / KS) * R;
    if (KS == 1 && row0 >= n_out) return;
    const int nsub = n_in / 32;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.f;
    if (row0 < n_out)
        for (int j = threadIdx.x + 32 * ks; j < nsub; j += 32 * KS) {
            Sub s[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r < n_out ? row0 + r : n_out - 1;
                piece<T>(w + (size_t) row * rb, j, s[r]);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < ncols) {
                    const Q8_1 xb = x[(size_t) c * nsub + j];
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r][c] = nsq::acc_add(acc[r][c], nsq::dot<T>(s[r], xb));
                }
        }
    if (KS == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = wsum(acc[r][c]);
                if (threadIdx.x == 0 && c < ncols && row0 + r < n_out) y[(size_t) c * n_out + row0 + r] = v;
            }
        return;
    }
    __shared__ float part[4][R * NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum(acc[r][c]);
            if (threadIdx.x == 0) part[threadIdx.y][r * NC + c] = v;
        }
    __syncthreads();
    if (ks == 0)
        for (int i = threadIdx.x; i < R * NC; i += 32) {
            const int r = i / NC, c = i % NC;
            float v = 0.f;
#pragma unroll
            for (int k = 0; k < KS; ++k) v += part[threadIdx.y + k][i];
            if (c < ncols && row0 + r < n_out) y[(size_t) c * n_out + row0 + r] = v;
        }
}

// The latent attention's heads (k_b: 256 values a row, v_b: 512) as nh's mmvq_ptrs_k multiplies them - entry e's weights at
// wp[e] (rows of rb bytes) . Q8_1 row xrow[e] of x, a warp a row, lane L piece L, then the butterfly - but with 8 or 16 pieces a
// row 24 or 16 of its lanes have none. Here P lanes a row (P = the pieces rounded up to a power of two, at most 16) and 32 / P
// rows a warp: lane i of a group adds what lane i of that row's warp would, the butterfly's steps across groups (where the
// partner lane held nothing) as additions of +0
template<int P>
__global__ void __launch_bounds__(128) heads_k(const unsigned long long* __restrict__ wp, size_t rb, const int32_t* __restrict__ xrow, const Q8_1* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out) {
    constexpr int G = 32 / P;
    const int row = (blockIdx.x * 4 + threadIdx.y) * G + threadIdx.x / P;
    const int i = threadIdx.x % P;
    const int e = blockIdx.y;
    const int nsub = n_in / 32;
    float acc = 0.f;
    if (row < n_out && i < nsub) {
        Sub s;
        piece<nsq::Q8_0>((const uint8_t*) wp[e] + (size_t) row * rb, i, s);
        acc = nsq::acc_add(acc, nsq::dot<nsq::Q8_0>(s, x[(size_t) xrow[e] * nsub + i]));
    }
#pragma unroll
    for (int o = 16; o >= P; o >>= 1) acc = __fadd_rn(acc, 0.f);
#pragma unroll
    for (int o = P / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (i == 0 && row < n_out) y[(size_t) e * n_out + row] = acc;
}

}  // namespace glmmv

#ifndef GLM_MV_KERNELS
#include "ns.h"
#include "ns_internal.hpp"
#include "glm.h"
#include "nh.h"

#include <cstdio>
#include <cstdlib>

namespace {

using nsq::Q8_1;

// the k-split nh_iq.cu's mmvq_shape gives nc columns (its NS_NH_MMVQ too): a row's sums depend on it, and on nothing else
int split_of(int dev, int nc, int64_t n_in, int64_t n_out) {
    static const int over = [] {
        int r = 0, ks = 0;
        if (const char* v = std::getenv("NS_NH_MMVQ")) std::sscanf(v, "%d,%d", &r, &ks);
        return r > 0 && ks > 0 ? ks : 0;
    }();
    if (over) return over;
    static int majors[64] = {};
    int major = majors[dev & 63];
    if (!major) {
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        if (major > 0) majors[dev & 63] = major;
    }
    const bool longk = n_in > n_out;
    if (major >= 9) {
        if (!longk) return 1;
        return nc <= 2 ? 4 : nc <= 6 ? 2 : 1;
    }
    if (!longk) return nc <= 3 ? 1 : 2;
    return nc <= 2 ? 4 : 2;
}

unsigned blocks_for(int64_t n, int64_t per) { return (unsigned) ((n + per - 1) / per); }

template<int T, int NC, int R, int KS>
void go(const uint8_t* w, size_t rb, const Q8_1* x, float* y, int n_in, int n_out, int nc, cudaStream_t q) {
    glmmv::mv_k<T, NC, R, KS><<<blocks_for(n_out, 4 / KS * R), dim3(32, 4), 0, q>>>(w, rb, x, y, n_in, n_out, nc);
}

// a row a warp (rows of fewer than 32 pieces: 4, their lanes are idle otherwise), measured on the A5000 with the engine's
// shapes (glm5next.md): one column 1-10 % less time than mmvq_k's two rows a warp, its Q4_K with three columns 10 %
template<int T, int NC>
void pick(int ks, const uint8_t* w, size_t rb, const Q8_1* x, float* y, int n_in, int n_out, int nc, cudaStream_t q) {
    const bool short_rows = n_in < 1024;
    switch (ks) {
        case 4: go<T, NC, 1, 4>(w, rb, x, y, n_in, n_out, nc, q); break;
        case 2: go<T, NC, 1, 2>(w, rb, x, y, n_in, n_out, nc, q); break;
        default:
            if (short_rows) go<T, NC, 4, 1>(w, rb, x, y, n_in, n_out, nc, q);
            else go<T, NC, 1, 1>(w, rb, x, y, n_in, n_out, nc, q);
            break;
    }
}

template<int T>
void launch(int ks, const uint8_t* w, const Q8_1* x, float* y, int n_in, int n_out, int nc, cudaStream_t q) {
    const size_t rb = (size_t) (n_in / nsq::Fmt<T>::qk) * nsq::Fmt<T>::bytes;
    switch (nc) {
        case 1: pick<T, 1>(ks, w, rb, x, y, n_in, n_out, nc, q); break;
        case 2: pick<T, 2>(ks, w, rb, x, y, n_in, n_out, nc, q); break;
        case 3: pick<T, 3>(ks, w, rb, x, y, n_in, n_out, nc, q); break;
        case 4: pick<T, 4>(ks, w, rb, x, y, n_in, n_out, nc, q); break;
        case 5: case 6: pick<T, 6>(ks, w, rb, x, y, n_in, n_out, nc, q); break;
        default: pick<T, 8>(ks, w, rb, x, y, n_in, n_out, nc, q); break;
    }
}

}  // namespace

extern "C" {

int ns_llm_glm5next_mv(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols, int one) {
    // Q8_0 rows of an even number of blocks (a block's last word read whole stays inside the matrix), 4-byte aligned; Q4_K rows
    // 16-byte aligned (every row of whole blocks then is)
    const bool ours = ncols >= 1 && ncols <= 8 && n_out > 0 && n_in > 0 &&
                      ((type == nsq::Q8_0 && n_in % 64 == 0 && ((uintptr_t) w & 3) == 0) || (type == nsq::Q4_K && n_in % 256 == 0 && ((uintptr_t) w & 15) == 0));
    // (Q8_0 with more columns: nemotronh's kernel was as fast or faster - its two-byte loads serve the columns' activations
    // better - and gives the same bits, in one launch with `one` too)
    if (!ours || (type == nsq::Q8_0 && ncols > 1))
        return one ? ns_nh_mmvq_one(g, type, w, xq, y, n_in, n_out, ncols) : ns_nh_mmvq(g, type, w, xq, y, n_in, n_out, ncols);
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    const int ks = split_of(g->dev, one ? 1 : (int) ncols, n_in, n_out);
    const auto* W = (const uint8_t*) w;
    const auto* X = (const Q8_1*) xq;
    if (type == nsq::Q8_0) launch<nsq::Q8_0>(ks, W, X, y, (int) n_in, (int) n_out, (int) ncols, g->q);
    else launch<nsq::Q4_K>(ks, W, X, y, (int) n_in, (int) n_out, (int) ncols, g->q);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_glm5next_mv_ptrs(ns_gpu* g, int type, const void* wptrs, const int32_t* xrow, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t n_entries) {
    const int64_t nsub = n_in / 32;
    if (type != nsq::Q8_0 || n_in % 32 != 0 || nsub > 16 || nsub < 1 || nsub % 2 != 0)
        return ns_nh_mmvq_ptrs(g, type, wptrs, xrow, xq, y, n_in, n_out, n_entries);
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n_entries <= 0 || n_out <= 0) return 0;
    const auto* wp = (const unsigned long long*) wptrs;
    const auto* X = (const Q8_1*) xq;
    const size_t rb = (size_t) nsub * 34;
    const int P = nsub <= 2 ? 2 : nsub <= 4 ? 4 : nsub <= 8 ? 8 : 16;
    const dim3 grid(blocks_for(n_out, 4 * (32 / P)), (unsigned) n_entries), block(32, 4);
    switch (P) {
        case 2: glmmv::heads_k<2><<<grid, block, 0, g->q>>>(wp, rb, xrow, X, y, (int) n_in, (int) n_out); break;
        case 4: glmmv::heads_k<4><<<grid, block, 0, g->q>>>(wp, rb, xrow, X, y, (int) n_in, (int) n_out); break;
        case 8: glmmv::heads_k<8><<<grid, block, 0, g->q>>>(wp, rb, xrow, X, y, (int) n_in, (int) n_out); break;
        default: glmmv::heads_k<16><<<grid, block, 0, g->q>>>(wp, rb, xrow, X, y, (int) n_in, (int) n_out); break;
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
#endif
