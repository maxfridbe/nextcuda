// ling_q8.cu: the routed experts' int8 products (ling.h), the host's (llm/ling3/src/cpu) bit for bit, so that an expert gives the same bits
// on either side. A copy of deepseek41's (kernels/llm/deepseek41/ds41_std.cu, "the experts' int8 products"; engines tune their own), with
// IQ2_S added, IQ1_M left out and Ling's middle. The activation as cpu::Act::new makes it: blocks of 256 (an odd count padded with a zero
// block), each a scale and int8 values, and where a block loses more than its share a second part (both parts' sums in the host's 16-lane
// order). The products: integer sums a piece of 32 values exact, then a float accumulator a lane of 16 over the pairs of blocks with
// the host's multiplies in its order, then its tree of the lanes.
#include "ns.h"
#include "ns_internal.hpp"
#include "ling.h"

#include <cuda_fp16.h>
#include <cstdint>

#include "../deepseek41/ds41_deq.cuh"

namespace {

// bytes(): the activation's int8 at 127 / m (ties to even through 1.5 x 2^23), the scale
__device__ __forceinline__ int q8_byte(float v, float k) { return (int) (int8_t) (__float_as_uint(__fadd_rn(__fmul_rn(v, k), 12582912.0f)) & 0xffu); }

// a block's largest magnitude and sum of squares, 16 lanes of 16 values summed in order (cpu::size)
__device__ __forceinline__ void q8_size16(const float* v, int j, float& m, float& s) {
    m = 0.f; s = 0.f;
    for (int c = 0; c < 16; ++c) {
        const float a = v[16 * c + j];
        m = fabsf(a) > m ? fabsf(a) : m;
        s = __fadd_rn(s, __fmul_rn(a, a));
    }
}

// one row a block of 256 threads; nq values a row (nb2 = nq / 256 blocks, the padding zero)
__global__ void __launch_bounds__(256) q8_act_k(const float* __restrict__ x, int64_t xs, int64_t n, int64_t T, int64_t nq, float loss, int8_t* __restrict__ q,
                                              float* __restrict__ d) {
    __shared__ float v[256], left[256], lm[16], ls[16], bm[32], bs[32], share;
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x, nb2 = (int) (nq / 256);
    const float* xr = x + t * xs;
    int8_t* q0 = q + t * nq;
    int8_t* q1 = q + (T + t) * nq;
    float* d0 = d + t * nb2;
    float* d1 = d + (T + t) * nb2;
    // the blocks' sizes, then the row's share
    for (int b = 0; b < nb2; ++b) {
        v[tid] = b * 256 + tid < n ? xr[b * 256 + tid] : 0.f;
        __syncthreads();
        if (tid < 16) q8_size16(v, tid, lm[tid], ls[tid]);
        __syncthreads();
        if (tid == 0) {
            float m = 0.f, ss = 0.f;
            for (int j = 0; j < 16; ++j) { m = fmaxf(m, lm[j]); ss = __fadd_rn(ss, ls[j]); }
            bm[b] = m; bs[b] = ss;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float tot = 0.f;
        for (int b = 0; b < nb2; ++b) tot = __fadd_rn(tot, bs[b]);
        share = __fdiv_rn(__fmul_rn(__fmul_rn(loss, loss), tot), (float) nb2);
    }
    __syncthreads();
    for (int b = 0; b < nb2; ++b) {
        const float a = b * 256 + tid < n ? xr[b * 256 + tid] : 0.f;
        const float m = bm[b];
        const float k = m > 1e-30f ? __fdiv_rn(127.f, m) : 0.f, dd = m > 1e-30f ? __fdiv_rn(m, 127.f) : 0.f;
        const int qa = q8_byte(a, k);
        q0[b * 256 + tid] = (int8_t) qa;
        left[tid] = __fsub_rn(a, __fmul_rn(dd, (float) qa));
        if (tid == 0) d0[b] = dd;
        __syncthreads();
        if (tid < 16) q8_size16(left, tid, lm[tid], ls[tid]);
        __syncthreads();
        float m2 = 0.f, s2 = 0.f;
        for (int j = 0; j < 16; ++j) { m2 = fmaxf(m2, lm[j]); s2 = __fadd_rn(s2, ls[j]); }
        const bool more = s2 > share;
        const float k2 = more && m2 > 1e-30f ? __fdiv_rn(127.f, m2) : 0.f, e2 = more && m2 > 1e-30f ? __fdiv_rn(m2, 127.f) : 0.f;
        q1[b * 256 + tid] = (int8_t) (more ? q8_byte(left[tid], k2) : 0);
        if (tid == 0) d1[b] = e2;
        __syncthreads();
    }
}

// four int8 weights: the magnitudes (bytes of e) with signs (bits of s) applied
__device__ __forceinline__ int q8_signed4(uint32_t e, uint32_t s) {
    const uint32_t m = ((s & 1u) ? 0xffu : 0u) | ((s & 2u) ? 0xff00u : 0u) | ((s & 4u) ? 0xff0000u : 0u) | ((s & 8u) ? 0xff000000u : 0u);
    return (int) __vsub4(e ^ m, m);
}
__device__ __forceinline__ int ld_i32(const int8_t* p) { return *reinterpret_cast<const int*>(p); }

// lane L's piece of pair p's block h = L / 8, decoded once for all of a tile's rows: 8 words of 4 int8 weights, each
// with its multiplier (IQ1_M's 16's scale, else 1), the offset of its 4 activation values in the block, its part (IQ2_XS:
// the 16 with the low nibble's scale or the high's); the parts' scales (times the block's d)
struct Q8Piece {
    int w[8], mul[8], off[8], part[8];
    float sc[2];
};
template <int T> struct Q8Lane;

// IQ2_XXS: lane l = piece l of the block (32 values: 4 grid bytes, a word of 4 x 7 sign bits and a 4-bit scale)
template <> struct Q8Lane<T_IQ2_XXS> {
    static constexpr int PARTS = 1;
    __device__ static void decode(const uint8_t* b, int l, float dh, Q8Piece& p) {
        const uint8_t* q2 = b + 2 + 8 * l;
        const uint32_t aux = ld32(q2 + 4);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint64_t e = nsq_iq2xxs_grid[q2[g]];
            const uint32_t sg = ksign(aux >> (7 * g));
            p.w[2 * g] = q8_signed4((uint32_t) e, sg);
            p.w[2 * g + 1] = q8_signed4((uint32_t) (e >> 32), sg >> 4);
            p.off[2 * g] = 32 * l + 8 * g;
            p.off[2 * g + 1] = 32 * l + 8 * g + 4;
            p.mul[2 * g] = p.mul[2 * g + 1] = 1;
            p.part[2 * g] = p.part[2 * g + 1] = 0;
        }
        p.sc[0] = __fmul_rn((float) (2 * (aux >> 28) + 1) * 0.125f, dh);
        p.sc[1] = 0.f;
    }
};

// IQ2_XS: lane l = piece l: 4 words (9 grid bits, 7 sign bits), a scale byte (a nibble a 16)
template <> struct Q8Lane<T_IQ2_XS> {
    static constexpr int PARTS = 2;
    __device__ static void decode(const uint8_t* b, int l, float dh, Q8Piece& p) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t w = ld16(b + 2 + 2 * (4 * l + g));
            const uint64_t e = nsq_iq2xs_grid[w & 511];
            const uint32_t sg = ksign(w >> 9);
            p.w[2 * g] = q8_signed4((uint32_t) e, sg);
            p.w[2 * g + 1] = q8_signed4((uint32_t) (e >> 32), sg >> 4);
            p.off[2 * g] = 32 * l + 8 * g;
            p.off[2 * g + 1] = 32 * l + 8 * g + 4;
            p.mul[2 * g] = p.mul[2 * g + 1] = 1;
            p.part[2 * g] = p.part[2 * g + 1] = g >> 1;
        }
        const uint32_t sb = b[66 + l];
        p.sc[0] = __fmul_rn((float) (2 * (sb & 15) + 1) * 0.125f, dh);
        p.sc[1] = __fmul_rn((float) (2 * (sb >> 4) + 1) * 0.125f, dh);
    }
};

// IQ2_S: lane l = piece l: 4 bytes of an entry's low 8 bits, a byte of their 2 high bits each, 4 sign bytes, a scale byte (a nibble a 16)
template <> struct Q8Lane<T_IQ2_S> {
    static constexpr int PARTS = 2;
    __device__ static void decode(const uint8_t* b, int l, float dh, Q8Piece& p) {
        const uint32_t qh = b[66 + l];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint64_t e = nsq_iq2s_grid[b[2 + 4 * l + g] | ((qh << (8 - 2 * g)) & 0x300)];
            const uint32_t sg = b[34 + 4 * l + g];
            p.w[2 * g] = q8_signed4((uint32_t) e, sg);
            p.w[2 * g + 1] = q8_signed4((uint32_t) (e >> 32), sg >> 4);
            p.off[2 * g] = 32 * l + 8 * g;
            p.off[2 * g + 1] = 32 * l + 8 * g + 4;
            p.mul[2 * g] = p.mul[2 * g + 1] = 1;
            p.part[2 * g] = p.part[2 * g + 1] = g >> 1;
        }
        const uint32_t sb = b[74 + l];
        p.sc[0] = __fmul_rn((float) (2 * (sb & 15) + 1) * 0.125f, dh);
        p.sc[1] = __fmul_rn((float) (2 * (sb >> 4) + 1) * 0.125f, dh);
    }
};

constexpr int Q8_ROWS = 8;  // output rows a block (a half-warp each)

// y [e][rows] = the matrix at wptrs[e] . activation row arow[e] (q, d as q8_act_k made them for T rows): the host's order.
// A block's tile: entries first .. first + n (n <= R) that share their matrix, each weight read and decoded once for them
template <int T, int R>
__global__ void __launch_bounds__(16 * Q8_ROWS) q8_mv_k(const uint64_t* __restrict__ wptrs, const int32_t* __restrict__ tiles, const int32_t* __restrict__ arow,
                                                        const int8_t* __restrict__ q, const float* __restrict__ d, int64_t T_, int64_t nq, float* __restrict__ y,
                                                        int64_t rows, int64_t nb) {
    constexpr int SB = sb_bytes(T);
    const int L = threadIdx.x & 15, h = L >> 3, l = L & 7;
    const int first = tiles ? tiles[2 * blockIdx.y] : (int) blockIdx.y, n = tiles ? tiles[2 * blockIdx.y + 1] : 1;
    const int64_t r = (int64_t) blockIdx.x * Q8_ROWS + (threadIdx.x >> 4);
    const unsigned mask = 0xffffu << (threadIdx.x & 16);
    const int nb2 = (int) (nq / 256), np = nb2 / 2;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(wptrs[first]) + (r < rows ? r : 0) * nb * SB;
    const uint8_t zero[SB > 0 ? SB : 1] = {};
    int64_t ar[R];
    float acc[R];
#pragma unroll
    for (int k = 0; k < R; ++k) {
        ar[k] = k < n ? (arow ? arow[first + k] : first + k) : 0;
        acc[k] = 0.f;
    }
    for (int p = 0; p < np; ++p) {
        const int blk = 2 * p + h;
        const uint8_t* b = blk < nb ? row + (int64_t) blk * SB : zero;
        Q8Piece pc;
        Q8Lane<T>::decode(b, l, h2f(b), pc);
#pragma unroll
        for (int k = 0; k < R; ++k) {
            if (k >= n) break;
            const bool more = d[(T_ + ar[k]) * nb2 + 2 * p] != 0.f || d[(T_ + ar[k]) * nb2 + 2 * p + 1] != 0.f;
            for (int part = 0; part < 2; ++part) {
                if (part == 1 && !more) break;
                const int8_t* a = q + (part * T_ + ar[k]) * nq + (int64_t) blk * 256;
                const float dx = d[(part * T_ + ar[k]) * nb2 + blk];
                int s[2] = {0, 0};
#pragma unroll
                for (int i = 0; i < 8; ++i) s[pc.part[i]] += pc.mul[i] * __dp4a(pc.w[i], ld_i32(a + pc.off[i]), 0);
#pragma unroll
                for (int i = 0; i < Q8Lane<T>::PARTS; ++i) acc[k] = __fmaf_rn((float) s[i], __fmul_rn(pc.sc[i], dx), acc[k]);
            }
        }
    }
    // the host's tree: lanes i and i + 8, i and i + 4, i and i + 2, 0 and 1
#pragma unroll
    for (int k = 0; k < R; ++k) {
        float v = acc[k];
        v = __fadd_rn(v, __shfl_down_sync(mask, v, 8, 16));
        v = __fadd_rn(v, __shfl_down_sync(mask, v, 4, 16));
        v = __fadd_rn(v, __shfl_down_sync(mask, v, 2, 16));
        v = __fadd_rn(v, __shfl_down_sync(mask, v, 1, 16));
        if (L == 0 && r < rows && k < n) y[(int64_t) (first + k) * rows + r] = v;
    }
}

// cpu::exp: e^x for x in -87 .. 87, its operations one at a time
__device__ __forceinline__ float q8_exp(float x) {
    x = fminf(fmaxf(x, -87.f), 87.f);
    const float r = __fadd_rn(__fmul_rn(x, 1.44269504088896340736f), 12582912.0f);
    const float n = __fsub_rn(r, 12582912.0f);
    x = __fadd_rn(__fsub_rn(x, __fmul_rn(n, 0.6933594f)), __fmul_rn(n, 2.1219444e-4f));
    float p = 1.9875691e-4f;
    p = __fadd_rn(__fmul_rn(p, x), 1.3981999e-3f);
    p = __fadd_rn(__fmul_rn(p, x), 8.333452e-3f);
    p = __fadd_rn(__fmul_rn(p, x), 4.1665796e-2f);
    p = __fadd_rn(__fmul_rn(p, x), 1.6666665e-1f);
    p = __fadd_rn(__fmul_rn(p, x), 5.0000001e-1f);
    const float yv = __fadd_rn(__fadd_rn(__fmul_rn(__fmul_rn(p, x), x), x), 1.0f);
    return __fmul_rn(yv, __uint_as_float((__float_as_uint(r) << 23) + 0x3f800000u));
}

// cpu::middle: min(silu(g), c) * clamp(u, -c, c)
__global__ void q8_middle_k(const float* g, const float* u, float* h, int64_t n, float c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = __fdiv_rn(g[i], __fadd_rn(1.0f, q8_exp(-g[i])));
    const float a = s < c ? s : c;
    const float uc = u[i] < -c ? -c : (u[i] > c ? c : u[i]);
    h[i] = __fmul_rn(a, uc);
}

// a block a row
__global__ void combine_k(const float* d, const int32_t* at, const float* w, float* y, int64_t K, int64_t C, bool add) {
    const int64_t t = blockIdx.x;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        float s = add ? y[t * C + c] : 0.f;
        for (int64_t k = 0; k < K; ++k) {
            const int32_t e = at[t * K + k];
            if (e >= 0) s += w[t * K + k] * d[(int64_t) e * C + c];
        }
        y[t * C + c] = s;
    }
}

// a prompt's sums in fixed point (2^-36), the same whatever order the experts' parts come in: a block a row of the batch
constexpr double FIX = 68719476736.0;
__global__ void acc_k(const float* d, const int32_t* rows, const int32_t* tp, const int32_t* ent, const float* w, int64_t* acc, int64_t C) {
    const int64_t r = blockIdx.x;
    int64_t* y = acc + (int64_t) rows[r] * C;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        int64_t s = y[c];
        for (int32_t j = tp[r]; j < tp[r + 1]; ++j) s += (int64_t) rint((double) w[j] * (double) d[(int64_t) ent[j] * C + c] * FIX);
        y[c] = s;
    }
}
__global__ void acc_rows_k(const int64_t* h, const int32_t* rows, int64_t* acc, int64_t C) {
    const int64_t r = blockIdx.x;
    int64_t* y = acc + (int64_t) rows[r] * C;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) y[c] += h[r * C + c];
}
__global__ void acc_out_k(const int64_t* acc, float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += (float) ((double) acc[i] / FIX);
}

}  // namespace

extern "C" {

int ns_llm_ling3_q8_supported(int type) { return type == T_IQ2_XXS || type == T_IQ2_XS || type == T_IQ2_S; }

int ns_llm_ling3_q8_act(ns_gpu* g, const float* x, int64_t xs, int64_t T, int64_t n, float loss, int8_t* q, float* d) {
    NS_TRY
    if (T <= 0) return 0;
    if (n <= 0 || n % 256 || n > 8192) return ns_fail("ns_llm_ling3_q8_act: rows of 256 to 8192 values, a multiple of 256");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t nq = (n + 511) / 512 * 512;
    q8_act_k<<<(unsigned) T, 256, 0, g->q>>>(x, xs, n, T, nq, loss, q, d);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ling3_q8_mv(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, int64_t tile_max, const int32_t* arow, const int8_t* q,
                       const float* d, int64_t T, float* y, int64_t rows, int64_t cols) {
    NS_TRY
    if (rows <= 0 || ntiles <= 0) return 0;
    if (cols % 256 || cols > 8192 || ntiles > 65535) return ns_fail("ns_llm_ling3_q8_mv: columns a multiple of 256 up to 8192, 65535 tiles at most");
    if (tile_max < 1 || tile_max > 8 || (!tiles && tile_max != 1)) return ns_fail("ns_llm_ling3_q8_mv: tiles of 1 to 8 entries");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t nq = (cols + 511) / 512 * 512, nb = cols / 256;
    const dim3 grid((unsigned) ((rows + Q8_ROWS - 1) / Q8_ROWS), (unsigned) ntiles);
    const uint64_t* p = reinterpret_cast<const uint64_t*>(wptrs);
#define Q8R(TY, RR) q8_mv_k<TY, RR><<<grid, 16 * Q8_ROWS, 0, g->q>>>(p, tiles, arow, q, d, T, nq, y, rows, nb)
#define Q8T(TY) if (tile_max == 1) Q8R(TY, 1); else if (tile_max <= 2) Q8R(TY, 2); else if (tile_max <= 4) Q8R(TY, 4); else Q8R(TY, 8); break
    switch (type) {
        case T_IQ2_XXS: Q8T(T_IQ2_XXS);
        case T_IQ2_XS: Q8T(T_IQ2_XS);
        case T_IQ2_S: Q8T(T_IQ2_S);
        default: return ns_fail("ns_llm_ling3_q8_mv: type " + std::to_string(type) + " (IQ2_XXS, IQ2_XS, IQ2_S)");
    }
#undef Q8T
#undef Q8R
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ling3_q8_middle(ns_gpu* g, const float* gate, const float* up, float* h, int64_t n, float c) {
    NS_TRY
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    q8_middle_k<<<(unsigned) ((n + 255) / 256), 256, 0, g->q>>>(gate, up, h, n, c);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ling3_combine(ns_gpu* g, const float* d, const int32_t* at, const float* w, float* y, int64_t T, int64_t K, int64_t C, int add) {
    NS_TRY
    if (T <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    combine_k<<<(unsigned) T, 256, 0, g->q>>>(d, at, w, y, K, C, add != 0);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ling3_acc(ns_gpu* g, const float* d, const int32_t* rows, const int32_t* tp, const int32_t* ent, const float* w, int64_t* acc, int64_t nr, int64_t C) {
    NS_TRY
    if (nr <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    acc_k<<<(unsigned) nr, 256, 0, g->q>>>(d, rows, tp, ent, w, acc, C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ling3_acc_rows(ns_gpu* g, const int64_t* h, const int32_t* rows, int64_t* acc, int64_t nr, int64_t C) {
    NS_TRY
    if (nr <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    acc_rows_k<<<(unsigned) nr, 256, 0, g->q>>>(h, rows, acc, C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ling3_acc_out(ns_gpu* g, const int64_t* acc, float* y, int64_t n) {
    NS_TRY
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    acc_out_k<<<(unsigned) ((n + 255) / 256), 256, 0, g->q>>>(acc, y, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
