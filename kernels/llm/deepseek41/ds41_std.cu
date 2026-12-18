// ds41_std.cu: the weights of DeepSeek-V4.1-Flash in ggml's own row types (ds41.h, "weights"), read on the GPU the way
// ggml's dequantize_row_* reads them, bit for bit. Origin: nextsycl's kernels/llm/deepseek41/silo/std.cpp (one scheme
// for every type), written anew for CUDA warps; the formulas are ggml's (llama.cpp ggml/src/ggml-quants.c at a10292098),
// the codebooks the formats' (nh_grids.cuh).
//
// One scheme for every type: a row is cut in pieces of 256 values (a K-quant / i-quant block; 8 Q8_0 or MXFP4 blocks;
// 256 BF16 values), a piece is 32 groups of 8, and each type has one function that makes group g of a piece (its scales,
// signs and grid read for that group alone). A decode product is a warp a row, lane g the piece's group g (a lane's 8
// weights meet 8 contiguous activations), the lanes' sums added in a fixed tree at the end; the expansion is a thread a
// group. The activations are float32, so one set of kernels serves every type.
//
// Exactness: a group's values are ggml's expressions in ggml's order, each operation rounded on its own (__fmul_rn /
// __fsub_rn where ggml multiplies and then adds: nvcc would otherwise fuse them into one rounding). kernels/llm/deepseek41/
// test/check.cu compares them with ggml-quants.c built with -ffp-contract=off.
#include "ns.h"
#include "ns_internal.hpp"
#include "ds41.h"

#include <cuda_fp16.h>
#include <cstdint>

#include "ds41_deq.cuh"

namespace {

constexpr int WARPS = 4;  // rows a block of the products (a warp each)
constexpr int NCMAX = 8;  // activation columns a launch of the products

// y[c * ys + r] = W[r, :] . x[c * xs + :] for c < nc; W rows `rowb` bytes apart. A warp a row, lane g group g of each
// piece; the 8 products of a lane in order, then the pieces in order, then the lanes' tree - the same for any nc
template <int T, int NC>
__global__ void __launch_bounds__(32 * WARPS) mv_k(const uint8_t* __restrict__ w, int64_t rowb, const float* __restrict__ x, int64_t xs, float* __restrict__ y,
                                                 int64_t ys, int64_t rows, int64_t nb, int nc) {
    constexpr int SB = sb_bytes(T);
    const int64_t r = (int64_t) blockIdx.x * WARPS + threadIdx.y;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const uint8_t* row = w + r * rowb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    for (int64_t k = 0; k < nb; ++k) {
        float wv[8];
        Deq<T>::group(row + k * SB, lane, wv);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            const float4* xv = reinterpret_cast<const float4*>(x + (int64_t) c * xs + k * 256 + lane * 8);
            const float4 a = xv[0], b = xv[1];
            float s = acc[c];
            s = fmaf(wv[0], a.x, s); s = fmaf(wv[1], a.y, s); s = fmaf(wv[2], a.z, s); s = fmaf(wv[3], a.w, s);
            s = fmaf(wv[4], b.x, s); s = fmaf(wv[5], b.y, s); s = fmaf(wv[6], b.z, s); s = fmaf(wv[7], b.w, s);
            acc[c] = s;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c >= nc) break;
        const float s = warp_sum(acc[c]);
        if (lane == 0) y[(int64_t) c * ys + r] = s;
    }
}

// The prompt's products: RW rows a warp and NCW columns a launch, each weight decoded once for all of them and each
// activation value read once for the RW rows; every (row, column) summed exactly as mv_k sums it (the same bits)
constexpr int NCW = 16, RW = 4;
template <int T>
__global__ void __launch_bounds__(32 * WARPS) mv_rows_k(const uint8_t* __restrict__ w, int64_t rowb, const float* __restrict__ x, int64_t xs, float* __restrict__ y,
                                                      int64_t ys, int64_t rows, int64_t nb) {
    constexpr int SB = sb_bytes(T);
    const int64_t r0 = ((int64_t) blockIdx.x * WARPS + threadIdx.y) * RW;
    if (r0 >= rows) return;
    const int lane = threadIdx.x;
    float acc[RW][NCW];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int c = 0; c < NCW; ++c) acc[i][c] = 0.f;
    for (int64_t k = 0; k < nb; ++k) {
        float wv[RW][8];
#pragma unroll
        for (int i = 0; i < RW; ++i) {
            const int64_t r = r0 + i < rows ? r0 + i : r0;
            Deq<T>::group(w + r * rowb + k * SB, lane, wv[i]);
        }
#pragma unroll
        for (int c = 0; c < NCW; ++c) {
            const float4* xv = reinterpret_cast<const float4*>(x + (int64_t) c * xs + k * 256 + lane * 8);
            const float4 a = xv[0], b = xv[1];
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                float s = acc[i][c];
                s = fmaf(wv[i][0], a.x, s); s = fmaf(wv[i][1], a.y, s); s = fmaf(wv[i][2], a.z, s); s = fmaf(wv[i][3], a.w, s);
                s = fmaf(wv[i][4], b.x, s); s = fmaf(wv[i][5], b.y, s); s = fmaf(wv[i][6], b.z, s); s = fmaf(wv[i][7], b.w, s);
                acc[i][c] = s;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
        for (int c = 0; c < NCW; ++c) {
            const float s = warp_sum(acc[i][c]);
            if (lane == 0 && r0 + i < rows) y[(int64_t) c * ys + r0 + i] = s;
        }
}

// the experts' products: entry e multiplies the matrix at wptrs[e] by x row xrow[e] (xrow null: row e) into y row e
template <int T>
__global__ void __launch_bounds__(32 * WARPS) mv_ptrs_k(const uint64_t* __restrict__ wptrs, const int32_t* __restrict__ xrow, const float* __restrict__ x,
                                                      float* __restrict__ y, int64_t rows, int64_t nb) {
    constexpr int SB = sb_bytes(T);
    const int64_t e = blockIdx.y, r = (int64_t) blockIdx.x * WARPS + threadIdx.y;
    if (r >= rows) return;
    const int lane = threadIdx.x;
    const uint8_t* row = reinterpret_cast<const uint8_t*>(wptrs[e]) + r * nb * SB;
    const float* xr = x + (int64_t) (xrow ? xrow[e] : e) * nb * 256;
    float s = 0.f;
    for (int64_t k = 0; k < nb; ++k) {
        float wv[8];
        Deq<T>::group(row + k * SB, lane, wv);
        const float4* xv = reinterpret_cast<const float4*>(xr + k * 256 + lane * 8);
        const float4 a = xv[0], b = xv[1];
        s = fmaf(wv[0], a.x, s); s = fmaf(wv[1], a.y, s); s = fmaf(wv[2], a.z, s); s = fmaf(wv[3], a.w, s);
        s = fmaf(wv[4], b.x, s); s = fmaf(wv[5], b.y, s); s = fmaf(wv[6], b.z, s); s = fmaf(wv[7], b.w, s);
    }
    s = warp_sum(s);
    if (lane == 0) y[e * rows + r] = s;
}

// (F32 rows are read as float4s: 16-byte aligned, as a tensor's offset in a GGUF is)
// out [rows][cols] = the matrix as float32 or half, a thread a group of 8
template <int T, bool F16>
__global__ void dequant_k(const uint8_t* __restrict__ src, int64_t nb, int64_t n, void* __restrict__ out) {
    constexpr int SB = sb_bytes(T);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t gr = i & 31, piece = i >> 5;  // piece = r * nb + k: the pieces of a row follow each other
    float w[8];
    Deq<T>::group(src + piece * SB, (int) gr, w);
    const int64_t o = piece * 256 + gr * 8;
    if (F16) {
        __half* hh = reinterpret_cast<__half*>(out) + o;
#pragma unroll
        for (int j = 0; j < 8; ++j) hh[j] = __float2half_rn(w[j]);
    } else {
        float* f = reinterpret_cast<float*>(out) + o;
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = w[j];
    }
}

#define DS41_TYPES(X) X(T_Q8_0) X(T_Q2_K) X(T_Q3_K) X(T_Q5_K) X(T_Q6_K) X(T_IQ2_XXS) X(T_IQ2_XS) X(T_IQ3_XXS) X(T_IQ1_S) X(T_IQ3_S) X(T_IQ2_S) X(T_IQ1_M) X(T_BF16) X(T_MXFP4) X(T_F32)

template <int T>
int mv_launch(ns_gpu* g, const uint8_t* w, const float* x, int64_t xs, float* y, int64_t ys, int64_t rows, int64_t cols, int64_t ncols) {
    const int64_t nb = cols / 256, rowb = nb * sb_bytes(T);
    const dim3 blk(32, WARPS), grid((unsigned) ((rows + WARPS - 1) / WARPS));
    // a prompt's columns NCW at a time, RW rows a warp; the rest as below
    const int64_t wide = ncols / NCW * NCW;
    const dim3 gw((unsigned) ((rows + WARPS * RW - 1) / (WARPS * RW)));
    for (int64_t c0 = 0; c0 < wide; c0 += NCW) {
        mv_rows_k<T><<<gw, blk, 0, g->q>>>(w, rowb, x + c0 * xs, xs, y + c0 * ys, ys, rows, nb);
        NS_LAUNCH_CHECK();
    }
    x += wide * xs;
    y += wide * ys;
    ncols -= wide;
    for (int64_t c0 = 0; c0 < ncols; c0 += NCMAX) {
        const int nc = (int) (ncols - c0 < NCMAX ? ncols - c0 : NCMAX);
        const float* xc = x + c0 * xs;
        float* yc = y + c0 * ys;
        if (nc == 1) mv_k<T, 1><<<grid, blk, 0, g->q>>>(w, rowb, xc, xs, yc, ys, rows, nb, nc);
        else if (nc <= 2) mv_k<T, 2><<<grid, blk, 0, g->q>>>(w, rowb, xc, xs, yc, ys, rows, nb, nc);
        else if (nc <= 4) mv_k<T, 4><<<grid, blk, 0, g->q>>>(w, rowb, xc, xs, yc, ys, rows, nb, nc);
        else mv_k<T, 8><<<grid, blk, 0, g->q>>>(w, rowb, xc, xs, yc, ys, rows, nb, nc);
        NS_LAUNCH_CHECK();
    }
    return 0;
}


// ---- the experts' int8 products: the host's (llm/deepseek41/src/cpu), bit for bit ----
// The activation as cpu::Act::new makes it: blocks of 256 (an odd count padded with a zero block), each a scale and int8
// values, and where a block loses more than its share a second part (both parts' sums in the host's 16-lane order). The
// products: integer sums a piece (IQ2_XXS, IQ2_XS: 32 values; IQ1_M: a lane's 2 x 4 x 4 values) exact, then a float
// accumulator a lane of 16 over the pairs of blocks with the host's multiplies in its order, then its tree of the lanes.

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

// IQ1_M: lane l = values 64 j + 4 l and 64 j + 32 + 4 l (4 each) for j < 4, each 4 times its 16's scale 2 s + 1; the weights
// 8 times the codebook's -1 / 0 / 1 plus the group's delta sign (dh is the half scale / 8)
template <> struct Q8Lane<T_IQ1_M> {
    static constexpr int PARTS = 1;
    __device__ static void decode(const uint8_t* b, int l, float dh, Q8Piece& p) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int v0 = 64 * j + 32 * h + 4 * l, c16 = v0 >> 4, grp = v0 >> 3, i = 2 * j + h;
                const uint32_t sw = ld16(b + 48 + 2 * (c16 >> 2));
                const uint32_t qh = b[32 + (grp >> 1)];
                const uint32_t nib = (grp & 1) ? (qh >> 4) : (qh & 15u);
                const uint32_t e = nsq_iq1s_grid[b[grp] | ((nib & 7u) << 8)];
                const int delta = (nib & 8u) ? -1 : 1;
                int w = 0;
#pragma unroll
                for (int t = 0; t < 4; ++t) w |= ((8 * iq1v(e, (v0 & 7) + t) + delta) & 0xff) << (8 * t);
                p.w[i] = w;
                p.mul[i] = 2 * (int) ((sw >> (3 * (c16 & 3))) & 7u) + 1;
                p.off[i] = v0;
                p.part[i] = 0;
            }
        }
        p.sc[0] = dh;
        p.sc[1] = 0.f;
    }
};

template <int T> __device__ __forceinline__ float q8_dh(const uint8_t* b) {
    if (T == T_IQ1_M) {
        const uint32_t s0 = ld16(b + 48), s1 = ld16(b + 50), s2 = ld16(b + 52), s3 = ld16(b + 54);
        const uint32_t dbits = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
        return __fmul_rn(__half2float(__ushort_as_half((unsigned short) dbits)), 0.125f);
    }
    return h2f(b);
}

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
        Q8Lane<T>::decode(b, l, q8_dh<T>(b), pc);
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

// cpu::middle: silu(min(g, c)) * clamp(u, -c, c)
__global__ void q8_middle_k(const float* g, const float* u, float* h, int64_t n, float c) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i] < c ? g[i] : c;
    const float uc = u[i] < -c ? -c : (u[i] > c ? c : u[i]);
    h[i] = __fmul_rn(__fdiv_rn(a, __fadd_rn(1.0f, q8_exp(-a))), uc);
}

}  // namespace

extern "C" {

int ns_llm_deepseek41_std_supported(int type, int64_t cols) {
    return sb_bytes(type) != 0 && cols > 0 && cols % 256 == 0;
}

size_t ns_llm_deepseek41_row_bytes(int type, int64_t cols) {
    return ns_llm_deepseek41_std_supported(type, cols) ? (size_t) (cols / 256) * (size_t) sb_bytes(type) : 0;
}

int ns_llm_deepseek41_mv(ns_gpu* g, int type, const void* w, const float* x, int64_t xs, float* y, int64_t ys, int64_t rows, int64_t cols, int64_t ncols) {
    NS_TRY
    if (!ns_llm_deepseek41_std_supported(type, cols)) return ns_fail("ns_llm_deepseek41_mv: type " + std::to_string(type) + " with " + std::to_string(cols) + " columns");
    if (rows <= 0 || ncols <= 0) return 0;
    if ((xs & 3) || ((uintptr_t) x & 15)) return ns_fail("ns_llm_deepseek41_mv: x rows not 16-byte aligned");
    NS_CU(cudaSetDevice(g->dev));
    const uint8_t* s = reinterpret_cast<const uint8_t*>(w);
    switch (type) {
#define CASE(T) case T: return mv_launch<T>(g, s, x, xs, y, ys, rows, cols, ncols);
        DS41_TYPES(CASE)
#undef CASE
        default: return ns_fail("ns_llm_deepseek41_mv: type");
    }
    NS_CATCH
}

int ns_llm_deepseek41_mv_ptrs(ns_gpu* g, int type, const void* wptrs, const int32_t* xrow, const float* x, float* y, int64_t rows, int64_t cols, int64_t entries) {
    NS_TRY
    if (!ns_llm_deepseek41_std_supported(type, cols)) return ns_fail("ns_llm_deepseek41_mv_ptrs: type " + std::to_string(type) + " with " + std::to_string(cols) + " columns");
    if (rows <= 0 || entries <= 0) return 0;
    if (entries > 65535) return ns_fail("ns_llm_deepseek41_mv_ptrs: more than 65535 entries");
    NS_CU(cudaSetDevice(g->dev));
    const dim3 blk(32, WARPS), grid((unsigned) ((rows + WARPS - 1) / WARPS), (unsigned) entries);
    const uint64_t* p = reinterpret_cast<const uint64_t*>(wptrs);
    switch (type) {
#define CASE(T) case T: mv_ptrs_k<T><<<grid, blk, 0, g->q>>>(p, xrow, x, y, rows, cols / 256); NS_LAUNCH_CHECK(); return 0;
        DS41_TYPES(CASE)
#undef CASE
        default: return ns_fail("ns_llm_deepseek41_mv_ptrs: type");
    }
    NS_CATCH
}

int ns_llm_deepseek41_q8_act(ns_gpu* g, const float* x, int64_t xs, int64_t T, int64_t n, float loss, int8_t* q, float* d) {
    NS_TRY
    if (T <= 0) return 0;
    if (n <= 0 || n % 256 || n > 8192) return ns_fail("ns_llm_deepseek41_q8_act: rows of 256 to 8192 values, a multiple of 256");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t nq = (n + 511) / 512 * 512;
    q8_act_k<<<(unsigned) T, 256, 0, g->q>>>(x, xs, n, T, nq, loss, q, d);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_deepseek41_q8_mv(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, int64_t tile_max, const int32_t* arow, const int8_t* q,
                            const float* d, int64_t T, float* y, int64_t rows, int64_t cols) {
    NS_TRY
    if (rows <= 0 || ntiles <= 0) return 0;
    if (cols % 256 || cols > 8192 || ntiles > 65535) return ns_fail("ns_llm_deepseek41_q8_mv: columns a multiple of 256 up to 8192, 65535 tiles at most");
    if (tile_max < 1 || tile_max > 8 || (!tiles && tile_max != 1)) return ns_fail("ns_llm_deepseek41_q8_mv: tiles of 1 to 8 entries");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t nq = (cols + 511) / 512 * 512, nb = cols / 256;
    const dim3 grid((unsigned) ((rows + Q8_ROWS - 1) / Q8_ROWS), (unsigned) ntiles);
    const uint64_t* p = reinterpret_cast<const uint64_t*>(wptrs);
#define Q8R(TY, RR) q8_mv_k<TY, RR><<<grid, 16 * Q8_ROWS, 0, g->q>>>(p, tiles, arow, q, d, T, nq, y, rows, nb)
#define Q8T(TY) if (tile_max == 1) Q8R(TY, 1); else if (tile_max <= 2) Q8R(TY, 2); else if (tile_max <= 4) Q8R(TY, 4); else Q8R(TY, 8); break
    switch (type) {
        case T_IQ2_XXS: Q8T(T_IQ2_XXS);
        case T_IQ2_XS: Q8T(T_IQ2_XS);
        case T_IQ1_M: Q8T(T_IQ1_M);
        default: return ns_fail("ns_llm_deepseek41_q8_mv: type " + std::to_string(type) + " (IQ2_XXS, IQ2_XS, IQ1_M)");
    }
#undef Q8T
#undef Q8R
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_deepseek41_q8_supported(int type) {
    return type == T_IQ2_XXS || type == T_IQ2_XS || type == T_IQ1_M;
}

int ns_llm_deepseek41_q8_middle(ns_gpu* g, const float* gate, const float* up, float* h, int64_t n, float c) {
    NS_TRY
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    q8_middle_k<<<(unsigned) ((n + 255) / 256), 256, 0, g->q>>>(gate, up, h, n, c);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_deepseek41_dequant(ns_gpu* g, int type, const void* src, int64_t rows, int64_t cols, void* out, int f16) {
    NS_TRY
    if (!ns_llm_deepseek41_std_supported(type, cols)) return ns_fail("ns_llm_deepseek41_dequant: type " + std::to_string(type) + " with " + std::to_string(cols) + " columns");
    if (rows <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const int64_t nb = cols / 256, n = rows * nb * 32;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    const uint8_t* s = reinterpret_cast<const uint8_t*>(src);
    switch (type) {
#define CASE(T) case T: if (f16) dequant_k<T, true><<<blocks, 256, 0, g->q>>>(s, nb, n, out); else dequant_k<T, false><<<blocks, 256, 0, g->q>>>(s, nb, n, out); \
        NS_LAUNCH_CHECK(); return 0;
        DS41_TYPES(CASE)
#undef CASE
        default: return ns_fail("ns_llm_deepseek41_dequant: type");
    }
    NS_CATCH
}

}  // extern "C"
