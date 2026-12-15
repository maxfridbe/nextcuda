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

#include "nh_grids.cuh"

namespace {

// ggml type numbers
enum : int {
    T_F32 = 0, T_Q8_0 = 8, T_Q2_K = 10, T_Q3_K = 11, T_Q5_K = 13, T_Q6_K = 14, T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ3_S = 21,
    T_IQ2_S = 22, T_IQ1_M = 29, T_BF16 = 30, T_MXFP4 = 39
};

// bytes of 256 values (0: a type not read here)
__host__ __device__ constexpr int sb_bytes(int type) {
    return type == T_Q8_0 ? 8 * 34 : type == T_Q2_K ? 84 : type == T_Q3_K ? 110 : type == T_Q5_K ? 176 : type == T_Q6_K ? 210 : type == T_IQ2_XXS ? 66
         : type == T_IQ2_XS ? 74 : type == T_IQ3_XXS ? 98 : type == T_IQ1_S ? 50 : type == T_IQ3_S ? 110 : type == T_IQ2_S ? 82 : type == T_IQ1_M ? 56
         : type == T_BF16 ? 512 : type == T_MXFP4 ? 8 * 17 : type == T_F32 ? 1024 : 0;
}

// blocks are 2-byte aligned only (66, 74, 82, 98, 110 bytes; Q8_0's 34, MXFP4's 17 not even that): bytes, or halves
// where the offset is even
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return (uint32_t) p[0] | ((uint32_t) p[1] << 8); }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(__ushort_as_half((unsigned short) ld16(p))); }

// ggml's ksigns_iq2xs[x] (x and an odd-parity bit 7), computed
__device__ __forceinline__ uint32_t ksign(uint32_t x) { x &= 127u; return x | ((__popc(x) & 1u) << 7); }
__device__ __forceinline__ float sgn(uint32_t signs, int j) { return ((signs >> j) & 1u) ? -1.f : 1.f; }
// byte j of a 64-bit / 32-bit grid entry
__device__ __forceinline__ float gb64(uint64_t e, int j) { return (float) (uint32_t) ((e >> (8 * j)) & 255u); }
__device__ __forceinline__ float gb32(uint32_t e, int j) { return (float) ((e >> (8 * j)) & 255u); }

__constant__ int8_t k_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

template <int T> struct Deq;

// IQ2_XXS: d; 32 u16 - per 32 values four grid bytes, then 28 sign bits (4 x 7) and a 4-bit scale
template <> struct Deq<T_IQ2_XXS> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int ib32 = g >> 2, l = g & 3;
        const uint8_t* q2 = b + 2 + 8 * ib32;
        const uint32_t a1 = ld32(q2 + 4);
        const float db = __fmul_rn(__fmul_rn(h2f(b), 0.5f + (float) (a1 >> 28)), 0.25f);
        const uint64_t e = nsq_iq2xxs_grid[q2[l]];
        const uint32_t signs = ksign(a1 >> (7 * l));
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __fmul_rn(__fmul_rn(db, gb64(e, j)), sgn(signs, j));
    }
};

// IQ2_XS: d; 32 u16 (9 grid bits, 7 sign bits); 8 scale bytes (a nibble per 16 values)
template <> struct Deq<T_IQ2_XS> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int ib32 = g >> 2, l = g & 3;
        const uint32_t q = ld16(b + 2 + 2 * (4 * ib32 + l));
        const float db = __fmul_rn(__fmul_rn(h2f(b), 0.5f + (float) ((b[66 + ib32] >> (4 * (l >> 1))) & 0xf)), 0.25f);
        const uint64_t e = nsq_iq2xs_grid[q & 511];
        const uint32_t signs = ksign(q >> 9);
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __fmul_rn(__fmul_rn(db, gb64(e, j)), sgn(signs, j));
    }
};

// IQ2_S: d; qs[64] (32 grid bytes, then 32 sign bytes); qh[8]; scales[8]
template <> struct Deq<T_IQ2_S> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int ib32 = g >> 2, l = g & 3;
        const uint8_t* qs = b + 2;
        const uint32_t qh = b[66 + ib32];
        const float dl = __fmul_rn(__fmul_rn(h2f(b), 0.5f + (float) ((b[74 + ib32] >> (4 * (l >> 1))) & 0xf)), 0.25f);
        const uint64_t e = nsq_iq2s_grid[qs[ib32 * 4 + l] | ((qh << (8 - 2 * l)) & 0x300)];
        const uint32_t signs = qs[32 + ib32 * 4 + l];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __fmul_rn(__fmul_rn(dl, gb64(e, j)), sgn(signs, j));
    }
};

// IQ3_XXS: d; qs[96] - 64 grid indices (two a group of 8), then per 32 values a u32 of 28 sign bits and a 4-bit scale
template <> struct Deq<T_IQ3_XXS> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int ib32 = g >> 2, l = g & 3;
        const uint8_t* qs = b + 2 + 8 * ib32;
        const uint32_t aux = ld32(b + 2 + 64 + 4 * ib32);
        const float db = __fmul_rn(__fmul_rn(h2f(b), 0.5f + (float) (aux >> 28)), 0.5f);
        const uint32_t signs = ksign(aux >> (7 * l));
        const uint32_t g1 = nsq_iq3xxs_grid[qs[2 * l]], g2 = nsq_iq3xxs_grid[qs[2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = __fmul_rn(__fmul_rn(db, gb32(g1, j)), sgn(signs, j));
            w[j + 4] = __fmul_rn(__fmul_rn(db, gb32(g2, j)), sgn(signs, j + 4));
        }
    }
};

// IQ3_S: d; qs[64]; qh[8]; signs[32]; scales[4] (a nibble per 32 values)
template <> struct Deq<T_IQ3_S> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int ib32 = g >> 2, l = g & 3;
        const uint8_t* qs = b + 2 + 8 * ib32;
        const uint32_t qh = b[66 + ib32];
        const float db = __fmul_rn(h2f(b), (float) (1 + 2 * ((b[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0xf)));
        const uint32_t signs = b[74 + 4 * ib32 + l];
        const uint32_t g1 = nsq_iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
        const uint32_t g2 = nsq_iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = __fmul_rn(__fmul_rn(db, gb32(g1, j)), sgn(signs, j));
            w[j + 4] = __fmul_rn(__fmul_rn(db, gb32(g2, j)), sgn(signs, j + 4));
        }
    }
};

// an IQ1 grid entry's value j (nh_grids.cuh's form: the value + 1 in nibbles, values 0-3 the even nibbles, 4-7 the odd)
__device__ __forceinline__ int iq1v(uint32_t e, int j) { return (int) ((e >> (j < 4 ? 8 * j : 8 * (j - 4) + 4)) & 0xF) - 1; }

// IQ1_S: d; qs[32] (8 index bits); qh[8] u16 - three high index bits a group of 8, a 3-bit scale, a delta sign
template <> struct Deq<T_IQ1_S> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int ib = g >> 2, l = g & 3;
        const uint32_t qh = ld16(b + 34 + 2 * ib);
        const float dl = __fmul_rn(h2f(b), (float) (2 * ((qh >> 12) & 7) + 1));
        const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
        const uint32_t e = nsq_iq1s_grid[b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __fmul_rn(dl, __fadd_rn((float) iq1v(e, j), delta));
    }
};

// IQ1_M: qs[32] (8 index bits); qh[16] (a nibble a group of 8: three high index bits, a delta sign); scales[8] - four
// u16 whose low 12 bits are 3-bit scales (one per 16 values) and whose top nibbles together are the block's f16 d
template <> struct Deq<T_IQ1_M> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int ib = g >> 2, l = g & 3;
        const uint8_t* sc = b + 48;
        const uint32_t s0 = ld16(sc), s1 = ld16(sc + 2), s2 = ld16(sc + 4), s3 = ld16(sc + 6);
        const uint32_t dbits = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
        const float d = __half2float(__ushort_as_half((unsigned short) dbits));
        const uint32_t s = ld16(sc + 2 * (ib >> 1));
        const float dl = __fmul_rn(d, (float) (2 * ((s >> (6 * (ib & 1) + 3 * (l >> 1))) & 0x7) + 1));
        const uint32_t qh = b[32 + 2 * ib + (l >> 1)];
        const uint32_t idx = b[4 * ib + l] | ((qh << ((l & 1) ? 4 : 8)) & 0x700);
        const float delta = (qh & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
        const uint32_t e = nsq_iq1s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __fmul_rn(dl, __fadd_rn((float) iq1v(e, j), delta));
    }
};

// Q2_K: scales[16] (a nibble pair a 16 values), qs[64], d, dmin
template <> struct Deq<T_Q2_K> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int v = g * 8, half = v >> 7, u = v & 127, jj = u >> 5, sec = (u & 31) >> 4, l0 = u & 15;
        const uint32_t sc = b[half * 8 + jj * 2 + sec];
        const float dl = __fmul_rn(h2f(b + 80), (float) (sc & 15)), ml = __fmul_rn(h2f(b + 82), (float) (sc >> 4));
        const uint8_t* q = b + 16 + half * 32 + sec * 16 + l0;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __fsub_rn(__fmul_rn(dl, (float) ((q[j] >> (2 * jj)) & 3)), ml);
    }
};

// Q3_K: hmask[32], qs[64], scales[12] (16 six-bit scales), d
template <> struct Deq<T_Q3_K> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int v = g * 8, half = v >> 7, u = v & 127, jj = u >> 5, sec = (u & 31) >> 4, l0 = u & 15;
        const int i = half * 8 + jj * 2 + sec;
        const uint8_t* sc = b + 96;
        const int lo = i < 8 ? (sc[i] & 0xF) : (sc[i - 8] >> 4);
        const int hi = (sc[8 + (i & 3)] >> (2 * (i >> 2))) & 3;
        const float dl = __fmul_rn(h2f(b + 108), (float) ((lo | (hi << 4)) - 32));
        const uint8_t* q = b + 32 + half * 32 + sec * 16 + l0;
        const uint8_t* hm = b + sec * 16 + l0;
        const int m = 1 << (half * 4 + jj);
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __fmul_rn(dl, (float) ((int) ((q[j] >> (2 * jj)) & 3) - ((hm[j] & m) ? 0 : 4)));
    }
};

// Q5_K: d, dmin, scales[12] (eight 6-bit scale / min pairs), qh[32], qs[128]
template <> struct Deq<T_Q5_K> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int v = g * 8, j = v >> 6, u = v & 63, hi = u >> 5, l0 = u & 31;
        const int is = 2 * j + hi;
        const uint8_t* q = b + 4;
        const uint32_t sc = is < 4 ? (q[is] & 63) : ((q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4));
        const uint32_t mn = is < 4 ? (q[is + 4] & 63) : ((q[is + 4] >> 4) | ((q[is] >> 6) << 4));
        const float d1 = __fmul_rn(h2f(b), (float) sc), m1 = __fmul_rn(h2f(b + 2), (float) mn);
        const uint8_t* qh = b + 16 + l0;
        const uint8_t* qs = b + 48 + 32 * j + l0;
        const int bit = 1 << is;
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = __fsub_rn(__fmul_rn(d1, (float) ((hi ? (qs[k] >> 4) : (qs[k] & 0xF)) + ((qh[k] & bit) ? 16 : 0))), m1);
    }
};

// Q6_K: ql[128], qh[64], scales[16] (int8), d
template <> struct Deq<T_Q6_K> {
    __device__ static void group(const uint8_t* b, int g, float* w) {
        const int v = g * 8, n = v >> 7, u = v & 127, quarter = u >> 5, l0 = u & 31;
        const float sc = __fmul_rn(h2f(b + 208), (float) (int8_t) b[192 + n * 8 + (l0 >> 4) + 2 * quarter]);
        const uint8_t* ql = b + n * 64 + (quarter & 1) * 32 + l0;
        const uint8_t* qh = b + 128 + n * 32 + l0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lo = quarter < 2 ? (ql[k] & 0xF) : (ql[k] >> 4);
            w[k] = __fmul_rn(sc, (float) ((lo | (((qh[k] >> (2 * quarter)) & 3) << 4)) - 32));
        }
    }
};

// MXFP4: 8 blocks of (E8M0 scale, 16 bytes of E2M1 nibbles: value j the low nibble of byte j, j + 16 the high); the
// scale halved, as ggml's kvalues are twice the E2M1 values
template <> struct Deq<T_MXFP4> {
    __device__ static void group(const uint8_t* r, int g, float* w) {
        const uint8_t* b = r + (g >> 2) * 17;
        const uint32_t e = b[0];
        const float d = __uint_as_float(e < 2 ? (0x00200000u << e) : ((e - 1) << 23));
        const int s = (g & 3) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int v = s + j;
            w[j] = __fmul_rn((float) k_mxfp4[v < 16 ? (b[1 + v] & 0xF) : (b[1 + v - 16] >> 4)], d);
        }
    }
};

// Q8_0: 8 blocks of (f16 scale, 32 int8)
template <> struct Deq<T_Q8_0> {
    __device__ static void group(const uint8_t* r, int g, float* w) {
        const uint8_t* b = r + (g >> 2) * 34;
        const float d = h2f(b);
        const int8_t* q = (const int8_t*) (b + 2) + (g & 3) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __fmul_rn((float) q[j], d);
    }
};

// BF16: the top half of a float32
template <> struct Deq<T_BF16> {
    __device__ static void group(const uint8_t* r, int g, float* w) {
        const uint8_t* p = r + 16 * g;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __uint_as_float(ld16(p + 2 * j) << 16);
    }
};

// F32: the values (the router's matrix)
template <> struct Deq<T_F32> {
    __device__ static void group(const uint8_t* r, int g, float* w) {
        const float4* p = reinterpret_cast<const float4*>(r + 32 * g);
        const float4 a = p[0], b = p[1];
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    }
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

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
