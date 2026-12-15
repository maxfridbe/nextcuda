// dec.cu: the deepseek41 silo's decode products (silo.h: ns_ds41s_mv1) - a one-row pass's Q8_0 and Q5_K matrices with the
// arithmetic of the engine's mv_k (ds41_std.cu) for one column, bit for bit (a warp a row, lane g the group g of each
// piece of 256, its 8 products in order, the pieces in order, the lanes' xor tree), the weights' bytes read in words,
// several products in one launch.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"
#include "../ds41_deq.cuh"

#include <string>

namespace {

// the engine's decoders (ds41_deq.cuh) with the same expressions, in two steps: a lane's raw words of a piece loaded
// first (U pieces ahead, so that a warp has U pieces' reads in flight and not one), then its 8 weights made from them.
// Q5_K: the block's 16-byte head (d, dmin, the 12 scale bytes) and the group's 8 quant bytes and 8 high-bit bytes, all
// aligned in its 176-byte block. Q8_0: the group's block scale and 8 quants as halves (2-byte aligned).
template <int T> struct Raw;
template <> struct Raw<T_Q5_K> {
    uint4 head;
    uint2 qh, qs;
    __device__ __forceinline__ void load(const uint8_t* b, int g) {
        const int v = g * 8, j = v >> 6, l0 = (v & 63) & 31;
        head = __ldg(reinterpret_cast<const uint4*>(b));
        qh = __ldg(reinterpret_cast<const uint2*>(b + 16 + l0));
        qs = __ldg(reinterpret_cast<const uint2*>(b + 48 + 32 * j + l0));
    }
    __device__ __forceinline__ void make(int g, float* w) const {
        const int v = g * 8, j = v >> 6, u = v & 63, hi = u >> 5;
        const int is = 2 * j + hi;
        // q[i] = byte 4 + i of the head
        // (selects, not an indexed array: that would live in local memory)
        auto q = [&](int i) -> uint32_t {
            const int p = 4 + i;
            const uint32_t wd = p < 8 ? head.y : p < 12 ? head.z : head.w;
            return (wd >> (8 * (p & 3))) & 0xFF;
        };
        const uint32_t sc = is < 4 ? (q(is) & 63) : ((q(is + 4) & 0xF) | ((q(is - 4) >> 6) << 4));
        const uint32_t mn = is < 4 ? (q(is + 4) & 63) : ((q(is + 4) >> 4) | ((q(is) >> 6) << 4));
        const float d = __half2float(__ushort_as_half((unsigned short) (head.x & 0xFFFF)));
        const float dm = __half2float(__ushort_as_half((unsigned short) (head.x >> 16)));
        const float d1 = __fmul_rn(d, (float) sc), m1 = __fmul_rn(dm, (float) mn);
        // the 8 quants 0..31 four to a word (nibble, then the high bit as 16), each made a float exactly by the 2^23 trick
        // (its byte the low mantissa of 2^23, 2^23 taken off: no integer-to-float conversion, a quarter-rate op)
        const uint32_t q0 = (hi ? (qs.x >> 4) & 0x0F0F0F0Fu : qs.x & 0x0F0F0F0Fu) | (((qh.x >> is) & 0x01010101u) << 4);
        const uint32_t q1 = (hi ? (qs.y >> 4) & 0x0F0F0F0Fu : qs.y & 0x0F0F0F0Fu) | (((qh.y >> is) & 0x01010101u) << 4);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float qf = __fsub_rn(__int_as_float((int) __byte_perm(k < 4 ? q0 : q1, 0x4B000000u, (k & 3) | 0x7540)), 8388608.f);
            w[k] = __fsub_rn(__fmul_rn(d1, qf), m1);
        }
    }
};
template <> struct Raw<T_F32> {
    float4 a, b;
    __device__ __forceinline__ void load(const uint8_t* r, int g) {
        const float4* p = reinterpret_cast<const float4*>(r + 32 * g);
        a = __ldg(p);
        b = __ldg(p + 1);
    }
    __device__ __forceinline__ void make(int, float* w) const {
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
    }
};
template <> struct Raw<T_Q8_0> {
    uint32_t d, q[4];
    __device__ __forceinline__ void load(const uint8_t* r, int g) {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(r + (g >> 2) * 34);
        d = __ldg(b);
        const int o = 1 + (g & 3) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = __ldg(b + o + j);
    }
    __device__ __forceinline__ void make(int, float* w) const {
        const float dd = __half2float(__ushort_as_half((unsigned short) d));
        // (a signed byte v as v + 128, the 2^23 trick as for Q5_K)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = q[j] ^ 0x8080u;
            w[2 * j] = __fmul_rn(__fsub_rn(__int_as_float((int) __byte_perm(u, 0x4B000000u, 0x7540)), 8388736.f), dd);
            w[2 * j + 1] = __fmul_rn(__fsub_rn(__int_as_float((int) __byte_perm(u, 0x4B000000u, 0x7541)), 8388736.f), dd);
        }
    }
};

constexpr int WARPS = 4;

// up to 8 products of one type in one launch (silo.h: ns_ds41s_mv1_many): each its blocks of the grid, in order
struct Many {
    const uint8_t* w[NS_DS41S_MANY];
    const float* x[NS_DS41S_MANY];
    float* y[NS_DS41S_MANY];
    int64_t rowb[NS_DS41S_MANY], rows[NS_DS41S_MANY], nb[NS_DS41S_MANY];
    int first[NS_DS41S_MANY + 1];
    int n;
};

// mv_k (ds41_std.cu) for one column: a warp a row, the same sums in the same order (each piece's raw words loaded, then
// its weights made); the products of `m` side by side, a block of WARPS rows of one of them at a time
template <int T>
__global__ void __launch_bounds__(32 * WARPS) mv1_k(const Many m) {
    constexpr int SB = sb_bytes(T);
    int e = 0;
    while (e + 1 < m.n && (int) blockIdx.x >= m.first[e + 1]) ++e;
    const int64_t r = (int64_t) (blockIdx.x - m.first[e]) * WARPS + threadIdx.y;
    if (r >= m.rows[e]) return;
    const int lane = threadIdx.x;
    const uint8_t* row = m.w[e] + r * m.rowb[e];
    const float* x = m.x[e];
    const int64_t nb = m.nb[e];
    float acc = 0.f;
    for (int64_t k = 0; k < nb; ++k) {
        Raw<T> raw;
        raw.load(row + k * SB, lane);
        const float4* xv = reinterpret_cast<const float4*>(x + k * 256 + lane * 8);
        const float4 a = xv[0], b = xv[1];
        float wv[8];
        raw.make(lane, wv);
        float s = acc;
        s = fmaf(wv[0], a.x, s); s = fmaf(wv[1], a.y, s); s = fmaf(wv[2], a.z, s); s = fmaf(wv[3], a.w, s);
        s = fmaf(wv[4], b.x, s); s = fmaf(wv[5], b.y, s); s = fmaf(wv[6], b.z, s); s = fmaf(wv[7], b.w, s);
        acc = s;
    }
    const float s = warp_sum(acc);
    if (lane == 0) m.y[e][r] = s;
}

}  // namespace

static int many(ns_gpu* g, int type, int n, const void* const* w, const int64_t* rowb, const float* const* x, float* const* y, const int64_t* rows, int64_t cols) {
    if (n < 1 || n > NS_DS41S_MANY) return ns_fail("ns_ds41s_mv1_many: 1 to 8 products");
    if (!ns_ds41s_mv1_supported(type, cols)) return ns_fail("ns_ds41s_mv1: type " + std::to_string(type) + " with " + std::to_string(cols) + " columns");
    Many m{};
    m.n = n;
    int blocks = 0;
    for (int i = 0; i < n; ++i) {
        if (((uintptr_t) x[i] & 15) || ((uintptr_t) w[i] & 15) || rowb[i] != cols / 256 * sb_bytes(type)) return ns_fail("ns_ds41s_mv1: x or the matrix not 16-byte aligned, or its rows");
        m.w[i] = reinterpret_cast<const uint8_t*>(w[i]);
        m.x[i] = x[i];
        m.y[i] = y[i];
        m.rowb[i] = rowb[i];
        m.rows[i] = rows[i];
        m.nb[i] = cols / 256;
        m.first[i] = blocks;
        blocks += (int) ((rows[i] + WARPS - 1) / WARPS);
    }
    m.first[n] = blocks;
    if (blocks == 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const dim3 blk(32, WARPS);
    if (type == T_Q8_0) mv1_k<T_Q8_0><<<blocks, blk, 0, g->q>>>(m);
    else if (type == T_F32) mv1_k<T_F32><<<blocks, blk, 0, g->q>>>(m);
    else mv1_k<T_Q5_K><<<blocks, blk, 0, g->q>>>(m);
    NS_LAUNCH_CHECK();
    return 0;
}

namespace {
}  // namespace

extern "C" {

int ns_ds41s_mv1_supported(int type, int64_t cols) {
    if (cols <= 0 || cols % 256) return 0;
    const int64_t rowb = cols / 256 * sb_bytes(type);
    return (type == T_Q8_0 || type == T_Q5_K || type == T_F32) && rowb % 16 == 0;
}

int ns_ds41s_mv1(ns_gpu* g, int type, const void* w, int64_t rowb, const float* x, float* y, int64_t rows, int64_t cols) {
    NS_TRY
    return many(g, type, 1, &w, &rowb, &x, &y, &rows, cols);
    NS_CATCH
}

int ns_ds41s_mv1_many(ns_gpu* g, int type, int n, const void* const* w, const int64_t* rowb, const float* const* x, float* const* y, const int64_t* rows, int64_t cols) {
    NS_TRY
    return many(g, type, n, w, rowb, x, y, rows, cols);
    NS_CATCH
}

}  // extern "C"
