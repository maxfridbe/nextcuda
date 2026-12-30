// dec.cu: the deepseek41 silo's decode products (silo.h: ns_ds41s_mv1) - a one-row pass's Q8_0 and Q5_K matrices with the
// arithmetic of the engine's mv_k (ds41_std.cu) for one column, bit for bit (a warp a row, lane g the group g of each
// piece of 256, its 8 products in order, the pieces in order, the lanes' xor tree), the weights' bytes read in words,
// several products in one launch.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"
#include "../ds41_deq.cuh"

#include <cstdlib>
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

// Q8_0 staged through shared memory: the piece's 272 bytes (16-byte aligned in its row) read as 17 uint4 by the warp,
// then each lane its block's scale and 8 quants as halves from there, the same values as Raw<T_Q8_0>
struct RawQ8s {
    uint32_t d, q[4];
    __device__ __forceinline__ void from(const uint8_t* sm, int g) {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(sm + (g >> 2) * 34);
        d = b[0];
        const int o = 1 + (g & 3) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = b[o + j];
    }
    __device__ __forceinline__ void make(int g, float* w) const {
        Raw<T_Q8_0> r;
        r.d = d;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.q[j] = q[j];
        r.make(g, w);
    }
};

// mv1_k's sums, bit for bit, with more of the matrix in flight: a warp R rows side by side (each its own sum in the same
// order), U pieces of each loaded before any of them is used, W warps a block. S (Q8_0 only): the pieces staged through
// shared memory in whole words
template <int T, int U, int R, int W, bool S>
__global__ void __launch_bounds__(32 * W) mvx_k(const Many m) {
    constexpr int SB = sb_bytes(T);
    __shared__ __align__(16) uint8_t stage[S ? W * R * U * 272 : 16];
    int e = 0;
    while (e + 1 < m.n && (int) blockIdx.x >= m.first[e + 1]) ++e;
    const int64_t r0 = ((int64_t) (blockIdx.x - m.first[e]) * W + threadIdx.y) * R;
    if (r0 >= m.rows[e]) return;
    const int lane = threadIdx.x;
    const float* x = m.x[e];
    const int64_t nb = m.nb[e], rows = m.rows[e];
    const uint8_t* row[R];
#pragma unroll
    for (int i = 0; i < R; ++i) row[i] = m.w[e] + (r0 + i < rows ? r0 + i : r0) * m.rowb[e];
    float acc[R];
#pragma unroll
    for (int i = 0; i < R; ++i) acc[i] = 0.f;
    uint8_t* sm = stage + threadIdx.y * (S ? R * U * 272 : 0);
    for (int64_t k0 = 0; k0 < nb; k0 += U) {
        Raw<T> raw[R][U];
        if constexpr (S) {
            // R x U pieces of 17 words, the warp's lanes in turn
            for (int i = lane; i < R * U * 17; i += 32) {
                const int p = i / 17, wd = i % 17, ri = p / U, u = p % U;
                if (k0 + u < nb) reinterpret_cast<uint4*>(sm + p * 272)[wd] = __ldg(reinterpret_cast<const uint4*>(row[ri] + (k0 + u) * SB) + wd);
            }
            __syncwarp();
        } else {
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int i = 0; i < R; ++i)
                    if (k0 + u < nb) raw[i][u].load(row[i] + (k0 + u) * SB, lane);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (k0 + u >= nb) break;
            const float4* xv = reinterpret_cast<const float4*>(x + (k0 + u) * 256 + lane * 8);
            const float4 a = xv[0], b = xv[1];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                float wv[8];
                if constexpr (S) {
                    RawQ8s q;
                    q.from(sm + (i * U + u) * 272, lane);
                    q.make(lane, wv);
                } else {
                    raw[i][u].make(lane, wv);
                }
                float s = acc[i];
                s = fmaf(wv[0], a.x, s); s = fmaf(wv[1], a.y, s); s = fmaf(wv[2], a.z, s); s = fmaf(wv[3], a.w, s);
                s = fmaf(wv[4], b.x, s); s = fmaf(wv[5], b.y, s); s = fmaf(wv[6], b.z, s); s = fmaf(wv[7], b.w, s);
                acc[i] = s;
            }
        }
        if constexpr (S) __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const float s = warp_sum(acc[i]);
        if (lane == 0 && r0 + i < rows) m.y[e][r0 + i] = s;
    }
}

}  // namespace

// a variant's launch: cfg = U | R << 4 | W << 8 | S << 12 (the ones built below); 0 is mv1_k
template <int T, int U, int R, int W, bool S>
static void mvx_launch(ns_gpu* g, Many& m, const int64_t* rows, int n) {
    int blocks = 0;
    for (int i = 0; i < n; ++i) {
        m.first[i] = blocks;
        blocks += (int) ((rows[i] + W * R - 1) / (W * R));
    }
    m.first[n] = blocks;
    if (blocks > 0) mvx_k<T, U, R, W, S><<<blocks, dim3(32, W), 0, g->q>>>(m);
}

template <int T>
static int mvx_pick(ns_gpu* g, int cfg, Many& m, const int64_t* rows, int n) {
    switch (cfg) {
#define C(U, R, W) case (U | R << 4 | W << 8): mvx_launch<T, U, R, W, false>(g, m, rows, n); return 0;
        C(1, 1, 4) C(2, 1, 4) C(4, 1, 4) C(1, 2, 4) C(2, 2, 4) C(4, 2, 4) C(1, 4, 4) C(2, 4, 4)
        C(1, 1, 8) C(2, 1, 8) C(4, 1, 8) C(1, 2, 8) C(2, 2, 8) C(1, 1, 2) C(2, 1, 2) C(4, 1, 2)
#undef C
    }
    if constexpr (T == T_Q8_0) {
        switch (cfg) {
#define C(U, R, W) case (U | R << 4 | W << 8 | 1 << 12): mvx_launch<T, U, R, W, true>(g, m, rows, n); return 0;
            C(1, 1, 4) C(2, 1, 4) C(4, 1, 4) C(1, 2, 4) C(2, 2, 4) C(1, 1, 8) C(2, 1, 8)
#undef C
        }
    }
    return ns_fail("ns_ds41s_mv1_cfg: no variant " + std::to_string(cfg));
}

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

// ---- a few rows (2 to 8: a draft's check) ----
// mv_k (ds41_std.cu) for nc columns, bit for bit for every (row, column): a warp a row, lane g the group g of each piece,
// a column's 8 products of a lane in order, the pieces in order, the lanes' xor tree - each column's sum the very sum
// of mv1_k and of mv_k<T, NC>; the weights' raw words read U pieces ahead and decoded once for all the columns. Up to
// NS_DS41S_MANY products in one launch, each its own x and y with their row strides
namespace {
struct ManyN {
    const uint8_t* w[NS_DS41S_MANY];
    const float* x[NS_DS41S_MANY];
    float* y[NS_DS41S_MANY];
    int64_t rowb[NS_DS41S_MANY], rows[NS_DS41S_MANY], xs[NS_DS41S_MANY], ys[NS_DS41S_MANY];
    int first[NS_DS41S_MANY + 1];
    int n;
    int64_t nb;
};

template <int T, int NC, int U, int R>
__global__ void __launch_bounds__(32 * WARPS) mvn_k(const ManyN m, int nc) {
    constexpr int SB = sb_bytes(T);
    int e = 0;
    while (e + 1 < m.n && (int) blockIdx.x >= m.first[e + 1]) ++e;
    // a warp R rows side by side (each its own sums, in mv_k's order), each activation value read once for them
    const int64_t r0 = ((int64_t) (blockIdx.x - m.first[e]) * WARPS + threadIdx.y) * R;
    const int64_t rows = m.rows[e];
    if (r0 >= rows) return;
    const int lane = threadIdx.x;
    const uint8_t* row[R];
#pragma unroll
    for (int i = 0; i < R; ++i) row[i] = m.w[e] + (r0 + i < rows ? r0 + i : r0) * m.rowb[e];
    const float* x = m.x[e];
    const int64_t nb = m.nb, xs = m.xs[e];
    float acc[R][NC];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[i][c] = 0.f;
    for (int64_t k0 = 0; k0 < nb; k0 += U) {
        Raw<T> raw[R][U];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (k0 + u < nb) raw[i][u].load(row[i] + (k0 + u) * SB, lane);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (k0 + u >= nb) break;
            float wv[R][8];
#pragma unroll
            for (int i = 0; i < R; ++i) raw[i][u].make(lane, wv[i]);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c >= nc) break;
                const float4* xv = reinterpret_cast<const float4*>(x + (int64_t) c * xs + (k0 + u) * 256 + lane * 8);
                const float4 a = xv[0], b = xv[1];
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    float s = acc[i][c];
                    s = fmaf(wv[i][0], a.x, s); s = fmaf(wv[i][1], a.y, s); s = fmaf(wv[i][2], a.z, s); s = fmaf(wv[i][3], a.w, s);
                    s = fmaf(wv[i][4], b.x, s); s = fmaf(wv[i][5], b.y, s); s = fmaf(wv[i][6], b.z, s); s = fmaf(wv[i][7], b.w, s);
                    acc[i][c] = s;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            const float s = warp_sum(acc[i][c]);
            if (lane == 0 && r0 + i < rows) m.y[e][(int64_t) c * m.ys[e] + r0 + i] = s;
        }
}

// blocks for each product at R rows a warp; the launch
template <int T, int NC, int U, int R>
void mvn_go(ns_gpu* g, ManyN& m, int nc) {
    int blocks = 0;
    for (int i = 0; i < m.n; ++i) {
        m.first[i] = blocks;
        blocks += (int) ((m.rows[i] + WARPS * R - 1) / (WARPS * R));
    }
    m.first[m.n] = blocks;
    if (blocks > 0) mvn_k<T, NC, U, R><<<blocks, dim3(32, WARPS), 0, g->q>>>(m, nc);
}

// mvn_k with the activations in shared memory, P pieces at a time for the block's SW warps (each R rows): x read from L2
// once a block in place of once a warp; [piece][column][half][lane] so that a warp's float4 reads are one line each.
// Every (row, column) the sums of mvn_k (and so of mv1_k / mv_k): a lane's 8 products in order, the pieces in order
constexpr int SW = 8;
template <int T, int NC, int R, int P>
__global__ void __launch_bounds__(32 * SW) mvs_k(const ManyN m, int nc) {
    constexpr int SB = sb_bytes(T);
    __shared__ float4 xs4[P * NC * 64];
    int e = 0;
    while (e + 1 < m.n && (int) blockIdx.x >= m.first[e + 1]) ++e;
    const int64_t r0 = ((int64_t) (blockIdx.x - m.first[e]) * SW + threadIdx.y) * R;
    const int64_t rows = m.rows[e];
    const bool live = r0 < rows;
    const int lane = threadIdx.x, tid = threadIdx.y * 32 + lane;
    const uint8_t* row[R];
#pragma unroll
    for (int i = 0; i < R; ++i) row[i] = m.w[e] + (r0 + i < rows ? r0 + i : rows - 1) * m.rowb[e];
    const float* x = m.x[e];
    const int64_t nb = m.nb, xs = m.xs[e];
    float acc[R][NC];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[i][c] = 0.f;
    for (int64_t k0 = 0; k0 < nb; k0 += P) {
        const int np = nb - k0 < P ? (int) (nb - k0) : P;
        Raw<T> raw[R][P];
        if (live) {
#pragma unroll
            for (int u = 0; u < P; ++u)
#pragma unroll
                for (int i = 0; i < R; ++i)
                    if (u < np) raw[i][u].load(row[i] + (k0 + u) * SB, lane);
        }
        __syncthreads();
        for (int j = tid; j < np * nc * 64; j += 32 * SW) {
            const int u = j / (nc * 64), rem = j % (nc * 64), c = rem / 64, q = rem % 64;
            xs4[(u * NC + c) * 64 + (q & 1) * 32 + (q >> 1)] = reinterpret_cast<const float4*>(x + (int64_t) c * xs + (k0 + u) * 256)[q];
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int u = 0; u < P; ++u) {
                if (u >= np) break;
                float wv[R][8];
#pragma unroll
                for (int i = 0; i < R; ++i) raw[i][u].make(lane, wv[i]);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c >= nc) break;
                    const float4 a = xs4[(u * NC + c) * 64 + lane], b = xs4[(u * NC + c) * 64 + 32 + lane];
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        float s = acc[i][c];
                        s = fmaf(wv[i][0], a.x, s); s = fmaf(wv[i][1], a.y, s); s = fmaf(wv[i][2], a.z, s); s = fmaf(wv[i][3], a.w, s);
                        s = fmaf(wv[i][4], b.x, s); s = fmaf(wv[i][5], b.y, s); s = fmaf(wv[i][6], b.z, s); s = fmaf(wv[i][7], b.w, s);
                        acc[i][c] = s;
                    }
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= nc) break;
            const float s = warp_sum(acc[i][c]);
            if (lane == 0 && r0 + i < rows) m.y[e][(int64_t) c * m.ys[e] + r0 + i] = s;
        }
}

template <int T, int NC, int R>
void mvs_go(ns_gpu* g, ManyN& m, int nc) {
    int blocks = 0;
    for (int i = 0; i < m.n; ++i) {
        m.first[i] = blocks;
        blocks += (int) ((m.rows[i] + SW * R - 1) / (SW * R));
    }
    m.first[m.n] = blocks;
    if (blocks > 0) mvs_k<T, NC, R, 2><<<blocks, dim3(32, SW), 0, g->q>>>(m, nc);
}

// (NC the columns rounded up: 2, 4, 8; R rows a warp: 1, 2 or 4)
template <int T, int U>
void mvn_launch(ns_gpu* g, ManyN& m, int nc, int r, bool sm) {
    if (sm) {
        if (nc <= 2) mvs_go<T, 2, 2>(g, m, nc);
        else if (nc <= 4) { if (r >= 4) mvs_go<T, 4, 4>(g, m, nc); else mvs_go<T, 4, 2>(g, m, nc); }
        else { if (r >= 4) mvs_go<T, 8, 4>(g, m, nc); else mvs_go<T, 8, 2>(g, m, nc); }
        return;
    }
    if (nc <= 2) { if (r >= 2) mvn_go<T, 2, U, 2>(g, m, nc); else mvn_go<T, 2, U, 1>(g, m, nc); }
    else if (nc <= 4) { if (r >= 4) mvn_go<T, 4, U, 4>(g, m, nc); else if (r >= 2) mvn_go<T, 4, U, 2>(g, m, nc); else mvn_go<T, 4, U, 1>(g, m, nc); }
    else { if (r >= 4) mvn_go<T, 8, U, 4>(g, m, nc); else if (r >= 2) mvn_go<T, 8, U, 2>(g, m, nc); else mvn_go<T, 8, U, 1>(g, m, nc); }
}
}  // namespace

static int many_n(ns_gpu* g, int type, int n, const void* const* w, const int64_t* rowb, const float* const* x, const int64_t* xs, float* const* y,
                  const int64_t* ys, const int64_t* rows, int64_t cols, int64_t ncols, int u, int r, bool sm) {
    if (n < 1 || n > NS_DS41S_MANY) return ns_fail("ns_ds41s_mvn_many: 1 to 8 products");
    if (ncols < 1 || ncols > 8) return ns_fail("ns_ds41s_mvn_many: 1 to 8 columns");
    if (!ns_ds41s_mv1_supported(type, cols)) return ns_fail("ns_ds41s_mvn: type " + std::to_string(type) + " with " + std::to_string(cols) + " columns");
    ManyN m{};
    m.n = n;
    m.nb = cols / 256;
    int64_t all = 0;
    for (int i = 0; i < n; ++i) {
        if (((uintptr_t) x[i] & 15) || ((uintptr_t) w[i] & 15) || (xs[i] & 3) || rowb[i] != cols / 256 * sb_bytes(type))
            return ns_fail("ns_ds41s_mvn: x, its rows or the matrix not 16-byte aligned, or the matrix's rows");
        m.w[i] = reinterpret_cast<const uint8_t*>(w[i]);
        m.x[i] = x[i];
        m.y[i] = y[i];
        m.rowb[i] = rowb[i];
        m.rows[i] = rows[i];
        m.xs[i] = xs[i];
        m.ys[i] = ys[i];
        all += rows[i];
    }
    if (all == 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const int nc = (int) ncols;
    if (type == T_Q8_0) { if (u >= 2) mvn_launch<T_Q8_0, 2>(g, m, nc, r, sm); else mvn_launch<T_Q8_0, 1>(g, m, nc, r, sm); }
    else if (type == T_F32) { if (u >= 2) mvn_launch<T_F32, 2>(g, m, nc, r, sm); else mvn_launch<T_F32, 1>(g, m, nc, r, sm); }
    else { if (u >= 2) mvn_launch<T_Q5_K, 2>(g, m, nc, r, sm); else mvn_launch<T_Q5_K, 1>(g, m, nc, r, sm); }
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

int ns_ds41s_mvn_many(ns_gpu* g, int type, int n, const void* const* w, const int64_t* rowb, const float* const* x, const int64_t* xs, float* const* y,
                      const int64_t* ys, const int64_t* rows, int64_t cols, int64_t ncols) {
    NS_TRY
    static const int u = [] { const char* v = getenv("NS_DS41S_MVN_U"); return v ? atoi(v) : 1; }();
    // rows a warp: NS_DS41S_MVN_R, else 1 for up to 2 columns, 2 for 3 or 4, 4 for more
    static const int rf = [] { const char* v = getenv("NS_DS41S_MVN_R"); return v ? atoi(v) : 0; }();
    const int r = rf > 0 ? rf : ncols <= 2 ? 1 : ncols <= 4 ? 2 : 4;
    // the activations through shared memory (mvs_k): NS_DS41S_MVN_SMEM columns or more (default 0: never; measured
    // 2026-12-26 slower at 3 to 6 columns, faster at 8)
    static const int smin = [] { const char* v = getenv("NS_DS41S_MVN_SMEM"); return v ? atoi(v) : 0; }();
    const bool sm = smin > 0 && ncols >= smin;
    return many_n(g, type, n, w, rowb, x, xs, y, ys, rows, cols, ncols, u, sm && rf <= 0 ? 2 : r, sm);
    NS_CATCH
}

int ns_ds41s_mv1_cfg(ns_gpu* g, int cfg, int type, int n, const void* const* w, const int64_t* rowb, const float* const* x, float* const* y, const int64_t* rows, int64_t cols) {
    NS_TRY
    if (cfg == 0) return many(g, type, n, w, rowb, x, y, rows, cols);
    if (n < 1 || n > NS_DS41S_MANY) return ns_fail("ns_ds41s_mv1_cfg: 1 to 8 products");
    if (!ns_ds41s_mv1_supported(type, cols)) return ns_fail("ns_ds41s_mv1_cfg: type or columns");
    Many m{};
    m.n = n;
    for (int i = 0; i < n; ++i) {
        if (((uintptr_t) x[i] & 15) || ((uintptr_t) w[i] & 15) || rowb[i] != cols / 256 * sb_bytes(type)) return ns_fail("ns_ds41s_mv1_cfg: alignment or rows");
        m.w[i] = reinterpret_cast<const uint8_t*>(w[i]);
        m.x[i] = x[i];
        m.y[i] = y[i];
        m.rowb[i] = rowb[i];
        m.rows[i] = rows[i];
        m.nb[i] = cols / 256;
    }
    NS_CU(cudaSetDevice(g->dev));
    int r = type == T_Q8_0 ? mvx_pick<T_Q8_0>(g, cfg, m, rows, n) : type == T_Q5_K ? mvx_pick<T_Q5_K>(g, cfg, m, rows, n) : ns_fail("ns_ds41s_mv1_cfg: Q8_0 or Q5_K");
    if (r) return r;
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
