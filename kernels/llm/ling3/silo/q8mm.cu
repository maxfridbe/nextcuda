// q8mm.cu: the routed experts' int8 products for a prompt's rows on the tensor cores (silo.h: ns_lings_q8_mm), bit for bit the engine's (ling_q8.cu,
// q8_mv_k) and the host's (llm/ling3/src/cpu). Those sum each piece of 32 weights times the row's int8 values as an integer, and only then meet the
// scales: an exact integer dot product of 32 is what one MMA (16 rows x 8 columns x 32, int8 to int32) gives for 128 (row, column) pairs. The float
// part follows q8_mv_k's order: 16 accumulators a (row, column), one a piece of a pair of blocks, the pairs in turn, then the host's tree.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cuda_fp16.h>
#include <cstdint>

#include "../../deepseek41/ds41_deq.cuh"

namespace {

// c [16][8] = a [16][32] . b [8][32]^T, int8
__device__ __forceinline__ void mma(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    c[0] = c[1] = c[2] = c[3] = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// four magnitudes (bytes of e, 8 / 25 / 43) with the signs of bits 0-3 of s, as int8: a negative byte is ~e + 1, which carries into no other
__device__ __forceinline__ uint32_t signed4(uint32_t e, uint32_t s) {
    const uint32_t one = ((s & 15u) * 0x00204081u) & 0x01010101u;
    return (e ^ (one * 255u)) + one;
}

// 8 and 4 bytes at an even address, from aligned words
__device__ __forceinline__ uint2 ld64e(const uint8_t* p) {
    const uint32_t* a = (const uint32_t*) ((uintptr_t) p & ~(uintptr_t) 3);
    const uint32_t s = ((uint32_t) (uintptr_t) p & 2u) * 8u, w0 = a[0], w1 = a[1];
    if (!s) return make_uint2(w0, w1);
    return make_uint2(__funnelshift_rc(w0, w1, 16), __funnelshift_rc(w1, (uint32_t) *(const uint16_t*) (a + 2), 16));
}
__device__ __forceinline__ uint32_t ld32e(const uint8_t* p) { return (uint32_t) ((const uint16_t*) p)[0] | (uint32_t) ((const uint16_t*) p)[1] << 16; }

// piece l of block b of a row: weights 8 g + 4 h .. + 3 with g = j / 2, h = j % 2 (lo) and g = 2 + j / 2 (hi), and the scales of its 16s (one of
// them for IQ2_XXS), the block's half scale in them
struct Bit { uint32_t lo, hi; float s[2]; };
__device__ __forceinline__ float small(uint32_t nibble, float d) { return __fmul_rn((float) (2 * (nibble & 15u) + 1) * 0.125f, d); }
template<int T> __device__ __forceinline__ Bit bit(const uint8_t* b, int l, int j) {
    const int g = j >> 1, h = j & 1;
    const float d = __half2float(*(const __half*) b);
    Bit o;
    if constexpr (T == T_IQ2_XXS) {
        const uint2 v = ld64e(b + 2 + 8 * l);
        o.lo = signed4((uint32_t) (nsq_iq2xxs_grid[(v.x >> (8 * g)) & 255u] >> (32 * h)), ksign(v.y >> (7 * g)) >> (4 * h));
        o.hi = signed4((uint32_t) (nsq_iq2xxs_grid[(v.x >> (8 * g + 16)) & 255u] >> (32 * h)), ksign(v.y >> (7 * g + 14)) >> (4 * h));
        o.s[0] = o.s[1] = small(v.y >> 28, d);
    } else if constexpr (T == T_IQ2_XS) {
        const uint2 v = ld64e(b + 2 + 8 * l);
        const uint32_t e = v.x >> (16 * g), f = v.y >> (16 * g), sc = b[66 + l];
        o.lo = signed4((uint32_t) (nsq_iq2xs_grid[e & 511u] >> (32 * h)), ksign(e >> 9) >> (4 * h));
        o.hi = signed4((uint32_t) (nsq_iq2xs_grid[f & 511u] >> (32 * h)), ksign(f >> 9) >> (4 * h));
        o.s[0] = small(sc, d);
        o.s[1] = small(sc >> 4, d);
    } else {
        const uint32_t i = ld32e(b + 2 + 4 * l), s = ld32e(b + 34 + 4 * l), qh = b[66 + l], sc = b[74 + l];
        o.lo = signed4((uint32_t) (nsq_iq2s_grid[((i >> (8 * g)) & 255u) | ((qh >> (2 * g)) & 3u) << 8] >> (32 * h)), s >> (8 * g + 4 * h));
        o.hi = signed4((uint32_t) (nsq_iq2s_grid[((i >> (8 * g + 16)) & 255u) | ((qh >> (2 * g + 4)) & 3u) << 8] >> (32 * h)), s >> (8 * g + 16 + 4 * h));
        o.s[0] = small(sc, d);
        o.s[1] = small(sc >> 4, d);
    }
    return o;
}

constexpr int WARPS = 4;                                 // 16 output rows each
constexpr int TILE = NS_LINGS_Q8_TILE, CG = TILE / 8;    // a tile's uses; the MMAs that serve them
constexpr int MAXB = 32;                                 // blocks of 256 a row

// a block a (64 output rows, tile): the weights decoded once for the tile's up to 32 uses, 8 an MMA. The accumulators' order is q8_mv_k's - one a piece
// of a pair, over the pairs - taken a piece at a time, so that only one of the 16 is held for each result; the pieces in the order in which the host's
// tree (i and i + 8, then + 4, + 2, + 1) puts them together
template<int T>
__global__ void __launch_bounds__(32 * WARPS) q8_mm_k(const uint64_t* __restrict__ wptrs, const int32_t* __restrict__ tiles, const int32_t* __restrict__ arow,
                                                      const int8_t* __restrict__ q, const float* __restrict__ d, int64_t T_, int64_t nq, float* __restrict__ y, int64_t rows,
                                                      int nb) {
    constexpr int SB = sb_bytes(T), PARTS = T == T_IQ2_XXS ? 1 : 2;
    __shared__ float dx[2][MAXB][TILE];                  // the uses' block scales: first parts, second parts
    __shared__ uint32_t many[CG];                        // the pairs in which some use of the 8 has a second part
    // Tree-reduction stack in shared memory (4 levels x 16 floats/lane/warp = 32 KiB) so IQ2_S compiles with 0 spills on sm_86.
    __shared__ float st_sm[WARPS][4][CG * 4][32];
    const int id = threadIdx.x, lane = id & 31, warp = id >> 5, g = lane >> 2, j = lane & 3;
    const int first = tiles[2 * blockIdx.y], n = tiles[2 * blockIdx.y + 1], cg = (n + 7) / 8;
    const int nb2 = (int) (nq / 256), np = nb2 / 2;
    for (int i = id; i < 2 * nb2 * TILE; i += 32 * WARPS) {
        const int c = i % TILE, b = i / TILE % nb2, part = i / TILE / nb2;
        dx[part][b][c] = c < n ? d[(part * T_ + (arow ? arow[first + c] : first + c)) * nb2 + b] : 0.f;
    }
    __syncthreads();
    if (id < CG) {
        uint32_t m = 0;
        for (int b = 0; b < nb2; ++b)
            for (int c = 0; c < 8; ++c) m |= (dx[1][b][id * 8 + c] != 0.f ? 1u : 0u) << (b >> 1);
        many[id] = m;
    }
    __syncthreads();
    const int64_t r0 = (int64_t) (blockIdx.x * WARPS + warp) * 16;
    if (r0 >= rows) return;
    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(wptrs[first]) + (r0 + g) * nb * SB;
    const uint8_t* w1 = w0 + (int64_t) 8 * nb * SB;
    // this lane's activation row in each MMA (none: zeros), and whether it has second parts to add
    const int8_t* x[CG];
    uint32_t more[CG];
#pragma unroll
    for (int k = 0; k < CG; ++k) {
        const int c = 8 * k + g;
        x[k] = c < n ? q + (int64_t) (arow ? arow[first + c] : first + c) * nq + 4 * j : nullptr;
        more[k] = many[k];
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int L = ((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3), h = L >> 3, l = L & 7;
        float acc[CG][4];
#pragma unroll
        for (int k = 0; k < CG; ++k)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[k][e] = 0.f;
        for (int p = 0; p < np; ++p) {
            const int blk = 2 * p + h;
            if (blk >= nb) break;                        // (an odd count's padding: zeros)
            const Bit a = bit<T>(w0 + (int64_t) blk * SB, l, j), b = bit<T>(w1 + (int64_t) blk * SB, l, j);
            const int at = blk * 256 + 32 * l;
#pragma unroll
            for (int k = 0; k < CG; ++k) {
                if (k >= cg) break;
                for (int part = 0; part < 2; ++part) {
                    if (part && !((more[k] >> p) & 1u)) break;
                    const int8_t* xp = x[k] + part * T_ * nq + at;
                    const uint32_t x0 = x[k] ? *(const uint32_t*) xp : 0u, x1 = x[k] ? *(const uint32_t*) (xp + 16) : 0u;
                    const float d0 = dx[part][blk][8 * k + 2 * j], d1 = dx[part][blk][8 * k + 2 * j + 1];
                    int c[4];
#pragma unroll
                    for (int s = 0; s < PARTS; ++s) {
                        if (PARTS == 1) mma(c, a.lo, b.lo, a.hi, b.hi, x0, x1);
                        else if (s == 0) mma(c, a.lo, b.lo, 0u, 0u, x0, 0u);
                        else mma(c, 0u, 0u, a.hi, b.hi, 0u, x1);
                        acc[k][0] = __fmaf_rn((float) c[0], __fmul_rn(a.s[s], d0), acc[k][0]);
                        acc[k][1] = __fmaf_rn((float) c[1], __fmul_rn(a.s[s], d1), acc[k][1]);
                        acc[k][2] = __fmaf_rn((float) c[2], __fmul_rn(b.s[s], d0), acc[k][2]);
                        acc[k][3] = __fmaf_rn((float) c[3], __fmul_rn(b.s[s], d1), acc[k][3]);
                    }
                }
            }
        }
        // (as many sums of pairs of sums as the leaves so far close)
        const int up = i & 1 ? i & 2 ? i & 4 ? i & 8 ? 4 : 3 : 2 : 1 : 0;
#pragma unroll
        for (int k = 0; k < CG; ++k)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = acc[k][e];
#pragma unroll
                for (int u = 0; u < up; ++u) v = __fadd_rn(st_sm[warp][u][k * 4 + e][lane], v);
                if (up < 4) {
                    st_sm[warp][up][k * 4 + e][lane] = v;
                } else {
                    const int c = 8 * k + 2 * j + (e & 1);
                    if (c < n) y[(int64_t) (first + c) * rows + r0 + g + (e >> 1) * 8] = v;
                }
            }
    }
}

}  // namespace

extern "C" {

int ns_lings_q8_mm_supported(int type, int64_t rows, int64_t cols) {
    return (type == T_IQ2_XXS || type == T_IQ2_XS || type == T_IQ2_S) && rows > 0 && rows % 16 == 0 && cols > 0 && cols % 256 == 0 && cols <= 8192;
}

int ns_lings_q8_mm(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, const int32_t* arow, const int8_t* q, const float* d, int64_t T,
                   float* y, int64_t rows, int64_t cols) {
    NS_TRY
    if (ntiles <= 0) return 0;
    if (!ns_lings_q8_mm_supported(type, rows, cols) || ntiles > 65535) return ns_fail("ns_lings_q8_mm: a type or shape it does not take");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t nq = (cols + 511) / 512 * 512;
    const dim3 grid((unsigned) ((rows + 16 * WARPS - 1) / (16 * WARPS)), (unsigned) ntiles);
    const uint64_t* p = reinterpret_cast<const uint64_t*>(wptrs);
    const int nb = (int) (cols / 256);
    switch (type) {
        case T_IQ2_XXS: q8_mm_k<T_IQ2_XXS><<<grid, 32 * WARPS, 0, g->q>>>(p, tiles, arow, q, d, T, nq, y, rows, nb); break;
        case T_IQ2_XS: q8_mm_k<T_IQ2_XS><<<grid, 32 * WARPS, 0, g->q>>>(p, tiles, arow, q, d, T, nq, y, rows, nb); break;
        default: q8_mm_k<T_IQ2_S><<<grid, 32 * WARPS, 0, g->q>>>(p, tiles, arow, q, d, T, nq, y, rows, nb); break;
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
