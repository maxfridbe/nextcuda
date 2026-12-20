// xmv.cu (the ampere-laptop-16g variant): the silo's expert products with the narrow rows (up to 4 blocks: the latent
// MoE's up product, 768 columns = 3 blocks) taken four rows a warp. The default's warp a row leaves a quarter of its lanes
// idle on such a row and ends after one round; here a warp's (row, block) units go four to a round, each block's sum
// the default's, the row's blocks added in order by one lane: the same bits (`nextcuda llm kernels`).
#include "ns.h"
#include "ns_internal.hpp"
#include "../../silo.h"

#include <cuda_fp16.h>

namespace {

__device__ __forceinline__ uint32_t u16_at(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t u32_at(const uint8_t* p) { return u16_at(p) | (u16_at(p + 2) << 16); }

// Q3_K: hmask [32], qs [64], 12 scale bytes (6 bits, minus 32), half d. Sub s (32 values): its two halves' scales
__device__ __forceinline__ int q3_scale(const uint8_t* sc, int k) {
    const int lo = k < 8 ? (sc[k] & 15) : (sc[k - 8] >> 4);
    const int hi = (sc[8 + (k & 3)] >> (2 * (k >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// Q4_K's 6-bit scale and min j of 8 from the 12 bytes at q
__device__ __forceinline__ void scale_min_k4(const uint8_t* q, int j, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// The int8 products: grid (rows / 8, tiles), 8 warps a block, a warp a row; lane l of an iteration takes block
// 4 it + l / 8, sub l % 8; the block's integers summed over its 8 lanes, the floats in order by lane 0
template<int TYPE, int RR>
__global__ void __launch_bounds__(256) xmv_k(const void* const* wptrs, const int32_t* tiles, const int32_t* arow, const int8_t* q, const float* d, float* y,
                                             int64_t rows, int64_t cols) {
    const int64_t row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int e0 = tiles[2 * blockIdx.y], cnt = tiles[2 * blockIdx.y + 1];
    constexpr int BB = TYPE == 11 ? 110 : 144;
    const int nb = (int) (cols / 256);
    const uint8_t* wr = (const uint8_t*) wptrs[e0] + row * (int64_t) nb * BB;
    float bv[4][RR];
    const int s = lane & 7;
    const int nit = (nb + 3) / 4;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it >= nit) break;
        const int blk = it * 4 + (lane >> 3);
        int vals[8];
        int sc0 = 0, sc1 = 0, mn = 0;
        float dw = 0.0f, dmw = 0.0f;
        if (blk < nb) {
            const uint8_t* b = wr + blk * BB;
            if (TYPE == 11) {
                const int n = s / 4, j = s % 4;
                sc0 = q3_scale(b + 96, 8 * n + 2 * j);
                sc1 = q3_scale(b + 96, 8 * n + 2 * j + 1);
                dw = __half2float(*(const __half*) (b + 108));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t qq = (u32_at(b + 32 + 32 * n + 4 * i) >> (2 * j)) & 0x03030303u;
                    const uint32_t hh = (u32_at(b + 4 * i) >> (4 * n + j)) & 0x01010101u;
                    vals[i] = (int) __vsub4(qq | (hh << 2), 0x04040404u);
                }
            } else {
                scale_min_k4(b + 4, s, sc0, mn);
                dw = __half2float(*(const __half*) b);
                dmw = __half2float(*(const __half*) (b + 2));
#pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] = (int) ((u32_at(b + 16 + 32 * (s / 2) + 4 * i) >> (4 * (s & 1))) & 0x0f0f0f0fu);
            }
        }
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            const bool on = r < cnt && blk < nb;
            int64_t ar = 0;
            int isc = 0, imn = 0;
            if (on) {
                ar = arow ? arow[e0 + r] : e0 + r;
                const int* a = (const int*) (q + ar * cols + blk * 256 + s * 32);
                int i0 = 0, i1 = 0, as = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    i0 = __dp4a(vals[i], a[i], i0);
                    i1 = __dp4a(vals[i + 4], a[i + 4], i1);
                }
                if (TYPE == 11) {
                    isc = sc0 * i0 + sc1 * i1;
                } else {
                    isc = sc0 * (i0 + i1);
#pragma unroll
                    for (int i = 0; i < 8; ++i) as = __dp4a(0x01010101, a[i], as);
                    imn = mn * as;
                }
            }
            // (every lane takes part in the shuffles; the integers' sum is the same in any order)
            isc += __shfl_xor_sync(0xffffffffu, isc, 1);
            isc += __shfl_xor_sync(0xffffffffu, isc, 2);
            isc += __shfl_xor_sync(0xffffffffu, isc, 4);
            imn += __shfl_xor_sync(0xffffffffu, imn, 1);
            imn += __shfl_xor_sync(0xffffffffu, imn, 2);
            imn += __shfl_xor_sync(0xffffffffu, imn, 4);
            float v = 0.0f;
            if (on) {
                const float da = d[ar * (cols / 256) + blk];
                if (TYPE == 11) v = __fmul_rn(__fmul_rn(dw, da), __int2float_rn(isc));
                else v = __fmul_rn(da, __fsub_rn(__fmul_rn(dw, __int2float_rn(isc)), __fmul_rn(dmw, __int2float_rn(imn))));
            }
            bv[it][r] = v;
        }
    }
#pragma unroll
    for (int r = 0; r < RR; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (it >= nit) break;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const float v = __shfl_sync(0xffffffffu, bv[it][r], qq * 8);
                if (it * 4 + qq < nb) acc = __fadd_rn(acc, v);
            }
        }
        if (lane == 0 && r < cnt) y[(int64_t) (e0 + r) * rows + row] = acc;
    }
}

// Rows of up to 4 blocks: grid (rows / 32, tiles), 8 warps a block, 4 rows a warp; unit u (row u / nb, block u % nb) of
// round it is lane l's when u = 4 it + l / 8; the blocks' floats through shared memory, summed in order by the row's lane
template<int TYPE, int RR>
__global__ void __launch_bounds__(256) xmv_narrow_k(const void* const* wptrs, const int32_t* tiles, const int32_t* arow, const int8_t* q, const float* d,
                                                    float* y, int64_t rows, int64_t cols) {
    __shared__ float part[8][4][4][RR];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t row0 = ((int64_t) blockIdx.x * 8 + warp) * 4;
    const int e0 = tiles[2 * blockIdx.y], cnt = tiles[2 * blockIdx.y + 1];
    constexpr int BB = TYPE == 11 ? 110 : 144;
    const int nb = (int) (cols / 256);
    const int units = 4 * nb;
    const int s = lane & 7;
    for (int it = 0; it * 4 < units; ++it) {
        const int u = it * 4 + (lane >> 3);
        const int rl = u / nb, blk = u % nb;
        const int64_t row = row0 + rl;
        const bool unit_on = u < units && row < rows;
        int vals[8];
        int sc0 = 0, sc1 = 0, mn = 0;
        float dw = 0.0f, dmw = 0.0f;
        if (unit_on) {
            const uint8_t* b = (const uint8_t*) wptrs[e0] + row * (int64_t) nb * BB + blk * BB;
            if (TYPE == 11) {
                const int n = s / 4, j = s % 4;
                sc0 = q3_scale(b + 96, 8 * n + 2 * j);
                sc1 = q3_scale(b + 96, 8 * n + 2 * j + 1);
                dw = __half2float(*(const __half*) (b + 108));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t qq = (u32_at(b + 32 + 32 * n + 4 * i) >> (2 * j)) & 0x03030303u;
                    const uint32_t hh = (u32_at(b + 4 * i) >> (4 * n + j)) & 0x01010101u;
                    vals[i] = (int) __vsub4(qq | (hh << 2), 0x04040404u);
                }
            } else {
                scale_min_k4(b + 4, s, sc0, mn);
                dw = __half2float(*(const __half*) b);
                dmw = __half2float(*(const __half*) (b + 2));
#pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] = (int) ((u32_at(b + 16 + 32 * (s / 2) + 4 * i) >> (4 * (s & 1))) & 0x0f0f0f0fu);
            }
        }
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            const bool on = r < cnt && unit_on;
            int64_t ar = 0;
            int isc = 0, imn = 0;
            if (on) {
                ar = arow ? arow[e0 + r] : e0 + r;
                const int* a = (const int*) (q + ar * cols + blk * 256 + s * 32);
                int i0 = 0, i1 = 0, as = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    i0 = __dp4a(vals[i], a[i], i0);
                    i1 = __dp4a(vals[i + 4], a[i + 4], i1);
                }
                if (TYPE == 11) {
                    isc = sc0 * i0 + sc1 * i1;
                } else {
                    isc = sc0 * (i0 + i1);
#pragma unroll
                    for (int i = 0; i < 8; ++i) as = __dp4a(0x01010101, a[i], as);
                    imn = mn * as;
                }
            }
            isc += __shfl_xor_sync(0xffffffffu, isc, 1);
            isc += __shfl_xor_sync(0xffffffffu, isc, 2);
            isc += __shfl_xor_sync(0xffffffffu, isc, 4);
            imn += __shfl_xor_sync(0xffffffffu, imn, 1);
            imn += __shfl_xor_sync(0xffffffffu, imn, 2);
            imn += __shfl_xor_sync(0xffffffffu, imn, 4);
            if (on && s == 0) {
                const float da = d[ar * (cols / 256) + blk];
                float v;
                if (TYPE == 11) v = __fmul_rn(__fmul_rn(dw, da), __int2float_rn(isc));
                else v = __fmul_rn(da, __fsub_rn(__fmul_rn(dw, __int2float_rn(isc)), __fmul_rn(dmw, __int2float_rn(imn))));
                part[warp][rl][blk][r] = v;
            }
        }
    }
    __syncwarp();
    if (lane < 4 && row0 + lane < rows) {
#pragma unroll
        for (int r = 0; r < RR; ++r) {
            if (r >= cnt) break;
            float acc = 0.0f;
            for (int blk = 0; blk < nb; ++blk) acc = __fadd_rn(acc, part[warp][lane][blk][r]);
            y[(int64_t) (e0 + r) * rows + row0 + lane] = acc;
        }
    }
}

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

}  // namespace

extern "C" {

int ns_ncs_xmv_supported(int type, int64_t cols) { return (type == 11 || type == 12) && cols % 256 == 0 && cols <= 4096 ? 1 : 0; }

int ns_ncs_xmv(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, int64_t tile_max, const int32_t* arow, const int8_t* q,
               const float* d, float* y, int64_t rows, int64_t cols) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (!ns_ncs_xmv_supported(type, cols)) return ns_fail("ns_ncs_xmv: Q3_K or Q4_K, columns a multiple of 256 up to 4096");
    if (ntiles <= 0) return 0;
    if (ntiles > 65535 || tile_max < 1 || tile_max > 8) return ns_fail("ns_ncs_xmv: 65535 tiles of 1 to 8 entries");
    const void* const* p = (const void* const*) wptrs;
    if (cols <= 1024) {
        // rows of up to 4 blocks: four rows a warp
        const dim3 grid(blocks(rows, 32), (unsigned) ntiles);
#define NCN(TY, R) xmv_narrow_k<TY, R><<<grid, 256, 0, g->q>>>(p, tiles, arow, q, d, y, rows, cols)
#define NCU(TY) if (tile_max == 1) NCN(TY, 1); else if (tile_max == 2) NCN(TY, 2); else if (tile_max <= 4) NCN(TY, 4); else NCN(TY, 8)
        if (type == 11) { NCU(11); } else { NCU(12); }
#undef NCU
#undef NCN
        NS_LAUNCH_CHECK();
        return 0;
    }
    const dim3 grid(blocks(rows, 8), (unsigned) ntiles);
#define NCS(TY, R) xmv_k<TY, R><<<grid, 256, 0, g->q>>>(p, tiles, arow, q, d, y, rows, cols)
#define NCT(TY) if (tile_max == 1) NCS(TY, 1); else if (tile_max == 2) NCS(TY, 2); else if (tile_max <= 4) NCS(TY, 4); else NCS(TY, 8)
    if (type == 11) { NCT(11); } else { NCT(12); }
#undef NCT
#undef NCS
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
