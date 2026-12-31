// attn.cu: Ling-3.3-flash's sparse attention for a prompt's rows (silo.h). Origin: nextcuda's glm5next (kernels/llm/glm5next/glm.cu, attend_many_k), changed for
// Ling's cache: rows of halves, a rotated key of 64 behind the latent's 512, which alone is summed.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int LAT = 512, ROW = 576, TILE = 16;

__device__ __forceinline__ void ldm(uint32_t (&r)[4], const void* smem) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldm_trans(uint32_t (&r)[4], const void* smem) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
// c [16][8] += a [16][16] . b [8][16]^T
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t halves(float a, float b) {
    return (uint32_t) __half_as_ushort(__float2half_rn(a)) | (uint32_t) __half_as_ushort(__float2half_rn(b)) << 16;
}

// A block a row, 8 warps = 64 heads (8 heads/warp): the cells go through shared memory 16 at a time (a row's 16-byte
// chunks swizzled so that 8 rows' reads meet no bank twice); the packed FP16 query fragments live in bank-free shared
// memory (92 KiB total <= 99 KiB opt-in on sm_86/sm_120) instead of 72 registers/thread, keeping 0 spills while halving
// KV cache reads relative to 32 heads/block.
constexpr int LING_NW = 8, LING_HB = LING_NW * 8;
constexpr int LING_E = ROW / 16, LING_EV = LAT / 16;
struct LingAttendSmem {
    __align__(16) uint32_t cell[TILE][ROW / 2];
    __align__(16) __half ps[LING_NW][8][TILE];
    __align__(16) uint32_t q0[LING_NW][LING_E][32];
    __align__(16) uint32_t q1[LING_NW][LING_E][32];
};

__global__ void __launch_bounds__(LING_NW * 32, 1) attend_many_k(const float* qa, const uint8_t* cache, float* u, int64_t H, int64_t pos0, float scale,
                                                                 const int32_t* sel, const int32_t* cnt, int64_t K) {
    extern __shared__ __align__(16) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<LingAttendSmem*>(raw_smem);
    const int64_t ng = H / LING_HB;
    const int64_t t = blockIdx.x / ng, p = pos0 + t;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, j = (lane & 3) * 2;
    const int64_t h0 = (blockIdx.x % ng) * LING_HB + w * 8;
    const int ns = cnt ? cnt[t] : -1;
    const int64_t tail = 4 * ((p + 1) / 4);
    const int n = (int) (ns < 0 ? p + 1 : 4 * (int64_t) ns + (p + 1 - tail));
    float acc[LING_EV][4];
    {
        const float* r = qa + (t * H + h0 + g) * ROW + j;
#pragma unroll
        for (int e = 0; e < LING_E; ++e) {
            sm.q0[w][e][lane] = halves(r[16 * e], r[16 * e + 1]);
            sm.q1[w][e][lane] = halves(r[16 * e + 8], r[16 * e + 9]);
        }
#pragma unroll
        for (int e = 0; e < LING_EV; ++e)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[e][k] = 0.f;
    }
    // heads j and j + 1 of the warp's: the largest score yet, and this lane's part of the sum
    float m0 = -INFINITY, m1 = -INFINITY, s0 = 0.f, s1 = 0.f;
    for (int at = 0; at < n; at += TILE) {
        __syncthreads();
        for (int b = threadIdx.x; b < TILE * LING_E; b += LING_NW * 32) {   // 16 values of cell b / E: two chunks
            const int r = b / LING_E, ch = b % LING_E, i = at + r;
            uint4 a = make_uint4(0, 0, 0, 0), c = a;
            if (i < n) {
                const int64_t cl = ns < 0 ? i : i < 4 * ns ? 4 * (int64_t) sel[t * K + i / 4] + i % 4 : tail + (i - 4 * ns);
                const uint4* z = (const uint4*) (cache + cl * ROW * 2) + 2 * ch;
                a = z[0];
                c = z[1];
            }
            *(uint4*) &sm.cell[r][((2 * ch) ^ (r & 7)) * 4] = a;
            *(uint4*) &sm.cell[r][((2 * ch + 1) ^ (r & 7)) * 4] = c;
        }
        __syncthreads();
        float c[4] = {0.f, 0.f, 0.f, 0.f};   // cells g and g + 8, heads j and j + 1
        uint32_t a[4];
#pragma unroll
        for (int e = 0; e < LING_E; ++e) {
            const int r = lane & 15, ch = 2 * e + (lane >> 4);
            ldm(a, &sm.cell[r][(ch ^ (r & 7)) * 4]);
            mma(c, a, sm.q0[w][e][lane], sm.q1[w][e][lane]);
        }
        const bool in0 = at + g < n, in1 = at + g + 8 < n;
        c[0] = in0 ? c[0] * scale : -INFINITY;
        c[1] = in0 ? c[1] * scale : -INFINITY;
        c[2] = in1 ? c[2] * scale : -INFINITY;
        c[3] = in1 ? c[3] * scale : -INFINITY;
        float n0 = fmaxf(c[0], c[2]), n1 = fmaxf(c[1], c[3]);
#pragma unroll
        for (int o = 16; o > 2; o >>= 1) {
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, o));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, o));
        }
        n0 = fmaxf(n0, m0);
        n1 = fmaxf(n1, m1);
        if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
            const float f0 = expf(m0 - n0), f1 = expf(m1 - n1);
            s0 *= f0;
            s1 *= f1;
#pragma unroll
            for (int e = 0; e < LING_EV; ++e) {
                acc[e][0] *= f0;
                acc[e][1] *= f1;
                acc[e][2] *= f0;
                acc[e][3] *= f1;
            }
            m0 = n0;
            m1 = n1;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = expf(c[k] - (k & 1 ? m1 : m0));
        sm.ps[w][j][g] = __float2half_rn(c[0]);
        sm.ps[w][j + 1][g] = __float2half_rn(c[1]);
        sm.ps[w][j][g + 8] = __float2half_rn(c[2]);
        sm.ps[w][j + 1][g + 8] = __float2half_rn(c[3]);
        s0 += c[0] + c[2];
        s1 += c[1] + c[3];
        __syncwarp();
        const uint32_t b0 = *(const uint32_t*) &sm.ps[w][g][j], b1 = *(const uint32_t*) &sm.ps[w][g][j + 8];
#pragma unroll
        for (int e = 0; e < LING_EV; ++e) {
            const int r = (lane & 7) + 8 * (lane >> 4), ch = 2 * e + ((lane >> 3) & 1);
            ldm_trans(a, &sm.cell[r][(ch ^ (r & 7)) * 4]);
            mma(acc[e], a, b0, b1);
        }
    }
#pragma unroll
    for (int o = 16; o > 2; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    float* r = u + (t * H + h0 + j) * LAT + g;
#pragma unroll
    for (int e = 0; e < LING_EV; ++e) {
        r[16 * e] = acc[e][0] / s0;
        r[LAT + 16 * e] = acc[e][1] / s1;
        r[16 * e + 8] = acc[e][2] / s0;
        r[LAT + 16 * e + 8] = acc[e][3] / s1;
    }
}

}  // namespace

extern "C" {

int ns_lings_attend_supported(int64_t T, int64_t H) { return T > 8 && H > 0 && H % LING_HB == 0; }

int ns_lings_attend(ns_gpu* g, const float* q, const void* cache, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel, const int32_t* cnt,
                    int64_t K) {
    NS_TRY
    if (T <= 0) return 0;
    if (H % LING_HB) return ns_fail("ns_lings_attend: the heads must be a multiple of 64");
    NS_CU(cudaSetDevice(g->dev));
    static bool raised[64] = {};
    if (!raised[g->dev & 63]) {
        NS_CU(cudaFuncSetAttribute(attend_many_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(LingAttendSmem)));
        raised[g->dev & 63] = true;
    }
    attend_many_k<<<(unsigned) (T * (H / LING_HB)), LING_NW * 32, sizeof(LingAttendSmem), g->q>>>(q, (const uint8_t*) cache, u, H, pos0, scale, sel, cnt, K);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
