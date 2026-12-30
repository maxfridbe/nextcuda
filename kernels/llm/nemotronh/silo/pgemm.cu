// pgemm.cu: the nemotronh silo's grouped prompt-pass MoE GEMM (silo.h: ns_nhs_moe_prompt).
// Every routed expert's tokens in a prompt pass run in one kernel launch: weights are decoded from any
// nh_blocks.cuh format (NVFP4, Q5_0, Q5_1, Q4_K, Q6_K, Q8_0, ...) straight into swizzled shared memory as half
// (no per-expert w16 expansion to global memory, no per-expert cuBLAS launch).
// Block: BM=64 token rows x BN=64 output rows, BK=64 (2 nsq::Sub per row), 128 threads (4 warps of 32 x 32):
// all 128 threads decode weights in parallel (2 pieces/row) and load activations vectorized (uint4), then multiply
// with bank-conflict-free ldmatrix.m8n8.x4 + mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (16 KiB smem -> 4-6 blocks/SM).
#include "ns.h"
#include "ns_internal.hpp"
#include "nh_blocks.cuh"
#include "silo.h"

#include <cuda_fp16.h>
#include <cstdint>

namespace {

using nsq::Fmt;
using nsq::Sub;

constexpr int BM = 64, BN = 64, BK = 64;

__device__ __forceinline__ int swz16(int row, int chunk8) {
    return row * BK + ((chunk8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ void ldsm4(uint32_t* d, const __half* p) {
    const uint32_t at = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(at));
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// tiles: [group_idx, first_row_of_x_and_y, n_rows] per tile; wptrs[group_idx] -> expert weight matrix [N][K]
template <int T>
__global__ void __launch_bounds__(128, 4) moe_prompt_k(const unsigned long long* __restrict__ wptrs, size_t rb, int64_t N, int64_t K,
                                                       const __half* __restrict__ x, float* __restrict__ y, const int32_t* __restrict__ tiles) {
    __shared__ __align__(16) __half Xs[BM * BK];
    __shared__ __align__(16) __half Ws[BN * BK];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int gi = tiles[blockIdx.y * 3];
    const int r0 = tiles[blockIdx.y * 3 + 1];
    const int nr = tiles[blockIdx.y * 3 + 2];
    const int64_t n0 = (int64_t) blockIdx.x * BN;
    const int wm = (wi >> 1) * 32, wn = (wi & 1) * 32;
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(wptrs[gi]);
    constexpr int spb = Fmt<T>::qk / 32;
    const int64_t nsteps = K / BK;

    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;

    const int w_r = tid >> 1;      // 0..63
    const int w_p = tid & 1;       // 0..1 (which 32-element piece inside BK=64)
    const uint8_t* wrow = wbase + (size_t) (n0 + w_r) * rb;

    for (int64_t st = 0; st < nsteps; ++st) {
        const int64_t l = st * 2 + w_p;
        // All 128 threads decode 64 rows x 2 pieces of 32 = 64 x 64 half weights into swizzled Ws
        Sub p;
        nsq::sub<T>(wrow + (size_t) (l / spb) * Fmt<T>::bytes, (int) (l % spb), p);
        uint4 wo[4];
        uint32_t* ow = reinterpret_cast<uint32_t*>(wo);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sc = i < 4 ? p.s0 : p.s1;
            const float of = i < 4 ? p.m0 : p.m1;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float v0 = (float) (int8_t) (p.v[i] >> (16 * k));
                const float v1 = (float) (int8_t) (p.v[i] >> (16 * k + 8));
                const __half2 h = (Fmt<T>::mins == 0)
                                      ? __floats2half2_rn(sc * v0, sc * v1)
                                      : __floats2half2_rn(__fmaf_rn(sc, v0, of), __fmaf_rn(sc, v1, of));
                ow[2 * i + k] = *reinterpret_cast<const uint32_t*>(&h);
            }
        }
        // All 128 threads load 64 rows x 64 halves = 512 uint4s (4 per thread) from global x
        uint4 xo[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128;
            const int rr = i >> 3, c8 = i & 7;
            xo[u] = rr < nr ? *reinterpret_cast<const uint4*>(x + (int64_t) (r0 + rr) * K + st * BK + (c8 << 3))
                            : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) *reinterpret_cast<uint4*>(Ws + swz16(w_r, (w_p << 2) + q)) = wo[q];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128;
            const int rr = i >> 3, c8 = i & 7;
            *reinterpret_cast<uint4*>(Xs + swz16(rr, c8)) = xo[u];
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int xr = wm + mt * 16 + (lane & 15);
                const int xc = (kk << 1) + (lane >> 4);
                ldsm4(a[mt], Xs + swz16(xr, xc));
            }
#pragma unroll
            for (int n2 = 0; n2 < 2; ++n2) {
                uint32_t b[4];
                const int wr = wn + n2 * 16 + ((lane >> 4) << 3) + (lane & 7);
                const int wc = (kk << 1) + ((lane >> 3) & 1);
                ldsm4(b, Ws + swz16(wr, wc));
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma16816(acc[mt][2 * n2], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[0], b[1]);
                    mma16816(acc[mt][2 * n2 + 1], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[2], b[3]);
                }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int rr = wm + mt * 16 + g;
            const int64_t c = n0 + wn + nt * 8 + 2 * tq;
            if (rr < nr) *reinterpret_cast<float2*>(y + (int64_t) (r0 + rr) * N + c) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            if (rr + 8 < nr) *reinterpret_cast<float2*>(y + (int64_t) (r0 + rr + 8) * N + c) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
        }
}

}  // namespace

extern "C" {

int ns_nhs_moe_prompt_supported(int type, int64_t N, int64_t K) {
    const int2 f = nsq::fmt_of(type);
    return f.x > 0 && N > 0 && K > 0 && N % BN == 0 && K % BK == 0 && K % f.x == 0 ? 1 : 0;
}

int ns_nhs_moe_prompt(ns_gpu* g, int type, const unsigned long long* wptrs, int64_t N, int64_t K, const void* x, float* y, const int32_t* tiles,
                      int64_t ntiles) {
    NS_TRY
    if (!ns_nhs_moe_prompt_supported(type, N, K)) return ns_fail("ns_nhs_moe_prompt: unsupported type or shape (N % 64, K % 64)");
    if (ntiles <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const int2 f = nsq::fmt_of(type);
    const size_t rb = (size_t) (K / f.x) * (size_t) f.y;
    const dim3 grid((unsigned) (N / BN), (unsigned) ntiles);
    switch (type) {
#define NHS_PM(TY) case TY: moe_prompt_k<TY><<<grid, 128, 0, g->q>>>(wptrs, rb, N, K, (const __half*) x, y, tiles); break;
        NSQ_TYPES_NH(NHS_PM)
#undef NHS_PM
        default: return ns_fail("ns_nhs_moe_prompt: unknown type");
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
