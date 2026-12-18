// pgemm.cu: the deepseek41 silo's prompt products (silo.h: ns_ds41s_mm). A block a 64 x 64 tile of y (64 rows of x,
// 64 rows of the matrix), four warps of 32 x 32, mma.sync m16n8k16 (half in, float32 sums), 32 columns at a time: one
// Q8_0 block of a row, or one Q5_K sub-block (its 6-bit scale and minimum). The 32's sums come out of the MMA in float32
// and are scaled into the float32 result: y += d (q . x) - m (sum of x).
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cuda_fp16.h>
#include <cstdint>
#include <string>

namespace {

constexpr int BM = 64, BN = 64, BK = 32, PAD = BK + 8, T_Q8_0 = 8, T_Q5_K = 13;

__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8)))); }

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pair(const __half* p) { return *reinterpret_cast<const uint32_t*>(p); }

template <int TY>
__global__ void __launch_bounds__(128) mm_k(const uint8_t* __restrict__ w, int64_t rowb, const float* __restrict__ x, int64_t xs, float* __restrict__ y, int64_t ys,
                                            int64_t rows, int64_t cols, int64_t T) {
    __shared__ __align__(16) __half Xh[BM * PAD], Xl[BM * PAD], Ws[BN * PAD];
    __shared__ float sd[BN], sm[BN], sx[BM][2];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int64_t t0 = (int64_t) blockIdx.y * BM, n0 = (int64_t) blockIdx.x * BN;
    const int wm = (wi >> 1) * 32, wn = (wi & 1) * 32;
    const int lr = tid >> 1, lh = tid & 1;   // the row (of x, of w) and the 16 of the 32 this thread loads
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.f;
    for (int64_t k0 = 0; k0 < cols; k0 += BK) {
        // x: 16 floats, as half and what the half left; their sum
        {
            float s = 0.f;
            const bool in = t0 + lr < T;
            const float4* xp = reinterpret_cast<const float4*>(x + (t0 + lr) * xs + k0 + 16 * lh);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v = in ? xp[q] : make_float4(0.f, 0.f, 0.f, 0.f);
                const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half h = __float2half_rn(vv[i]);
                    Xh[lr * PAD + 16 * lh + 4 * q + i] = h;
                    Xl[lr * PAD + 16 * lh + 4 * q + i] = __float2half_rn(vv[i] - __half2float(h));
                    s += vv[i];
                }
            }
            sx[lr][lh] = s;
        }
        // w: 16 quants as half; the 32's scale and minimum
        {
            const bool in = n0 + lr < rows;
            const uint8_t* rp = w + (in ? n0 + lr : 0) * rowb;
            if (TY == T_Q8_0) {
                const uint8_t* b = rp + (k0 / 32) * 34;
                const int8_t* q = reinterpret_cast<const int8_t*>(b + 2) + 16 * lh;
#pragma unroll
                for (int i = 0; i < 16; ++i) Ws[lr * PAD + 16 * lh + i] = __int2half_rn(in ? (int) q[i] : 0);
                if (lh == 0) { sd[lr] = in ? h2f(b) : 0.f; sm[lr] = 0.f; }
            } else {
                const uint8_t* b = rp + (k0 / 256) * 176;
                const int is = (int) ((k0 % 256) / 32), j = is >> 1, hi = is & 1;
                const uint8_t* qq = b + 4;
                const uint8_t* qh = b + 16;
                const uint8_t* qs = b + 48 + 32 * j;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int l = 16 * lh + i;
                    const int v = ((hi ? (qs[l] >> 4) : (qs[l] & 0xF)) + ((qh[l] >> is) & 1 ? 16 : 0));
                    Ws[lr * PAD + l] = __int2half_rn(in ? v : 0);
                }
                if (lh == 0) {
                    const uint32_t sc = is < 4 ? (qq[is] & 63) : ((qq[is + 4] & 0xF) | ((qq[is - 4] >> 6) << 4));
                    const uint32_t mn = is < 4 ? (qq[is + 4] & 63) : ((qq[is + 4] >> 4) | ((qq[is] >> 6) << 4));
                    sd[lr] = in ? h2f(b) * (float) sc : 0.f;
                    sm[lr] = in ? h2f(b + 2) * (float) mn : 0.f;
                }
            }
        }
        __syncthreads();
        float c[2][4][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int jn = 0; jn < 4; ++jn)
#pragma unroll
                for (int v = 0; v < 4; ++v) c[i][jn][v] = 0.f;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t ah[2][4], al[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int m = wm + 16 * i + g;
                ah[i][0] = pair(&Xh[m * PAD + kk + 2 * tq]);
                ah[i][1] = pair(&Xh[(m + 8) * PAD + kk + 2 * tq]);
                ah[i][2] = pair(&Xh[m * PAD + kk + 8 + 2 * tq]);
                ah[i][3] = pair(&Xh[(m + 8) * PAD + kk + 8 + 2 * tq]);
                al[i][0] = pair(&Xl[m * PAD + kk + 2 * tq]);
                al[i][1] = pair(&Xl[(m + 8) * PAD + kk + 2 * tq]);
                al[i][2] = pair(&Xl[m * PAD + kk + 8 + 2 * tq]);
                al[i][3] = pair(&Xl[(m + 8) * PAD + kk + 8 + 2 * tq]);
            }
#pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                const int n = wn + 8 * jn + g;
                const uint32_t b0 = pair(&Ws[n * PAD + kk + 2 * tq]), b1 = pair(&Ws[n * PAD + kk + 8 + 2 * tq]);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    mma16816(c[i][jn], ah[i], b0, b1);
                    mma16816(c[i][jn], al[i], b0, b1);
                }
            }
        }
        // the 32's sums scaled into the result: c[i][jn] = {(m, n), (m, n + 1), (m + 8, n), (m + 8, n + 1)}
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int jn = 0; jn < 4; ++jn)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int m = wm + 16 * i + g + 8 * (v >> 1), n = wn + 8 * jn + 2 * tq + (v & 1);
                    const float s = sx[m][0] + sx[m][1];
                    acc[i][jn][v] = fmaf(sd[n], c[i][jn][v], fmaf(-sm[n], s, acc[i][jn][v]));
                }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int jn = 0; jn < 4; ++jn)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int64_t m = t0 + wm + 16 * i + g + 8 * (v >> 1), n = n0 + wn + 8 * jn + 2 * tq + (v & 1);
                if (m < T && n < rows) y[m * ys + n] = acc[i][jn][v];
            }
}

}  // namespace

extern "C" {

int ns_ds41s_mm_supported(int type, int64_t cols) {
    return (type == T_Q8_0 && cols % 32 == 0) || (type == T_Q5_K && cols % 256 == 0);
}

int ns_ds41s_mm(ns_gpu* g, int type, const void* w, int64_t rowb, const float* x, int64_t xs, float* y, int64_t ys, int64_t rows, int64_t cols, int64_t T) {
    NS_TRY
    if (rows <= 0 || T <= 0) return 0;
    if (!ns_ds41s_mm_supported(type, cols)) return ns_fail("ns_ds41s_mm: type " + std::to_string(type) + " with " + std::to_string(cols) + " columns");
    if ((xs & 3) || ((uintptr_t) x & 15)) return ns_fail("ns_ds41s_mm: x rows not 16-byte aligned");
    if (T > 65535 * (int64_t) BM) return ns_fail("ns_ds41s_mm: too many rows of x");
    NS_CU(cudaSetDevice(g->dev));
    const dim3 grid((unsigned) ((rows + BN - 1) / BN), (unsigned) ((T + BM - 1) / BM));
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(w);
    if (type == T_Q8_0) mm_k<T_Q8_0><<<grid, 128, 0, g->q>>>(wb, rowb, x, xs, y, ys, rows, cols, T);
    else mm_k<T_Q5_K><<<grid, 128, 0, g->q>>>(wb, rowb, x, xs, y, ys, rows, cols, T);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
