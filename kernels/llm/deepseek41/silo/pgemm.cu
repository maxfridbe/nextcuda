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

__device__ __forceinline__ uint32_t ld32_2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) __ldg(h) | ((uint32_t) __ldg(h + 1) << 16);
}

// Bit-exact unsigned byte (0..255) pair -> half2 via 1024.0 (0x6400) FP16 exponent bias subtraction.
__device__ __forceinline__ uint32_t u8x2_to_h2(uint32_t bytes, uint32_t sel, uint32_t bias_u32) {
    const uint32_t raw = __byte_perm(bytes, 0x6464u, sel);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), *reinterpret_cast<const __half2*>(&bias_u32));
    return *reinterpret_cast<const uint32_t*>(&h);
}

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
    const bool xin = t0 + lr < T;
    const bool win = n0 + lr < rows;
    const uint8_t* rp = w + (win ? n0 + lr : 0) * rowb;
    const bool w_al16 = (((uintptr_t) rp & 15) == 0);
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.f;
    for (int64_t k0 = 0; k0 < cols; k0 += BK) {
        // x: 16 floats, as half and what the half left; their sum (exact order preserved, vectorized 128-bit smem stores)
        {
            float s = 0.f;
            const float4* xp = reinterpret_cast<const float4*>(x + (t0 + lr) * xs + k0 + 16 * lh);
            uint4 xh_out[2], xl_out[2];
            uint32_t* xh_u = reinterpret_cast<uint32_t*>(xh_out);
            uint32_t* xl_u = reinterpret_cast<uint32_t*>(xl_out);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 v = xin ? __ldg(xp + q) : make_float4(0.f, 0.f, 0.f, 0.f);
                const __half h0 = __float2half_rn(v.x), h1 = __float2half_rn(v.y);
                const __half h2 = __float2half_rn(v.z), h3 = __float2half_rn(v.w);
                const __half l0 = __float2half_rn(v.x - __half2float(h0)), l1 = __float2half_rn(v.y - __half2float(h1));
                const __half l2 = __float2half_rn(v.z - __half2float(h2)), l3 = __float2half_rn(v.w - __half2float(h3));
                const __half2 p0 = __halves2half2(h0, h1), p1 = __halves2half2(h2, h3);
                const __half2 r0 = __halves2half2(l0, l1), r1 = __halves2half2(l2, l3);
                xh_u[2 * q + 0] = *reinterpret_cast<const uint32_t*>(&p0);
                xh_u[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&p1);
                xl_u[2 * q + 0] = *reinterpret_cast<const uint32_t*>(&r0);
                xl_u[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&r1);
                s += v.x; s += v.y; s += v.z; s += v.w;
            }
            uint4* xh_dst = reinterpret_cast<uint4*>(&Xh[lr * PAD + 16 * lh]);
            uint4* xl_dst = reinterpret_cast<uint4*>(&Xl[lr * PAD + 16 * lh]);
            xh_dst[0] = xh_out[0]; xh_dst[1] = xh_out[1];
            xl_dst[0] = xl_out[0]; xl_dst[1] = xl_out[1];
            sx[lr][lh] = s;
        }
        // w: 16 quants as half (vectorized global loads + bit-exact PRMT/HADD2 unpack + 128-bit smem stores); the 32's scale and minimum
        {
            uint4 ws_out[2];
            uint32_t* ws_u = reinterpret_cast<uint32_t*>(ws_out);
            if (TY == T_Q8_0) {
                const uint8_t* b = rp + (k0 / 32) * 34;
                const uint8_t* q = b + 2 + 16 * lh;
                if (win) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t u = ld32_2(q + 4 * i) ^ 0x80808080u;
                        ws_u[2 * i + 0] = u8x2_to_h2(u, 0x4140u, 0x64806480u);
                        ws_u[2 * i + 1] = u8x2_to_h2(u, 0x4342u, 0x64806480u);
                    }
                } else {
                    ws_out[0] = make_uint4(0, 0, 0, 0); ws_out[1] = make_uint4(0, 0, 0, 0);
                }
                if (lh == 0) { sd[lr] = win ? __half2float(__ldg(reinterpret_cast<const __half*>(b))) : 0.f; sm[lr] = 0.f; }
            } else {
                const uint8_t* b = rp + (k0 / 256) * 176;
                const int is = (int) ((k0 % 256) / 32), j = is >> 1, hi = is & 1;
                if (win) {
                    const uint8_t* qhp = b + 16 + 16 * lh;
                    const uint8_t* qsp = b + 48 + 32 * j + 16 * lh;
                    uint32_t qh4[4], qs4[4];
                    if (w_al16) {
                        const uint4 h4 = __ldg(reinterpret_cast<const uint4*>(qhp));
                        const uint4 s4 = __ldg(reinterpret_cast<const uint4*>(qsp));
                        qh4[0] = h4.x; qh4[1] = h4.y; qh4[2] = h4.z; qh4[3] = h4.w;
                        qs4[0] = s4.x; qs4[1] = s4.y; qs4[2] = s4.z; qs4[3] = s4.w;
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) { qh4[i] = ld32_2(qhp + 4 * i); qs4[i] = ld32_2(qsp + 4 * i); }
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t sv = (qs4[i] >> (hi * 4)) & 0x0f0f0f0fu;
                        const uint32_t hv = ((qh4[i] >> is) & 0x01010101u) << 4;
                        const uint32_t qv = sv | hv;
                        ws_u[2 * i + 0] = u8x2_to_h2(qv, 0x4140u, 0x64006400u);
                        ws_u[2 * i + 1] = u8x2_to_h2(qv, 0x4342u, 0x64006400u);
                    }
                } else {
                    ws_out[0] = make_uint4(0, 0, 0, 0); ws_out[1] = make_uint4(0, 0, 0, 0);
                }
                if (lh == 0) {
                    const uint8_t* qq = b + 4;
                    const uint32_t sc = is < 4 ? (qq[is] & 63) : ((qq[is + 4] & 0xF) | ((qq[is - 4] >> 6) << 4));
                    const uint32_t mn = is < 4 ? (qq[is + 4] & 63) : ((qq[is + 4] >> 4) | ((qq[is] >> 6) << 4));
                    sd[lr] = win ? __half2float(__ldg(reinterpret_cast<const __half*>(b))) * (float) sc : 0.f;
                    sm[lr] = win ? __half2float(__ldg(reinterpret_cast<const __half*>(b + 2))) * (float) mn : 0.f;
                }
            }
            uint4* ws_dst = reinterpret_cast<uint4*>(&Ws[lr * PAD + 16 * lh]);
            ws_dst[0] = ws_out[0]; ws_dst[1] = ws_out[1];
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
