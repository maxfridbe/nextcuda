// s2p.cu: the Fish Audio S2 Pro engine's own kernels (s2p.h). The decode reads every matrix once a frame (the slow
// model's 36 layers, the fast model's 4 layers ten times), so its product keeps the file's Q8_0 blocks - 1.06 bytes a
// weight, not half's 2 - with the int8 codes and the block scales in two arrays so a lane reads 8 aligned codes; the
// rest are plain thread-per-row kernels. Ported from nextsycl's s2p.cpp (the same names, arguments and arithmetic; its
// sub-groups of 16 are warps of 32 here).
#include "ns.h"
#include "ns_internal.hpp"
#include "s2p.h"

#include <cuda_fp16.h>
#include <cmath>

namespace {

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a warp R output rows, its lanes 8 codes at a time across K (8 codes sit in one block of 32); a block NW warps
constexpr int NW = 8, R = 2, MM = 8, V = 8;

__global__ void gemv_q8_k(const float* x, int m_rows, int64_t K, const int8_t* q, const __half* sc, int64_t N, float* out, int64_t ldo, bool add) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int64_t n0 = ((int64_t) blockIdx.x * NW + w) * R;
    const int64_t nb = K / 32;
    float a[MM][R];
#pragma unroll
    for (int m = 0; m < MM; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) a[m][r] = 0.0f;
    for (int64_t k = (int64_t) lane * V; k < K; k += 32 * V) {
        float wf[R][V];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int64_t n = n0 + r < N ? n0 + r : N - 1;
            const int2 raw = *reinterpret_cast<const int2*>(q + n * K + k);
            const int8_t* wv = reinterpret_cast<const int8_t*>(&raw);
            const float d = __half2float(sc[n * nb + k / 32]);
#pragma unroll
            for (int i = 0; i < V; ++i) wf[r][i] = d * (float) wv[i];
        }
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            if (m < m_rows) {
                const float4 x0 = *reinterpret_cast<const float4*>(x + m * K + k);
                const float4 x1 = *reinterpret_cast<const float4*>(x + m * K + k + 4);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    a[m][r] += wf[r][0] * x0.x + wf[r][1] * x0.y + wf[r][2] * x0.z + wf[r][3] * x0.w +
                               wf[r][4] * x1.x + wf[r][5] * x1.y + wf[r][6] * x1.z + wf[r][7] * x1.w;
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        if (m < m_rows) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float v = warp_sum(a[m][r]);
                const int64_t n = n0 + r;
                if (lane == 0 && n < N) {
                    float* o = out + m * ldo + n;
                    *o = add ? *o + v : v;
                }
            }
        }
    }
}

__global__ void dequant_q8_k(const int8_t* q, const __half* sc, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __half2float(sc[i / 32]) * (float) q[i];
}

__global__ void half_float_k(const __half* h, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __half2float(h[i]);
}

// one thread a (row, head): the norm over its D values, then each interleaved pair rotated (fish-speech's
// apply_rotary_emb: (x0, x1) -> (x0 c - x1 s, x1 c + x0 s))
__global__ void norm_rope_k(float* x, int64_t xs, int64_t S, int64_t H, int64_t D, const float* weight, float eps, const float* cs, int64_t p0,
                            int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t r = id / H, h = id % H, pairs = D / 2;
    float* v = x + r * xs + h * D;
    if (weight) {
        float ss = 0.0f;
        for (int64_t d = 0; d < D; ++d) ss += v[d] * v[d];
        const float inv = rsqrtf(ss / (float) D + eps);
        for (int64_t d = 0; d < D; ++d) v[d] = v[d] * inv * weight[d];
    }
    const float* t = cs + (p0 + r % S) * pairs * 2;
    for (int64_t j = 0; j < pairs; ++j) {
        const float c = t[2 * j], s = t[2 * j + 1], x0 = v[2 * j], x1 = v[2 * j + 1];
        v[2 * j] = x0 * c - x1 * s;
        v[2 * j + 1] = x1 * c + x0 * s;
    }
}

}  // namespace

extern "C" {

int ns_audio_s2p_gemv_q8(ns_gpu* g, const float* x, int64_t M, int64_t K, const int8_t* q, const void* s, int64_t N, float* out, int64_t ldo,
                         int acc) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 8 || K % 256 != 0) return ns_fail("ns_audio_s2p_gemv_q8: at most 8 rows, K a multiple of 256");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t grid = (N + NW * R - 1) / (NW * R);
    gemv_q8_k<<<(unsigned) grid, 32 * NW, 0, g->q>>>(x, (int) M, K, q, (const __half*) s, N, out, ldo, acc != 0);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_s2p_dequant_q8(ns_gpu* g, const int8_t* q, const void* s, int64_t N, int64_t K, float* out) {
    if (K % 32 != 0) return ns_fail("ns_audio_s2p_dequant_q8: K a multiple of 32");
    if (N <= 0 || K <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    dequant_q8_k<<<blocks(N * K, 256), 256, 0, g->q>>>(q, (const __half*) s, out, N * K);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_s2p_half_float(ns_gpu* g, const void* x, int64_t n, float* out) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    half_float_k<<<blocks(n, 256), 256, 0, g->q>>>((const __half*) x, out, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_s2p_norm_rope(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t H, int64_t D, const float* weight, float eps,
                           const float* cs, int64_t p0) {
    if (D > 256 || D % 2 != 0 || S <= 0) return ns_fail("ns_audio_s2p_norm_rope: D even, at most 256");
    if (rows <= 0 || H <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    norm_rope_k<<<blocks(rows * H, 128), 128, 0, g->q>>>(x, xs, S, H, D, weight, eps, cs, p0, rows * H);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
