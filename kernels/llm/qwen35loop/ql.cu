// ql.cu: the qwen35loop engine's own kernels (ql.h) - Looped Qwen3.8's adapter in float32: row RMS norms, the
// low-rank products (a warp an output for decode rows, cuBLAS on the TF32 tensor cores for a prompt's), the entry's and the mixer's
// element-wise ends and LoopCD-Hidden. Written from the reference's formulas (looped_qwen38.py); nothing vendored.
#include "ns.h"
#include "ns_internal.hpp"
#include "ql.h"

#include <cublas_v2.h>
#include <cmath>
#include <mutex>
#include <string>

namespace {

constexpr int WS = 32;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a block's sum (every thread gets it); sh: 32 floats of shared memory, blockDim a multiple of 32
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = blockDim.x / WS;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

// a block a row
__global__ void rms_k(const float* x, const float* w, float* y, int64_t n, int64_t ldy, float eps) {
    __shared__ float sh[32];
    const float* xr = x + blockIdx.x * n;
    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(s, sh) / (float) n + eps);
    float* yr = y + blockIdx.x * ldy;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}

// decode rows (T <= 8): a warp an output column n, its row of W read once for every row of x; each lane's share of K
// summed in order, then the warp's (the same order whatever T is)
template <int T>
__global__ void mm_rows_k(const float* x, int64_t ldx, const float* w, float* y, int64_t N, int64_t K, int acc) {
    const int lane = threadIdx.x % WS;
    const int64_t n = (int64_t) blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (n >= N) return;
    const float* wr = w + n * K;
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) s[t] = 0.0f;
    for (int64_t k = lane; k < K; k += WS) {
        const float wv = wr[k];
#pragma unroll
        for (int t = 0; t < T; ++t) s[t] += wv * x[t * ldx + k];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(s[t]);
        if (lane == 0) y[t * N + n] = acc ? y[t * N + n] + v : v;
    }
}

// a cuBLAS handle a device, on the GPU's stream (made at the adapter's load, before a prompt stage is captured)
cublasHandle_t blas(ns_gpu* g) {
    static std::mutex mu;
    static cublasHandle_t h[64] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (g->dev < 0 || g->dev >= 64) return nullptr;
    if (!h[g->dev] && cublasCreate(&h[g->dev]) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetStream(h[g->dev], g->q);
    return h[g->dev];
}

// a block a row: the two RMS (eps 1e-6, as _rms_match), then the entry's sum
__global__ void entry_k(const float* anchor, const float* ns, int64_t ldns, const float* delta, const float* gs, const float* gm, float* x, int64_t n) {
    __shared__ float sh[32];
    const int64_t r = blockIdx.x;
    const float* a = anchor + r * n;
    const float* s = ns + r * ldns;
    float sa = 0.0f, ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        sa += a[i] * a[i];
        ss += s[i] * s[i];
    }
    const float ra = sqrtf(block_sum(sa, sh) / (float) n + 1e-6f);
    const float rs = sqrtf(block_sum(ss, sh) / (float) n + 1e-6f);
    const float k = ra / rs;
    const float* d = delta + r * n;
    float* xr = x + r * n;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float sh_ = s[i] * k;
        xr[i] = a[i] + gs[i] * (sh_ - a[i]) + gm[i] * d[i];
    }
}

__global__ void mix_k(float* x, const float* delta, const float* dk, const float* gam, int64_t total, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t c = i % n;
    const float xv = x[i];
    x[i] = xv + dk[c] * xv + gam[c] * delta[i];
}

__global__ void loopcd_k(float* x, const float* prev, int64_t n, float omega, int match) {
    __shared__ float sh[32];
    float* xr = x + blockIdx.x * n;
    const float* p = prev + blockIdx.x * n;
    float sx = 0.0f, sh2 = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float h = xr[i] + omega * (xr[i] - p[i]);
        sx += xr[i] * xr[i];
        sh2 += h * h;
    }
    const float rx = sqrtf(block_sum(sx, sh) / (float) n + 1e-6f);
    const float rh = sqrtf(block_sum(sh2, sh) / (float) n + 1e-6f);
    const float k = match ? rx / rh : 1.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float h = xr[i] + omega * (xr[i] - p[i]);
        xr[i] = h * k;
    }
}

}  // namespace

extern "C" {

int ns_ql_rms(ns_gpu* g, const float* x, const float* w, float* y, int64_t T, int64_t n, int64_t ldy, float eps) {
    NS_TRY
    if (T <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    rms_k<<<(unsigned) T, 256, 0, g->q>>>(x, w, y, n, ldy, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_ql_mm(ns_gpu* g, const float* x, int64_t ldx, const float* w, float* y, int64_t T, int64_t N, int64_t K, int acc) {
    NS_TRY
    if (T <= 0 || N <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 8) {
        const unsigned blocks = (unsigned) ((N + 7) / 8);
        switch (T) {
#define ROWS(n) case n: mm_rows_k<n><<<blocks, 256, 0, g->q>>>(x, ldx, w, y, N, K, acc); break;
            ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8)
#undef ROWS
        }
    } else {
        // a prompt's rows: cuBLAS on the TF32 tensor cores (float32 in and out; the reference's LoRAs are bfloat16)
        cublasHandle_t h = blas(g);
        if (!h) return ns_fail("ns_ql_mm: no cuBLAS handle");
        const float one = 1.0f, beta = acc ? 1.0f : 0.0f;
        // column-major: Y^T [N, T] = W^T (w is K x N column-major) . X^T [K, T]
        const cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, w, CUDA_R_32F, (int) K, x, CUDA_R_32F,
                                               (int) ldx, &beta, y, CUDA_R_32F, (int) N, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return ns_fail("ns_ql_mm: cublasGemmEx failed (" + std::to_string((int) st) + ")");
        return 0;
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_ql_entry(ns_gpu* g, const float* anchor, const float* ns, int64_t ldns, const float* delta, const float* gs, const float* gm, float* x, int64_t T,
                int64_t n) {
    NS_TRY
    if (T <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    entry_k<<<(unsigned) T, 256, 0, g->q>>>(anchor, ns, ldns, delta, gs, gm, x, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_ql_mix(ns_gpu* g, float* x, const float* delta, const float* dk, const float* gam, int64_t T, int64_t n) {
    NS_TRY
    if (T <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const int64_t total = T * n;
    mix_k<<<(unsigned) ((total + 255) / 256), 256, 0, g->q>>>(x, delta, dk, gam, total, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_ql_loopcd(ns_gpu* g, float* x, const float* prev, int64_t T, int64_t n, float omega, int match) {
    NS_TRY
    if (T <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    loopcd_k<<<(unsigned) T, 256, 0, g->q>>>(x, prev, n, omega, match);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
