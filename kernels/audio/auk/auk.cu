// auk.cu: the AuK engine's own kernels (auk.h): what its flow transformer, its audio encoder's front end and its
// BigVGAN decoder need beyond the shared diffusion kernels (products, norms, rotary positions, attention) and the
// MiniMax Music engine's convolutions. Sequences are a few hundred rows of 1536 features and the decoder's signals
// are channels x a few hundred thousand samples, so these are plain block-per-row or thread-per-element kernels.
// Ported from nextsycl's auk.cpp (the same names, arguments and arithmetic).
#include "ns.h"
#include "ns_internal.hpp"
#include "auk.h"

#include <cuda_fp16.h>
#include <cmath>

namespace {
constexpr int WG = 128;

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// a block of WG (128)'s sum; every thread gets it
__device__ float block_sum(float v) {
    __shared__ float part[WG / 32];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < WG / 32; ++i) s += part[i];
    return s;
}

__device__ inline float mish(float x) {
    // torch: x * tanh(softplus(x)), softplus beta 1 threshold 20
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    return x * tanhf(sp);
}

__device__ inline float load(const void* p, int dt, int64_t i) {
    return dt == 1 ? __half2float(((const __half*) p)[i]) : ((const float*) p)[i];
}

__device__ inline void store(void* p, int dt, int64_t i, float v) {
    if (dt == 1) ((__half*) p)[i] = __float2half(v);
    else ((float*) p)[i] = v;
}

#define AK_ID(n)                                                       \
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; \
    if (id >= (n)) return

__global__ void adaln_k(const float* x, int64_t C, const float* shift, const float* scale, float eps, void* out, int out_dt) {
    const int64_t r = blockIdx.x;
    const int l = threadIdx.x;
    const float* xr = x + r * C;
    float s = 0.0f;
    for (int64_t i = l; i < C; i += WG) s += xr[i];
    const float mean = block_sum(s) / (float) C;
    float v = 0.0f;
    for (int64_t i = l; i < C; i += WG) {
        const float d = xr[i] - mean;
        v += d * d;
    }
    const float inv = rsqrtf(block_sum(v) / (float) C + eps);
    for (int64_t i = l; i < C; i += WG) store(out, out_dt, r * C + i, (xr[i] - mean) * inv * (1.0f + scale[i]) + shift[i]);
}

__global__ void gconv_k(const float* x, int64_t N, int64_t C, int64_t cg, int64_t K, int64_t pad, const float* w, const float* bias, int mish_after,
                        float* out, int64_t total) {
    AK_ID(total);
    const int64_t n = id / C, co = id % C, grp = co / cg;
    float a = bias ? bias[co] : 0.0f;
    const float* wr = w + co * cg * K;
    for (int64_t k = 0; k < K; ++k) {
        const int64_t t = n + k - pad;
        if (t < 0 || t >= N) continue;
        const float* xr = x + t * C + grp * cg;
        for (int64_t ci = 0; ci < cg; ++ci) a += wr[ci * K + k] * xr[ci];
    }
    out[n * C + co] = mish_after ? mish(a) : a;
}

__global__ void ln_acc_k(const void* h, int dt, int64_t C, float wgt, float eps, float* acc, int first) {
    const int64_t r = blockIdx.x;
    const int l = threadIdx.x;
    float s = 0.0f;
    for (int64_t i = l; i < C; i += WG) s += load(h, dt, r * C + i);
    const float mean = block_sum(s) / (float) C;
    float v = 0.0f;
    for (int64_t i = l; i < C; i += WG) {
        const float d = load(h, dt, r * C + i) - mean;
        v += d * d;
    }
    const float inv = rsqrtf(block_sum(v) / (float) C + eps);
    for (int64_t i = l; i < C; i += WG) {
        const float n = (load(h, dt, r * C + i) - mean) * inv * wgt;
        acc[r * C + i] = first ? n : acc[r * C + i] + n;
    }
}

__global__ void aa_snake_k(const float* x, int64_t C, int64_t L, const float* log_alpha, const float* log_beta, const float* up, const float* down,
                           float* out, int64_t total) {
    AK_ID(total);
    const int64_t n = id % L, bc = id / L, ch = bc % C;
    const float* xr = x + bc * L;
    const float alpha = expf(log_alpha[ch]), inv_beta = 1.0f / (expf(log_beta[ch]) + 1e-9f);
    float acc = 0.0f;
    for (int k = 0; k < 12; ++k) {
        // the filtered signal's tap k: the upsampled signal (length 2L) at 2n + k - 11, its start repeated ahead
        int64_t j = 2 * n + k - 11;
        j = j < 0 ? 0 : j;
        float u = 0.0f;
        // up[j] = 2 sum_kk f[kk] xp[(j + 15 - kk) / 2] over the kk of j + 15's parity; xp[p] = x[clamp(p - 5)]
        for (int kk = (int) ((j + 15) & 1); kk < 12; kk += 2) {
            int64_t p = (j + 15 - kk) / 2 - 5;
            p = p < 0 ? 0 : (p > L - 1 ? L - 1 : p);
            u += up[kk] * xr[p];
        }
        u *= 2.0f;
        const float s = sinf(alpha * u);
        acc += down[k] * (u + inv_beta * s * s);
    }
    out[bc * L + n] = acc;
}

__global__ void leaky_k(float* x, int64_t n, float slope) {
    AK_ID(n);
    x[id] = x[id] > 0.0f ? x[id] : slope * x[id];
}
__global__ void axpy_k(float* acc, const float* x, int64_t n, float s) {
    AK_ID(n);
    acc[id] += x[id] * s;
}
__global__ void add_row_k(float* x, const float* y, int64_t C, int64_t n) {
    AK_ID(n);
    x[id] += y[id % C];
}
__global__ void euler_k(float* x, const float* vc, const float* vu, int64_t n, float cfg, float dt) {
    AK_ID(n);
    x[id] += dt * (vc[id] + cfg * (vc[id] - vu[id]));
}
__global__ void pool2_k(const float* x, int64_t C, float* out, int64_t n) {
    AK_ID(n);
    const int64_t r = id / C, c = id % C;
    out[id] = 0.5f * (x[2 * r * C + c] + x[(2 * r + 1) * C + c]);
}
__global__ void silu_half_k(const float* x, int64_t n, __half* out) {
    AK_ID(n);
    const float v = x[id];
    out[id] = __float2half(v / (1.0f + expf(-v)));
}
__global__ void silu_f32_k(const float* x, int64_t n, float* out) {
    AK_ID(n);
    const float v = x[id];
    out[id] = v / (1.0f + expf(-v));
}
}  // namespace

#define AK_LAUNCH(kern, grid, threads, ...)                       \
    do {                                                          \
        NS_CU(cudaSetDevice(g->dev));                             \
        kern<<<(grid), (threads), 0, g->q>>>(__VA_ARGS__);        \
        NS_LAUNCH_CHECK();                                        \
    } while (0)

extern "C" {

int ns_audio_auk_adaln(ns_gpu* g, const float* x, int64_t M, int64_t C, const float* shift, const float* scale, float eps, void* out, int out_dt) {
    if (M <= 0 || C <= 0) return 0;
    AK_LAUNCH(adaln_k, (unsigned) M, WG, x, C, shift, scale, eps, out, out_dt);
    return 0;
}

int ns_audio_auk_gconv(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t groups, int64_t K, const float* w, const float* bias, int mish_after,
                       float* out) {
    if (N <= 0 || C <= 0) return 0;
    if (groups <= 0 || C % groups != 0 || K % 2 != 1) return ns_fail("ns_audio_auk_gconv: groups divide the channels, an odd kernel");
    AK_LAUNCH(gconv_k, blocks(N * C, 256), 256, x, N, C, C / groups, K, K / 2, w, bias, mish_after, out, N * C);
    return 0;
}

int ns_audio_auk_ln_acc(ns_gpu* g, const void* h, int dt, int64_t M, int64_t C, float wgt, float eps, float* acc, int first) {
    if (M <= 0 || C <= 0) return 0;
    AK_LAUNCH(ln_acc_k, (unsigned) M, WG, h, dt, C, wgt, eps, acc, first);
    return 0;
}

int ns_audio_auk_aa_snake(ns_gpu* g, const float* x, int64_t B, int64_t C, int64_t L, const float* log_alpha, const float* log_beta, const float* up,
                          const float* down, float* out) {
    if (B <= 0 || C <= 0 || L <= 0) return 0;
    AK_LAUNCH(aa_snake_k, blocks(B * C * L, 256), 256, x, C, L, log_alpha, log_beta, up, down, out, B * C * L);
    return 0;
}

int ns_audio_auk_leaky(ns_gpu* g, float* x, int64_t n, float slope) {
    if (n > 0) AK_LAUNCH(leaky_k, blocks(n, 256), 256, x, n, slope);
    return 0;
}

int ns_audio_auk_axpy(ns_gpu* g, float* acc, const float* x, int64_t n, float s) {
    if (n > 0) AK_LAUNCH(axpy_k, blocks(n, 256), 256, acc, x, n, s);
    return 0;
}

int ns_audio_auk_add_row(ns_gpu* g, float* x, const float* y, int64_t rows, int64_t C) {
    if (rows > 0 && C > 0) AK_LAUNCH(add_row_k, blocks(rows * C, 256), 256, x, y, C, rows * C);
    return 0;
}

int ns_audio_auk_euler(ns_gpu* g, float* x, const float* vc, const float* vu, int64_t n, float cfg, float dt) {
    if (n > 0) AK_LAUNCH(euler_k, blocks(n, 256), 256, x, vc, vu, n, cfg, dt);
    return 0;
}

int ns_audio_auk_pool2(ns_gpu* g, const float* x, int64_t N, int64_t C, float* out) {
    if (N >= 2 && C > 0) AK_LAUNCH(pool2_k, blocks(N / 2 * C, 256), 256, x, C, out, N / 2 * C);
    return 0;
}

int ns_audio_auk_silu_half(ns_gpu* g, const float* x, int64_t n, void* out) {
    if (n > 0) AK_LAUNCH(silu_half_k, blocks(n, 256), 256, x, n, (__half*) out);
    return 0;
}

int ns_audio_auk_silu_f32(ns_gpu* g, const float* x, int64_t n, float* out) {
    if (n > 0) AK_LAUNCH(silu_f32_k, blocks(n, 256), 256, x, n, out);
    return 0;
}

}  // extern "C"
