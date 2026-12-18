// gp.cu: the Gepard engine's own kernels (gp.h). The language model's attention is 8 query heads of 256 over 2 key
// heads, a few hundred to two thousand positions: scores a thread each, then a block a (row, head) for the softmax and
// the weighted sum (its threads the output's features, reading the values coalesced). The codec's pieces are plain
// thread-per-sample kernels. Ported from nextsycl's gp.cpp (the same names, arguments and arithmetic).
#include "ns.h"
#include "ns_internal.hpp"
#include "gp.h"

#include <cuda_fp16.h>
#include <cmath>

namespace {

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum / max (blockDim.x a multiple of 32); every thread gets it
__device__ float block_sum(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return warp_sum(lane < nw ? part[lane] : 0.0f);
}
__device__ float block_max(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return warp_max(lane < nw ? part[lane] : -INFINITY);
}

// scores: part[(s, h), t] for t < U, -inf past the row's own position
__global__ void attn_scores_k(const float* q, int64_t qs, const __half* k, int64_t Hq, int64_t G, int64_t D, int64_t T, int64_t p0, int64_t U,
                              float scale, float* part, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t t = id % U, sh = id / U, h = sh % Hq, s = sh / Hq;
    float* row = part + sh * T;
    if (t > p0 + s) {
        row[t] = -INFINITY;
        return;
    }
    const float* qi = q + s * qs + h * D;
    const __half* kt = k + ((h / G) * T + t) * D;
    float acc = 0.0f;
    for (int64_t d = 0; d < D; ++d) acc += qi[d] * __half2float(kt[d]);
    row[t] = acc * scale;
}

// softmax and the weighted sum: a block of D threads a (row, head)
__global__ void attn_out_k(const float* gate, int64_t qs, const __half* v, int64_t Hq, int64_t G, int64_t D, int64_t T, int64_t p0, float* part,
                           float* out) {
    __shared__ float red[32];
    const int64_t sh = blockIdx.x, h = sh % Hq, s = sh / Hq, d = threadIdx.x;
    const int64_t n = p0 + s + 1;
    float* row = part + sh * T;
    float mx = -INFINITY;
    for (int64_t t = d; t < n; t += D) mx = fmaxf(mx, row[t]);
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int64_t t = d; t < n; t += D) {
        const float p = expf(row[t] - mx);
        row[t] = p;
        sum += p;
    }
    sum = block_sum(sum, red);
    __syncthreads();  // every probability written before any thread reads the row
    const __half* vh = v + (h / G) * T * D + d;
    float acc = 0.0f;
    for (int64_t t = 0; t < n; ++t) acc += row[t] * __half2float(vh[t * D]);
    const float gt = gate[s * qs + h * D + d];
    out[s * Hq * D + h * D + d] = acc / sum / (1.0f + expf(-gt));
}

__global__ void half_snake_k(float* x, int64_t L, int64_t snake_c, const float* alpha, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t c = i / L;
    const float v = x[i];
    if (c < snake_c) {
        const float a = alpha[c], sn = sinf(a * v);
        x[i] = v + sn * sn / (a + 1e-9f);
    } else {
        x[i] = v >= 0.0f ? v : 0.01f * v;
    }
}

__global__ void up_k(const float* x, int64_t R, int64_t L, const float* w, int64_t K, int64_t s, const float* bias, float* out, int64_t Lo, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t o = i / Lo, j = i % Lo;
    float acc = bias ? bias[o] : 0.0f;
    // the inputs t with 0 <= j - t s < K
    const int64_t t_hi = j / s, t_lo = (j - K + 1 + s - 1) / s;
    for (int64_t t = t_lo < 0 ? 0 : t_lo; t <= t_hi && t < L; ++t) {
        const int64_t tap = j - t * s;
        if (tap < 0 || tap >= K) continue;
        for (int64_t r = 0; r < R; ++r) acc += x[(o * R + r) * L + t] * w[(o * R + r) * K + tap];
    }
    out[i] = acc;
}

__global__ void pad_rep_k(const float* x, int64_t L, int64_t pl, int64_t W, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t c = i / W;
    int64_t j = i % W - pl;
    j = j < 0 ? 0 : (j >= L ? L - 1 : j);
    out[i] = x[c * L + j];
}

}  // namespace

extern "C" {

int64_t ns_audio_gp_attn_scratch(int64_t S, int64_t Hq, int64_t T) {
    return S * Hq * T;
}

int ns_audio_gp_attn(ns_gpu* g, const float* q, const float* gate, int64_t qs, const void* kc, const void* vc, int64_t S, int64_t Hq,
                     int64_t Hkv, int64_t D, int64_t T, int64_t p0, float* part, float* out) {
    if (S <= 0) return 0;
    if (D > 256 || D % 32 != 0 || Hkv <= 0 || Hq % Hkv != 0) return ns_fail("ns_audio_gp_attn: D <= 256 (a multiple of 32), query heads a multiple of the key heads");
    if (p0 + S > T) return ns_fail("ns_audio_gp_attn: past the cache's capacity");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t G = Hq / Hkv, U = p0 + S, n = S * Hq * U;
    attn_scores_k<<<blocks(n, 256), 256, 0, g->q>>>(q, qs, (const __half*) kc, Hq, G, D, T, p0, U, 1.0f / sqrtf((float) D), part, n);
    NS_LAUNCH_CHECK();
    attn_out_k<<<(unsigned) (S * Hq), (unsigned) D, 0, g->q>>>(gate, qs, (const __half*) vc, Hq, G, D, T, p0, part, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_gp_half_snake(ns_gpu* g, float* x, int64_t C, int64_t L, int64_t snake_c, const float* alpha) {
    if (C * L <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    half_snake_k<<<blocks(C * L, 256), 256, 0, g->q>>>(x, L, snake_c, alpha, C * L);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_gp_up(ns_gpu* g, const float* x, int64_t Ci, int64_t L, const float* w, int64_t Co, int64_t K, int64_t s, const float* bias,
                   float* out) {
    if (Co <= 0 || Ci % Co != 0 || s <= 0) return ns_fail("ns_audio_gp_up: inputs a multiple of the outputs, a stride");
    const int64_t R = Ci / Co, Lo = L * s;
    if (Co * Lo <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    up_k<<<blocks(Co * Lo, 256), 256, 0, g->q>>>(x, R, L, w, K, s, bias, out, Lo, Co * Lo);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_gp_pad_rep(ns_gpu* g, const float* x, int64_t C, int64_t L, int64_t pl, int64_t pr, float* out) {
    if (L <= 0) return ns_fail("ns_audio_gp_pad_rep: an empty signal");
    const int64_t W = pl + L + pr;
    if (C * W <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    pad_rep_k<<<blocks(C * W, 256), 256, 0, g->q>>>(x, L, pl, W, out, C * W);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
