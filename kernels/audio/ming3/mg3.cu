// mg3.cu: the Ming-3.0-tts engine's own kernels (mg3.h): the decode's product for any K, attention with 64-wide heads
// (cached, or a window of keys), the cache's store, the vocoder head's spectrum, the flow transformer's input rows.
// Ported from nextsycl's mg3.cpp (the same names, arguments and arithmetic; its sub-groups of 16 are warps of 32 here).
#include "ns.h"
#include "ns_internal.hpp"
#include "mg3.h"

#include <cuda_fp16.h>
#include <cmath>

namespace {
constexpr int NW = 8, R = 2, MM = 8, V = 8;

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block of 64's sum / max; every thread gets it
__device__ float block_sum64(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return part[0] + part[1];
}
__device__ float block_max64(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return fmaxf(part[0], part[1]);
}

// out rows: each warp R output rows; a lane takes V features at a time of a row (8 halves) when K is a multiple of
// 32 * V... of 128 (a lane's 8 halves aligned), else one at a time
template <bool VEC>
__global__ void gemv_k(const float* x, int M, int64_t K, const __half* w, int64_t N, const float* bias, float* out, int64_t ldo, bool acc) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int64_t n0 = ((int64_t) blockIdx.x * NW + wi) * R;
    float a[MM][R];
#pragma unroll
    for (int m = 0; m < MM; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) a[m][r] = 0.0f;
    if constexpr (VEC) {
        for (int64_t k = (int64_t) lane * V; k < K; k += 32 * V) {
            float wf[R][V];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int64_t n = n0 + r < N ? n0 + r : N - 1;
                const uint4 raw = *reinterpret_cast<const uint4*>(w + n * K + k);
                const __half* wv = reinterpret_cast<const __half*>(&raw);
#pragma unroll
                for (int i = 0; i < V; ++i) wf[r][i] = __half2float(wv[i]);
            }
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                if (m < M) {
                    float xv[V];
#pragma unroll
                    for (int i = 0; i < V; ++i) xv[i] = x[(int64_t) m * K + k + i];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float s = 0.0f;
#pragma unroll
                        for (int i = 0; i < V; ++i) s += wf[r][i] * xv[i];
                        a[m][r] += s;
                    }
                }
            }
        }
    } else {
        for (int64_t k = lane; k < K; k += 32) {
            float wf[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int64_t n = n0 + r < N ? n0 + r : N - 1;
                wf[r] = __half2float(w[n * K + k]);
            }
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                if (m < M) {
                    const float xv = x[(int64_t) m * K + k];
#pragma unroll
                    for (int r = 0; r < R; ++r) a[m][r] += wf[r] * xv;
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        if (m < M) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = warp_sum(a[m][r]);
                const int64_t n = n0 + r;
                if (lane == 0 && n < N) {
                    const float v = s + (bias ? bias[n] : 0.0f);
                    float* o = out + m * ldo + n;
                    *o = acc ? *o + v : v;
                }
            }
        }
    }
}

// a block (64) a (query row, head): the threads take the keys for the scores, the block's max and sum, then the threads
// take the features for the weighted values
constexpr int AWG = 64;
__global__ void attn_k(const float* q, int64_t qs, const float* k, const float* v, int64_t khs, int64_t kps, int64_t Hq, int64_t G, int64_t D,
                       int64_t p0, int64_t window, float scale, float* out) {
    extern __shared__ float sc[];
    __shared__ float ql[128];
    __shared__ float part[2];
    const int64_t gi = blockIdx.x;
    const int lid = threadIdx.x;
    const int64_t r = gi / Hq, hq = gi % Hq, kh = hq / G;
    const int64_t pos = p0 + r, j1 = pos + 1;
    const int64_t j0 = window > 0 ? (j1 - window > 0 ? j1 - window : 0) : 0;
    const int64_t nk = j1 - j0;
    const float* qi = q + r * qs + hq * D;
    for (int d = lid; d < D; d += AWG) ql[d] = qi[d];
    __syncthreads();
    const float* kb = k + kh * khs + j0 * kps;
    float mx = -INFINITY;
    for (int64_t j = lid; j < nk; j += AWG) {
        const float* kj = kb + j * kps;
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += ql[d] * kj[d];
        s *= scale;
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max64(mx, part);
    float sum = 0.0f;
    for (int64_t j = lid; j < nk; j += AWG) {
        const float e = expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = block_sum64(sum, part);
    __syncthreads();
    const float* vb = v + kh * khs + j0 * kps;
    float* o = out + r * (Hq * D) + hq * D;
    for (int d = lid; d < D; d += AWG) {
        float a = 0.0f;
        for (int64_t j = 0; j < nk; ++j) a += sc[j] * vb[j * kps + d];
        o[d] = a / sum;
    }
}

__global__ void kv_store_k(const float* k, const float* v, int64_t ks, int64_t Hkv, int64_t D, int64_t T, int64_t p0, float* kc, float* vc, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t s = id / (Hkv * D), kh = (id / D) % Hkv, d = id % D;
    const int64_t dst = (kh * T + p0 + s) * D + d;
    kc[dst] = k[s * ks + kh * D + d];
    vc[dst] = v[s * ks + kh * D + d];
}

__global__ void istft_prep_k(const float* y, int64_t F, float* x, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t t = id / F, f = id % F;
    const float m = fminf(expf(y[t * 2 * F + f]), 100.0f), p = y[t * 2 * F + F + f];
    x[t * 2 * F + f] = m * cosf(p);
    x[t * 2 * F + F + f] = m * sinf(p);
}

__global__ void dit_rows_k(const float* yc, const float* yu, const float* hist, const float* x, int64_t d, float* out) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 6 * d) return;
    const int64_t r = id / d, c = id % d;
    const float* src = r == 0 ? yc : r == 3 ? yu : (r % 3 == 1) ? hist : x;
    out[id] = src[c];
}

__global__ void agg_rows_k(const float* cls, const float* emb, int64_t d, float* out, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t r = id / d, c = id % d;
    out[id] = (r % 2 == 0) ? cls[c] : emb[(r / 2) * d + c];
}

__global__ void add_row_k(const float* a, const float* b, int64_t n, float* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
}  // namespace

extern "C" {

int ns_audio_mg3_gemv(ns_gpu* g, const float* x, int64_t M, int64_t K, const void* w, int64_t N, const float* bias, float* out, int64_t ldo,
                      int acc) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 8) return ns_fail("ns_audio_mg3_gemv: at most 8 rows");
    NS_CU(cudaSetDevice(g->dev));
    const unsigned grid = (unsigned) ((N + NW * R - 1) / (NW * R));
    // a lane's 8 halves at k = lane * 8 + 256 i: aligned 16-byte loads when each row starts aligned (K a multiple of 8)
    // and every lane's step stays inside the row (K a multiple of 256); else one feature at a time
    if (K % 256 == 0) gemv_k<true><<<grid, 32 * NW, 0, g->q>>>(x, (int) M, K, (const __half*) w, N, bias, out, ldo, acc != 0);
    else gemv_k<false><<<grid, 32 * NW, 0, g->q>>>(x, (int) M, K, (const __half*) w, N, bias, out, ldo, acc != 0);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_mg3_attn(ns_gpu* g, const float* q, int64_t qs, const float* k, const float* v, int64_t khs, int64_t kps, int64_t S, int64_t Hq,
                      int64_t Hkv, int64_t D, int64_t p0, int64_t window, float* out) {
    if (S <= 0) return 0;
    if (D > 128 || Hkv <= 0 || Hq % Hkv != 0) return ns_fail("ns_audio_mg3_attn: D <= 128, query heads a multiple of the key heads");
    const int64_t maxk = window > 0 ? (window < p0 + S ? window : p0 + S) : p0 + S;
    if (maxk > 4096) return ns_fail("ns_audio_mg3_attn: at most 4096 keys a query");
    NS_CU(cudaSetDevice(g->dev));
    attn_k<<<(unsigned) (S * Hq), AWG, (size_t) maxk * sizeof(float), g->q>>>(q, qs, k, v, khs, kps, Hq, Hq / Hkv, D, p0, window,
                                                                                1.0f / sqrtf((float) D), out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_mg3_kv_store(ns_gpu* g, const float* k, const float* v, int64_t ks, int64_t S, int64_t Hkv, int64_t D, int64_t T, int64_t p0,
                          float* kc, float* vc) {
    if (S <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const int64_t n = S * Hkv * D;
    kv_store_k<<<blocks(n, 256), 256, 0, g->q>>>(k, v, ks, Hkv, D, T, p0, kc, vc, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_mg3_istft_prep(ns_gpu* g, const float* y, int64_t T, int64_t F, float* x) {
    if (T <= 0 || F <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    istft_prep_k<<<blocks(T * F, 256), 256, 0, g->q>>>(y, F, x, T * F);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_mg3_dit_rows(ns_gpu* g, const float* yc, const float* yu, const float* hist, const float* x, int64_t d, float* out) {
    if (d <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    dit_rows_k<<<blocks(6 * d, 256), 256, 0, g->q>>>(yc, yu, hist, x, d, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_mg3_agg_rows(ns_gpu* g, const float* cls, const float* emb, int64_t n, int64_t d, float* out) {
    if (n <= 0 || d <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    agg_rows_k<<<blocks(2 * n * d, 256), 256, 0, g->q>>>(cls, emb, d, out, 2 * n * d);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_mg3_add_row(ns_gpu* g, const float* a, const float* b, int64_t n, float* out) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    add_row_k<<<blocks(n, 256), 256, 0, g->q>>>(a, b, n, out);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
