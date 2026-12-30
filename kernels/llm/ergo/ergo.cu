// ergo.cu: the Ergo engine's own kernels (ergo.h): rotary positions, the key / value ring, attention with a window or
// over everything, the normalized residual step and the sum of the experts' outputs, each with its own norm. nextcuda's own.
#include "ns.h"
#include "ns_internal.hpp"
#include "ergo.h"

#include <cuda_fp16.h>
#include <cmath>
#include <string>

namespace {

constexpr int D = 128;       // a head
constexpr int RT = 1024;     // threads of a block that takes one row

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a block's sum, every thread getting it (s: 32 floats of shared memory)
__device__ __forceinline__ float block_sum(float v, float* s) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += s[i];
    return t;
}

__global__ void rope_k(float* x, int64_t T, int64_t H, int64_t d, const float* cs, int64_t p0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t half = d / 2;
    if (i >= T * H * half) return;
    const int64_t t = i / (H * half), p = i % half;
    const float c = cs[((p0 + t) * half + p) * 2], s = cs[((p0 + t) * half + p) * 2 + 1];
    const float a = x[2 * i], b = x[2 * i + 1];
    x[2 * i] = a * c - b * s;
    x[2 * i + 1] = a * s + b * c;
}

__global__ void kv_store_k(const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t d, int64_t cap, int64_t p0, __half* ko,
                           __half* vo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * Hkv * d) return;
    const int64_t c = i % d, h = (i / d) % Hkv, t = i / (d * Hkv);
    const int64_t at = (h * cap + (p0 + t) % cap) * d + c;
    ko[at] = __float2half_rn(k[t * ks + h * d + c]);
    vo[at] = __float2half_rn(v[t * vs + h * d + c]);
}

// A block a row and key head: its HQ query heads read the keys and values once. The keys come CH at a time from the window's
// first, each chunk's scores in shared memory; the softmax is kept as it goes - the largest score so far, the sum and the
// values' sum relative to it, both scaled down when a chunk brings a larger one - so no count of keys is too many.
constexpr int CH = 256;
template<int HQ>
__global__ void __launch_bounds__(CH) attn_k(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, int Hkv, int64_t cap,
                                             int64_t p0, int64_t window, float* __restrict__ out) {
    __shared__ float qv[HQ][D];
    __shared__ float sc[HQ][CH];
    __shared__ float red[HQ][CH / 32];
    __shared__ float part[HQ][D];
    const int64_t r = blockIdx.x / Hkv, hk = blockIdx.x % Hkv;
    const int64_t p = p0 + r, lo = window > 0 && p - window + 1 > 0 ? p - window + 1 : 0;
    const int me = threadIdx.x, lane = me & 31, wp = me >> 5, dim = me % D, grp = me / D;
    const float* qr = q + (r * Hkv + hk) * HQ * D;
    const float scale = 1.f / sqrtf((float) D);
    for (int i = me; i < HQ * D; i += CH) qv[0][i] = qr[i] * scale;
    const __half* kb = kc + hk * cap * D;
    const __half* vb = vc + hk * cap * D;
    float mx[HQ], sum[HQ], acc[HQ];
#pragma unroll
    for (int h = 0; h < HQ; ++h) mx[h] = -INFINITY, sum[h] = 0.f, acc[h] = 0.f;
    __syncthreads();
    for (int64_t j0 = lo; j0 <= p; j0 += CH) {
        const int n = (int) (p - j0 + 1 < CH ? p - j0 + 1 : CH);
        float s[HQ];
#pragma unroll
        for (int h = 0; h < HQ; ++h) s[h] = me < n ? 0.f : -INFINITY;
        if (me < n) {
            const uint4* kr = (const uint4*) (kb + ((j0 + me) % cap) * D);
            for (int b = 0; b < D / 8; ++b) {
                const uint4 w = kr[b];
                const float2 k0 = __half22float2(*(const __half2*) &w.x), k1 = __half22float2(*(const __half2*) &w.y);
                const float2 k2 = __half22float2(*(const __half2*) &w.z), k3 = __half22float2(*(const __half2*) &w.w);
#pragma unroll
                for (int h = 0; h < HQ; ++h) {
                    const float* y = qv[h] + 8 * b;
                    s[h] += k0.x * y[0] + k0.y * y[1] + k1.x * y[2] + k1.y * y[3] + k2.x * y[4] + k2.y * y[5] + k3.x * y[6] + k3.y * y[7];
                }
            }
        }
        // the chunk's largest score a head
#pragma unroll
        for (int h = 0; h < HQ; ++h) {
            float m = s[h];
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) red[h][wp] = m;
        }
        __syncthreads();
        float nm[HQ];
#pragma unroll
        for (int h = 0; h < HQ; ++h) {
            nm[h] = mx[h];
            for (int i = 0; i < CH / 32; ++i) nm[h] = fmaxf(nm[h], red[h][i]);
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < HQ; ++h) {
            const float f = __expf(mx[h] - nm[h]);   // (the first chunk: exp(-inf) = 0)
            sum[h] *= f;
            acc[h] *= f;
            mx[h] = nm[h];
            const float e = me < n ? __expf(s[h] - nm[h]) : 0.f;
            sc[h][me] = e;
            const float w = warp_sum(e);
            if (lane == 0) red[h][wp] = w;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < HQ; ++h)
            for (int i = 0; i < CH / 32; ++i) sum[h] += red[h][i];
        // the values: a thread a dimension, the chunk's keys split between the block's two halves
        for (int j = grp; j < n; j += CH / D) {
            const float v = __half2float(vb[((j0 + j) % cap) * D + dim]);
#pragma unroll
            for (int h = 0; h < HQ; ++h) acc[h] += sc[h][j] * v;
        }
        __syncthreads();
    }
    if (grp == 1)
#pragma unroll
        for (int h = 0; h < HQ; ++h) part[h][dim] = acc[h];
    __syncthreads();
    if (grp == 0) {
        float* o = out + (r * Hkv + hk) * HQ * D;
#pragma unroll
        for (int h = 0; h < HQ; ++h) o[h * D + dim] = (acc[h] + part[h][dim]) / sum[h];
    }
}

__global__ void __launch_bounds__(RT) resid_k(const float* a, const float* w, const float* h, const float* s, float* out, int64_t C, float eps) {
    __shared__ float red[32];
    const size_t at = (size_t) blockIdx.x * C;
    float m = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += RT) m += a[at + c] * a[at + c];
    m = 1.f / sqrtf(block_sum(m, red) / (float) C + eps);
    for (int64_t c = threadIdx.x; c < C; c += RT) out[at + c] = w[c] * (a[at + c] * m) + s[c] * h[at + c];
}

__global__ void __launch_bounds__(RT) moe_combine_k(float* out, const float* dn, const int32_t* tp, const int32_t* ids, const int32_t* xs, const float* w,
                                                    const float* en, int64_t C, float eps, int add) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    float* o = out + (size_t) t * C;
    if (!add)
        for (int64_t c = threadIdx.x; c < C; c += RT) o[c] = 0.f;
    for (int e = tp[t]; e < tp[t + 1]; ++e) {
        const int j = ids[e];
        const float* d = dn + (size_t) j * C;
        const float* n = en + (size_t) xs[j] * C;
        float m = 0.f;
        for (int64_t c = threadIdx.x; c < C; c += RT) m += d[c] * d[c];
        m = w[j] / sqrtf(block_sum(m, red) / (float) C + eps);
        for (int64_t c = threadIdx.x; c < C; c += RT) o[c] += m * d[c] * n[c];
    }
}

// moe_combine_k's sums in fixed point (2^-32): integers add in any order to the same bits, so a long pass whose batches of
// experts arrive in another order gives the same result (NS_ERGO_FIXED_SUM, for measurements)
constexpr double FIX = 4294967296.0;
__global__ void __launch_bounds__(RT) moe_combine_fixed_k(long long* acc, const float* dn, const int32_t* tp, const int32_t* ids, const int32_t* xs, const float* w,
                                                          const float* en, int64_t C, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    long long* o = acc + (size_t) t * C;
    for (int e = tp[t]; e < tp[t + 1]; ++e) {
        const int j = ids[e];
        const float* d = dn + (size_t) j * C;
        const float* n = en + (size_t) xs[j] * C;
        float m = 0.f;
        for (int64_t c = threadIdx.x; c < C; c += RT) m += d[c] * d[c];
        m = w[j] / sqrtf(block_sum(m, red) / (float) C + eps);
        for (int64_t c = threadIdx.x; c < C; c += RT) o[c] += __double2ll_rn((double) (m * d[c] * n[c]) * FIX);
    }
}

__global__ void fixed_add_k(float* out, const long long* acc, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] += (float) ((double) acc[i] / FIX);
}

unsigned blocks_for(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

}  // namespace

extern "C" {

int ns_llm_ergo_rope(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t d, const float* cs, int64_t p0) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (d % 2 != 0) return ns_fail("ns_llm_ergo_rope: an even head");
    rope_k<<<blocks_for(T * H * (d / 2), 256), 256, 0, g->q>>>(x, T, H, d, cs, p0);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ergo_kv_store(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t d, int64_t cap, int64_t p0,
                         void* kc, void* vc) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (T > cap) return ns_fail("ns_llm_ergo_kv_store: more rows than the cache has slots");
    kv_store_k<<<blocks_for(T * Hkv * d, 256), 256, 0, g->q>>>(k, ks, v, vs, T, Hkv, d, cap, p0, (__half*) kc, (__half*) vc);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ergo_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t d, int64_t cap, int64_t p0,
                     int64_t window, float* out) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (d != D || Hq != 8 * Hkv) return ns_fail("ns_llm_ergo_attn: heads of 128, 8 query heads a key head");
    // the oldest key the first row sees must not have been written over by the last row's
    const int64_t lo = window > 0 && p0 - window + 1 > 0 ? p0 - window + 1 : 0;
    if (p0 + T - lo > cap) return ns_fail("ns_llm_ergo_attn: the cache has " + std::to_string(cap) + " slots for " + std::to_string(p0 + T - lo) + " keys");
    attn_k<8><<<(unsigned) (T * Hkv), CH, 0, g->q>>>(q, (const __half*) kc, (const __half*) vc, (int) Hkv, cap, p0, window, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ergo_moe_combine_fixed(ns_gpu* g, int64_t* acc, const float* dn, const int32_t* tp, const int32_t* ids, const int32_t* xs, const float* w,
                                  const float* en, int64_t T, int64_t C, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    moe_combine_fixed_k<<<(unsigned) T, RT, 0, g->q>>>((long long*) acc, dn, tp, ids, xs, w, en, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ergo_fixed_add(ns_gpu* g, float* out, const int64_t* acc, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n <= 0) return 0;
    fixed_add_k<<<blocks_for(n, 256), 256, 0, g->q>>>(out, (const long long*) acc, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ergo_resid(ns_gpu* g, const float* a, const float* w, const float* h, const float* s, float* out, int64_t T, int64_t C, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    resid_k<<<(unsigned) T, RT, 0, g->q>>>(a, w, h, s, out, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_ergo_moe_combine(ns_gpu* g, float* out, const float* dn, const int32_t* tp, const int32_t* ids, const int32_t* xs, const float* w, const float* en,
                            int64_t T, int64_t C, float eps, int add) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    moe_combine_k<<<(unsigned) T, RT, 0, g->q>>>(out, dn, tp, ids, xs, w, en, C, eps, add);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
