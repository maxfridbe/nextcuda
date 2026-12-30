// llama.cu: the llama engine's own kernels (llama.h) - the rotary positions on adjacent pairs, as llama.cpp's NORM rope
// (ggml's rope_norm) turns a LLaMA GGUF's queries and keys. nextcuda's own. The angle in double precision (a position
// of 16K radians loses ~2e-3 of it in float32), then the turn in float32.
#include "ns.h"
#include "ns_internal.hpp"
#include "llama.h"

#include <cmath>
#include <cfloat>
#include <cuda_fp16.h>

namespace {

// a block a row t, a thread a pair i of every head of q and k (precompute sin/cos once per pair i in shared memory
// instead of redundant FP64 exp+sincos across all Hq + Hk heads: bit-exact and 40-64x fewer FP64 ops)
__global__ void rope_k(float* q, int64_t qs, int Hq, float* k, int64_t ks, int Hk, int D, int n_rot, double log_theta, int64_t p0) {
    __shared__ float sc_cos[256];
    __shared__ float sc_sin[256];
    const int64_t t = blockIdx.x;
    const int half = n_rot / 2;
    const double pos = (double) (p0 + t);
    const double step = -2.0 / (double) n_rot * log_theta;
    if (half <= 256) {
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const double a = pos * exp((double) i * step);
            double sd, cd;
            sincos(a, &sd, &cd);
            sc_cos[i] = (float) cd;
            sc_sin[i] = (float) sd;
        }
        __syncthreads();
        for (int j = threadIdx.x; j < half * (Hq + Hk); j += blockDim.x) {
            const int i = j % half, h = j / half;
            const float c = sc_cos[i], s = sc_sin[i];
            float* x = h < Hq ? q + t * qs + (int64_t) h * D : k + t * ks + (int64_t) (h - Hq) * D;
            const float x0 = x[2 * i], x1 = x[2 * i + 1];
            x[2 * i] = x0 * c - x1 * s;
            x[2 * i + 1] = x0 * s + x1 * c;
        }
        return;
    }
    for (int j = threadIdx.x; j < half * (Hq + Hk); j += blockDim.x) {
        const int i = j % half, h = j / half;
        const double a = pos * exp((double) i * step);
        double sd, cd;
        sincos(a, &sd, &cd);
        const float s = (float) sd, c = (float) cd;
        float* x = h < Hq ? q + t * qs + (int64_t) h * D : k + t * ks + (int64_t) (h - Hq) * D;
        const float x0 = x[2 * i], x1 = x[2 * i + 1];
        x[2 * i] = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
    }
}

constexpr int RUN = 256, WARPS = 4;

// a block a (row t, query head h, run of RUN keys): each warp takes keys w, w + 4, ...; a lane holds F = AD / 32
// features (F*l..F*l+F-1) of the query and of its running sum; the four warps' (max, sum, values) merged in shared
// memory -> part [T][Hq][runs][2 + AD]. AD: the head's features, 128 (Janus-Pro, DeepSeek-LLM) or 64 (SmolLM2)
template <int AD>
__global__ void __launch_bounds__(128) attn_dec_k(const float* q, int64_t qs, const __half* kc, const __half* vc, int Hq, int G, int64_t cap,
                                                  int64_t p0, int runs, float* part) {
    constexpr int F = AD / 32;
    const int t = blockIdx.x / Hq, h = blockIdx.x % Hq, run = blockIdx.y;
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    const int64_t nk = p0 + t + 1, k0 = (int64_t) run * RUN, k1 = min(nk, k0 + RUN);
    const float scale = rsqrtf((float) AD);
    float qv[F], a[F];
#pragma unroll
    for (int f = 0; f < F; ++f) {
        qv[f] = q[t * qs + (int64_t) h * AD + F * l + f];
        a[f] = 0.f;
    }
    const int64_t base = ((int64_t) (h / G) * cap) * AD + F * l;
    float m = -FLT_MAX, s = 0.f;
    for (int64_t j = k0 + w; j < k1; j += WARPS) {
        const __half2* kr = reinterpret_cast<const __half2*>(kc + base + j * AD);
        float d = 0.f;
#pragma unroll
        for (int f = 0; f < F / 2; ++f) {
            const float2 k2 = __half22float2(kr[f]);
            d += qv[2 * f] * k2.x + qv[2 * f + 1] * k2.y;
        }
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        d *= scale;
        const float mn = fmaxf(m, d), c = __expf(m - mn), e = __expf(d - mn);
        const __half2* vr = reinterpret_cast<const __half2*>(vc + base + j * AD);
        s = s * c + e;
#pragma unroll
        for (int f = 0; f < F / 2; ++f) {
            const float2 v2 = __half22float2(vr[f]);
            a[2 * f] = a[2 * f] * c + e * v2.x;
            a[2 * f + 1] = a[2 * f + 1] * c + e * v2.y;
        }
        m = mn;
    }
    __shared__ float sm[WARPS], ss[WARPS], sa[WARPS][AD];
    if (l == 0) {
        sm[w] = m;
        ss[w] = s;
    }
#pragma unroll
    for (int f = 0; f < F; ++f) sa[w][F * l + f] = a[f];
    __syncthreads();
    const int d = threadIdx.x;
    if (d >= AD) return;
    float M = -FLT_MAX;
    for (int i = 0; i < WARPS; ++i) M = fmaxf(M, sm[i]);
    float* o = part + ((int64_t) blockIdx.x * runs + run) * (AD + 2);
    float acc = 0.f, S = 0.f;
    for (int i = 0; i < WARPS; ++i) {
        if (ss[i] <= 0.f) continue;
        const float c = __expf(sm[i] - M);
        S += c * ss[i];
        acc += c * sa[i][d];
    }
    if (d == 0) {
        o[0] = M;
        o[1] = S;
    }
    o[2 + d] = acc;
}

// a block a (row, head), a thread a feature: the runs' parts merged
template <int AD>
__global__ void attn_dec_merge_k(const float* part, int runs, float* out) {
    const float* p = part + (int64_t) blockIdx.x * runs * (AD + 2);
    float M = -FLT_MAX;
    for (int r = 0; r < runs; ++r) M = fmaxf(M, p[r * (AD + 2)]);
    float S = 0.f, acc = 0.f;
    for (int r = 0; r < runs; ++r) {
        const float* o = p + r * (AD + 2);
        if (o[1] <= 0.f) continue;
        const float c = __expf(o[0] - M);
        S += c * o[1];
        acc += c * o[2 + threadIdx.x];
    }
    out[(int64_t) blockIdx.x * AD + threadIdx.x] = S > 0.f ? acc / S : 0.f;
}

}  // namespace

extern "C" {

int ns_llama_rope(ns_gpu* g, float* q, int64_t qs, int64_t Hq, float* k, int64_t ks, int64_t Hk, int64_t T, int64_t D, int64_t n_rot, float theta,
                  int64_t p0) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (n_rot <= 0 || n_rot > D || n_rot % 2) return ns_fail("ns_llama_rope: an even rotary width within the head");
    if (!k) Hk = 0;
    rope_k<<<(unsigned) T, 256, 0, g->q>>>(q, qs, (int) Hq, k, ks, (int) Hk, (int) D, (int) n_rot, std::log((double) theta), p0);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int64_t ns_llama_attn_scratch(int64_t T, int64_t Hq, int64_t p0, int64_t D) {
    const int64_t runs = (p0 + T + RUN - 1) / RUN;
    return T * Hq * runs * (D + 2);
}

int ns_llama_attn_decode(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap,
                         int64_t p0, int64_t D, float* out, float* scratch) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (Hkv <= 0 || Hq % Hkv || p0 + T > cap) return ns_fail("ns_llama_attn_decode: query heads a multiple of the key heads, the keys within the cache");
    if (D != 128 && D != 64) return ns_fail("ns_llama_attn_decode: heads of 128 or 64");
    const int runs = (int) ((p0 + T + RUN - 1) / RUN);
    const dim3 grid((unsigned) (T * Hq), (unsigned) runs);
    // (a row's runs past its own keys write empty parts: S = 0)
    if (D == 128) {
        attn_dec_k<128><<<grid, 128, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, (int) Hq, (int) (Hq / Hkv), cap, p0, runs, scratch);
        NS_LAUNCH_CHECK();
        attn_dec_merge_k<128><<<(unsigned) (T * Hq), 128, 0, g->q>>>(scratch, runs, out);
    } else {
        attn_dec_k<64><<<grid, 128, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, (int) Hq, (int) (Hq / Hkv), cap, p0, runs, scratch);
        NS_LAUNCH_CHECK();
        attn_dec_merge_k<64><<<(unsigned) (T * Hq), 64, 0, g->q>>>(scratch, runs, out);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
