// attn.cu: the deepseek41 silo's attention for passes of a few rows (silo.h: ns_ds41s_attend) - a decode step and a
// draft's check. The engine's attend_k (ds41.cu) bit for bit, on 512 threads a (row, head) in place of 128: the scores a
// warp a key (the lanes over D in order, then the warp's tree) with 16 warps in place of 4; the denominator by the first
// 128 threads exactly as attend_k's (the other warps add zeros to its block sum); each output value a thread (attend_k's
// threads made four in turn, each the keys in order). The keys' list made by a warp with ballots, in attend_k's order.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cmath>
#include <string>

namespace {

constexpr int NT = 512, NW = NT / 32, MAXK = 2048, OLD = 128;  // threads; the engine's block (its den's partition)

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__global__ void __launch_bounds__(NT) attend1_k(const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                                                const float* sinks, float* out, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale) {
    __shared__ float qs[512];
    __shared__ float sc[MAXK];
    __shared__ const float* kp[MAXK];
    __shared__ float red[NW];
    __shared__ int nk;
    const int64_t t = blockIdx.x / H, h = blockIdx.x % H, p = pos0 + t;
    const int id = threadIdx.x, lane = id & 31, wp = id >> 5;
    const float* qr = q + (t * H + h) * D;
    for (int i = id; i < D; i += NT) qs[i] = qr[i];
    // the keys: the window's in position order, then the visible picked rows in sel's order
    const int64_t first = p - window + 1 > 0 ? p - window + 1 : 0;
    const int nwin = (int) (p - first + 1);
    for (int i = id; i < nwin; i += NT) kp[i] = ring + ((first + i) % cap) * D;
    if (wp == 0) {
        int n = nwin;
        if (comp && sel) {
            const int64_t nv = (p + 1) / ratio;
            for (int64_t k0 = 0; k0 < K && n < MAXK; k0 += 32) {
                const int64_t k = k0 + lane;
                const int32_t j = k < K ? sel[t * K + k] : -1;
                const bool ok = j >= 0 && j < nv;
                const unsigned b = __ballot_sync(0xffffffffu, ok);
                const int at = n + __popc(b & ((1u << lane) - 1u));
                if (ok && at < MAXK) kp[at] = comp + (int64_t) j * cs;
                n += __popc(b);
            }
            n = n < MAXK ? n : MAXK;
        }
        if (lane == 0) nk = n;
    }
    __syncthreads();
    const int n = nk;
    for (int k = wp; k < n; k += NW) {
        const float* kr = kp[k];
        float s = 0.f;
        for (int64_t d = lane; d < D; d += 32) s += qs[d] * kr[d];
        s = wsum(s);
        if (lane == 0) sc[k] = s * scale;
    }
    __syncthreads();
    const float sink = sinks[h];
    // the max (any order)
    float m = sink;
    for (int k = id; k < n; k += NT) m = fmaxf(m, sc[k]);
    m = wmax(m);
    if (lane == 0) red[wp] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < NW; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    // the denominator as attend_k's 128 threads make it: thread id < 128 its keys id, id + 128, ...; then its warps' trees
    // and their sum in warp order
    float den = 0.f;
    if (id < OLD) {
        for (int k = id; k < n; k += OLD) {
            const float e = expf(sc[k] - m);
            sc[k] = e;
            den += e;
        }
    }
    den = wsum(den);
    if (lane == 0) red[wp] = den;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < OLD / 32; ++i) tot += red[i];
    den = tot + expf(sink - m);
    const float inv = 1.f / den;
    float* o = out + (t * H + h) * D;
    for (int64_t d = id; d < D; d += NT) {
        float v = 0.f;
        for (int k = 0; k < n; ++k) v += sc[k] * kp[k][d];
        o[d] = v * inv;
    }
}

}  // namespace

extern "C" {

int ns_ds41s_attend_supported(int64_t T, int64_t H, int64_t D, int64_t window, int64_t K) {
    return T >= 1 && T < 16 && H > 0 && D > 0 && D <= 512 && window + K <= MAXK;
}

int ns_ds41s_attend(ns_gpu* g, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K, const float* sinks,
                    float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale) {
    NS_TRY
    if (!ns_ds41s_attend_supported(T, H, D, window, K) || window > cap) return ns_fail("ns_ds41s_attend: a shape it does not take");
    NS_CU(cudaSetDevice(g->dev));
    attend1_k<<<(unsigned) (T * H), NT, 0, g->q>>>(q, ring, cap, comp, cs, sel, K, sinks, out, H, D, pos0, window, ratio > 0 ? ratio : 1, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
