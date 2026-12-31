// dflash.cu: the DFlash2 drafter's steps for the nemochonk engine (llm/nemochonk/src/dflash.rs): the trunk's stream
// readout taps, the drafter's dynamic depthwise convolution along a block, NeoX rotation, rows into its half caches (a
// ring), and the block's attention (grouped heads, not causal) over its cache and its own rows, split over the keys
// (after llama.cpp's src/models/dflash.cpp / dflash2.cpp). Drafts only: none of this touches the trunk's numbers.
#include "ns.h"
#include "ns_internal.hpp"
#include "nc.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

inline unsigned nblk(int64_t n, int b) { return (unsigned) ((n + b - 1) / b); }

__global__ void df_tap_k(const float* x, float w0, float w1, float w2, float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = w0 * x[3 * i] + w1 * x[3 * i + 1] + w2 * x[3 * i + 2];
}

__global__ void df_conv_k(const float* in, const float* dyn, int64_t dld, const float* base, int side, float* out, int64_t T, int64_t C, int G,
                          int K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    const int64_t t = i / C, c = i % C;
    const int64_t ng = C / G;
    float s = 0.f;
    for (int tap = 0; tap < K && tap <= t; ++tap) {
        const float w = base[((int64_t) side * K + tap) * C + c] + dyn[t * dld + ((int64_t) side * K + tap) * ng + c / G];
        s += w * in[(t - tap) * C + c];
    }
    out[i] = s;
}

__global__ void df_rope_k(float* x, int64_t T, int64_t H, int D, int64_t p0, float neg2_log_theta_over_d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int half = D / 2;
    if (i >= T * H * half) return;
    const int64_t t = i / (H * half);
    const int j = (int) (i % half);
    float* r = x + (i / half) * D;
    const float f = expf((float) j * neg2_log_theta_over_d);
    const float a = (float) (p0 + t) * f;
    float sn, cs;
    sincosf(a, &sn, &cs);
    const float x0 = r[j], x1 = r[j + half];
    r[j] = x0 * cs - x1 * sn;
    r[j + half] = x1 * cs + x0 * sn;
}

__global__ void df_put_k(const float* x, __half* c, int64_t cap, int64_t p0, int64_t T, int64_t D) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % D;
    c[((p0 + t) % cap) * D + d] = __float2half(x[i]);
}

// one block a (kv head, key range): every query of that head's group (T rows x R heads, at most 64) against the range's
// keys, online softmax a warp a query; partial (max, sum, acc[128]) out. Ranges past the cache's: the block's own rows.
constexpr int DH = 128;
__global__ void __launch_bounds__(128) df_attn_k(const float* q, const __half* kc, const __half* vc, int64_t cap, int64_t lo, int64_t hi, int chunk,
                                                 const float* kb, const float* vb, int T, int H, int KVH, float scale, float* pm, float* pl,
                                                 float* pa, int S) {
    const int kvh = blockIdx.x, s = blockIdx.y;
    const int R = H / KVH, NQ = T * R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t nctx = hi - lo;
    const int sctx = (int) ((nctx + chunk - 1) / chunk);
    const bool own = s >= sctx;
    int64_t k0, k1;
    if (own) {
        k0 = 0;
        k1 = T;
    } else {
        k0 = lo + (int64_t) s * chunk;
        k1 = k0 + chunk < hi ? k0 + chunk : hi;
    }
    for (int qi = warp; qi < NQ; qi += 4) {
        const int t = qi / R, h = kvh * R + qi % R;
        const float* qr = q + ((int64_t) t * H + h) * DH;
        float qv[4], acc[4] = {0, 0, 0, 0};
        for (int d = 0; d < 4; ++d) qv[d] = qr[lane * 4 + d];
        float m = -INFINITY, l = 0.f;
        for (int64_t j = k0; j < k1; ++j) {
            float kv4[4], vv4[4];
            if (own) {
                const float* kr = kb + ((int64_t) j * KVH + kvh) * DH + lane * 4;
                const float* vr = vb + ((int64_t) j * KVH + kvh) * DH + lane * 4;
                for (int d = 0; d < 4; ++d) {
                    kv4[d] = kr[d];
                    vv4[d] = vr[d];
                }
            } else {
                const int64_t row = (j % cap) * KVH + kvh;
                const __half* kr = kc + row * DH + lane * 4;
                const __half* vr = vc + row * DH + lane * 4;
                for (int d = 0; d < 4; ++d) {
                    kv4[d] = __half2float(kr[d]);
                    vv4[d] = __half2float(vr[d]);
                }
            }
            float dot = qv[0] * kv4[0] + qv[1] * kv4[1] + qv[2] * kv4[2] + qv[3] * kv4[3];
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float sc = dot * scale;
            const float mn = fmaxf(m, sc);
            const float a = __expf(m - mn), b = __expf(sc - mn);
            l = l * a + b;
            for (int d = 0; d < 4; ++d) acc[d] = acc[d] * a + b * vv4[d];
            m = mn;
        }
        const int64_t at = ((int64_t) s * KVH + kvh) * NQ + qi;
        if (lane == 0) {
            pm[at] = m;
            pl[at] = l;
        }
        for (int d = 0; d < 4; ++d) pa[at * DH + lane * 4 + d] = acc[d];
    }
}

__global__ void df_comb_k(const float* pm, const float* pl, const float* pa, float* out, int T, int H, int KVH, int S) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int R = H / KVH, NQ = T * R, kvh = h / R, qi = t * R + h % R;
    float m = -INFINITY;
    for (int s = 0; s < S; ++s) m = fmaxf(m, pm[((int64_t) s * KVH + kvh) * NQ + qi]);
    float l = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const int64_t at = ((int64_t) s * KVH + kvh) * NQ + qi;
        const float ms = pm[at];
        if (ms == -INFINITY) continue;
        const float w = __expf(ms - m);
        l += w * pl[at];
        a += w * pa[at * DH + d];
    }
    out[((int64_t) t * H + h) * DH + d] = l > 0.f ? a / l : 0.f;
}

}  // namespace

extern "C" {

int ns_llm_nemochonk_df_tap(ns_gpu* g, const float* x, float w0, float w1, float w2, float* y, int64_t T, int64_t C) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T * C > 0) df_tap_k<<<nblk(T * C, 256), 256, 0, g->q>>>(x, w0, w1, w2, y, T * C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_df_conv(ns_gpu* g, const float* in, const float* dyn, int64_t dld, const float* base, int side, float* out, int64_t T, int64_t C,
                             int64_t G, int64_t K) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T * C > 0) df_conv_k<<<nblk(T * C, 256), 256, 0, g->q>>>(in, dyn, dld, base, side, out, T, C, (int) G, (int) K);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_df_rope(ns_gpu* g, float* x, int64_t T, int64_t H, int64_t D, int64_t p0, float theta) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    const float k = -2.0f * std::log(theta) / (float) D;
    if (T * H > 0) df_rope_k<<<nblk(T * H * (D / 2), 256), 256, 0, g->q>>>(x, T, H, (int) D, p0, k);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_df_put(ns_gpu* g, const float* x, void* cache, int64_t cap, int64_t p0, int64_t T, int64_t D) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T * D > 0) df_put_k<<<nblk(T * D, 256), 256, 0, g->q>>>(x, (__half*) cache, cap, p0, T, D);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int64_t ns_llm_nemochonk_df_attn_scratch(int64_t T, int64_t H, int64_t KVH, int64_t nctx, int64_t chunk) {
    const int64_t S = (nctx + chunk - 1) / chunk + 1;
    return S * T * H * (2 + DH) * (int64_t) sizeof(float);
}

int ns_llm_nemochonk_df_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t cap, int64_t lo, int64_t hi, const float* kb,
                             const float* vb, float* out, int64_t T, int64_t H, int64_t KVH, float scale, float* scratch, int64_t chunk) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (H % KVH || T * (H / KVH) > 64) return ns_fail("df_attn: at most 64 queries a key head");
    const int S = (int) ((hi - lo + chunk - 1) / chunk) + 1;
    const int64_t nq = T * H;
    float* pm = scratch;
    float* pl = pm + (int64_t) S * nq;
    float* pa = pl + (int64_t) S * nq;
    df_attn_k<<<dim3((unsigned) KVH, (unsigned) S), 128, 0, g->q>>>(q, (const __half*) kc, (const __half*) vc, cap, lo, hi, (int) chunk, kb, vb, (int) T,
                                                                   (int) H, (int) KVH, scale, pm, pl, pa, S);
    df_comb_k<<<dim3((unsigned) T, (unsigned) H), DH, 0, g->q>>>(pm, pl, pa, out, (int) T, (int) H, (int) KVH, S);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"

// (measurement, NS_NC_GAPS) the stream held until the host writes seq into the mapped word
__global__ void gate_k(const volatile uint32_t* flag, uint32_t seq) {
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (*flag != seq) {   // (at most 50 ms: a host that waits on the card inside a segment)
        __nanosleep(200);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > 50000000ull) break;
    }
}

int ns_llm_nemochonk_gate(ns_gpu* g, const void* flag, uint32_t seq) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    gate_k<<<1, 1, 0, g->q>>>((const volatile uint32_t*) flag, seq);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}
