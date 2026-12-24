// mg.cu: the museglimmer engine's own kernels (mg.h): the per-head norms with the rotation, the attention gate, the post
// norm into the residual, the token rows' plain norm, the soft cap, and the attention over a ring or the whole context
// (rows that may see the pass's keys through a mask, keys split at fixed positions so a row's result does not depend
// on the rows beside it). Plain kernels first (llama.cpp's src/models/muse-glimmer.cpp is the reference).
#include "ns.h"
#include "ns_internal.hpp"
#include "mg.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <string>

namespace {

constexpr int D = 128;

inline unsigned nblk(int64_t n, int b) { return (unsigned) ((n + b - 1) / b); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// a block's sum (blockDim.x a multiple of 32, at most 1024), the same order whatever the rows beside it
__device__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += red[i];
    return s;
}

// a warp a (row, head): 4 values a lane (two adjacent pairs)
__global__ void qk_norm_rope_k(float* x, int64_t xs, int T, int H, const float* w, float eps, int rope, float ts, int64_t p0, const int32_t* pos) {
    const int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= (int64_t) T * H) return;
    const int lane = threadIdx.x & 31;
    const int64_t t = unit / H, h = unit % H;
    float* r = x + t * xs + h * D + lane * 4;
    float4 v = *(float4*) r;
    const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float m = rsqrtf(ss / (float) D + eps);
    const float4 wv = *(const float4*) (w + lane * 4);
    v.x = v.x * m * wv.x;
    v.y = v.y * m * wv.y;
    v.z = v.z * m * wv.z;
    v.w = v.w * m * wv.w;
    if (rope) {
        const float p = (float) (pos ? (int64_t) pos[t] : p0 + t);
        const int i0 = lane * 2;
        float s0, c0, s1, c1;
        sincosf(p * powf(ts, (float) i0), &s0, &c0);
        sincosf(p * powf(ts, (float) (i0 + 1)), &s1, &c1);
        const float a = v.x, b = v.y, c = v.z, d = v.w;
        v.x = a * c0 - b * s0;
        v.y = a * s0 + b * c0;
        v.z = c * c1 - d * s1;
        v.w = c * s1 + d * c1;
    }
    *(float4*) r = v;
}

__global__ void gate_k(float* a, const float* g, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = a[i] * (1.f / (1.f + __expf(-g[i])));
}

__global__ void post_add_k(float* x, const float* y, const float* w, int64_t C, float eps) {
    __shared__ float red[32];
    const size_t at = (size_t) blockIdx.x * C;
    float s = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) s += y[at + c] * y[at + c];
    const float m = rsqrtf(block_sum(s, red) / (float) C + eps);
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) x[at + c] += y[at + c] * m * w[c];
}

__global__ void rms_plain_k(const float* x, float* y, int64_t C, float eps) {
    __shared__ float red[32];
    const size_t at = (size_t) blockIdx.x * C;
    float s = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) s += x[at + c] * x[at + c];
    const float m = rsqrtf(block_sum(s, red) / (float) C + eps);
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) y[at + c] = x[at + c] * m;
}

__global__ void softcap_k(float* x, int64_t n, float scale, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i] * scale;
    x[i] = cap > 0.f ? cap * tanhf(v / cap) : v;
}

// ---- the attention
constexpr int TILE = 64;     // keys a tile (at absolute multiples)
constexpr int SPLIT = 512;   // keys a split for passes of <= 32 rows (at absolute multiples)
constexpr int RG = 2;        // rows a block
constexpr int WARPS = 8;
constexpr int QMAX = 32;     // queries a block: RG x (Hq / Hkv) <= 32
constexpr int QW = QMAX / WARPS;
constexpr int KP = D + 8;    // a key row in shared memory, padded

struct AttnSmem {
    float q[QMAX][D];
    __half k[TILE][KP];
    __half v[TILE][D];
    float p[WARPS][QW][TILE];
};

__device__ __forceinline__ int64_t row_pos(const int32_t* rpos, int64_t p0, int t) { return rpos ? (int64_t) rpos[t] : p0 + t; }

// With a mask a row's pass keys are taken at the positions they hold on its own path: the j-th key past p0 is its j-th
// ancestor (the j-th set bit of its mask; ancestors come before their children and lie one a depth), so every key is
// at the lane, tile and split it holds in a pass of the path alone, and the row sums the same terms in the same order.
// Its pass keys are then loaded for it alone: a block holds one row.

// does row t see the key at (path) position kp
__device__ __forceinline__ bool sees(int t, int64_t kp, int64_t p0, int64_t rp, int64_t window, const uint32_t* mask) {
    if (kp < 0) return false;
    if (kp >= p0) {
        const int j = (int) (kp - p0);
        return mask ? j < __popc(mask[t]) : j <= t;
    }
    return window <= 0 || rp - kp < window;
}

// the slot of row t's key at (path) position kp >= p0 under a mask: its ancestor's (-1: none)
__device__ __forceinline__ int64_t path_slot(uint32_t m, int64_t kp, int64_t p0) {
    int j = (int) (kp - p0);
    if (j >= __popc(m)) return -1;
    for (; j > 0; --j) m &= m - 1;
    return p0 + __ffs(m) - 1;
}

__global__ void __launch_bounds__(WARPS * 32) attn_k(const float* q, int64_t qs, const __half* kc, const __half* vc, int T, int Hq, int Hkv,
                                                      int64_t cap, int64_t p0, int64_t window, const int32_t* rpos, const uint32_t* mask,
                                                      float* out, float* pm, float* pl, float* pa, int64_t s0, int split) {
    extern __shared__ __align__(16) unsigned char raw[];
    AttnSmem& sm = *(AttnSmem*) raw;
    const int R = Hq / Hkv;
    const int kvh = blockIdx.y;
    const int rg = mask ? 1 : RG;
    const int r0 = blockIdx.x * rg;
    const int nr = min(rg, T - r0);
    const int nq = nr * R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = rsqrtf((float) D);
    // the block's key range: the lowest a row sees to the highest
    int64_t lo = p0, hi = p0;
    for (int i = 0; i < nr; ++i) {
        const int t = r0 + i;
        const int64_t rp = row_pos(rpos, p0, t);
        const int64_t l = window > 0 ? (rp - window + 1 > 0 ? rp - window + 1 : 0) : 0;
        lo = l < lo ? l : lo;
        const int64_t h = mask ? p0 + T : p0 + t + 1;
        hi = h > hi ? h : hi;
    }
    if (split) {
        const int64_t a = (s0 + blockIdx.z) * SPLIT, b = a + SPLIT;
        lo = lo > a ? lo : a;
        hi = hi < b ? hi : b;
    }
    // the block's queries into shared memory
    for (int i = threadIdx.x; i < nq * D; i += blockDim.x) {
        const int qi = i / D, d = i % D;
        const int t = r0 + qi / R, h = kvh * R + qi % R;
        sm.q[qi][d] = q[(int64_t) t * qs + (int64_t) h * D + d];
    }
    float m[QW], l[QW], acc[QW][4];
#pragma unroll
    for (int j = 0; j < QW; ++j) {
        m[j] = -INFINITY;
        l[j] = 0.f;
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    }
    const int64_t first = lo < hi ? (lo / TILE) * TILE : hi;
    for (int64_t k0 = first; k0 < hi; k0 += TILE) {
        __syncthreads();
        for (int i = threadIdx.x; i < TILE * (D / 8); i += blockDim.x) {
            const int kk = i / (D / 8), c = (i % (D / 8)) * 8;
            const int64_t kp = k0 + kk;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            const int64_t ks = mask && kp >= p0 ? path_slot(mask[r0], kp, p0) : kp;
            if (kp >= lo && kp < hi && ks >= 0) {
                const int64_t row = ((int64_t) kvh * cap + ks % cap) * D + c;
                kv = *(const uint4*) (kc + row);
                vv = *(const uint4*) (vc + row);
            }
            *(uint4*) &sm.k[kk][c] = kv;
            *(uint4*) &sm.v[kk][c] = vv;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < QW; ++j) {
            const int qi = warp + j * WARPS;
            if (qi >= nq) break;
            const int t = r0 + qi / R;
            const int64_t rp = row_pos(rpos, p0, t);
            float sc[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int kk = lane + 32 * u;
                const int64_t kp = k0 + kk;
                float dot = 0.f;
                const __half2* kr = (const __half2*) sm.k[kk];
                const float2* qr = (const float2*) sm.q[qi];
#pragma unroll 16
                for (int d2 = 0; d2 < D / 2; ++d2) {
                    const float2 kf = __half22float2(kr[d2]);
                    const float2 qf = qr[d2];
                    dot = fmaf(qf.x, kf.x, dot);
                    dot = fmaf(qf.y, kf.y, dot);
                }
                sc[u] = (kp >= lo && kp < hi && sees(t, kp, p0, rp, window, mask)) ? dot * scale : -INFINITY;
            }
            const float mt = warp_max(fmaxf(sc[0], sc[1]));
            if (mt == -INFINITY) continue;
            const float mn = fmaxf(m[j], mt);
            const float alpha = __expf(m[j] - mn);
            const float e0 = __expf(sc[0] - mn), e1 = __expf(sc[1] - mn);
            sm.p[warp][j][lane] = e0;
            sm.p[warp][j][lane + 32] = e1;
            l[j] = l[j] * alpha + warp_sum(e0 + e1);
            m[j] = mn;
            __syncwarp();
            float a0 = acc[j][0] * alpha, a1 = acc[j][1] * alpha, a2 = acc[j][2] * alpha, a3 = acc[j][3] * alpha;
            for (int kk = 0; kk < TILE; ++kk) {
                const float pw = sm.p[warp][j][kk];
                const __half2* vr = (const __half2*) &sm.v[kk][lane * 4];
                const float2 v0 = __half22float2(vr[0]), v1 = __half22float2(vr[1]);
                a0 = fmaf(pw, v0.x, a0);
                a1 = fmaf(pw, v0.y, a1);
                a2 = fmaf(pw, v1.x, a2);
                a3 = fmaf(pw, v1.y, a3);
            }
            acc[j][0] = a0;
            acc[j][1] = a1;
            acc[j][2] = a2;
            acc[j][3] = a3;
            __syncwarp();
        }
    }
#pragma unroll
    for (int j = 0; j < QW; ++j) {
        const int qi = warp + j * WARPS;
        if (qi >= nq) break;
        const int t = r0 + qi / R, h = kvh * R + qi % R;
        if (split) {
            const int64_t at = ((int64_t) blockIdx.z * T + t) * Hq + h;
            if (lane == 0) {
                pm[at] = m[j];
                pl[at] = l[j];
            }
            *(float4*) (pa + at * D + lane * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        } else {
            const float inv = l[j] > 0.f ? 1.f / l[j] : 0.f;
            *(float4*) (out + ((int64_t) t * Hq + h) * D + lane * 4) = make_float4(acc[j][0] * inv, acc[j][1] * inv, acc[j][2] * inv, acc[j][3] * inv);
        }
    }
}

// the splits merged in order: a thread a feature
__global__ void attn_merge_k(const float* pm, const float* pl, const float* pa, float* out, int T, int Hq, int S) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float m = -INFINITY;
    for (int s = 0; s < S; ++s) m = fmaxf(m, pm[((int64_t) s * T + t) * Hq + h]);
    float l = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const int64_t at = ((int64_t) s * T + t) * Hq + h;
        const float ms = pm[at];
        if (ms == -INFINITY) continue;
        const float w = __expf(ms - m);
        l += w * pl[at];
        a += w * pa[at * D + d];
    }
    out[((int64_t) t * Hq + h) * D + d] = l > 0.f ? a / l : 0.f;
}

// one block a key head: the rows read first, then written
__global__ void kv_keep_k(__half* kc, __half* vc, int64_t cap, int64_t p0, const int32_t* src, int n) {
    __shared__ __align__(16) __half ks[32][D];
    __shared__ __align__(16) __half vs[32][D];
    const int64_t base = (int64_t) blockIdx.x * cap;
    for (int i = threadIdx.x; i < n * D; i += blockDim.x) {
        const int r = i / D, d = i % D;
        const int64_t slot = (p0 + src[r]) % cap;
        ks[r][d] = kc[(base + slot) * D + d];
        vs[r][d] = vc[(base + slot) * D + d];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n * D; i += blockDim.x) {
        const int r = i / D, d = i % D;
        const int64_t slot = (p0 + r) % cap;
        kc[(base + slot) * D + d] = ks[r][d];
        vc[(base + slot) * D + d] = vs[r][d];
    }
}

__global__ void pick_k(const float* x, const int32_t* idx, float* out, int64_t n, int64_t K, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t r = i / K;
    const int32_t j = idx[i];
    out[i] = j >= 0 && j < n ? x[r * n + j] : -INFINITY;
}

int64_t splits_for(int64_t lo, int64_t hi) { return hi <= lo ? 1 : (hi - 1) / SPLIT - lo / SPLIT + 1; }

}  // namespace

extern "C" {

int ns_mg_qk_norm_rope(ns_gpu* g, float* x, int64_t xs, int64_t T, int64_t H, const float* w, float eps, int rope, float theta, int64_t p0,
                       const int32_t* pos) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T * H <= 0) return 0;
    const float ts = powf(theta, -2.0f / (float) D);
    qk_norm_rope_k<<<nblk(T * H, 8), 256, 0, g->q>>>(x, xs, (int) T, (int) H, w, eps, rope, ts, p0, pos);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_gate(ns_gpu* g, float* a, const float* gate, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n <= 0) return 0;
    gate_k<<<nblk(n, 256), 256, 0, g->q>>>(a, gate, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_post_add(ns_gpu* g, float* x, const float* y, const float* w, int64_t T, int64_t C, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    post_add_k<<<(unsigned) T, 512, 0, g->q>>>(x, y, w, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_rms_plain(ns_gpu* g, const float* x, float* y, int64_t T, int64_t C, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    rms_plain_k<<<(unsigned) T, 512, 0, g->q>>>(x, y, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_softcap(ns_gpu* g, float* x, int64_t n, float scale, float cap) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n <= 0) return 0;
    softcap_k<<<nblk(n, 256), 256, 0, g->q>>>(x, n, scale, cap);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int64_t ns_mg_attn_scratch(int64_t T, int64_t Hq, int64_t hi) {
    if (T > 32) return 0;
    const int64_t S = splits_for(0, hi);
    return S * T * Hq * (2 + D);
}

int ns_mg_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0,
               int64_t window, const int32_t* rpos, const uint32_t* mask, float* out, float* scratch) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (Hq % Hkv != 0 || Hq / Hkv * RG > QMAX) return ns_fail("ns_mg_attn: at most 16 query heads a key head");
    if (mask && T > 32) return ns_fail("ns_mg_attn: a mask with more than 32 rows");
    if (rpos && !mask) return ns_fail("ns_mg_attn: row positions without a mask");
    const size_t smem = sizeof(AttnSmem);
    static bool sized = false;
    if (!sized) {
        NS_CU(cudaFuncSetAttribute(attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        sized = true;
    }
    // the oldest key a row may see must still be in the ring (the pass's own keys stored over the oldest slots)
    const int64_t lo_all = window > 0 && p0 - window + 1 > 0 ? p0 - window + 1 : 0;
    if (p0 + T - lo_all > cap) return ns_fail("ns_mg_attn: the cache has " + std::to_string(cap) + " slots for " + std::to_string(p0 + T - lo_all) + " keys");
    const int rg = mask ? 1 : RG;
    const dim3 grid0((unsigned) ((T + rg - 1) / rg), (unsigned) Hkv, 1);
    if (T > 32) {
        attn_k<<<grid0, WARPS * 32, smem, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, (int) T, (int) Hq, (int) Hkv, cap, p0, window, rpos, mask,
                                                 out, nullptr, nullptr, nullptr, 0, 0);
        NS_LAUNCH_CHECK();
        return 0;
    }
    const int64_t s0 = lo_all / SPLIT;
    const int64_t S = splits_for(lo_all, p0 + T);
    float* pm = scratch;
    float* pl = pm + S * T * Hq;
    float* pa = pl + S * T * Hq;
    const dim3 grid(grid0.x, grid0.y, (unsigned) S);
    attn_k<<<grid, WARPS * 32, smem, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, (int) T, (int) Hq, (int) Hkv, cap, p0, window, rpos, mask,
                                            out, pm, pl, pa, s0, 1);
    NS_LAUNCH_CHECK();
    attn_merge_k<<<dim3((unsigned) T, (unsigned) Hq), D, 0, g->q>>>(pm, pl, pa, out, (int) T, (int) Hq, (int) S);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_pick(ns_gpu* g, const float* x, const int32_t* idx, float* out, int64_t rows, int64_t n, int64_t K) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (rows * K <= 0) return 0;
    pick_k<<<nblk(rows * K, 256), 256, 0, g->q>>>(x, idx, out, n, K, rows * K);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_kv_keep(ns_gpu* g, void* kc, void* vc, int64_t Hkv, int64_t cap, int64_t p0, const int32_t* src, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n <= 0) return 0;
    if (n > 32) return ns_fail("ns_mg_kv_keep: at most 32 rows");
    kv_keep_k<<<(unsigned) Hkv, 256, 0, g->q>>>((__half*) kc, (__half*) vc, cap, p0, src, (int) n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
