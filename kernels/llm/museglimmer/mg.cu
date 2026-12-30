// mg.cu: the museglimmer engine's own kernels (mg.h): the per-head norms with the rotation, the attention gate, the post
// norm into the residual, the token rows' plain norm, the soft cap, and the attention over a ring or the whole context
// (rows that may see the pass's keys through a mask, keys split at fixed positions so a row's result does not depend
// on the rows beside it). Plain kernels first (llama.cpp's src/models/muse-glimmer.cpp is the reference).
//
// The tensor-core attention (attn_tc_k for prompt passes, and attn_tcv_k built on it for decode and verify passes, the default)
// is adapted from Sneo (https://github.com/oscarsantanaarias/Sneo, src/muse.h's museLook), under the MIT License:
//
// MIT License
//
// Copyright (c) 2026 Oscar Santana
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of
// the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
// THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "ns.h"
#include "ns_internal.hpp"
#include "mg.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
// a head's 128 values (a lane 4 of them at r): RMS norm by w, then turned by position p (rope)
__device__ __forceinline__ float4 qk_head(float* r, int lane, const float* w, float eps, int rope, float ts, float p) {
    float4 v = *(float4*) r;
    const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float m = rsqrtf(ss / (float) D + eps);
    const float4 wv = *(const float4*) (w + lane * 4);
    v.x = v.x * m * wv.x;
    v.y = v.y * m * wv.y;
    v.z = v.z * m * wv.z;
    v.w = v.w * m * wv.w;
    if (rope) {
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
    return v;
}

__global__ void qk_norm_rope_k(float* x, int64_t xs, int T, int H, const float* w, float eps, int rope, float ts, int64_t p0, const int32_t* pos) {
    const int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= (int64_t) T * H) return;
    const int lane = threadIdx.x & 31;
    const int64_t t = unit / H, h = unit % H;
    qk_head(x + t * xs + h * D + lane * 4, lane, w, eps, rope, ts, (float) (pos ? (int64_t) pos[t] : p0 + t));
}

// the query heads' and the key heads' norms (and turns) in one launch, the keys then into the half cache with the
// values (as ns_llm_ergo_kv_store: slot (p0 + t) % cap, round to nearest): the same bits as the three launches
__global__ void qkv_prep_k(float* q, int64_t qs, int Hq, const float* wq, float* k, int64_t ks, const float* v, int64_t vs, int Hkv, const float* wk, int T,
                           float eps, int rope, float ts, int64_t p0, const int32_t* pos, int64_t cap, __half* kc, __half* vc) {
    int64_t unit = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (unit < (int64_t) T * Hq) {
        const int64_t t = unit / Hq, h = unit % Hq;
        qk_head(q + t * qs + h * D + lane * 4, lane, wq, eps, rope, ts, (float) (pos ? (int64_t) pos[t] : p0 + t));
        return;
    }
    unit -= (int64_t) T * Hq;
    if (unit >= (int64_t) T * Hkv) return;
    const int64_t t = unit / Hkv, h = unit % Hkv;
    const float4 kv = qk_head(k + t * ks + h * D + lane * 4, lane, wk, eps, rope, ts, (float) (pos ? (int64_t) pos[t] : p0 + t));
    const float4 vv = *(const float4*) (v + t * vs + h * D + lane * 4);
    const int64_t at = (h * cap + (p0 + t) % cap) * D + lane * 4;
    kc[at] = __float2half_rn(kv.x);
    kc[at + 1] = __float2half_rn(kv.y);
    kc[at + 2] = __float2half_rn(kv.z);
    kc[at + 3] = __float2half_rn(kv.w);
    vc[at] = __float2half_rn(vv.x);
    vc[at + 1] = __float2half_rn(vv.y);
    vc[at + 2] = __float2half_rn(vv.z);
    vc[at + 3] = __float2half_rn(vv.w);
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

// x [T][C] += rms_norm(y, ep) * wp, then h = rms_norm(x, en) * wn: post_add_k's arithmetic (512 threads) and then
// nemotronh's rms_k's (ns_nh_rms_norm: 256 threads; the block's other warps add zeros), the same sums in the same order,
// so the same bits as the two kernels; one launch, and a row's values loaded before they are summed (one memory latency
// a phase, not one an iteration: a decode row is a single block). C <= PR_T x PR_N
constexpr int PR_T = 512, PR_N = 16;
// the tile products' input layout 2 (ns_q35_tiles_quantize's): chunks of 256 values, a scale a 128, rows padded
constexpr int XQ_CH = 256, XQ_G = 128;
inline int64_t xq_tpad(int64_t t) { return t <= 32 ? 32 : t <= 64 ? 64 : (t + 127) / 128 * 128; }
__global__ void __launch_bounds__(PR_T) post_rms_k(float* x, const float* y, const float* wp, const float* wn, float* h, int C, float ep, float en) {
    __shared__ float red[32];
    extern __shared__ float xs[];
    const size_t at = (size_t) blockIdx.x * C;
    const int t = threadIdx.x;
    float yv[PR_N];
#pragma unroll
    for (int k = 0; k < PR_N; ++k) {
        const int c = t + k * PR_T;
        yv[k] = c < C ? y[at + c] : 0.f;
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PR_N; ++k)
        if (t + k * PR_T < C) s += yv[k] * yv[k];
    const float m = rsqrtf(block_sum(s, red) / (float) C + ep);
#pragma unroll
    for (int k = 0; k < PR_N; ++k) {
        const int c = t + k * PR_T;
        if (c < C) {
            float xv = x[at + c];
            xv += yv[k] * m * wp[c];
            x[at + c] = xv;
            xs[c] = xv;
        }
    }
    __syncthreads();
    float ss = 0.f;
    if (t < 256) {
#pragma unroll
        for (int k = 0; k < 2 * PR_N; ++k) {
            const int c = t + k * 256;
            if (c < C) ss += xs[c] * xs[c];
        }
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) C + en);
    for (int c = t; c < C; c += PR_T) h[at + c] = xs[c] * inv * wn[c];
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
                                                      float* out, float* pm, float* pl, float* pa, int64_t s0, int split, int QG) {
    extern __shared__ __align__(16) unsigned char raw[];
    AttnSmem& sm = *(AttnSmem*) raw;
    const int R = Hq / Hkv;
    // QG blocks share a key head's queries (every QG-th): more blocks for a few rows, each query's sums unchanged
    const int kvh = blockIdx.y / QG, qg = blockIdx.y % QG;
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
    // the block's queries into shared memory (its local query lq is the key head's qg + QG lq)
    const int nl = (nq - qg + QG - 1) / QG;
    for (int i = threadIdx.x; i < nl * D; i += blockDim.x) {
        const int lq = i / D, d = i % D, qi = qg + QG * lq;
        const int t = r0 + qi / R, h = kvh * R + qi % R;
        sm.q[lq][d] = q[(int64_t) t * qs + (int64_t) h * D + d];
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
            const int lq = warp + j * WARPS, qi = qg + QG * lq;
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
                const float2* qr = (const float2*) sm.q[lq];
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
        const int qi = qg + QG * (warp + j * WARPS);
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

// ---- a verify pass's attention with many queries a block (attn_mq_k)
// The same arithmetic as attn_k for every query - its dot over d in order from the same halves, the tiles at absolute
// multiples of TILE and the splits at absolute multiples of SPLIT, each tile's online softmax, its weights over a
// tile's keys in order, the lane that holds each key and feature - so a row's bits are those of its one-row pass. What
// differs is the work's shape: a block holds MQ_W warps x QWM queries (up to four rows of a key head's 16), a tile's keys and
// values are staged once for all of them, and each key and value element is converted once a warp. Under a mask the
// rows' own (pass) keys differ by row: the tile stages the pass's nodes at their positions, and a query reads its path's
// node from the staged tile when the node falls in it (an ancestor's slot is never before the key's position), else from
// the cache - the same halves either way.
constexpr int MKP = D + 8;   // a staged key row: 68 words, a lane a key reads 16 bytes at a time without bank conflicts

template <int MQ_W, int QWM>
struct MqSmem {
    float q[MQ_W * QWM][D];
    __half k[TILE][MKP];
    __half v[TILE][D];
    float p[MQ_W][QWM][TILE];
};

template <int MQ_W, int QWM>
__global__ void __launch_bounds__(MQ_W * 32) attn_mq_k(const float* q, int64_t qs, const __half* kc, const __half* vc, int T, int Hq, int Hkv,
                                                      int64_t cap, int64_t p0, int64_t window, const int32_t* rpos, const uint32_t* mask,
                                                      float* pm, float* pl, float* pa, int64_t s0) {
    extern __shared__ __align__(16) unsigned char raw[];
    MqSmem<MQ_W, QWM>& sm = *(MqSmem<MQ_W, QWM>*) raw;
    const int R = Hq / Hkv;
    const int RGM = MQ_W * QWM / R;
    const int kvh = blockIdx.y;
    const int r0 = blockIdx.x * RGM;
    const int nr = min(RGM, T - r0);
    const int nq = nr * R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = rsqrtf((float) D);
    int64_t lo = p0, hi = p0;
    for (int i = 0; i < nr; ++i) {
        const int t = r0 + i;
        const int64_t rp = row_pos(rpos, p0, t);
        const int64_t l = window > 0 ? (rp - window + 1 > 0 ? rp - window + 1 : 0) : 0;
        lo = l < lo ? l : lo;
        const int64_t h = mask ? p0 + T : p0 + t + 1;
        hi = h > hi ? h : hi;
    }
    {
        const int64_t a = (s0 + blockIdx.z) * SPLIT, b = a + SPLIT;
        lo = lo > a ? lo : a;
        hi = hi < b ? hi : b;
    }
    for (int i = threadIdx.x; i < nq * D; i += blockDim.x) {
        const int qi = i / D, d = i % D;
        const int t = r0 + qi / R, h = kvh * R + qi % R;
        sm.q[qi][d] = q[(int64_t) t * qs + (int64_t) h * D + d];
    }
    // this warp's queries: qi = warp + MQ_W j for j < jn
    int jn = 0;
#pragma unroll
    for (int j = 0; j < QWM; ++j)
        if (warp + MQ_W * j < nq) jn = j + 1;
    int trow[QWM];
    int64_t rpj[QWM];
    uint32_t mj[QWM];
#pragma unroll
    for (int j = 0; j < QWM; ++j) {
        const int qi = warp + MQ_W * j;
        trow[j] = r0 + (qi < nq ? qi : 0) / R;
        rpj[j] = row_pos(rpos, p0, trow[j]);
        mj[j] = mask ? mask[trow[j]] : 0u;
    }
    // under a mask, lane d's anc[j]: the node of query j's path at depth d (path_slot's p0 + anc; -1 none)
    int anc[QWM];
#pragma unroll
    for (int j = 0; j < QWM; ++j) {
        uint32_t m = mj[j];
        int a = -1;
        if (lane < __popc(m)) {
            for (int i = 0; i < lane; ++i) m &= m - 1;
            a = __ffs(m) - 1;
        }
        anc[j] = a;
    }
    float m[QWM], l[QWM], acc[QWM][4];
#pragma unroll
    for (int j = 0; j < QWM; ++j) {
        m[j] = -INFINITY;
        l[j] = 0.f;
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    }
    const int64_t first = lo < hi ? (lo / TILE) * TILE : hi;
    for (int64_t k0 = first; k0 < hi; k0 += TILE) {
        __syncthreads();
        // the tile's keys and values (under a mask past p0 the pass's nodes, by slot): every load issued before the first store
        {
            constexpr int IT = TILE * (D / 8) / (MQ_W * 32);
            const int64_t base = k0 % cap;
            uint4 kv[IT], vv[IT];
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                const int i = threadIdx.x + it * MQ_W * 32;
                const int kk = i / (D / 8), c = (i % (D / 8)) * 8;
                const int64_t kp = k0 + kk;
                kv[it] = make_uint4(0, 0, 0, 0);
                vv[it] = make_uint4(0, 0, 0, 0);
                if (kp >= lo && kp < hi) {
                    int64_t slot = base + kk;
                    if (slot >= cap) slot -= cap;
                    const int64_t row = ((int64_t) kvh * cap + slot) * D + c;
                    kv[it] = *(const uint4*) (kc + row);
                    vv[it] = *(const uint4*) (vc + row);
                }
            }
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                const int i = threadIdx.x + it * MQ_W * 32;
                const int kk = i / (D / 8), c = (i % (D / 8)) * 8;
                *(uint4*) &sm.k[kk][c] = kv[it];
                *(uint4*) &sm.v[kk][c] = vv[it];
            }
        }
        __syncthreads();
        if (jn == 0) continue;
        float dot[QWM][2];
#pragma unroll
        for (int j = 0; j < QWM; ++j) dot[j][0] = dot[j][1] = 0.f;
        // eight features at a time: a key's 16 bytes and each query's 32 in one load each
        const uint4* kr0 = (const uint4*) sm.k[lane];
        const uint4* kr1 = (const uint4*) sm.k[lane + 32];
#pragma unroll 2
        for (int d8 = 0; d8 < D / 8; ++d8) {
            float k0f[8], k1f[8];
            {
                const uint4 a = kr0[d8], b = kr1[d8];
                const __half2* ah = (const __half2*) &a;
                const __half2* bh = (const __half2*) &b;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 fa = __half22float2(ah[e]), fb = __half22float2(bh[e]);
                    k0f[2 * e] = fa.x;
                    k0f[2 * e + 1] = fa.y;
                    k1f[2 * e] = fb.x;
                    k1f[2 * e + 1] = fb.y;
                }
            }
#pragma unroll
            for (int j = 0; j < QWM; ++j) {
                const float4 qa = ((const float4*) sm.q[warp + MQ_W * j])[2 * d8];
                const float4 qb = ((const float4*) sm.q[warp + MQ_W * j])[2 * d8 + 1];
                const float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dot[j][0] = fmaf(qv[e], k0f[e], dot[j][0]);
                    dot[j][1] = fmaf(qv[e], k1f[e], dot[j][1]);
                }
            }
        }
        // under a mask, the keys at or past p0: each query's path node's dot - the staged node's, from the lane that holds
        // it, when the node is in this tile, else read from the cache, the dot in the same order
        const bool pass = mask && k0 + TILE > p0;
        if (pass) {
#pragma unroll
            for (int j = 0; j < QWM; ++j) {
                if (j >= jn) continue;
                float nd[2];
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int64_t kp = k0 + lane + 32 * u;
                    const bool in = kp >= p0 && kp < hi;
                    const int a = __shfl_sync(0xffffffffu, anc[j], in ? (int) (kp - p0) : 0);
                    const int64_t ks = in && a >= 0 ? p0 + a : -1;
                    const int r = ks >= 0 ? (int) (ks - k0) : 0;
                    const float s0 = __shfl_sync(0xffffffffu, dot[j][0], r & 31), s1 = __shfl_sync(0xffffffffu, dot[j][1], r & 31);
                    nd[u] = dot[j][u];
                    if (ks < 0) continue;
                    if (r < TILE) {
                        nd[u] = r < 32 ? s0 : s1;
                        continue;
                    }
                    const __half2* kr = (const __half2*) (kc + ((int64_t) kvh * cap + ks % cap) * D);
                    const float2* qr = (const float2*) sm.q[warp + MQ_W * j];
                    float dt = 0.f;
                    for (int d2 = 0; d2 < D / 2; ++d2) {
                        const float2 kf = __half22float2(kr[d2]);
                        const float2 qf = qr[d2];
                        dt = fmaf(qf.x, kf.x, dt);
                        dt = fmaf(qf.y, kf.y, dt);
                    }
                    nd[u] = dt;
                }
                dot[j][0] = nd[0];
                dot[j][1] = nd[1];
            }
        }
        bool live[QWM];
#pragma unroll
        for (int j = 0; j < QWM; ++j) {
            live[j] = false;
            if (j >= jn) continue;
            const int t = trow[j];
            float sc[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int64_t kp = k0 + lane + 32 * u;
                sc[u] = (kp >= lo && kp < hi && sees(t, kp, p0, rpj[j], window, mask)) ? dot[j][u] * scale : -INFINITY;
            }
            const float mt = warp_max(fmaxf(sc[0], sc[1]));
            if (mt == -INFINITY) continue;
            live[j] = true;
            const float mn = fmaxf(m[j], mt);
            const float alpha = __expf(m[j] - mn);
            const float e0 = __expf(sc[0] - mn), e1 = __expf(sc[1] - mn);
            sm.p[warp][j][lane] = e0;
            sm.p[warp][j][lane + 32] = e1;
            l[j] = l[j] * alpha + warp_sum(e0 + e1);
            m[j] = mn;
            acc[j][0] *= alpha;
            acc[j][1] *= alpha;
            acc[j][2] *= alpha;
            acc[j][3] *= alpha;
        }
        __syncwarp();
        const int kpass = pass ? (int) (p0 - k0 > 0 ? p0 - k0 : 0) : TILE;
        // four keys at a time: each query's four weights in one load
        const int k4 = kpass & ~3;
        for (int kb = 0; kb < k4; kb += 4) {
            float vf[4][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const __half2* vr = (const __half2*) &sm.v[kb + u][lane * 4];
                const float2 v0 = __half22float2(vr[0]), v1 = __half22float2(vr[1]);
                vf[u][0] = v0.x;
                vf[u][1] = v0.y;
                vf[u][2] = v1.x;
                vf[u][3] = v1.y;
            }
#pragma unroll
            for (int j = 0; j < QWM; ++j) {
                if (!live[j]) continue;
                const float4 p4 = *(const float4*) &sm.p[warp][j][kb];
                const float pw[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    acc[j][0] = fmaf(pw[u], vf[u][0], acc[j][0]);
                    acc[j][1] = fmaf(pw[u], vf[u][1], acc[j][1]);
                    acc[j][2] = fmaf(pw[u], vf[u][2], acc[j][2]);
                    acc[j][3] = fmaf(pw[u], vf[u][3], acc[j][3]);
                }
            }
        }
        for (int kk = k4; kk < kpass; ++kk) {
            const __half2* vr = (const __half2*) &sm.v[kk][lane * 4];
            const float2 v0 = __half22float2(vr[0]), v1 = __half22float2(vr[1]);
#pragma unroll
            for (int j = 0; j < QWM; ++j) {
                if (!live[j]) continue;
                const float pw = sm.p[warp][j][kk];
                acc[j][0] = fmaf(pw, v0.x, acc[j][0]);
                acc[j][1] = fmaf(pw, v0.y, acc[j][1]);
                acc[j][2] = fmaf(pw, v1.x, acc[j][2]);
                acc[j][3] = fmaf(pw, v1.y, acc[j][3]);
            }
        }
        // the path's values past p0 (zero where the row has none, as attn_k stages them); past the pass's keys (hi) a
        // weight and value of zero each: fmaf(0, 0, a) is a + 0 (-0 to +0, else a), however many times
        const int kend = pass && hi - k0 < TILE ? (int) (hi - k0) : TILE;
        for (int kk = kpass; kk < kend; ++kk) {
            const int64_t kp = k0 + kk;
            const bool in = kp >= lo && kp < hi;
#pragma unroll
            for (int j = 0; j < QWM; ++j) {
                if (!live[j]) continue;
                const int a = __shfl_sync(0xffffffffu, anc[j], in ? (int) (kp - p0) : 0);
                const int64_t ks = in && a >= 0 ? p0 + a : -1;
                float2 v0 = make_float2(0.f, 0.f), v1 = make_float2(0.f, 0.f);
                if (ks >= 0) {
                    const __half2* vr = ks - k0 < TILE ? (const __half2*) &sm.v[ks - k0][lane * 4] : (const __half2*) (vc + ((int64_t) kvh * cap + ks % cap) * D + lane * 4);
                    v0 = __half22float2(vr[0]);
                    v1 = __half22float2(vr[1]);
                }
                const float pw = sm.p[warp][j][kk];
                acc[j][0] = fmaf(pw, v0.x, acc[j][0]);
                acc[j][1] = fmaf(pw, v0.y, acc[j][1]);
                acc[j][2] = fmaf(pw, v1.x, acc[j][2]);
                acc[j][3] = fmaf(pw, v1.y, acc[j][3]);
            }
        }
        if (kend < TILE) {
#pragma unroll
            for (int j = 0; j < QWM; ++j) {
                if (!live[j]) continue;
                acc[j][0] += 0.f;
                acc[j][1] += 0.f;
                acc[j][2] += 0.f;
                acc[j][3] += 0.f;
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int j = 0; j < QWM; ++j) {
        if (j >= jn) break;
        const int qi = warp + MQ_W * j;
        const int t = r0 + qi / R, h = kvh * R + qi % R;
        const int64_t at = ((int64_t) blockIdx.z * T + t) * Hq + h;
        if (lane == 0) {
            pm[at] = m[j];
            pl[at] = l[j];
        }
        *(float4*) (pa + at * D + lane * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    }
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


// ---- the DFlash2 drafter's block attention (not causal): every block row sees the ring's keys [lo, hi) (layout
// [cap][Hkv][128] half, position j at slot j % cap) and all the block's own keys (kb / vb [T][Hkv][128] float, read as
// half). A block: one key head, one split of DSPLIT context keys (or the block's own rows: the last split), QMAX of the
// head's T x R queries; tiles of 64 keys, a lane a key for the scores, a lane four features for the sums (attn_k's
// arithmetic). Partials (max, sum, acc) per split, merged by attn_merge_k. The drafts only: the text never depends on
// them, so neither splits nor rounding need to match anything.
constexpr int DSPLIT = 256;
__global__ void __launch_bounds__(WARPS * 32) df_attn_k(const float* q, const __half* kc, const __half* vc, int64_t cap, int64_t lo, int64_t hi,
                                                         const float* kb, const float* vb, int T, int Hq, int Hkv, float scale, float* pm, float* pl,
                                                         float* pa, int sctx) {
    extern __shared__ __align__(16) unsigned char raw[];
    AttnSmem& sm = *(AttnSmem*) raw;
    const int R = Hq / Hkv;
    const int kvh = blockIdx.x, s = blockIdx.y;
    const int q0 = blockIdx.z * QMAX;
    const int nq = min(QMAX, T * R - q0);
    if (nq <= 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool own = s >= sctx;
    const int64_t k_lo = own ? 0 : lo + (int64_t) s * DSPLIT;
    const int64_t k_hi = own ? T : (k_lo + DSPLIT < hi ? k_lo + DSPLIT : hi);
    for (int i = threadIdx.x; i < nq * D; i += blockDim.x) {
        const int qi = i / D, d = i % D;
        const int g = q0 + qi;
        const int t = g / R, h = kvh * R + g % R;
        sm.q[qi][d] = q[((int64_t) t * Hq + h) * D + d];
    }
    float m[QW], l[QW], acc[QW][4];
#pragma unroll
    for (int j = 0; j < QW; ++j) {
        m[j] = -INFINITY;
        l[j] = 0.f;
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    }
    for (int64_t k0 = k_lo; k0 < k_hi; k0 += TILE) {
        __syncthreads();
        for (int i = threadIdx.x; i < TILE * (D / 8); i += blockDim.x) {
            const int kk = i / (D / 8), c = (i % (D / 8)) * 8;
            const int64_t kp = k0 + kk;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp < k_hi) {
                if (own) {
                    const float* kr = kb + (kp * Hkv + kvh) * D + c;
                    const float* vr = vb + (kp * Hkv + kvh) * D + c;
                    __half2 hk[4], hv[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        hk[u] = __floats2half2_rn(kr[2 * u], kr[2 * u + 1]);
                        hv[u] = __floats2half2_rn(vr[2 * u], vr[2 * u + 1]);
                    }
                    kv = *(uint4*) hk;
                    vv = *(uint4*) hv;
                } else {
                    const int64_t row = ((kp % cap) * Hkv + kvh) * D + c;
                    kv = *(const uint4*) (kc + row);
                    vv = *(const uint4*) (vc + row);
                }
            }
            *(uint4*) &sm.k[kk][c] = kv;
            *(uint4*) &sm.v[kk][c] = vv;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < QW; ++j) {
            const int qi = warp + j * WARPS;
            if (qi >= nq) break;
            float sc[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int kk = lane + 32 * u;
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
                sc[u] = k0 + kk < k_hi ? dot * scale : -INFINITY;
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
        const int g = q0 + qi;
        const int t = g / R, h = kvh * R + g % R;
        const int64_t at = ((int64_t) s * T + t) * Hq + h;
        if (lane == 0) {
            pm[at] = m[j];
            pl[at] = l[j];
        }
        *(float4*) (pa + at * D + lane * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    }
}


// ---- each row's K likeliest for the tree's sampled walk (the host sampler's 256: higher first in the float total
// order, then the lower index) and the row's entropy at a temperature: nemochonk's topk_big (a radix select of the
// K-th largest key, 11 + 11 + 10 bits, over many blocks a row; then the places in order, the equals the K still has
// room for lowest first) on f32::total_cmp's keys (-0 below +0), the values written beside the places
constexpr int TB = 256;
struct TopState { uint32_t prefix, mask, left, pad; };
__device__ __forceinline__ uint32_t tot_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

__global__ void top_init_k(uint32_t* hist, TopState* st, uint32_t K) {
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) hist[blockIdx.x * 2048 + b] = 0;
    if (threadIdx.x == 0) st[blockIdx.x] = TopState{0, 0, K, 0};
}

__global__ void __launch_bounds__(TB) top_hist_k(const float* x, int64_t n, int64_t seg, uint32_t* hist, const TopState* st, int shift, int bits) {
    __shared__ uint32_t h[2048];
    const int64_t t = blockIdx.y;
    const float* row = x + t * n;
    const int nb = 1 << bits;
    for (int b = threadIdx.x; b < nb; b += TB) h[b] = 0;
    __syncthreads();
    const uint32_t prefix = st[t].prefix, mask = st[t].mask;
    const int64_t j0 = blockIdx.x * seg, j1 = min(j0 + seg, n);
    for (int64_t j = j0 + threadIdx.x; j < j1; j += TB) {
        const uint32_t k = tot_key(row[j]);
        if ((k & mask) == prefix) atomicAdd(&h[(k >> shift) & (nb - 1)], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < nb; b += TB)
        if (h[b]) atomicAdd(&hist[t * 2048 + b], h[b]);
}

// a block a row: the digit the K-th largest has; the row's histogram zeroed for the next pass
__global__ void __launch_bounds__(TB) top_select_k(uint32_t* hist, TopState* st, int shift, int bits) {
    __shared__ uint32_t h[2048];
    const int64_t t = blockIdx.x;
    const int nb = 1 << bits;
    for (int b = threadIdx.x; b < nb; b += TB) {
        h[b] = hist[t * 2048 + b];
        hist[t * 2048 + b] = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t above = 0;
        int d = nb - 1;
        for (; d > 0; --d) {
            if (above + h[d] >= st[t].left) break;
            above += h[d];
        }
        st[t].prefix |= (uint32_t) d << shift;
        st[t].mask |= (uint32_t) (nb - 1) << shift;
        st[t].left -= above;
    }
}

// each block's count of keys above the K-th and equal to it
__global__ void __launch_bounds__(TB) top_count_k(const float* x, int64_t n, int64_t seg, const TopState* st, uint32_t* cnt) {
    __shared__ uint32_t sg[TB / 32], se[TB / 32];
    const int64_t t = blockIdx.y;
    const float* row = x + t * n;
    const uint32_t kth = st[t].prefix;
    const int64_t j0 = blockIdx.x * seg, j1 = min(j0 + seg, n);
    uint32_t gt = 0, eq = 0;
    for (int64_t j = j0 + threadIdx.x; j < j1; j += TB) {
        const uint32_t k = tot_key(row[j]);
        gt += k > kth;
        eq += k == kth;
    }
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if ((threadIdx.x & 31) == 0) {
        sg[threadIdx.x >> 5] = gt;
        se[threadIdx.x >> 5] = eq;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t a = 0, b = 0;
        for (int w = 0; w < TB / 32; ++w) {
            a += sg[w];
            b += se[w];
        }
        cnt[(t * gridDim.x + blockIdx.x) * 2] = a;
        cnt[(t * gridDim.x + blockIdx.x) * 2 + 1] = b;
    }
}

// each block's places in order after the blocks before it, with their values
__global__ void __launch_bounds__(TB) top_write_k(const float* x, int64_t n, int64_t seg, const TopState* st, const uint32_t* cnt, int32_t* idx, float* val,
                                                  int64_t K) {
    __shared__ uint32_t wq[TB / 32], we[TB / 32];
    __shared__ uint32_t base_out, base_eq;
    const int64_t t = blockIdx.y;
    const float* row = x + t * n;
    const uint32_t kth = st[t].prefix, ties = st[t].left;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (threadIdx.x == 0) {
        uint32_t gb = 0, eb = 0;
        for (unsigned b = 0; b < blockIdx.x; ++b) {
            gb += cnt[(t * gridDim.x + b) * 2];
            eb += cnt[(t * gridDim.x + b) * 2 + 1];
        }
        base_out = gb + min(eb, ties);
        base_eq = eb;
    }
    __syncthreads();
    uint32_t out = base_out, eqs = base_eq;
    int32_t* o = idx + t * K;
    float* ov = val + t * K;
    const int64_t j0 = blockIdx.x * seg, j1 = min(j0 + seg, n);
    for (int64_t c = j0; c < j1; c += TB) {
        const int64_t j = c + threadIdx.x;
        uint32_t k = 0;
        float v = 0.f;
        bool isg = false, ise = false;
        if (j < j1) {
            v = row[j];
            k = tot_key(v);
            isg = k > kth;
            ise = k == kth;
        }
        const unsigned be = __ballot_sync(0xffffffffu, ise);
        if (lane == 0) we[wp] = __popc(be);
        __syncthreads();
        uint32_t ebefore = eqs;
        for (int w = 0; w < wp; ++w) ebefore += we[w];
        ebefore += __popc(be & ((1u << lane) - 1));
        const bool take = isg || (ise && ebefore < ties);
        const unsigned bq = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wq[wp] = __popc(bq);
        __syncthreads();
        uint32_t at = out;
        for (int w = 0; w < wp; ++w) at += wq[w];
        at += __popc(bq & ((1u << lane) - 1));
        if (take && at < (uint32_t) K) {
            o[at] = (int32_t) j;
            ov[at] = v;
        }
        uint32_t tq = 0, te = 0;
        for (int w = 0; w < TB / 32; ++w) {
            tq += wq[w];
            te += we[w];
        }
        out += tq;
        eqs += te;
        __syncthreads();
    }
}

// a row's entropy of softmax(x / heat), a block a row in one read: each thread's running (max, sum, sum of the
// shifted logit), joined
struct Ent {
    float m, s, sy;
};
__device__ __forceinline__ void ent_add(Ent& e, float y) {
    if (!(y > -INFINITY)) return;
    if (e.m == -INFINITY) {
        e = Ent{y, 1.f, 0.f};
    } else if (y <= e.m) {
        const float w = __expf(y - e.m);
        e.s += w;
        e.sy += w * (y - e.m);
    } else {
        const float d = e.m - y, w = __expf(d);
        e.sy = w * (e.sy + d * e.s);
        e.s = w * e.s + 1.f;
        e.m = y;
    }
}
__device__ __forceinline__ Ent ent_join(Ent a, Ent b) {
    if (a.m == -INFINITY) return b;
    if (b.m == -INFINITY) return a;
    const float m = fmaxf(a.m, b.m), da = a.m - m, db = b.m - m, wa = __expf(da), wb = __expf(db);
    return Ent{m, wa * a.s + wb * b.s, wa * (a.sy + da * a.s) + wb * (b.sy + db * b.s)};
}
__global__ void __launch_bounds__(1024) ent_k(const float* x, int64_t n, float inv_heat, float* ent) {
    __shared__ Ent red[32];
    const float* row = x + (int64_t) blockIdx.x * n;
    Ent e{-INFINITY, 0.f, 0.f};
    for (int64_t j = threadIdx.x; j < n; j += blockDim.x) ent_add(e, row[j] * inv_heat);
    for (int o = 16; o > 0; o >>= 1) {
        const Ent b{__shfl_xor_sync(0xffffffffu, e.m, o), __shfl_xor_sync(0xffffffffu, e.s, o), __shfl_xor_sync(0xffffffffu, e.sy, o)};
        e = ent_join(e, b);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = e;
    __syncthreads();
    if (threadIdx.x == 0) {
        Ent a = red[0];
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w) a = ent_join(a, red[w]);
        ent[blockIdx.x] = a.s > 0.f ? logf(a.s) - a.sy / a.s : 0.f;
    }
}


// ---- prompt passes (more than 32 rows, no mask, 16 query heads a key head): the tensor cores (mma m16n8k16, f16
// operands, f32 sums), after Sneo's museLook (src/muse.h; MIT, Copyright (c) 2026 Oscar Santana): a warp a row, the 16
// query heads of the block's key head the products' 16 rows; a block 8 rows, a tile of 64 keys and values in shared
// memory (the next tile's loaded into registers during this one's products); scores in base 2, softmax online. Not
// the bits of attn_k (queries and weights in f16): the prompt only, so decode and verify stay row-invariant.
constexpr int TCW = 8, TCT = 64, TCP = D + 8;
__device__ __forceinline__ uint32_t tc_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65504.f), 65504.f), fminf(fmaxf(b, -65504.f), 65504.f));
    return *(const uint32_t*) &h;
}
__device__ __forceinline__ void tc_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tc_ldsm(uint32_t* b, const __half* p) {
    const uint32_t at = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
}
__device__ __forceinline__ void tc_ldsm_t(uint32_t* b, const __half* p) {
    const uint32_t at = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
}

__global__ void __launch_bounds__(TCW * 32) attn_tc_k(const float* q, int64_t qs, const __half* kc, const __half* vc, int T, int Hq, int64_t cap,
                                                     int64_t p0, int64_t window, float* out) {
    __shared__ __align__(16) __half ks[TCT][TCP];
    __shared__ __align__(16) __half vs[TCT][TCP];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int kvh = blockIdx.y;
    const int r0 = blockIdx.x * TCW;
    const int t = min(r0 + warp, T - 1);   // a warp past the pass's rows: the last row again, not written
    const int64_t rp = p0 + t;
    const int64_t rlo = window > 0 && rp - window + 1 > 0 ? rp - window + 1 : 0;
    const int64_t blo = window > 0 && p0 + r0 - window + 1 > 0 ? p0 + r0 - window + 1 : 0;
    const int64_t bhi = p0 + min(r0 + TCW, T);
    uint32_t qa[8][4];
    {
        const float* qr = q + (int64_t) t * qs + (int64_t) (kvh * 16 + g) * D + tig * 2;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float2 a = *(const float2*) (qr + c * 16), b = *(const float2*) (qr + 8 * D + c * 16);
            const float2 e = *(const float2*) (qr + c * 16 + 8), f = *(const float2*) (qr + 8 * D + c * 16 + 8);
            qa[c][0] = tc_h2(a.x, a.y);
            qa[c][1] = tc_h2(b.x, b.y);
            qa[c][2] = tc_h2(e.x, e.y);
            qa[c][3] = tc_h2(f.x, f.y);
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float mx[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
    const float sl2 = rsqrtf((float) D) * 1.4426950408889634f;
    const int64_t first = (blo / TCT) * TCT;
    // a thread's four 16-byte pieces of a tile's keys and of its values
    uint4 kn[4], vn[4];
    auto fetch = [&](int64_t k0) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = threadIdx.x + u * TCW * 32;
            const int kk = i >> 4, c = (i & 15) * 8;
            const int64_t kp = k0 + kk;
            kn[u] = make_uint4(0, 0, 0, 0);
            vn[u] = make_uint4(0, 0, 0, 0);
            if (kp >= blo && kp < bhi) {
                const int64_t at = ((int64_t) kvh * cap + kp % cap) * D + c;
                kn[u] = *(const uint4*) (kc + at);
                vn[u] = *(const uint4*) (vc + at);
            }
        }
    };
    if (first < bhi) fetch(first);
    for (int64_t k0 = first; k0 < bhi; k0 += TCT) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = threadIdx.x + u * TCW * 32;
            *(uint4*) &ks[i >> 4][(i & 15) * 8] = kn[u];
            *(uint4*) &vs[i >> 4][(i & 15) * 8] = vn[u];
        }
        __syncthreads();
        if (k0 + TCT < bhi) fetch(k0 + TCT);
        if (k0 > rp || k0 + TCT <= rlo) continue;   // none of this tile's keys are the row's
        float sc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
        for (int up = 0; up < 4; ++up) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t b[4];
                tc_ldsm(b, &ks[16 * up + (lane >> 4) * 8 + (lane & 7)][c * 16 + (lane & 8)]);
                tc_mma(sc[2 * up], qa[c], b[0], b[1]);
                tc_mma(sc[2 * up + 1], qa[c], b[2], b[3]);
            }
        }
        uint32_t pa[4][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float best = mx[h];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int64_t kp = k0 + (i >> 1) * 8 + tig * 2 + (i & 1);
                float& v = sc[i >> 1][2 * h + (i & 1)];
                v = kp >= rlo && kp <= rp ? v * sl2 : -1e30f;
                best = fmaxf(best, v);
            }
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 1));
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 2));
            const float fade = exp2f(mx[h] - best);
            mx[h] = best;
            sum[h] *= fade;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][2 * h] *= fade;
                o[i][2 * h + 1] *= fade;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float a = exp2f(sc[i][2 * h] - best), b = exp2f(sc[i][2 * h + 1] - best);
                sum[h] += a + b;
                pa[i >> 1][(i & 1) * 2 + h] = tc_h2(a, b);
            }
        }
#pragma unroll
        for (int part = 0; part < 8; ++part) {
#pragma unroll
            for (int up = 0; up < 4; ++up) {
                uint32_t b[4];
                tc_ldsm_t(b, &vs[16 * up + (lane & 15)][part * 16 + (lane >> 4) * 8]);
                tc_mma(o[2 * part], pa[up], b[0], b[1]);
                tc_mma(o[2 * part + 1], pa[up], b[2], b[3]);
            }
        }
    }
    if (r0 + warp >= T) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float all = sum[h] + __shfl_xor_sync(0xffffffffu, sum[h], 1);
        all += __shfl_xor_sync(0xffffffffu, all, 2);
        const float inv = 1.f / all;
        float* orow = out + ((int64_t) t * Hq + kvh * 16 + g + 8 * h) * D + tig * 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) *(float2*) (orow + i * 8) = make_float2(o[i][2 * h] * inv, o[i][2 * h + 1] * inv);
    }
}

// ---- the default (NS_MG_ATTN_TCV=0 turns it off): decode and verify passes on the tensor cores (attn_tcv_k), f16 queries and weights
// as the prompt's attn_tc_k, so not attn_k's bits; but a row's own bits whatever rows share its pass, so drafted text
// stays the same as undrafted: a warp a row (its key head's 16 query heads the products' rows), keys split at absolute
// multiples of SPLIT and tiled at absolute multiples of TCT, each product element a function of its query and key
// alone, the online softmax and the merge per row and head. Under a mask the pass's own keys sit in a slab beside the
// tile, and each lane points the matrix loads at its row's path keys (ldmatrix takes a row address a lane).
constexpr int TVS = 32;   // the slab's rows: a pass's keys
// KT = 32 on sm_90+/sm_120 (halves sc/pa_ register footprint so sm_120 stops spilling: +32..48% decode on RTX 5070);
// KT = 64 on sm_86 (keeps 100% bit-exact TCV=1 outputs on A5000/3060 where KT=64 already runs without spills).
template <int KT>
struct TcvSmem {
    __half k[KT][TCP];
    __half v[KT][TCP];
    __half sk[TVS][TCP];
    __half sv[TVS][TCP];
    __half zero[TCP];
};

template <int W, int KT>
__global__ void __launch_bounds__(W * 32) attn_tcv_k(const float* q, int64_t qs, const __half* kc, const __half* vc, int T, int Hq, int64_t cap,
                                                    int64_t p0, int64_t window, const int32_t* rpos, const uint32_t* mask, float* pm, float* pl,
                                                    float* pa, int64_t s0) {
    constexpr int UP = KT / 16;
    extern __shared__ __align__(16) unsigned char raw[];
    TcvSmem<KT>& sm = *(TcvSmem<KT>*) raw;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int kvh = blockIdx.y;
    const int r0 = blockIdx.x * W;
    const int nr = min(W, T - r0);
    const int t = r0 + min(warp, nr - 1);
    const bool mine = warp < nr;
    const int64_t rp = row_pos(rpos, p0, t);
    const uint32_t mt = mask ? mask[t] : 0u;
    const int npath = __popc(mt);
    const int64_t rlo = window > 0 && rp - window + 1 > 0 ? rp - window + 1 : 0;
    // the block's keys: the lowest its rows see to the highest, within the split
    int64_t blo = INT64_MAX, bhi = 0;
    for (int i = 0; i < nr; ++i) {
        const int64_t p = row_pos(rpos, p0, r0 + i);
        const int64_t l = window > 0 && p - window + 1 > 0 ? p - window + 1 : 0;
        blo = l < blo ? l : blo;
        bhi = p + 1 > bhi ? p + 1 : bhi;
    }
    const int64_t a = (s0 + blockIdx.z) * SPLIT, b = a + SPLIT;
    blo = blo > a ? blo : a;
    bhi = bhi < b ? bhi : b;
    // the pass's keys into the slab (under a mask, when the split reaches them)
    for (int i = threadIdx.x; i < TCP / 8; i += blockDim.x) *(uint4*) &sm.zero[i * 8] = make_uint4(0, 0, 0, 0);
    if (mask && bhi > p0) {
        for (int i = threadIdx.x; i < T * (D / 8); i += blockDim.x) {
            const int n = i / (D / 8), c = (i % (D / 8)) * 8;
            const int64_t at = ((int64_t) kvh * cap + (p0 + n) % cap) * D + c;
            *(uint4*) &sm.sk[n][c] = *(const uint4*) (kc + at);
            *(uint4*) &sm.sv[n][c] = *(const uint4*) (vc + at);
        }
    }
    uint32_t qa[8][4];
    {
        const float* qr = q + (int64_t) t * qs + (int64_t) (kvh * 16 + g) * D + tig * 2;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float2 x0 = *(const float2*) (qr + c * 16), x1 = *(const float2*) (qr + 8 * D + c * 16);
            const float2 x2 = *(const float2*) (qr + c * 16 + 8), x3 = *(const float2*) (qr + 8 * D + c * 16 + 8);
            qa[c][0] = tc_h2(x0.x, x0.y);
            qa[c][1] = tc_h2(x1.x, x1.y);
            qa[c][2] = tc_h2(x2.x, x2.y);
            qa[c][3] = tc_h2(x3.x, x3.y);
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float mx[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
    const float sl2 = rsqrtf((float) D) * 1.4426950408889634f;
    const int64_t first = blo < bhi ? (blo / KT) * KT : bhi;
    for (int64_t k0 = first; k0 < bhi; k0 += KT) {
        __syncthreads();
        for (int i = threadIdx.x; i < KT * (D / 8); i += blockDim.x) {
            const int kk = i >> 4, c = (i & 15) * 8;
            const int64_t kp = k0 + kk;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp >= blo && kp < bhi && !(mask && kp >= p0)) {
                const int64_t at = ((int64_t) kvh * cap + kp % cap) * D + c;
                kv = *(const uint4*) (kc + at);
                vv = *(const uint4*) (vc + at);
            }
            *(uint4*) &sm.k[kk][c] = kv;
            *(uint4*) &sm.v[kk][c] = vv;
        }
        __syncthreads();
        if (!mine || k0 > rp || k0 + KT <= rlo) continue;   // none of this tile's keys are the row's
        // where a key's row is: the tile's, or under a mask past p0 its path key's in the slab (none: zeros)
        auto krow = [&](int ki, bool val) -> const __half* {
            const int64_t kp = k0 + ki;
            if (!(mask && kp >= p0)) return val ? sm.v[ki] : sm.k[ki];
            const int64_t s = kp <= rp ? path_slot(mt, kp, p0) : -1;
            return s < 0 ? sm.zero : (val ? sm.sv[s - p0] : sm.sk[s - p0]);
        };
        float sc[2 * UP][4];
#pragma unroll
        for (int i = 0; i < 2 * UP; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
        for (int up = 0; up < UP; ++up) {
            const __half* kr = krow(16 * up + (lane >> 4) * 8 + (lane & 7), false);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t bb[4];
                tc_ldsm(bb, kr + c * 16 + (lane & 8));
                tc_mma(sc[2 * up], qa[c], bb[0], bb[1]);
                tc_mma(sc[2 * up + 1], qa[c], bb[2], bb[3]);
            }
        }
        uint32_t pa_[UP][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float best = mx[h];
#pragma unroll
            for (int i = 0; i < 4 * UP; ++i) {
                const int64_t kp = k0 + (i >> 1) * 8 + tig * 2 + (i & 1);
                float& v = sc[i >> 1][2 * h + (i & 1)];
                v = kp >= rlo && kp <= rp && (!mask || kp < p0 || kp - p0 < npath) ? v * sl2 : -1e30f;
                best = fmaxf(best, v);
            }
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 1));
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 2));
            const float fade = exp2f(mx[h] - best);
            mx[h] = best;
            sum[h] *= fade;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][2 * h] *= fade;
                o[i][2 * h + 1] *= fade;
            }
#pragma unroll
            for (int i = 0; i < 2 * UP; ++i) {
                const float x = exp2f(sc[i][2 * h] - best), y = exp2f(sc[i][2 * h + 1] - best);
                sum[h] += x + y;
                pa_[i >> 1][(i & 1) * 2 + h] = tc_h2(x, y);
            }
        }
#pragma unroll
        for (int up = 0; up < UP; ++up) {
            const __half* vr = krow(16 * up + (lane & 15), true);
#pragma unroll
            for (int part = 0; part < 8; ++part) {
                uint32_t bb[4];
                tc_ldsm_t(bb, vr + part * 16 + (lane >> 4) * 8);
                tc_mma(o[2 * part], pa_[up], bb[0], bb[1]);
                tc_mma(o[2 * part + 1], pa_[up], bb[2], bb[3]);
            }
        }
    }
    if (!mine) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float all = sum[h] + __shfl_xor_sync(0xffffffffu, sum[h], 1);
        all += __shfl_xor_sync(0xffffffffu, all, 2);
        const int hd = kvh * 16 + g + 8 * h;
        const int64_t at = ((int64_t) blockIdx.z * T + t) * Hq + hd;
        if (tig == 0) {
            pm[at] = mx[h];
            pl[at] = all;
        }
        float* orow = pa + at * D + tig * 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) *(float2*) (orow + i * 8) = make_float2(o[i][2 * h], o[i][2 * h + 1]);
    }
}

// the splits of attn_tcv_k merged in order (its maxima in base 2)
__global__ void attn_merge2_k(const float* pm, const float* pl, const float* pa, float* out, int T, int Hq, int S) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float m = -1e30f;
    for (int s = 0; s < S; ++s) m = fmaxf(m, pm[((int64_t) s * T + t) * Hq + h]);
    float l = 0.f, a = 0.f;
    for (int s = 0; s < S; ++s) {
        const int64_t at = ((int64_t) s * T + t) * Hq + h;
        const float w = exp2f(pm[at] - m);
        l += w * pl[at];
        a += w * pa[at * D + d];
    }
    out[((int64_t) t * Hq + h) * D + d] = l > 0.f ? a / l : 0.f;
}


// ---- post_rms_k with the next product's input quantized in the same launch (NS_MG_PQ, the default): the same sums in
// the same order (x, the post weights and the next norm's weights loaded with y, before the first sum), h also staged
// in shared memory and quantized as xq_fused_k quantizes (the tile products' layout 2: xq_k<128>'s bytes), a warp a
// chunk of 256. Blocks past the pass's rows zero their rows of the layout (rows T..tp, as the quantize writes them)
__global__ void __launch_bounds__(PR_T) post_rms_q_k(float* x, const float* y, const float* wp, const float* wn, float* h, int C, float ep, float en,
                                                    uint8_t* __restrict__ xq, int T, int tp) {
    __shared__ float red[32];
    extern __shared__ float xs[];
    const int row = blockIdx.x, t = threadIdx.x;
    const int nch = C / XQ_CH;
    float* Dq = (float*) (xq + (int64_t) nch * tp * XQ_CH);
    int16_t* Sq = (int16_t*) (Dq + (int64_t) nch * (XQ_CH / XQ_G) * tp);
    if (row >= T) {
        for (int i = t; i < nch * (XQ_CH / 16); i += PR_T)
            *(uint4*) (xq + ((int64_t) (i / (XQ_CH / 16)) * tp + row) * XQ_CH + (i % (XQ_CH / 16)) * 16) = make_uint4(0, 0, 0, 0);
        for (int i = t; i < nch * (XQ_CH / XQ_G); i += PR_T) Dq[(int64_t) i * tp + row] = 0.f;
        for (int i = t; i < nch * 16; i += PR_T) Sq[((int64_t) (i / 16) * tp + row) * 16 + i % 16] = 0;
        return;
    }
    const size_t at = (size_t) row * C;
    float yv[PR_N], xv[PR_N], pv[PR_N], nv[PR_N];
#pragma unroll
    for (int k = 0; k < PR_N; ++k) {
        const int c = t + k * PR_T;
        yv[k] = c < C ? y[at + c] : 0.f;
        xv[k] = c < C ? x[at + c] : 0.f;
        pv[k] = c < C ? wp[c] : 0.f;
        nv[k] = c < C ? wn[c] : 0.f;
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PR_N; ++k)
        if (t + k * PR_T < C) s += yv[k] * yv[k];
    const float m = rsqrtf(block_sum(s, red) / (float) C + ep);
#pragma unroll
    for (int k = 0; k < PR_N; ++k) {
        const int c = t + k * PR_T;
        if (c < C) {
            float v = xv[k];
            v += yv[k] * m * pv[k];
            x[at + c] = v;
            xs[c] = v;
        }
    }
    __syncthreads();
    float ss = 0.f;
    if (t < 256) {
#pragma unroll
        for (int k = 0; k < 2 * PR_N; ++k) {
            const int c = t + k * 256;
            if (c < C) ss += xs[c] * xs[c];
        }
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) C + en);
#pragma unroll
    for (int k = 0; k < PR_N; ++k) {
        const int c = t + k * PR_T;
        if (c < C) {
            const float hv = xs[c] * inv * nv[k];
            h[at + c] = hv;
            yv[k] = hv;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < PR_N; ++k) {
        const int c = t + k * PR_T;
        if (c < C) xs[c] = yv[k];
    }
    __syncthreads();
    const int warp = t >> 5, lane = t & 31;
    for (int c = warp; c < nch; c += PR_T / 32) {
        float v[8];
        *(float4*) v = *(const float4*) &xs[c * XQ_CH + lane * 8];
        *(float4*) (v + 4) = *(const float4*) &xs[c * XQ_CH + lane * 8 + 4];
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
#pragma unroll
        for (int o = 1; o < XQ_G / 8; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float d = am / 127.f;
        uint32_t w0 = 0, w1 = 0;
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qv = am == 0.f ? 0 : (int) roundf(v[i] / d);
            sum += qv;
            if (i < 4) w0 |= (uint32_t) (qv & 255) << (8 * i);
            else w1 |= (uint32_t) (qv & 255) << (8 * (i - 4));
        }
        *(uint2*) (xq + ((int64_t) c * tp + row) * XQ_CH + lane * 8) = make_uint2(w0, w1);
        if (lane % (XQ_G / 8) == 0) Dq[((int64_t) c * (XQ_CH / XQ_G) + lane / (XQ_G / 8)) * tp + row] = d;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if ((lane & 1) == 0) Sq[((int64_t) c * tp + row) * 16 + lane / 2] = (int16_t) sum;
    }
}


// ---- the drafter's block attention on the tensor cores (NS_MG_DF_TC, the default): df_attn_k's splits (DSPLIT context
// keys a split, the block's own rows last) and partials, attn_tc_k's arithmetic (mma m16n8k16, f16 queries and
// weights, f32 sums, the softmax in base 2), merged by attn_merge2_k. A warp 16 of a key head's queries (its rows g and
// g + 8: queries q0 + g and q0 + g + 8, numbered as df_attn_k numbers them, row t = q / R, head kvh R + q % R), a block
// DFW warps; a tile of TCT keys and values staged in shared memory. The drafts only, like df_attn_k.
constexpr int DFW = 4;
__global__ void __launch_bounds__(DFW * 32) df_attn_tc_k(const float* q, const __half* kc, const __half* vc, int64_t cap, int64_t lo, int64_t hi,
                                                          const float* kb, const float* vb, int T, int Hq, int Hkv, float sl2, float* pm, float* pl,
                                                          float* pa, int sctx) {
    __shared__ __align__(16) __half ks[TCT][TCP];
    __shared__ __align__(16) __half vs[TCT][TCP];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int R = Hq / Hkv, kvh = blockIdx.x, s = blockIdx.y;
    const int NQ = T * R;
    const int qb = ((int) blockIdx.z * DFW + warp) * 16;
    const bool own = s >= sctx;
    const int64_t k_lo = own ? 0 : lo + (int64_t) s * DSPLIT;
    const int64_t k_hi = own ? T : (k_lo + DSPLIT < hi ? k_lo + DSPLIT : hi);
    int qt[2], qh[2];
    bool qok[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int qi = qb + g + 8 * h;
        qok[h] = qi < NQ;
        const int qc = qi < NQ ? qi : NQ - 1;
        qt[h] = qc / R;
        qh[h] = kvh * R + qc % R;
    }
    uint32_t qa[8][4];
    {
        const float* r0 = q + ((int64_t) qt[0] * Hq + qh[0]) * D + tig * 2;
        const float* r1 = q + ((int64_t) qt[1] * Hq + qh[1]) * D + tig * 2;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float2 a = *(const float2*) (r0 + c * 16), b = *(const float2*) (r1 + c * 16);
            const float2 e = *(const float2*) (r0 + c * 16 + 8), f = *(const float2*) (r1 + c * 16 + 8);
            qa[c][0] = tc_h2(a.x, a.y);
            qa[c][1] = tc_h2(b.x, b.y);
            qa[c][2] = tc_h2(e.x, e.y);
            qa[c][3] = tc_h2(f.x, f.y);
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float mx[2] = {-1e30f, -1e30f}, sum[2] = {0.f, 0.f};
    for (int64_t k0 = k_lo; k0 < k_hi; k0 += TCT) {
        __syncthreads();
        for (int i = threadIdx.x; i < TCT * (D / 8); i += DFW * 32) {
            const int kk = i >> 4, c = (i & 15) * 8;
            const int64_t kp = k0 + kk;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp < k_hi) {
                if (own) {
                    const float* kr = kb + (kp * Hkv + kvh) * D + c;
                    const float* vr = vb + (kp * Hkv + kvh) * D + c;
                    const float4 k0f = *(const float4*) kr, k1f = *(const float4*) (kr + 4);
                    const float4 v0f = *(const float4*) vr, v1f = *(const float4*) (vr + 4);
                    kv = make_uint4(tc_h2(k0f.x, k0f.y), tc_h2(k0f.z, k0f.w), tc_h2(k1f.x, k1f.y), tc_h2(k1f.z, k1f.w));
                    vv = make_uint4(tc_h2(v0f.x, v0f.y), tc_h2(v0f.z, v0f.w), tc_h2(v1f.x, v1f.y), tc_h2(v1f.z, v1f.w));
                } else {
                    const int64_t row = ((kp % cap) * Hkv + kvh) * D + c;
                    kv = *(const uint4*) (kc + row);
                    vv = *(const uint4*) (vc + row);
                }
            }
            *(uint4*) &ks[kk][c] = kv;
            *(uint4*) &vs[kk][c] = vv;
        }
        __syncthreads();
        if (qb >= NQ) continue;
        float sc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
        for (int up = 0; up < 4; ++up) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint32_t b[4];
                tc_ldsm(b, &ks[16 * up + (lane >> 4) * 8 + (lane & 7)][c * 16 + (lane & 8)]);
                tc_mma(sc[2 * up], qa[c], b[0], b[1]);
                tc_mma(sc[2 * up + 1], qa[c], b[2], b[3]);
            }
        }
        uint32_t pw[4][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float best = mx[h];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int64_t kp = k0 + (i >> 1) * 8 + tig * 2 + (i & 1);
                float& v = sc[i >> 1][2 * h + (i & 1)];
                v = kp < k_hi ? v * sl2 : -1e30f;
                best = fmaxf(best, v);
            }
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 1));
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 2));
            const float fade = exp2f(mx[h] - best);
            mx[h] = best;
            sum[h] *= fade;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][2 * h] *= fade;
                o[i][2 * h + 1] *= fade;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float a = exp2f(sc[i][2 * h] - best), b = exp2f(sc[i][2 * h + 1] - best);
                sum[h] += a + b;
                pw[i >> 1][(i & 1) * 2 + h] = tc_h2(a, b);
            }
        }
#pragma unroll
        for (int part = 0; part < 8; ++part) {
#pragma unroll
            for (int up = 0; up < 4; ++up) {
                uint32_t b[4];
                tc_ldsm_t(b, &vs[16 * up + (lane & 15)][part * 16 + (lane >> 4) * 8]);
                tc_mma(o[2 * part], pw[up], b[0], b[1]);
                tc_mma(o[2 * part + 1], pw[up], b[2], b[3]);
            }
        }
    }
    if (qb >= NQ) return;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float all = sum[h] + __shfl_xor_sync(0xffffffffu, sum[h], 1);
        all += __shfl_xor_sync(0xffffffffu, all, 2);
        if (!qok[h]) continue;
        const int64_t at = ((int64_t) s * T + qt[h]) * Hq + qh[h];
        if (tig == 0) {
            pm[at] = mx[h];
            pl[at] = all;
        }
        float* orow = pa + at * D + tig * 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) *(float2*) (orow + i * 8) = make_float2(o[i][2 * h], o[i][2 * h + 1]);
    }
}


// ---- the drafter's top K (at most 32) of each row of its logits (NS_MG_DTOP, the default): ns_q35_dsp_topk's result
// (higher first, the lower index among equals) and the values beside it. Each chunk of DT_C values' maximum
// (dtop_max_k); then a block a row (dtop_sel_k): the K-th largest chunk maximum t, the chunks that reach it, their
// values >= t the candidates (each of the K best is one: K values reach t), the K best of those in order. Past DT_CAP
// candidates (many equal values) the K best are found over the chunks that reach t, each pass the best below the last.
constexpr int DT_C = 128, DT_TB = 256, DT_CAP = 1024, DT_MAXCH = 2048;
__device__ __forceinline__ bool dt_better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
// the block's best of (v[j], ix[j]), j < n, that the pair (lv, li) beats (every pair when li < 0); every thread gets it
__device__ void dt_best(const float* v, const int* ix, int n, float lv, int li, float* rv, int* ri, float& bv, int& bi) {
    float m = -INFINITY;
    int i = INT_MAX;
    bool any = false;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float vj = v[j];
        const int ij = ix[j];
        if (li >= 0 && !dt_better(lv, li, vj, ij)) continue;
        if (!any || dt_better(vj, ij, m, i)) {
            m = vj;
            i = ij;
            any = true;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (oi != INT_MAX && (i == INT_MAX || dt_better(om, oi, m, i))) {
            m = om;
            i = oi;
        }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) {
        rv[w] = m;
        ri[w] = i;
    }
    __syncthreads();
    bv = -INFINITY;
    bi = INT_MAX;
    for (int k = 0; k < (int) (blockDim.x >> 5); ++k)
        if (ri[k] != INT_MAX && (bi == INT_MAX || dt_better(rv[k], ri[k], bv, bi))) {
            bv = rv[k];
            bi = ri[k];
        }
}

__global__ void __launch_bounds__(DT_TB) dtop_max_k(const float* x, int64_t n, int nch, float* cm) {
    const int64_t row = blockIdx.y;
    const int w = (int) ((blockIdx.x * DT_TB + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (w >= nch) return;
    const int64_t a = (int64_t) w * DT_C;
    float m = -INFINITY;
#pragma unroll
    for (int u = 0; u < DT_C / 32; ++u) {
        const int64_t i = a + u * 32 + lane;
        if (i < n) m = fmaxf(m, x[row * n + i]);
    }
    m = warp_max(m);
    if (lane == 0) cm[row * nch + w] = m;
}

__global__ void __launch_bounds__(DT_TB) dtop_sel_k(const float* x, int64_t n, int nch, const float* cm, int K, int32_t* idx, float* val) {
    __shared__ float cv[DT_MAXCH];
    __shared__ int ci[DT_MAXCH];
    __shared__ int fl[DT_MAXCH];
    __shared__ float rv[DT_TB / 32];
    __shared__ int ri[DT_TB / 32];
    __shared__ int nfl, nc;
    const int64_t row = blockIdx.x;
    const float* xr = x + row * n;
    for (int j = threadIdx.x; j < nch; j += DT_TB) {
        cv[j] = cm[row * nch + j];
        ci[j] = j;
    }
    if (threadIdx.x == 0) nfl = nc = 0;
    __syncthreads();
    // the K-th largest chunk maximum (each pass the best the last one beats)
    float tv = 0.f;
    int ti = -1;
    for (int k = 0; k < K; ++k) {
        float bv;
        int bi;
        dt_best(cv, ci, nch, tv, ti, rv, ri, bv, bi);
        tv = bv;
        ti = bi;
    }
    const float tau = tv;
    for (int j = threadIdx.x; j < nch; j += DT_TB)
        if (cv[j] >= tau) fl[atomicAdd(&nfl, 1)] = j;
    __syncthreads();
    const int ne = nfl * DT_C;
    for (int e = threadIdx.x; e < ne; e += DT_TB) {
        const int64_t i = (int64_t) fl[e / DT_C] * DT_C + e % DT_C;
        if (i >= n) continue;
        const float v = xr[i];
        if (v >= tau) {
            const int at = atomicAdd(&nc, 1);
            if (at < DT_CAP) {
                cv[at] = v;
                ci[at] = (int) i;
            }
        }
    }
    __syncthreads();
    const int m = nc;
    float lv = 0.f;
    int li = -1;
    if (m <= DT_CAP) {
        for (int k = 0; k < K; ++k) {
            float bv;
            int bi;
            dt_best(cv, ci, m, lv, li, rv, ri, bv, bi);
            if (threadIdx.x == 0) {
                idx[row * K + k] = bi;
                val[row * K + k] = bv;
            }
            lv = bv;
            li = bi;
        }
        return;
    }
    // many equal values: each pass over the chunks that reach t, staged DT_CAP values at a time
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int bix = INT_MAX;
        for (int e0 = 0; e0 < ne; e0 += DT_CAP) {
            __syncthreads();
            const int cnt = min(DT_CAP, ne - e0);
            for (int e = threadIdx.x; e < cnt; e += DT_TB) {
                const int64_t i = (int64_t) fl[(e0 + e) / DT_C] * DT_C + (e0 + e) % DT_C;
                cv[e] = i < n ? xr[i] : -INFINITY;
                ci[e] = i < n ? (int) i : INT_MAX - 1;
            }
            __syncthreads();
            float bv;
            int bi;
            dt_best(cv, ci, cnt, lv, li, rv, ri, bv, bi);
            if (bi != INT_MAX && (bix == INT_MAX || dt_better(bv, bi, best, bix))) {
                best = bv;
                bix = bi;
            }
        }
        if (threadIdx.x == 0) {
            idx[row * K + k] = bix;
            val[row * K + k] = best;
        }
        lv = best;
        li = bix;
    }
}


// ---- the SwiGLU (ns_q35_swiglu's arithmetic) or the attention gate (gate_k's) joined with the next product's input
// quantization: the tile products' layout 2 for the 256-value block types, as ns_q35_tiles_quantize makes it
// (q35_tiles.cu's xq_k<128>: a warp a (chunk, row), a lane 8 values, a scale a 128). The same values and bytes as the
// two launches. OP 0: SwiGLU of a (gate) and b (up), limit as ns_q35_swiglu's; OP 1: a times the sigmoid of b, the
// gated rows also written to `out` (when not null) for the taps
template <int OP>
__global__ void xq_fused_k(const float* a, const float* b, float* out, uint8_t* __restrict__ xq, int64_t T, int64_t tp, int64_t K,
                           float limit) {
    const int64_t wid = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t nch = K / XQ_CH;
    if (wid >= nch * tp) return;
    const int64_t c = wid / tp, t = wid % tp;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
    if (t < T) {
        // a lane's 8 values in two 16-byte loads of each input (the same values as one at a time)
        const int64_t at = t * K + c * XQ_CH + lane * 8;
        float av[8], bv[8];
        *(float4*) av = *(const float4*) (a + at);
        *(float4*) (av + 4) = *(const float4*) (a + at + 4);
        *(float4*) bv = *(const float4*) (b + at);
        *(float4*) (bv + 4) = *(const float4*) (b + at + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (OP == 0) {
                const float g = fminf(av[i], limit);
                const float u = fminf(fmaxf(bv[i], -limit), limit);
                v[i] = g / (1.0f + expf(-g)) * u;
            } else {
                v[i] = av[i] * (1.f / (1.f + __expf(-bv[i])));
            }
        }
        if (OP == 1 && out) {
            *(float4*) (out + at) = *(const float4*) v;
            *(float4*) (out + at + 4) = *(const float4*) (v + 4);
        }
    }
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
#pragma unroll
    for (int o = 1; o < XQ_G / 8; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am / 127.f;
    uint32_t w0 = 0, w1 = 0;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qv = am == 0.f ? 0 : (int) roundf(v[i] / d);
        sum += qv;
        if (i < 4) w0 |= (uint32_t) (qv & 255) << (8 * i);
        else w1 |= (uint32_t) (qv & 255) << (8 * (i - 4));
    }
    *(uint2*) (xq + (c * tp + t) * XQ_CH + lane * 8) = make_uint2(w0, w1);
    float* D = (float*) (xq + nch * tp * XQ_CH);
    int16_t* S = (int16_t*) (D + nch * (XQ_CH / XQ_G) * tp);
    if (lane % (XQ_G / 8) == 0) D[(c * (XQ_CH / XQ_G) + lane / (XQ_G / 8)) * tp + t] = d;
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if ((lane & 1) == 0) S[(c * tp + t) * 16 + lane / 2] = (int16_t) sum;
}

int64_t splits_for(int64_t lo, int64_t hi) { return hi <= lo ? 1 : (hi - 1) / SPLIT - lo / SPLIT + 1; }

// NS_MG_ATTN_MQ: verify passes (2..32 rows) on attn_mq_k (the same bits as attn_k): 0 off, 1 by the pass's blocks (the
// default), 2 / 4 / 8 that many queries a warp
static int mq_mode() {
    static const int n = [] {
        const char* v = getenv("NS_MG_ATTN_MQ");
        const int q = v ? atoi(v) : 1;
        return q == 0 || q == 82 || q == 84 || q == 88 || q == 162 || q == 164 ? q : 1;
    }();
    return n;
}

template <int MQ_W, int QWM>
static int launch_mq(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0,
                     int64_t window, const int32_t* rpos, const uint32_t* mask, float* pm, float* pl, float* pa, int64_t s0, int64_t S) {
    const size_t smem = sizeof(MqSmem<MQ_W, QWM>);
    static bool sized[64] = {};
    if (!sized[g->dev & 63]) {
        NS_CU(cudaFuncSetAttribute(attn_mq_k<MQ_W, QWM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        sized[g->dev & 63] = true;
    }
    const int rgm = MQ_W * QWM / (int) (Hq / Hkv);
    attn_mq_k<MQ_W, QWM><<<dim3((unsigned) ((T + rgm - 1) / rgm), (unsigned) Hkv, (unsigned) S), MQ_W * 32, smem, g->q>>>(
        q, qs, (const __half*) kc, (const __half*) vc, (int) T, (int) Hq, (int) Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0);
    NS_LAUNCH_CHECK();
    return 0;
}

// NS_MG_ATTN_TCV (default 1): decode and verify passes on attn_tcv_k (not attn_k's bits; a row's bits still the same
// whatever rows share its pass); 0: attn_mq_k / attn_k as before; 4 / 8 / 16: rows a block forced
static int tcv_mode() {
    static const int n = [] {
        const char* v = getenv("NS_MG_ATTN_TCV");
        const int w = v && *v ? atoi(v) : 1;
        return w == 1 || w == 4 || w == 8 || w == 16 ? w : 0;
    }();
    return n;
}

template <int W, int KT>
static int launch_tcv_kt(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0,
                         int64_t window, const int32_t* rpos, const uint32_t* mask, float* pm, float* pl, float* pa, int64_t s0, int64_t S) {
    const size_t smem = sizeof(TcvSmem<KT>);
    static bool sized[64] = {};
    if (!sized[g->dev & 63]) {
        NS_CU(cudaFuncSetAttribute(attn_tcv_k<W, KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        sized[g->dev & 63] = true;
    }
    attn_tcv_k<W, KT><<<dim3((unsigned) ((T + W - 1) / W), (unsigned) Hkv, (unsigned) S), W * 32, smem, g->q>>>(
        q, qs, (const __half*) kc, (const __half*) vc, (int) T, (int) Hq, cap, p0, window, rpos, mask, pm, pl, pa, s0);
    NS_LAUNCH_CHECK();
    return 0;
}

template <int W>
static int launch_tcv(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0,
                      int64_t window, const int32_t* rpos, const uint32_t* mask, float* pm, float* pl, float* pa, int64_t s0, int64_t S) {
    static int majors[64] = {};
    int major = majors[g->dev & 63];
    if (!major) {
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, g->dev);
        if (major > 0) majors[g->dev & 63] = major;
    }
    if (major >= 9) return launch_tcv_kt<W, 32>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S);
    return launch_tcv_kt<W, 64>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S);
}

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

int ns_mg_qkv_prep(ns_gpu* g, float* q, int64_t qs, int64_t Hq, const float* wq, float* k, int64_t ks, const float* v, int64_t vs, int64_t Hkv,
                   const float* wk, int64_t T, float eps, int rope, float theta, int64_t p0, const int32_t* pos, int64_t cap, void* kc, void* vc) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (T > cap) return ns_fail("ns_mg_qkv_prep: more rows than the cache has slots");
    const float ts = powf(theta, -2.0f / (float) D);
    qkv_prep_k<<<nblk(T * (Hq + Hkv), 8), 256, 0, g->q>>>(q, qs, (int) Hq, wq, k, ks, v, vs, (int) Hkv, wk, (int) T, eps, rope, ts, p0, pos, cap, (__half*) kc,
                                                          (__half*) vc);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// the SwiGLU (op 0: a gate, b up, limit) or the attention gate (op 1: a times the sigmoid of b, also into out when not
// null) of x [T][K], quantized into the tile products' layout 2 (ns_q35_mmq_quantize's for a 256-value block type)
int ns_mg_quant_fused(ns_gpu* g, int op, const float* a, const float* b, float* out, int64_t T, int64_t K, float limit, void* xq) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (K % XQ_CH != 0) return ns_fail("ns_mg_quant_fused: K not a multiple of 256");
    if (T <= 0) return 0;
    const int64_t tp = xq_tpad(T), n = (K / XQ_CH) * tp * 32;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (op == 0) xq_fused_k<0><<<blocks, 256, 0, g->q>>>(a, b, nullptr, (uint8_t*) xq, T, tp, K, limit);
    else xq_fused_k<1><<<blocks, 256, 0, g->q>>>(a, b, out, (uint8_t*) xq, T, tp, K, limit);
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

int ns_mg_post_rms(ns_gpu* g, float* x, const float* y, const float* wp, const float* wn, float* h, int64_t T, int64_t C, float ep, float en) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (C > PR_T * PR_N) return ns_fail("ns_mg_post_rms: rows of more than 8192");
    post_rms_k<<<(unsigned) T, PR_T, (size_t) C * sizeof(float), g->q>>>(x, y, wp, wn, h, (int) C, ep, en);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_post_rms_q(ns_gpu* g, float* x, const float* y, const float* wp, const float* wn, float* h, int64_t T, int64_t C, float ep, float en,
                     void* xq) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (C > PR_T * PR_N || C % XQ_CH != 0) return ns_fail("ns_mg_post_rms_q: rows of more than 8192, or not whole chunks of 256");
    const int64_t tp = xq_tpad(T);
    post_rms_q_k<<<(unsigned) tp, PR_T, (size_t) C * sizeof(float), g->q>>>(x, y, wp, wn, h, (int) C, ep, en, (uint8_t*) xq, (int) T, (int) tp);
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

// NS_MG_ATTN_QG: blocks a key head's queries share in decode and verify passes (0: by the pass's blocks; the same
// bits at any)
static int qgroups() {
    static const int n = [] {
        const char* v = getenv("NS_MG_ATTN_QG");
        const int q = v ? atoi(v) : 0;
        return q < 0 ? 0 : q > 8 ? 8 : q;
    }();
    return n;
}

// NS_MG_ATTN_TC=0: prompt passes on attn_k too (the bits before the tensor-core kernel)
static bool tc_prompt() {
    static const bool on = [] {
        const char* v = getenv("NS_MG_ATTN_TC");
        return !(v && v[0] == '0');
    }();
    return on;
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
    static bool sized[64] = {};
    if (!sized[g->dev & 63]) {
        NS_CU(cudaFuncSetAttribute(attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        sized[g->dev & 63] = true;
    }
    // the oldest key a row may see must still be in the ring (the pass's own keys stored over the oldest slots)
    const int64_t lo_all = window > 0 && p0 - window + 1 > 0 ? p0 - window + 1 : 0;
    if (p0 + T - lo_all > cap) return ns_fail("ns_mg_attn: the cache has " + std::to_string(cap) + " slots for " + std::to_string(p0 + T - lo_all) + " keys");
    const int rg = mask ? 1 : RG;
    const dim3 grid0((unsigned) ((T + rg - 1) / rg), (unsigned) Hkv, 1);
    if (T > 32 && Hq == 16 * Hkv && tc_prompt()) {
        attn_tc_k<<<dim3((unsigned) ((T + TCW - 1) / TCW), (unsigned) Hkv), TCW * 32, 0, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, (int) T, (int) Hq,
                                                                                            cap, p0, window, out);
        NS_LAUNCH_CHECK();
        return 0;
    }
    if (T > 32) {
        attn_k<<<grid0, WARPS * 32, smem, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, (int) T, (int) Hq, (int) Hkv, cap, p0, window, rpos, mask,
                                                 out, nullptr, nullptr, nullptr, 0, 0, 1);
        NS_LAUNCH_CHECK();
        return 0;
    }
    const int64_t s0 = lo_all / SPLIT;
    const int64_t S = splits_for(lo_all, p0 + T);
    float* pm = scratch;
    float* pl = pm + S * T * Hq;
    float* pa = pl + S * T * Hq;
    if (Hq == 16 * Hkv && tcv_mode() != 0) {
        int w = tcv_mode();
        if (w == 1) w = 8;
        const int rc = w == 16  ? launch_tcv<16>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S)
                       : w == 4 ? launch_tcv<4>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S)
                                : launch_tcv<8>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S);
        if (rc) return rc;
        attn_merge2_k<<<dim3((unsigned) T, (unsigned) Hq), D, 0, g->q>>>(pm, pl, pa, out, (int) T, (int) Hq, (int) S);
        NS_LAUNCH_CHECK();
        return 0;
    }
    // a verify pass of 2..32 rows: four rows a block or one
    if (T >= 2 && Hq == 16 * Hkv && mq_mode() != 0) {
        int wq = mq_mode();
        // four rows a block (16 warps) where its waves take less time than a row a block's (8 warps): a block of four
        // rows takes about 1.9 times one of a row (A5000 laptop, 8-32 rows at 0.2K-16K keys); in a window the first
        // split is short, and a row a block measured as fast or faster (8-32 rows; a 16-row pass's attention at 4K
        // keys 289 -> 245 us, in a window of 2K 149 -> 140)
        if (wq == 1) {
            static int per4 = 0, per1 = 0, nsm = 0;
            if (!nsm) {
                int dev = 0;
                NS_CU(cudaGetDevice(&dev));
                NS_CU(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
                NS_CU(cudaFuncSetAttribute(attn_mq_k<16, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(MqSmem<16, 4>)));
                NS_CU(cudaFuncSetAttribute(attn_mq_k<8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(MqSmem<8, 2>)));
                NS_CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per4, attn_mq_k<16, 4>, 16 * 32, sizeof(MqSmem<16, 4>)));
                NS_CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per1, attn_mq_k<8, 2>, 8 * 32, sizeof(MqSmem<8, 2>)));
                per4 = per4 > 0 ? per4 : 1;
                per1 = per1 > 0 ? per1 : 1;
            }
            const int64_t s4 = (int64_t) per4 * nsm, s1 = (int64_t) per1 * nsm;
            const int64_t w4 = ((T + 3) / 4 * Hkv * S + s4 - 1) / s4, w1 = (T * Hkv * S + s1 - 1) / s1;
            wq = window <= 0 && 19 * w4 < 10 * w1 ? 164 : 82;
        }
        int rc;
        switch (wq) {
            case 88: rc = launch_mq<8, 8>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S); break;
            case 84: rc = launch_mq<8, 4>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S); break;
            case 164: rc = launch_mq<16, 4>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S); break;
            case 162: rc = launch_mq<16, 2>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S); break;
            default: rc = launch_mq<8, 2>(g, q, qs, kc, vc, T, Hq, Hkv, cap, p0, window, rpos, mask, pm, pl, pa, s0, S); break;
        }
        if (rc) return rc;
        attn_merge_k<<<dim3((unsigned) T, (unsigned) Hq), D, 0, g->q>>>(pm, pl, pa, out, (int) T, (int) Hq, (int) S);
        NS_LAUNCH_CHECK();
        return 0;
    }
    // a decode or verify pass's few blocks: each key head's queries over QG blocks (one a warp at 16): 4 while they
    // fill one wave of the card's SMs, 2 while two, without a mask (measured, a pass's attention: a row 2.46 -> 1.49 ms
    // at a short context, 5.11 -> 3.54 at 4K; a tree's rows are a block each already: 1)
    const int64_t nb = (int64_t) grid0.x * grid0.y * S;
    const int QG = qgroups() > 0 ? qgroups() : mask ? 1 : nb * 4 <= 48 ? 4 : nb * 2 <= 96 ? 2 : 1;
    const dim3 grid(grid0.x, grid0.y * (unsigned) QG, (unsigned) S);
    attn_k<<<grid, WARPS * 32, smem, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, (int) T, (int) Hq, (int) Hkv, cap, p0, window, rpos, mask,
                                            out, pm, pl, pa, s0, 1, QG);
    NS_LAUNCH_CHECK();
    attn_merge_k<<<dim3((unsigned) T, (unsigned) Hq), D, 0, g->q>>>(pm, pl, pa, out, (int) T, (int) Hq, (int) S);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int64_t ns_mg_df_attn_scratch(int64_t T, int64_t Hq, int64_t nctx) {
    const int64_t S = (nctx + DSPLIT - 1) / DSPLIT + 1;
    return S * T * Hq * (2 + D);
}

int ns_mg_df_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t cap, int64_t lo, int64_t hi, const float* kb, const float* vb,
                  float* out, int64_t T, int64_t Hq, int64_t Hkv, float scale, float* scratch) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (Hq % Hkv != 0) return ns_fail("ns_mg_df_attn: query heads not a multiple of the key heads");
    const size_t smem = sizeof(AttnSmem);
    static bool sized = false;
    if (!sized) {
        NS_CU(cudaFuncSetAttribute(df_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        sized = true;
    }
    const int sctx = hi > lo ? (int) ((hi - lo + DSPLIT - 1) / DSPLIT) : 0;
    const int S = sctx + 1;
    const int nqg = (int) ((T * (Hq / Hkv) + QMAX - 1) / QMAX);
    float* pm = scratch;
    float* pl = pm + (int64_t) S * T * Hq;
    float* pa = pl + (int64_t) S * T * Hq;
    df_attn_k<<<dim3((unsigned) Hkv, (unsigned) S, (unsigned) nqg), WARPS * 32, smem, g->q>>>(q, (const __half*) kc, (const __half*) vc, cap, lo, hi, kb, vb,
                                                                                            (int) T, (int) Hq, (int) Hkv, scale, pm, pl, pa, sctx);
    NS_LAUNCH_CHECK();
    attn_merge_k<<<dim3((unsigned) T, (unsigned) Hq), D, 0, g->q>>>(pm, pl, pa, out, (int) T, (int) Hq, S);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_df_attn_tc(ns_gpu* g, const float* q, const void* kc, const void* vc, int64_t cap, int64_t lo, int64_t hi, const float* kb, const float* vb,
                     float* out, int64_t T, int64_t Hq, int64_t Hkv, float scale, float* scratch) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (Hq % Hkv != 0) return ns_fail("ns_mg_df_attn_tc: query heads not a multiple of the key heads");
    const int sctx = hi > lo ? (int) ((hi - lo + DSPLIT - 1) / DSPLIT) : 0;
    const int S = sctx + 1;
    const int nqg = (int) ((T * (Hq / Hkv) + DFW * 16 - 1) / (DFW * 16));
    float* pm = scratch;
    float* pl = pm + (int64_t) S * T * Hq;
    float* pa = pl + (int64_t) S * T * Hq;
    df_attn_tc_k<<<dim3((unsigned) Hkv, (unsigned) S, (unsigned) nqg), DFW * 32, 0, g->q>>>(q, (const __half*) kc, (const __half*) vc, cap, lo, hi, kb, vb,
                                                                                         (int) T, (int) Hq, (int) Hkv, scale * 1.4426950408889634f, pm, pl,
                                                                                         pa, sctx);
    NS_LAUNCH_CHECK();
    attn_merge2_k<<<dim3((unsigned) T, (unsigned) Hq), D, 0, g->q>>>(pm, pl, pa, out, (int) T, (int) Hq, S);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int64_t ns_mg_dtop_scratch(int64_t rows, int64_t n) { return rows * ((n + DT_C - 1) / DT_C); }

int ns_mg_dtop(ns_gpu* g, const float* x, int64_t rows, int64_t n, int64_t K, int32_t* idx, float* val, float* scratch) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (rows <= 0) return 0;
    const int64_t nch = (n + DT_C - 1) / DT_C;
    if (K < 1 || K > 32 || nch > DT_MAXCH || K > nch) return ns_fail("ns_mg_dtop: 1..32 of a row of at most 262,144");
    dtop_max_k<<<dim3((unsigned) ((nch * 32 + DT_TB - 1) / DT_TB), (unsigned) rows), DT_TB, 0, g->q>>>(x, n, (int) nch, scratch);
    NS_LAUNCH_CHECK();
    dtop_sel_k<<<(unsigned) rows, DT_TB, 0, g->q>>>(x, n, (int) nch, scratch, (int) K, idx, val);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_mg_entropy(ns_gpu* g, const float* x, int64_t T, int64_t n, float heat, float* ent) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (heat <= 0.f) return ns_fail("ns_mg_entropy: a temperature of 0");
    ent_k<<<(unsigned) T, 1024, 0, g->q>>>(x, n, 1.f / heat, ent);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int64_t ns_mg_top_scratch(int64_t T) { return T * (2048 * 4 + (int64_t) sizeof(TopState) + 256 * 8); }

int ns_mg_top(ns_gpu* g, const float* x, int64_t T, int64_t n, int64_t K, float heat, int32_t* idx, float* val, float* ent, void* scratch) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (n < K || K <= 0) return ns_fail("ns_mg_top: fewer values than asked for");
    const int64_t nb = std::min<int64_t>(256, std::max<int64_t>(1, n / 4096));
    const int64_t seg = ((n + nb - 1) / nb + TB - 1) / TB * TB;
    const unsigned blk = (unsigned) ((n + seg - 1) / seg);
    uint32_t* hist = (uint32_t*) scratch;
    TopState* st = (TopState*) (hist + T * 2048);
    uint32_t* cnt = (uint32_t*) (st + T);
    top_init_k<<<(unsigned) T, TB, 0, g->q>>>(hist, st, (uint32_t) K);
    const int sh[3] = {21, 10, 0}, bits[3] = {11, 11, 10};
    for (int p = 0; p < 3; ++p) {
        top_hist_k<<<dim3(blk, (unsigned) T), TB, 0, g->q>>>(x, n, seg, hist, st, sh[p], bits[p]);
        top_select_k<<<(unsigned) T, TB, 0, g->q>>>(hist, st, sh[p], bits[p]);
    }
    top_count_k<<<dim3(blk, (unsigned) T), TB, 0, g->q>>>(x, n, seg, st, cnt);
    top_write_k<<<dim3(blk, (unsigned) T), TB, 0, g->q>>>(x, n, seg, st, cnt, idx, val, K);
    if (ent && heat > 0.f) ent_k<<<(unsigned) T, 1024, 0, g->q>>>(x, n, 1.f / heat, ent);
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
