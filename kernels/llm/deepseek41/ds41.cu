// ds41.cu: the deepseek41 engine's kernels besides the weights' (ds41.h): norms, the hyper-connections, ggml's rope with
// YaRN, the raw window, the compressor's pooling, the indexer and its candidate blocks, the top-k, attention with sinks over
// the window and the picked compressed rows, the Engram's gate. Plain and exact first: every reduction has a fixed order,
// so a row gives the same bits alone and beside others. The hyper-connections and the top-k are glm5next's (glm.cu), the
// mixes' weights here float32 and the pre-mix applied apart (DeepSeek-V4.1 applies it one half-layer later).
#include "ns.h"
#include "ns_internal.hpp"
#include "ds41.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace {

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

// a block's sum, every thread getting it (a block of whole warps, at most 1024 threads)
__device__ float block_sum(float v) {
    __shared__ float s[32];
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += s[i];
    return t;
}
__device__ float block_max(float v) {
    __shared__ float s[32];
    v = warp_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, s[i]);
    return t;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ int64_t tid() { return (int64_t) blockIdx.x * blockDim.x + threadIdx.x; }
inline unsigned blocks_for(int64_t n, int64_t per) { return (unsigned) ((n + per - 1) / per); }

// ---- norms, sums

__global__ void __launch_bounds__(256) rms_k(const float* x, int64_t xs, const float* w, float* y, int64_t ys, int64_t C, float eps) {
    const float* xr = x + blockIdx.x * xs;
    float* yr = y + blockIdx.x * ys;
    float s = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += 256) s += xr[c] * xr[c];
    const float inv = 1.f / sqrtf(block_sum(s) / (float) C + eps);
    for (int64_t c = threadIdx.x; c < C; c += 256) yr[c] = w ? xr[c] * inv * w[c] : xr[c] * inv;
}

__global__ void add_k(float* y, const float* x, int64_t n) {
    const int64_t i = tid();
    if (i < n) y[i] += x[i];
}

__global__ void combine_k(const float* d, const float* w, float* y, int64_t T, int64_t K, int64_t C) {
    const int64_t i = tid();
    if (i >= T * C) return;
    const int64_t t = i / C, c = i % C;
    float v = 0.f;
    for (int64_t k = 0; k < K; ++k) v += w[t * K + k] * d[(t * K + k) * C + c];
    y[i] = v;
}

// combine_k with entry e's row of d at at[e]: the same sum in the same order
__global__ void combine_at_k(const float* d, const int32_t* at, const float* w, float* y, int64_t T, int64_t K, int64_t C) {
    const int64_t i = tid();
    if (i >= T * C) return;
    const int64_t t = i / C, c = i % C;
    float v = 0.f;
    for (int64_t k = 0; k < K; ++k) v += w[t * K + k] * d[(int64_t) at[t * K + k] * C + c];
    y[i] = v;
}

__global__ void scale_k(float* x, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fmul_rn(x[i], s);
}

__global__ void swiglu_k(const float* gate, const float* up, float* out, int64_t n, float c) {
    const int64_t i = tid();
    if (i >= n) return;
    const float g = fminf(gate[i], c), u = fminf(fmaxf(up[i], -c), c);
    out[i] = g / (1.f + __expf(-g)) * u;
}

// ---- hyper-connections

constexpr int MIX = 24, HC_NB = 16;

// a block a (row, 1/16 of its 4 C columns): the 24 dot products and the sum of squares of its columns
__global__ void __launch_bounds__(256) hc_dots_k(const float* x, const float* fn, float* part, int64_t n) {
    __shared__ float red[8][MIX + 1];
    const int64_t t = blockIdx.x / HC_NB, b = blockIdx.x % HC_NB, chunk = n / HC_NB;
    const float* xr = x + t * n;
    float acc[MIX + 1] = {};
    for (int64_t c = b * chunk + threadIdx.x; c < (b + 1) * chunk; c += 256) {
        const float v = xr[c];
#pragma unroll
        for (int o = 0; o < MIX; ++o) acc[o] += fn[o * n + c] * v;
        acc[MIX] += v * v;
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 0; o <= MIX; ++o) {
        const float v = warp_sum(acc[o]);
        if (lane == 0) red[w][o] = v;
    }
    __syncthreads();
    if (threadIdx.x <= MIX) {
        float v = 0.f;
        for (int k = 0; k < 8; ++k) v += red[k][threadIdx.x];
        part[(int64_t) blockIdx.x * (MIX + 1) + threadIdx.x] = v;
    }
}

// a warp a row: the mixes to pre, post and comb (the 4 x 4 Sinkhorn on 16 lanes, entry d + 4 s a lane)
__global__ void hc_mix_k(const float* part, const float* scale, const float* base, float* pre, float* post, float* comb, int64_t C, float eps, float hc_eps,
                         int iters) {
    const int64_t t = blockIdx.x;
    const int id = threadIdx.x, e = id & 15;
    const float* pr = part + t * HC_NB * (MIX + 1);
    const auto mix = [&](int o) {
        float v = 0.f;
        for (int b = 0; b < HC_NB; ++b) v += pr[b * (MIX + 1) + o];
        return v;
    };
    const float inv = 1.f / sqrtf(mix(MIX) / (float) (4 * C) + eps);
    if (id < 4) pre[t * 4 + id] = sigmoid(mix(id) * inv * scale[0] + base[id]) + hc_eps;
    else if (id < 8) post[t * 4 + id - 4] = 2.f * sigmoid(mix(id) * inv * scale[1] + base[id]);
    // lane e = d + 4 s holds comb[s][d] = m[8 + 4 s + d]
    float c = mix(8 + e) * inv * scale[2] + base[8 + e];
    // over a source's 4 targets: the lanes 1 and 2 apart; over a target's 4 sources: 4 and 8 apart
    const auto sum = [](float v, int o) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
        return v + __shfl_xor_sync(0xffffffffu, v, 2 * o);
    };
    float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    c = __expf(c - m);
    c = c / sum(c, 1) + hc_eps;
    c /= hc_eps + sum(c, 4);
    for (int k = 1; k < iters; ++k) {
        c /= hc_eps + sum(c, 1);
        c /= hc_eps + sum(c, 4);
    }
    if (id < 16) comb[t * 16 + id] = c;
}

__global__ void hc_pre_k(const float* x, const float* w, float* y, int64_t T, int64_t C) {
    const int64_t i = tid();
    if (i >= T * C) return;
    const int64_t t = i / C, k = i % C;
    const float* xr = x + t * 4 * C + k;
    if (!w) {
        y[i] = xr[0];
        return;
    }
    const float* wr = w + t * 4;
    float v = 0.f;
    for (int h = 0; h < 4; ++h) v += wr[h] * xr[h * C];
    y[i] = v;
}

__global__ void hc_post_k(const float* y, const float* x, const float* post, const float* comb, float* out, int64_t T, int64_t C) {
    const int64_t i = tid();
    if (i >= T * C) return;
    const int64_t t = i / C, k = i % C;
    const float* xr = x + t * 4 * C;
    float in[4];
    for (int s = 0; s < 4; ++s) in[s] = xr[s * C + k];
    for (int d = 0; d < 4; ++d) {
        float v = post[t * 4 + d] * y[i];
        for (int s = 0; s < 4; ++s) v += comb[t * 16 + d + 4 * s] * in[s];
        out[(t * 4 + d) * C + k] = v;
    }
}

__global__ void hc_mean_k(const float* x, float* y, int64_t T, int64_t C) {
    const int64_t i = tid();
    if (i >= T * C) return;
    const float* xr = x + i / C * 4 * C + i % C;
    y[i] = (xr[0] + xr[C] + xr[2 * C] + xr[3 * C]) * 0.25f;
}

// ---- rope (ggml-cpu's rope_yarn and its cache, ops.cpp: the same float operations)

__global__ void rope_k(float* x, int64_t rs, int64_t T, int64_t H, int64_t hs, int64_t off, int64_t half, int64_t pos0, int64_t pstep, float theta_scale,
                       float freq_scale, float ext_factor, float corr0, float corr1, float mscale, float sin_sign) {
    const int64_t i = tid();
    if (i >= T * H * half) return;
    const int64_t p = i % half, h = (i / half) % H, t = i / (half * H);
    float theta_extrap = (float) (pos0 + t * pstep);
    for (int64_t k = 0; k < p; ++k) theta_extrap = __fmul_rn(theta_extrap, theta_scale);
    // (each operation rounded on its own, as ggml's C reads: a fused multiply-add here moves a large angle visibly)
    const float theta_interp = __fmul_rn(freq_scale, theta_extrap);
    float theta = theta_interp, ms = mscale;
    if (ext_factor != 0.0f) {
        const float y = __fdiv_rn(__fsub_rn((float) p, corr0), fmaxf(0.001f, __fsub_rn(corr1, corr0)));
        const float ramp_mix = __fmul_rn(__fsub_rn(1.f, fminf(1.f, fmaxf(0.f, y))), ext_factor);
        theta = __fadd_rn(__fmul_rn(theta_interp, __fsub_rn(1.f, ramp_mix)), __fmul_rn(theta_extrap, ramp_mix));
        ms = __fmul_rn(ms, __fadd_rn(1.0f, __fmul_rn(0.1f, logf(__fdiv_rn(1.0f, freq_scale)))));
    }
    const float c = __fmul_rn(cosf(theta), ms), s = __fmul_rn(__fmul_rn(sinf(theta), ms), sin_sign);
    float* v = x + t * rs + h * hs + off + 2 * p;
    const float x0 = v[0], x1 = v[1];
    v[0] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
    v[1] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
}

// ---- attention

__global__ void window_put_k(const float* x, float* ring, int64_t cap, int64_t pos0, int64_t T, int64_t D) {
    const int64_t i = tid();
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % D;
    ring[((pos0 + t) % cap) * D + d] = x[i];
}

__global__ void comp_pool_k(const float* kv, const float* sc, float* out, int64_t nb, int64_t ratio, int64_t D) {
    const int64_t i = tid();
    if (i >= nb * D) return;
    const int64_t b = i / D, d = i % D;
    if (!sc) {
        out[i] = kv[b * D + d];
        return;
    }
    float m = -INFINITY;
    for (int64_t j = 0; j < ratio; ++j) m = fmaxf(m, sc[(b * ratio + j) * D + d]);
    float s = 0.f;
    for (int64_t j = 0; j < ratio; ++j) s += __expf(sc[(b * ratio + j) * D + d] - m);
    float v = 0.f;
    for (int64_t j = 0; j < ratio; ++j) v += kv[(b * ratio + j) * D + d] * (__expf(sc[(b * ratio + j) * D + d] - m) / s);
    out[i] = v;
}

// a block of 256 keys a row: the row's queries in shared memory; a thread a key, its H dots in order
constexpr int IDX_MAXQ = 4096, IDX_MAXBLK = 2048;  // (blocks a run of 256 keys meets, as bits)
__global__ void __launch_bounds__(256) idx_score_k(const float* iq, const float* w, const float* keys, int64_t ks, int64_t koff, float* score, int64_t H,
                                                   int64_t D, int64_t n, int64_t ld, int64_t pos0, int64_t ratio, const int32_t* cand, int64_t nc,
                                                   int64_t blk) {
    __shared__ float4 q[IDX_MAXQ / 4];
    __shared__ uint32_t bits[IDX_MAXBLK / 32];
    const int64_t t = blockIdx.y, j0 = (int64_t) blockIdx.x * 256, j = j0 + threadIdx.x;
    const float4* qr = (const float4*) (iq + t * H * D);
    for (int i = threadIdx.x; i < H * D / 4; i += 256) q[i] = qr[i];
    // the candidate blocks this block's keys can fall in: a bit each
    const int64_t b0 = j0 / blk, b1 = (j0 + 255) / blk;
    if (cand) {
        for (int64_t b = b0 + threadIdx.x; b <= b1; b += 256) bits[(b - b0) >> 5] = 0;
        __syncthreads();
        for (int64_t c = threadIdx.x; c < nc; c += 256) {
            const int64_t b = cand[t * nc + c];
            if (b >= b0 && b <= b1) atomicOr(&bits[(b - b0) >> 5], 1u << ((b - b0) & 31));
        }
    }
    __syncthreads();
    if (j >= n) return;
    float s = -INFINITY;
    const bool visible = j < (pos0 + t + 1) / ratio;
    const bool picked = !cand || ((bits[(j / blk - b0) >> 5] >> ((j / blk - b0) & 31)) & 1u);
    if (visible && picked) {
        const float4* k = (const float4*) (keys + j * ks + koff);
        s = 0.f;
        for (int64_t h = 0; h < H; ++h) {
            float d = 0.f;
            for (int64_t c = 0; c < D / 4; ++c) {
                const float4 a = q[h * (D / 4) + c], v = k[c];
                d += a.x * v.x + a.y * v.y + a.z * v.z + a.w * v.w;
            }
            s += fmaxf(d, 0.f) * w[t * H + h];
        }
    }
    score[t * ld + j] = s;
}

__global__ void block_max_k(const float* score, float* bs, int64_t T, int64_t n, int64_t ld, int64_t blk, int64_t nbld, int64_t pos0, int64_t ratio) {
    const int64_t i = tid();
    const int64_t nblk = (n + blk - 1) / blk;
    if (i >= T * nblk) return;
    const int64_t t = i / nblk, b = i % nblk;
    float m = -INFINITY;
    for (int64_t j = b * blk; j < b * blk + blk && j < n; ++j) m = fmaxf(m, score[t * ld + j]);
    const int64_t nv = (pos0 + t + 1) / ratio;
    if (nv > 0 && b == (nv - 1) / blk) m += 1e30f;
    bs[t * nbld + b] = m;
}

// a block a row: the K-th largest key by 8 bits at a time from the top (counts over the threads' own runs of places), then
// the places above it and the first of its equals, written in order (glm5next's topk_k)
constexpr int TKT = 512, TKH = 8;
__global__ void __launch_bounds__(TKT) topk_k(const float* score, int32_t* sel, int64_t n, int64_t ld, int64_t K) {
    __shared__ uint32_t hist[TKH][256], st[3], cnt[TKT + 1];
    const int id = threadIdx.x;
    const float* row = score + (int64_t) blockIdx.x * ld;
    const int64_t seg = (n + TKT - 1) / TKT, j0 = min((int64_t) id * seg, n), j1 = min(j0 + seg, n);
    const auto key = [](float f) {
        const uint32_t u = __float_as_uint(f == 0.f ? 0.f : f);   // (-0 equals 0)
        return u & 0x80000000u ? ~u : u | 0x80000000u;   // a larger float, a larger key
    };
    if (id == 0) { st[0] = 0; st[1] = 0; st[2] = (uint32_t) K; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = id; b < TKH * 256; b += TKT) hist[b >> 8][b & 255] = 0;
        __syncthreads();
        const uint32_t prefix = st[0], mask = st[1];
        for (int64_t j = j0; j < j1; ++j) {
            const uint32_t k = key(row[j]);
            if ((k & mask) == prefix) atomicAdd(&hist[id % TKH][(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (id < 256) {
            uint32_t c = 0;
            for (int m = 0; m < TKH; ++m) c += hist[m][id];
            hist[0][id] = c;
        }
        __syncthreads();
        if (id == 0) {
            uint32_t above = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (above + hist[0][d] >= st[2]) break;
                above += hist[0][d];
            }
            st[0] = prefix | (uint32_t) d << shift;
            st[1] = mask | 255u << shift;
            st[2] -= above;
        }
        __syncthreads();
    }
    const uint32_t kth = st[0], ties = st[2];
    uint32_t gt = 0, eq = 0;
    for (int64_t j = j0; j < j1; ++j) {
        const uint32_t k = key(row[j]);
        gt += k > kth;
        eq += k == kth;
    }
    // the count before each thread, by one thread in turn
    const auto before = [&](uint32_t v) {
        cnt[id] = v;
        __syncthreads();
        if (id == 0) {
            uint32_t s = 0;
            for (int i = 0; i < TKT; ++i) { const uint32_t c = cnt[i]; cnt[i] = s; s += c; }
        }
        __syncthreads();
        const uint32_t r = cnt[id];
        __syncthreads();
        return r;
    };
    const uint32_t eb = before(eq);
    uint32_t left = eb >= ties ? 0u : min(eq, ties - eb);
    uint32_t at = before(gt + left);
    int32_t* out = sel + (int64_t) blockIdx.x * K;
    for (int64_t j = j0; j < j1; ++j) {
        const uint32_t k = key(row[j]);
        if (k > kth || (k == kth && left > 0)) {
            if (k == kth) --left;
            out[at++] = (int32_t) j;
        }
    }
}

// a block a (row, head), 4 warps: the query in shared memory; the keys' scores a warp a key (lanes over D, then the
// warp's tree), the softmax with the sink, then a thread a few of the D outputs over the keys in order
constexpr int ATT_W = 4, ATT_MAXK = 2048;
__global__ void __launch_bounds__(32 * ATT_W) attend_k(const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel,
                                                       int64_t K, const float* sinks, float* out, int64_t H, int64_t D, int64_t pos0, int64_t window,
                                                       int64_t ratio, float scale) {
    __shared__ float qs[512];
    __shared__ float sc[ATT_MAXK];
    __shared__ const float* kp[ATT_MAXK];
    __shared__ int nk;
    const int64_t t = blockIdx.x / H, h = blockIdx.x % H, p = pos0 + t;
    const int id = threadIdx.x, lane = id & 31, wp = id >> 5;
    const float* qr = q + (t * H + h) * D;
    for (int i = id; i < D; i += 32 * ATT_W) qs[i] = qr[i];
    // the keys: the window's in position order, then the visible picked rows in sel's order
    if (id == 0) {
        int n = 0;
        const int64_t first = p - window + 1 > 0 ? p - window + 1 : 0;
        for (int64_t pp = first; pp <= p; ++pp) kp[n++] = ring + (pp % cap) * D;
        if (comp && sel) {
            const int64_t nv = (p + 1) / ratio;
            for (int64_t k = 0; k < K && n < ATT_MAXK; ++k) {
                const int32_t j = sel[t * K + k];
                if (j >= 0 && j < nv) kp[n++] = comp + (int64_t) j * cs;
            }
        }
        nk = n;
    }
    __syncthreads();
    const int n = nk;
    for (int k = wp; k < n; k += ATT_W) {
        const float* kr = kp[k];
        float s = 0.f;
        for (int64_t d = lane; d < D; d += 32) s += qs[d] * kr[d];
        s = warp_sum(s);
        if (lane == 0) sc[k] = s * scale;
    }
    __syncthreads();
    const float sink = sinks[h];
    float m = sink;
    for (int k = id; k < n; k += 32 * ATT_W) m = fmaxf(m, sc[k]);
    m = block_max(m);
    // the denominator in key order, by one warp's lanes then its tree (a fixed order)
    float den = 0.f;
    for (int k = id; k < n; k += 32 * ATT_W) {
        const float e = __expf(sc[k] - m);
        sc[k] = e;
        den += e;
    }
    den = block_sum(den) + __expf(sink - m);
    __syncthreads();
    const float inv = 1.f / den;
    float* o = out + (t * H + h) * D;
    for (int64_t d = id; d < D; d += 32 * ATT_W) {
        float v = 0.f;
        for (int k = 0; k < n; ++k) v += sc[k] * kp[k][d];
        o[d] = v * inv;
    }
}

// The same (the same bits) for HG heads of a row a block (the keys and values one row for all heads): each key read once for the group.
// Scores a warp a key (lanes over D, each head's sum then its tree), the softmax a warp a head (lanes over the keys in
// order, then the tree), the outputs a thread a few of the D (the keys in order). Dynamic shared memory: the queries
// [HG][D], the scores [HG][nmax], the keys' rows [nmax]
template <int HG>
__global__ void __launch_bounds__(32 * ATT_W) attend_g_k(const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel,
                                                         int64_t K, const float* sinks, float* out, int64_t H, int64_t D, int64_t pos0, int64_t window,
                                                         int64_t ratio, float scale, int nmax) {
    extern __shared__ __align__(16) unsigned char att_sm[];
    const float** kp = reinterpret_cast<const float**>(att_sm);
    float* qs = reinterpret_cast<float*>(att_sm + (size_t) nmax * sizeof(float*));
    float* sc = qs + HG * D;
    __shared__ int nk;
    __shared__ float inv[HG];
    const int64_t ng = H / HG, t = blockIdx.x / ng, h0 = (blockIdx.x % ng) * HG, p = pos0 + t;
    const int id = threadIdx.x, lane = id & 31, wp = id >> 5;
    for (int i = id; i < HG * D; i += 32 * ATT_W) qs[i] = q[(t * H + h0) * D + i];
    if (id == 0) {
        int n = 0;
        const int64_t first = p - window + 1 > 0 ? p - window + 1 : 0;
        for (int64_t pp = first; pp <= p; ++pp) kp[n++] = ring + (pp % cap) * D;
        if (comp && sel) {
            const int64_t nv = (p + 1) / ratio;
            for (int64_t k = 0; k < K && n < nmax; ++k) {
                const int32_t j = sel[t * K + k];
                if (j >= 0 && j < nv) kp[n++] = comp + (int64_t) j * cs;
            }
        }
        nk = n;
    }
    __syncthreads();
    const int n = nk;
    for (int k = wp; k < n; k += ATT_W) {
        const float* kr = kp[k];
        float s[HG];
#pragma unroll
        for (int h = 0; h < HG; ++h) s[h] = 0.f;
        for (int64_t d = lane; d < D; d += 32) {
            const float kv = kr[d];
#pragma unroll
            for (int h = 0; h < HG; ++h) s[h] = fmaf(qs[h * D + d], kv, s[h]);
        }
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            const float v = warp_sum(s[h]);
            if (lane == 0) sc[h * nmax + k] = v * scale;
        }
    }
    __syncthreads();
    for (int h = wp; h < HG; h += ATT_W) {
        float* sh = sc + h * nmax;
        const float sink = sinks[h0 + h];
        float m = sink;
        for (int k = lane; k < n; k += 32) m = fmaxf(m, sh[k]);
        m = warp_max(m);
        // (the denominator summed as attend_k's block of ATT_W warps sums it: the same bits)
        float part[ATT_W];
#pragma unroll
        for (int j = 0; j < ATT_W; ++j) {
            part[j] = 0.f;
            for (int k = 32 * j + lane; k < n; k += 32 * ATT_W) {
                const float e = __expf(sh[k] - m);
                sh[k] = e;
                part[j] += e;
            }
        }
        float den = 0.f;
#pragma unroll
        for (int j = 0; j < ATT_W; ++j) den += warp_sum(part[j]);
        den += __expf(sink - m);
        if (lane == 0) inv[h] = 1.f / den;
    }
    __syncthreads();
    for (int64_t d = id; d < D; d += 32 * ATT_W) {
        float v[HG];
#pragma unroll
        for (int h = 0; h < HG; ++h) v[h] = 0.f;
        for (int k = 0; k < n; ++k) {
            const float kv = kp[k][d];
#pragma unroll
            for (int h = 0; h < HG; ++h) v[h] = fmaf(sc[h * nmax + k], kv, v[h]);
        }
#pragma unroll
        for (int h = 0; h < HG; ++h) out[(t * H + h0 + h) * D + d] = v[h] * inv[h];
    }
}

// ---- Engram

__global__ void __launch_bounds__(256) engram_k(float* x, const float* kv, const float* gate, int64_t C, float eps) {
    __shared__ float gs[4];
    const int64_t t = blockIdx.x;
    float* xr = x + t * 4 * C;
    const float* kr = kv + t * 5 * C;
    for (int h = 0; h < 4; ++h) {
        float sx = 0.f, sk = 0.f;
        for (int64_t c = threadIdx.x; c < C; c += 256) {
            sx += xr[h * C + c] * xr[h * C + c];
            sk += kr[h * C + c] * kr[h * C + c];
        }
        const float ix = 1.f / sqrtf(block_sum(sx) / (float) C + eps);
        const float ik = 1.f / sqrtf(block_sum(sk) / (float) C + eps);
        float d = 0.f;
        for (int64_t c = threadIdx.x; c < C; c += 256) d += xr[h * C + c] * ix * (kr[h * C + c] * ik) * gate[h * C + c];
        const float dot = block_sum(d) * (1.0f / sqrtf((float) C));
        if (threadIdx.x == 0) {
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            gs[h] = sigmoid(dot < 0.f ? -mag : mag);
        }
    }
    __syncthreads();
    for (int h = 0; h < 4; ++h)
        for (int64_t c = threadIdx.x; c < C; c += 256) xr[h * C + c] += kr[4 * C + c] * gs[h];
}

}  // namespace

#define DS41_BEGIN(empty) NS_TRY NS_CU(cudaSetDevice(g->dev)); if (empty) return 0
#define DS41_END NS_LAUNCH_CHECK(); return 0; NS_CATCH

extern "C" {

int ns_llm_deepseek41_rms_norm(ns_gpu* g, const float* x, int64_t xs, const float* w, float* y, int64_t ys, int64_t T, int64_t C, float eps) {
    DS41_BEGIN(T <= 0);
    rms_k<<<(unsigned) T, 256, 0, g->q>>>(x, xs, w, y, ys, C, eps);
    DS41_END
}

int ns_llm_deepseek41_add(ns_gpu* g, float* y, const float* x, int64_t n) {
    DS41_BEGIN(n <= 0);
    add_k<<<blocks_for(n, 256), 256, 0, g->q>>>(y, x, n);
    DS41_END
}

int ns_llm_deepseek41_combine(ns_gpu* g, const float* d, const float* w, float* y, int64_t T, int64_t K, int64_t C) {
    DS41_BEGIN(T <= 0);
    combine_k<<<blocks_for(T * C, 256), 256, 0, g->q>>>(d, w, y, T, K, C);
    DS41_END
}

int ns_llm_deepseek41_combine_at(ns_gpu* g, const float* d, const int32_t* at, const float* w, float* y, int64_t T, int64_t K, int64_t C) {
    DS41_BEGIN(T <= 0);
    combine_at_k<<<blocks_for(T * C, 256), 256, 0, g->q>>>(d, at, w, y, T, K, C);
    DS41_END
}

int ns_llm_deepseek41_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float c) {
    DS41_BEGIN(n <= 0);
    swiglu_k<<<blocks_for(n, 256), 256, 0, g->q>>>(gate, up, out, n, c);
    DS41_END
}

int ns_llm_deepseek41_scale(ns_gpu* g, float* x, int64_t n, float s) {
    DS41_BEGIN(n <= 0);
    scale_k<<<blocks_for(n, 256), 256, 0, g->q>>>(x, n, s);
    DS41_END
}

int64_t ns_llm_deepseek41_hc_part(void) { return HC_NB * (MIX + 1); }

int ns_llm_deepseek41_hc_mix(ns_gpu* g, const float* x, const float* fn, const float* scale, const float* base, float* pre, float* post, float* comb,
                             float* part, int64_t T, int64_t C, float eps, float hc_eps, int iters) {
    DS41_BEGIN(T <= 0);
    if ((4 * C) % HC_NB) return ns_fail("ns_llm_deepseek41_hc_mix: 4 C not a multiple of 16");
    hc_dots_k<<<(unsigned) (T * HC_NB), 256, 0, g->q>>>(x, fn, part, 4 * C);
    NS_LAUNCH_CHECK();
    hc_mix_k<<<(unsigned) T, 32, 0, g->q>>>(part, scale, base, pre, post, comb, C, eps, hc_eps, iters);
    DS41_END
}

int ns_llm_deepseek41_hc_pre(ns_gpu* g, const float* x, const float* w, float* y, int64_t T, int64_t C) {
    DS41_BEGIN(T <= 0);
    hc_pre_k<<<blocks_for(T * C, 256), 256, 0, g->q>>>(x, w, y, T, C);
    DS41_END
}

int ns_llm_deepseek41_hc_post(ns_gpu* g, const float* y, const float* x, const float* post, const float* comb, float* out, int64_t T, int64_t C) {
    DS41_BEGIN(T <= 0);
    hc_post_k<<<blocks_for(T * C, 256), 256, 0, g->q>>>(y, x, post, comb, out, T, C);
    DS41_END
}

int ns_llm_deepseek41_hc_mean(ns_gpu* g, const float* x, float* y, int64_t T, int64_t C) {
    DS41_BEGIN(T <= 0);
    hc_mean_k<<<blocks_for(T * C, 256), 256, 0, g->q>>>(x, y, T, C);
    DS41_END
}

int ns_llm_deepseek41_rope(ns_gpu* g, float* x, int64_t rs, int64_t T, int64_t H, int64_t hs, int64_t off, int64_t n_dims, int64_t pos0, int64_t pstep,
                           float theta_scale, float freq_scale, float ext_factor, float corr0, float corr1, float mscale, int inverse) {
    DS41_BEGIN(T <= 0 || H <= 0);
    if (n_dims & 1) return ns_fail("ns_llm_deepseek41_rope: an odd number of dims");
    const int64_t half = n_dims / 2;
    rope_k<<<blocks_for(T * H * half, 256), 256, 0, g->q>>>(x, rs, T, H, hs, off, half, pos0, pstep, theta_scale, freq_scale, ext_factor, corr0, corr1, mscale,
                                                           inverse ? -1.f : 1.f);
    DS41_END
}

int ns_llm_deepseek41_window_put(ns_gpu* g, const float* x, float* ring, int64_t cap, int64_t pos0, int64_t T, int64_t D) {
    DS41_BEGIN(T <= 0);
    if (T > cap) return ns_fail("ns_llm_deepseek41_window_put: more rows than the ring holds");
    window_put_k<<<blocks_for(T * D, 256), 256, 0, g->q>>>(x, ring, cap, pos0, T, D);
    DS41_END
}

int ns_llm_deepseek41_comp_pool(ns_gpu* g, const float* kv, const float* sc, float* out, int64_t nb, int64_t ratio, int64_t D) {
    DS41_BEGIN(nb <= 0);
    comp_pool_k<<<blocks_for(nb * D, 256), 256, 0, g->q>>>(kv, sc, out, nb, ratio, D);
    DS41_END
}

int ns_llm_deepseek41_idx_score(ns_gpu* g, const float* iq, const float* w, const float* keys, int64_t ks, int64_t koff, float* score, int64_t T, int64_t H,
                                int64_t D, int64_t n, int64_t ld, int64_t pos0, int64_t ratio, const int32_t* cand, int64_t nc, int64_t blk) {
    DS41_BEGIN(T <= 0 || n <= 0);
    if (H * D > IDX_MAXQ || D % 4 || (ks & 3) || (koff & 3)) return ns_fail("ns_llm_deepseek41_idx_score: H D past 4096, or keys not float4s");
    if (cand && (blk <= 0 || 256 / blk + 2 > IDX_MAXBLK)) return ns_fail("ns_llm_deepseek41_idx_score: block size");
    idx_score_k<<<dim3(blocks_for(n, 256), (unsigned) T), 256, 0, g->q>>>(iq, w, keys, ks, koff, score, H, D, n, ld, pos0, ratio, cand, nc, blk > 0 ? blk : 1);
    DS41_END
}

int ns_llm_deepseek41_block_max(ns_gpu* g, const float* score, float* bs, int64_t T, int64_t n, int64_t ld, int64_t blk, int64_t nbld, int64_t pos0,
                                int64_t ratio) {
    DS41_BEGIN(T <= 0 || n <= 0);
    const int64_t nblk = (n + blk - 1) / blk;
    if (nblk > nbld) return ns_fail("ns_llm_deepseek41_block_max: more blocks than a row holds");
    block_max_k<<<blocks_for(T * nblk, 256), 256, 0, g->q>>>(score, bs, T, n, ld, blk, nbld, pos0, ratio);
    DS41_END
}

int ns_llm_deepseek41_topk(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K) {
    DS41_BEGIN(T <= 0 || K <= 0);
    if (n < K) return ns_fail("ns_llm_deepseek41_topk: fewer values than asked for");
    topk_k<<<(unsigned) T, TKT, 0, g->q>>>(score, sel, n, ld, K);
    DS41_END
}

int ns_llm_deepseek41_attend(ns_gpu* g, const float* q, const float* ring, int64_t cap, const float* comp, int64_t cs, const int32_t* sel, int64_t K,
                             const float* sinks, float* out, int64_t T, int64_t H, int64_t D, int64_t pos0, int64_t window, int64_t ratio, float scale) {
    DS41_BEGIN(T <= 0);
    if (D > 512) return ns_fail("ns_llm_deepseek41_attend: heads past 512");
    if (window > cap || window + K > ATT_MAXK) return ns_fail("ns_llm_deepseek41_attend: more keys than a row takes");
    // (a few rows - a decode step, a draft's check - as attend_k: enough blocks for the card)
    if (H % 8 == 0 && T >= 16) {
        // HG heads a block: the keys read once for them
        constexpr int HG = 8;
        const int nmax = (int) (window + K < ATT_MAXK ? window + K : ATT_MAXK);
        const size_t sm = (size_t) nmax * sizeof(float*) + (size_t) HG * D * sizeof(float) + (size_t) HG * nmax * sizeof(float);
        static bool raised[64] = {};
        if (sm > 48 * 1024 && !raised[g->dev & 63]) {
            NS_CU(cudaFuncSetAttribute(attend_g_k<HG>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
            raised[g->dev & 63] = true;
        }
        if (sm > 99 * 1024) return ns_fail("ns_llm_deepseek41_attend: more keys than shared memory takes");
        attend_g_k<HG><<<(unsigned) (T * (H / HG)), 32 * ATT_W, sm, g->q>>>(q, ring, cap, comp, cs, sel, K, sinks, out, H, D, pos0, window, ratio > 0 ? ratio : 1,
                                                                           scale, nmax);
    } else {
        attend_k<<<(unsigned) (T * H), 32 * ATT_W, 0, g->q>>>(q, ring, cap, comp, cs, sel, K, sinks, out, H, D, pos0, window, ratio > 0 ? ratio : 1, scale);
    }
    DS41_END
}

int ns_llm_deepseek41_engram(ns_gpu* g, float* x, const float* kv, const float* gate, int64_t T, int64_t C, float eps) {
    DS41_BEGIN(T <= 0);
    engram_k<<<(unsigned) T, 256, 0, g->q>>>(x, kv, gate, C, eps);
    DS41_END
}

}  // extern "C"
