// glm.cu: the glm5next engine's kernels (glm.h): hyper-connections, the KDA recurrence and its gates, latent attention over an
// 8-bit cache, the indexer that picks what it reads, the gated middle. After nextsycl's kernels/llm/glm5next/glm.cpp, laid
// out anew for warps. Every reduction has a fixed order, so a row gives the same bits alone and beside others.
#include "ns.h"
#include "ns_internal.hpp"
#include "glm.h"

#include <cuda_fp16.h>
#include <cmath>

extern "C" int ns_hgemm_batch(cudaStream_t s, const void* W, int64_t ldw, int64_t sw, const void* X, int64_t ldx, int64_t sx, float* Y, int64_t ldy, int64_t sy,
                              int64_t m, int64_t n, int64_t k, float alpha, int64_t batch, int64_t gq);

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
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

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ int64_t tid() { return (int64_t) blockIdx.x * blockDim.x + threadIdx.x; }

inline unsigned blocks_for(int64_t n, int64_t per) { return (unsigned) ((n + per - 1) / per); }

// ---- hyper-connections

constexpr int MIX = 24, HC_NB = 16;

// a block a (row, 1/16 of its 4 C columns): the 24 dot products and the sum of squares of its columns
__global__ void __launch_bounds__(256) hc_dots_k(const float* x, const __half* fn, float* part, int64_t n) {
    __shared__ float red[8][MIX + 1];
    const int64_t t = blockIdx.x / HC_NB, b = blockIdx.x % HC_NB, chunk = n / HC_NB;
    const float* xr = x + t * n;
    float acc[MIX + 1] = {};
    for (int64_t c = b * chunk + threadIdx.x; c < (b + 1) * chunk; c += 256) {
        const float v = xr[c];
#pragma unroll
        for (int o = 0; o < MIX; ++o) acc[o] += __half2float(fn[o * n + c]) * v;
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

// a block a row: the mixes to pre, post and comb (the 4 x 4 Sinkhorn on 16 lanes, entry dst + 4 src a lane), the streams'
// sum and its norm
__global__ void __launch_bounds__(256) hc_mix_k(const float* x, const float* part, const float* scale, const float* base, const float* nw, float* normed,
                                                float* post, float* comb, int64_t C, float eps, float hc_eps, int iters) {
    __shared__ float pre[4];
    const int64_t t = blockIdx.x;
    const int id = threadIdx.x;
    if (id < 32) {
        const int e = id & 15;
        const float* pr = part + t * HC_NB * (MIX + 1);
        const auto mix = [&](int o) {
            float v = 0.f;
            for (int b = 0; b < HC_NB; ++b) v += pr[b * (MIX + 1) + o];
            return v;
        };
        const float inv = 1.f / sqrtf(mix(MIX) / (float) (4 * C) + eps);
        if (id < 4) pre[id] = sigmoid(mix(id) * inv * scale[0] + base[id]) + hc_eps;
        else if (id < 8) post[t * 4 + id - 4] = 2.f * sigmoid(mix(id) * inv * scale[1] + base[id]);
        float c = mix(8 + e) * inv * scale[2] + base[8 + e];
        // over a source's 4 targets: the lanes 1 and 2 apart; over a target's 4 sources: 4 and 8 apart
        const auto sum = [](float v, int o) {
            v += __shfl_xor_sync(0xffffffffu, v, o);
            return v + __shfl_xor_sync(0xffffffffu, v, 2 * o);
        };
        float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        c = expf(c - m);
        c = c / sum(c, 1) + hc_eps;
        c /= hc_eps + sum(c, 4);
        for (int k = 1; k < iters; ++k) {
            c /= hc_eps + sum(c, 1);
            c /= hc_eps + sum(c, 4);
        }
        if (id < 16) comb[t * 16 + id] = c;
    }
    __syncthreads();
    const float* xr = x + t * 4 * C;
    float* y = normed + t * C;
    float s = 0.f;
    for (int64_t k = id; k < C; k += 256) {
        float v = 0.f;
        for (int i = 0; i < 4; ++i) v += pre[i] * xr[i * C + k];
        y[k] = v;
        s += v * v;
    }
    const float inv = 1.f / sqrtf(block_sum(s) / (float) C + eps);
    for (int64_t k = id; k < C; k += 256) y[k] = y[k] * inv * nw[k];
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

// ---- products and norms

// a block a row of W: its products with up to 8 rows of x
__global__ void __launch_bounds__(256) gemv_half_k(const __half* W, const float* x, float* y, int T, int64_t R, int64_t C) {
    __shared__ float red[8][8];
    const int64_t r = blockIdx.x;
    float s[8] = {};
    for (int64_t c = threadIdx.x; c < C / 4; c += 256) {
        const ushort4 h = ((const ushort4*) (W + r * C))[c];
        const float4 w = make_float4(__half2float(__ushort_as_half(h.x)), __half2float(__ushort_as_half(h.y)), __half2float(__ushort_as_half(h.z)),
                                     __half2float(__ushort_as_half(h.w)));
        for (int t = 0; t < T; ++t) {
            const float4 v = ((const float4*) (x + t * C))[c];
            // (written out: left to the compiler, the fused products may differ between the copies of an unrolled loop, and a
            // row's bits with the number of rows)
            s[t] = fmaf(w.w, v.w, fmaf(w.z, v.z, fmaf(w.y, v.y, fmaf(w.x, v.x, s[t]))));
        }
    }
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(s[t]);
        if ((threadIdx.x & 31) == 0) red[t][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if ((int) threadIdx.x < T) {
        float v = 0.f;
        for (int k = 0; k < 8; ++k) v += red[threadIdx.x][k];
        y[threadIdx.x * R + r] = v;
    }
}

// a block a tile of 32 rows of W and 32 of x, a thread an output: 32 columns of both at a time through shared memory
__global__ void __launch_bounds__(1024) gemm_f32_k(const float* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    __shared__ float ws[32][32], xs[32][32];   // (W's by column: a warp reads 32 of its rows at once, from 32 banks)
    const int a = threadIdx.x & 31, b = threadIdx.x >> 5;
    const int64_t r0 = (int64_t) blockIdx.x * 32, t0 = (int64_t) blockIdx.y * 32;
    const bool hw = r0 + b < R, hx = t0 + b < T;
    float s = 0.f;
    for (int64_t c = 0; c < C; c += 32) {
        ws[a][b] = hw ? W[(r0 + b) * C + c + a] : 0.f;
        xs[b][a] = hx ? x[(t0 + b) * C + c + a] : 0.f;
        __syncthreads();
        float v = 0.f;   // (a sum of sums: 4096 terms one after the other round too much)
#pragma unroll
        for (int k = 0; k < 32; ++k) v = fmaf(ws[k][a], xs[b][k], v);
        s += v;
        __syncthreads();
    }
    if (r0 + a < R && hx) y[(t0 + b) * R + r0 + a] = s;
}

__global__ void layer_norm_k(const float* x, const float* w, const float* b, float* y, int64_t C, float eps) {
    const int64_t r = blockIdx.x;
    const float* xr = x + r * C;
    float s = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) s += xr[c];
    const float mean = block_sum(s) / (float) C;
    s = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) s += (xr[c] - mean) * (xr[c] - mean);
    const float inv = 1.f / sqrtf(block_sum(s) / (float) C + eps);
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) y[r * C + c] = (xr[c] - mean) * inv * w[c] + b[c];
}

// ---- KDA

// a thread a channel of q, k or v (rows of x xt apart by matrix): the rows in order over a window of its last k inputs
__global__ void conv_k(const float* x, int64_t xt, const float* state, const float* w, float* out, float* state_out, int64_t T, int64_t D, int k) {
    const int64_t i = tid();
    if (i >= 3 * D) return;
    const int64_t m = i / D, c = i % D;
    const float* xc = x + m * xt * D + c;
    float win[8], cw[8];
    for (int j = 0; j < k - 1; ++j) win[j] = state[(m * (k - 1) + j) * D + c];
    for (int j = 0; j < k; ++j) cw[j] = w[i * k + j];
    for (int64_t t = 0; t < T; ++t) {
        win[k - 1] = xc[t * D];
        if (out) {
            float s = 0.f;
            for (int j = 0; j < k; ++j) s += win[j] * cw[j];
            out[(m * xt + t) * D + c] = silu(s);
        }
        for (int j = 0; j < k - 1; ++j) win[j] = win[j + 1];
    }
    for (int j = 0; j < k - 1; ++j) state_out[(m * (k - 1) + j) * D + c] = win[j];
}

// a warp a row of up to a few hundred values
__global__ void l2_norm_k(float* x, int64_t rows, int64_t n, float eps) {
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    float* xr = x + r * n;
    float s = 0.f;
    for (int64_t c = threadIdx.x & 31; c < n; c += 32) s += xr[c] * xr[c];
    const float inv = 1.f / sqrtf(warp_sum(s) + eps);
    for (int64_t c = threadIdx.x & 31; c < n; c += 32) xr[c] *= inv;
}

__global__ void kda_gate_k(float* gate, const float* dt_bias, const float* A, int64_t n, int64_t HD, int64_t D, float low) {
    const int64_t i = tid();
    if (i >= n) return;
    const int64_t c = i % HD;
    gate[i] = expf(low / (1.f + expf((gate[i] + dt_bias[c]) * A[c / D])));
}
__global__ void sigmoid_k(float* x, int64_t n) {
    const int64_t i = tid();
    if (i < n) x[i] = sigmoid(x[i]);
}

constexpr int KD = 128, KNC = 8;   // KNC value columns a warp, 4 of the 128 keys a lane

// a block: 4 warps, 32 value columns of a head (4 blocks a head); the state in registers while the rows pass.
// Global state loads/stores are staged through an XOR-swizzled [128][32] shared tile so every warp issues coalesced
// 128-byte transactions with zero shared-memory bank conflicts, preserving the exact register scan arithmetic.
__global__ void __launch_bounds__(128) kda_scan_k(const float* __restrict__ qv, const float* __restrict__ kv, const float* __restrict__ vv,
                                                  const float* __restrict__ dec, const float* __restrict__ beta, const float* __restrict__ Si,
                                                  float* __restrict__ So, float* __restrict__ o, int64_t T, int64_t H) {
    __shared__ float sm[KD][32];
    const int64_t hd = blockIdx.x >> 2;
    const int jb = (blockIdx.x & 3) * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int i0 = lane * 4, j0 = jb + warp * KNC;

    const int r_base = tid >> 3, c4 = (tid & 7) * 4;
    const float* si_base = Si + hd * KD * KD + jb + c4;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = r_base + k * 16;
        const float4 v = *reinterpret_cast<const float4*>(si_base + r * KD);
        const int xor_r = (r >> 2) ^ (r & 3);
        sm[r][c4 ^ xor_r]       = v.x;
        sm[r][(c4 + 1) ^ xor_r] = v.y;
        sm[r][(c4 + 2) ^ xor_r] = v.z;
        sm[r][(c4 + 3) ^ xor_r] = v.w;
    }
    __syncthreads();

    float col[KNC][4];
    const int c_off = warp * KNC;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = i0 + i;
        const int xor_r = lane ^ i;
#pragma unroll
        for (int n = 0; n < KNC; ++n) col[n][i] = sm[r][(c_off + n) ^ xor_r];
    }
    const float scale = 1.f / sqrtf((float) KD);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t at = (t * H + hd) * KD;
        const float4 k4 = *(const float4*) (kv + at + i0), g4 = *(const float4*) (dec + at + i0);
        const float k[4] = {k4.x, k4.y, k4.z, k4.w}, g[4] = {g4.x, g4.y, g4.z, g4.w};
        const float bt = beta[t * H + hd];
        float d[KNC];
#pragma unroll
        for (int n = 0; n < KNC; ++n) {
            d[n] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                col[n][i] *= g[i];
                d[n] += col[n][i] * k[i];
            }
        }
#pragma unroll
        for (int n = 0; n < KNC; ++n) d[n] = warp_sum(d[n]);
#pragma unroll
        for (int n = 0; n < KNC; ++n) {
            const float delta = (vv[at + j0 + n] - d[n]) * bt;
#pragma unroll
            for (int i = 0; i < 4; ++i) col[n][i] += k[i] * delta;
        }
        if (o) {
            const float4 q4 = *(const float4*) (qv + at + i0);
#pragma unroll
            for (int n = 0; n < KNC; ++n) d[n] = col[n][0] * q4.x + col[n][1] * q4.y + col[n][2] * q4.z + col[n][3] * q4.w;
#pragma unroll
            for (int n = 0; n < KNC; ++n) d[n] = warp_sum(d[n]);
            float mine = d[0];
#pragma unroll
            for (int n = 1; n < KNC; ++n) mine = lane == n ? d[n] : mine;
            if (lane < KNC) o[at + j0 + lane] = mine * scale;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = i0 + i;
        const int xor_r = lane ^ i;
#pragma unroll
        for (int n = 0; n < KNC; ++n) sm[r][(c_off + n) ^ xor_r] = col[n][i];
    }
    __syncthreads();

    float* so_base = So + hd * KD * KD + jb + c4;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = r_base + k * 16;
        const int xor_r = (r >> 2) ^ (r & 3);
        *reinterpret_cast<float4*>(so_base + r * KD) = make_float4(
            sm[r][c4 ^ xor_r], sm[r][(c4 + 1) ^ xor_r], sm[r][(c4 + 2) ^ xor_r], sm[r][(c4 + 3) ^ xor_r]);
    }
}

// a warp a (row, head)
__global__ void kda_out_k(const float* o, const float* gate, const float* w, float* y, int64_t rows, int64_t D, float eps) {
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float* xr = o + r * D;
    float s = 0.f;
    for (int64_t c = threadIdx.x & 31; c < D; c += 32) s += xr[c] * xr[c];
    const float inv = 1.f / sqrtf(warp_sum(s) / (float) D + eps);
    for (int64_t c = threadIdx.x & 31; c < D; c += 32) y[r * D + c] = xr[c] * inv * w[c] * sigmoid(gate[r * D + c]);
}

// ---- the gated middle

template<class O> __global__ void swiglu_k(const float* gate, const float* up, O* out, int64_t n, float c) {
    const int64_t i = tid();
    if (i >= n) return;
    const float v = silu(fminf(gate[i], c)) * fminf(fmaxf(up[i], -c), c);
    if constexpr (sizeof(O) == 2) out[i] = __float2half_rn(v);
    else out[i] = v;
}

// ---- latent attention

constexpr int LAT = 512, LAT_BYTES = 32 + LAT, MAXN = 2560, HG = 4;

// a thread a block of 32 values: the half scale amax / 127, then the values over the scale as it was stored
__global__ void latent_put_k(const float* x, uint8_t* rows, int64_t n) {
    const int64_t i = tid();
    if (i >= n * (LAT / 32)) return;
    const int64_t r = i / (LAT / 32), b = i % (LAT / 32);
    const float* v = x + i * 32;
    float m = 0.f;
    for (int e = 0; e < 32; ++e) m = fmaxf(m, fabsf(v[e]));
    const __half dh = __float2half_rn(m / 127.f);
    const float d = __half2float(dh), inv = d > 0.f ? 1.f / d : 0.f;
    uint8_t* row = rows + r * LAT_BYTES;
    ((__half*) row)[b] = dh;
    int8_t* q = (int8_t*) (row + 32 + b * 32);
    for (int e = 0; e < 32; ++e) q[e] = (int8_t) fminf(fmaxf(rintf(v[e] * inv), -127.f), 127.f);
}

// a block a (row, 4 heads), so that a cell read from the cache serves 4: warp w takes cells w, w + 8 ..., a lane 16 of their 512
// values. The scores, their softmax, the weighted cells; the warps' sums put together in shared memory
__global__ void __launch_bounds__(256) attend_k(const float* qa, const uint8_t* cache, float* u, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                                                const int32_t* cnt, int64_t K) {
    __shared__ float sc[HG * MAXN];
    __shared__ float red[2][HG][8];
    const int64_t t = blockIdx.x / (H / HG), h0 = (blockIdx.x % (H / HG)) * HG, p = pos0 + t;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ns = cnt ? cnt[t] : -1;
    const int64_t tail = 4 * ((p + 1) / 4);
    const int n = (int) (ns < 0 ? p + 1 : 4 * (int64_t) ns + (p + 1 - tail));
    const auto load = [&](int i, float (&v)[16]) {
        const int64_t c = ns < 0 ? i : i < 4 * ns ? 4 * (int64_t) sel[t * K + i / 4] + i % 4 : tail + (i - 4 * ns);
        const uint8_t* row = cache + c * LAT_BYTES;
        const float d = __half2float(((const __half*) row)[lane >> 1]);
        const int4 q = ((const int4*) (row + 32))[lane];
        const int x[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int e = 0; e < 16; ++e) v[e] = d * (float) (int8_t) (x[e >> 2] >> (8 * (e & 3)));
    };
    float a[HG][16];
#pragma unroll
    for (int h = 0; h < HG; ++h) {
        const float4* r = (const float4*) (qa + (t * H + h0 + h) * LAT + lane * 16);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float4 v = r[e];
            a[h][4 * e] = v.x; a[h][4 * e + 1] = v.y; a[h][4 * e + 2] = v.z; a[h][4 * e + 3] = v.w;
        }
    }
    float mx[HG], v[16];
#pragma unroll
    for (int h = 0; h < HG; ++h) mx[h] = -INFINITY;
    for (int i = w; i < n; i += 8) {
        load(i, v);
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            float d = 0.f;
#pragma unroll
            for (int e = 0; e < 16; ++e) d += a[h][e] * v[e];
            d = warp_sum(d) * scale;
            if (lane == 0) sc[h * MAXN + i] = d;
            mx[h] = fmaxf(mx[h], d);
        }
    }
    if (lane == 0)
        for (int h = 0; h < HG; ++h) red[0][h][w] = mx[h];
    __syncthreads();
#pragma unroll
    for (int h = 0; h < HG; ++h) {
        mx[h] = red[0][h][0];
        for (int k = 1; k < 8; ++k) mx[h] = fmaxf(mx[h], red[0][h][k]);
    }
    float sum[HG];
#pragma unroll
    for (int h = 0; h < HG; ++h) {
        sum[h] = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) a[h][e] = 0.f;
    }
    for (int i = w; i < n; i += 8) {
        load(i, v);
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            const float q = expf(sc[h * MAXN + i] - mx[h]);
            sum[h] += q;
#pragma unroll
            for (int e = 0; e < 16; ++e) a[h][e] += q * v[e];
        }
    }
    if (lane == 0)
        for (int h = 0; h < HG; ++h) red[1][h][w] = sum[h];
    // the 8 warps' sums by halves, over the scores' memory (read by all now)
#pragma unroll
    for (int k = 4; k > 0; k >>= 1) {
        __syncthreads();
        if (w >= k && w < 2 * k) {
#pragma unroll
            for (int h = 0; h < HG; ++h)
#pragma unroll
                for (int e = 0; e < 16; ++e) sc[((w - k) * HG + h) * LAT + lane * 16 + e] = a[h][e];
        }
        __syncthreads();
        if (w < k) {
#pragma unroll
            for (int h = 0; h < HG; ++h)
#pragma unroll
                for (int e = 0; e < 16; ++e) a[h][e] += sc[(w * HG + h) * LAT + lane * 16 + e];
        }
    }
    if (w == 0) {
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            float s = 0.f;
            for (int k = 0; k < 8; ++k) s += red[1][h][k];
            float4* r = (float4*) (u + (t * H + h0 + h) * LAT + lane * 16);
#pragma unroll
            for (int e = 0; e < 4; ++e) r[e] = make_float4(a[h][4 * e] / s, a[h][4 * e + 1] / s, a[h][4 * e + 2] / s, a[h][4 * e + 3] / s);
        }
    }
}

// The same for a prompt's rows, on the tensor cores (half operands, float sums). A block a row, a warp 8 heads of its 64: the cells
// go through shared memory 16 at a time (as half, a row's 16-byte chunks swizzled so that 8 rows' reads meet no bank twice);
// their scores, the softmax against the largest score so far - the sums are scaled down when a larger one comes - and the
// weighted cells, read transposed. The heads' vectors and the sums stay in registers
constexpr int TILE = 16;

__device__ __forceinline__ void ldm(uint32_t (&r)[4], const void* smem) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldm_trans(uint32_t (&r)[4], const void* smem) {
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
// c [16][8] += a [16][16] . b [8][16]^T
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t halves(float a, float b) {
    return (uint32_t) __half_as_ushort(__float2half_rn(a)) | (uint32_t) __half_as_ushort(__float2half_rn(b)) << 16;
}

constexpr int QSH_STR = LAT / 2 + 4;   // 260 words: 8 heads x 4 lanes -> 32 distinct banks (zero conflicts)
constexpr size_t ATTEND_MANY_SMEM = (size_t) TILE * (LAT / 2) * 4 + (size_t) 8 * 8 * TILE * 2 + (size_t) 8 * 8 * QSH_STR * 4;

__global__ void __launch_bounds__(256, 1) attend_many_k(const float* qa, const uint8_t* cache, float* u, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                                                        const int32_t* cnt, int64_t K) {
    extern __shared__ __align__(16) uint8_t sm_raw[];
    uint32_t (*cell)[LAT / 2] = reinterpret_cast<uint32_t (*)[LAT / 2]>(sm_raw);
    __half (*ps)[8][TILE] = reinterpret_cast<__half (*)[8][TILE]>(sm_raw + (size_t) TILE * (LAT / 2) * 4);
    uint32_t (*qsh)[8][QSH_STR] = reinterpret_cast<uint32_t (*)[8][QSH_STR]>(sm_raw + (size_t) TILE * (LAT / 2) * 4 + (size_t) 8 * 8 * TILE * 2);
    const int64_t t = blockIdx.x / (H / 64), p = pos0 + t;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, j = (lane & 3) * 2, q4 = lane & 3;
    const int64_t h0 = (blockIdx.x % (H / 64)) * 64 + w * 8;
    const int ns = cnt ? cnt[t] : -1;
    const int64_t tail = 4 * ((p + 1) / 4);
    const int n = (int) (ns < 0 ? p + 1 : 4 * (int64_t) ns + (p + 1 - tail));
    constexpr int E = LAT / 16;
    float acc[E][4];
    {
        const float* r = qa + (t * H + h0 + g) * LAT + j;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            qsh[w][g][8 * e + q4] = halves(r[16 * e], r[16 * e + 1]);
            qsh[w][g][8 * e + 4 + q4] = halves(r[16 * e + 8], r[16 * e + 9]);
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[e][k] = 0.f;
        }
    }
    // heads j and j + 1 of the warp's: the largest score yet, and this lane's part of the sum
    float m0 = -INFINITY, m1 = -INFINITY, s0 = 0.f, s1 = 0.f;
    for (int at = 0; at < n; at += TILE) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b = threadIdx.x * 2 + k, r = b >> 5, ch = b & 31, i = at + r;   // 16 values of cell r: two chunks
            uint32_t v[8] = {};
            if (i < n) {
                const int64_t c = ns < 0 ? i : i < 4 * ns ? 4 * (int64_t) sel[t * K + i / 4] + i % 4 : tail + (i - 4 * ns);
                const uint8_t* row = cache + c * LAT_BYTES;
                const float d = __half2float(((const __half*) row)[ch >> 1]);
                const int4 z = ((const int4*) (row + 32))[ch];
                const int x[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int y = x[e >> 1] >> (16 * (e & 1));
                    v[e] = halves(d * (float) (int8_t) y, d * (float) (int8_t) (y >> 8));
                }
            }
            *(uint4*) &cell[r][((2 * ch) ^ (r & 7)) * 4] = make_uint4(v[0], v[1], v[2], v[3]);
            *(uint4*) &cell[r][((2 * ch + 1) ^ (r & 7)) * 4] = make_uint4(v[4], v[5], v[6], v[7]);
        }
        __syncthreads();
        float c[4] = {0.f, 0.f, 0.f, 0.f};   // cells g and g + 8, heads j and j + 1
        uint32_t a[4];
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int r = lane & 15, ch = 2 * e + (lane >> 4);
            ldm(a, &cell[r][(ch ^ (r & 7)) * 4]);
            mma(c, a, qsh[w][g][8 * e + q4], qsh[w][g][8 * e + 4 + q4]);
        }
        const bool in0 = at + g < n, in1 = at + g + 8 < n;
        c[0] = in0 ? c[0] * scale : -INFINITY;
        c[1] = in0 ? c[1] * scale : -INFINITY;
        c[2] = in1 ? c[2] * scale : -INFINITY;
        c[3] = in1 ? c[3] * scale : -INFINITY;
        float n0 = fmaxf(c[0], c[2]), n1 = fmaxf(c[1], c[3]);
#pragma unroll
        for (int o = 16; o > 2; o >>= 1) {
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, o));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, o));
        }
        n0 = fmaxf(n0, m0);
        n1 = fmaxf(n1, m1);
        if (__any_sync(0xffffffffu, n0 > m0 || n1 > m1)) {
            const float f0 = expf(m0 - n0), f1 = expf(m1 - n1);
            s0 *= f0;
            s1 *= f1;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                acc[e][0] *= f0;
                acc[e][1] *= f1;
                acc[e][2] *= f0;
                acc[e][3] *= f1;
            }
            m0 = n0;
            m1 = n1;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = expf(c[k] - (k & 1 ? m1 : m0));
        ps[w][j][g] = __float2half_rn(c[0]);
        ps[w][j + 1][g] = __float2half_rn(c[1]);
        ps[w][j][g + 8] = __float2half_rn(c[2]);
        ps[w][j + 1][g + 8] = __float2half_rn(c[3]);
        s0 += c[0] + c[2];
        s1 += c[1] + c[3];
        __syncwarp();
        const uint32_t b0 = *(const uint32_t*) &ps[w][g][j], b1 = *(const uint32_t*) &ps[w][g][j + 8];
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int r = (lane & 7) + 8 * (lane >> 4), ch = 2 * e + ((lane >> 3) & 1);
            ldm_trans(a, &cell[r][(ch ^ (r & 7)) * 4]);
            mma(acc[e], a, b0, b1);
        }
    }
#pragma unroll
    for (int o = 16; o > 2; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    float* r = u + (t * H + h0 + j) * LAT + g;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        r[16 * e] = acc[e][0] / s0;
        r[LAT + 16 * e] = acc[e][1] / s1;
        r[16 * e + 8] = acc[e][2] / s0;
        r[LAT + 16 * e + 8] = acc[e][3] / s1;
    }
}

// ---- the indexer

__global__ void idx_pool_k(const float* ring, const float* ik, const float* ig, const __half* ape, float* pooled, int64_t pos0, int64_t j0, int64_t n, int64_t D) {
    const int64_t i = tid();
    if (i >= n * D) return;
    const int64_t j = j0 + i / D, c = i % D;
    float lg[4], kv[4], mx = -INFINITY;
    for (int m = 0; m < 4; ++m) {
        const int64_t p = 4 * j + m;
        kv[m] = p >= pos0 ? ik[(p - pos0) * D + c] : ring[(p % 8) * 2 * D + c];
        lg[m] = (p >= pos0 ? ig[(p - pos0) * D + c] : ring[(p % 8) * 2 * D + D + c]) + __half2float(ape[m * D + c]);
        mx = fmaxf(mx, lg[m]);
    }
    float s = 0.f, acc = 0.f;
    for (int m = 0; m < 4; ++m) {
        const float e = expf(lg[m] - mx);
        s += e;
        acc += e * kv[m];
    }
    pooled[j * D + c] = acc / s;
}
__global__ void idx_ring_k(float* ring, const float* ik, const float* ig, int64_t pos0, int64_t first, int64_t n, int64_t D) {
    const int64_t i = tid();
    if (i >= n * D) return;
    const int64_t p = first + i / D, c = i % D;
    ring[(p % 8) * 2 * D + c] = ik[(p - pos0) * D + c];
    ring[(p % 8) * 2 * D + D + c] = ig[(p - pos0) * D + c];
}

// a block a (row, 256 pools), a thread a pool; the row's queries in shared memory
__global__ void __launch_bounds__(256) idx_score_k(const float* iq, const float* w, const float* pooled, float* score, int H, int D, int64_t n, int64_t ld, int64_t pos0) {
    __shared__ float4 q[1024];
    const int64_t t = blockIdx.y, j = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const float4* qr = (const float4*) (iq + t * H * D);
    for (int i = threadIdx.x; i < H * D / 4; i += 256) q[i] = qr[i];
    __syncthreads();
    if (j >= n) return;
    float s = -INFINITY;
    if (j < (pos0 + t + 1) / 4) {
        float d[32] = {};
        const float4* k = (const float4*) (pooled + j * D);
        for (int c = 0; c < D / 4; ++c) {
            const float4 v = k[c];
#pragma unroll
            for (int h = 0; h < 32; ++h) {
                if (h < H) {
                    const float4 a = q[h * (D / 4) + c];
                    d[h] += a.x * v.x + a.y * v.y + a.z * v.z + a.w * v.w;
                }
            }
        }
        s = 0.f;
        for (int h = 0; h < H; ++h) s += fmaxf(d[h], 0.f) * w[t * H + h];
    }
    score[t * ld + j] = s;
}

// a block a row: the K-th largest key by 8 bits at a time from the top (counts over the threads' own runs of places), then
// the places above it and the first of its equals, written in order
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

__global__ void combine_k(float* y, const float* rows, const int32_t* tp, const int32_t* ent, const float* w, int64_t C) {
    const int64_t t = blockIdx.x;
    for (int64_t k = threadIdx.x; k < C; k += blockDim.x) {
        float s = 0.f;
        for (int j = tp[t]; j < tp[t + 1]; ++j) s += w[j] * rows[(int64_t) ent[j] * C + k];
        y[t * C + k] += s;
    }
}

}  // namespace

#define GLM_BEGIN(empty) NS_TRY NS_CU(cudaSetDevice(g->dev)); if (empty) return 0
#define GLM_END NS_LAUNCH_CHECK(); return 0; NS_CATCH

extern "C" {

int64_t ns_llm_glm5next_hc_part(void) { return HC_NB * (MIX + 1); }

int ns_llm_glm5next_hc_pre(ns_gpu* g, const float* x, const void* fn, const float* scale, const float* base, const float* nw, float* normed, float* post,
                           float* comb, float* part, int64_t T, int64_t C, float eps, float hc_eps, int iters) {
    GLM_BEGIN(T <= 0);
    if (C % 64 != 0) return ns_fail("ns_llm_glm5next_hc_pre: the width a multiple of 64");
    hc_dots_k<<<(unsigned) (T * HC_NB), 256, 0, g->q>>>(x, (const __half*) fn, part, 4 * C);
    NS_LAUNCH_CHECK();
    hc_mix_k<<<(unsigned) T, 256, 0, g->q>>>(x, part, scale, base, nw, normed, post, comb, C, eps, hc_eps, iters);
    GLM_END
}

int ns_llm_glm5next_hc_post(ns_gpu* g, const float* y, const float* x, const float* post, const float* comb, float* out, int64_t T, int64_t C) {
    GLM_BEGIN(T <= 0);
    hc_post_k<<<blocks_for(T * C, 256), 256, 0, g->q>>>(y, x, post, comb, out, T, C);
    GLM_END
}

int ns_llm_glm5next_hc_mean(ns_gpu* g, const float* x, float* y, int64_t T, int64_t C) {
    GLM_BEGIN(T <= 0);
    hc_mean_k<<<blocks_for(T * C, 256), 256, 0, g->q>>>(x, y, T, C);
    GLM_END
}

int ns_llm_glm5next_gemv_half(ns_gpu* g, const void* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    GLM_BEGIN(T <= 0);
    if (T > 8 || C % 4 != 0) return ns_fail("ns_llm_glm5next_gemv_half: up to 8 rows of a multiple of 4 values");
    gemv_half_k<<<(unsigned) R, 256, 0, g->q>>>((const __half*) W, x, y, (int) T, R, C);
    GLM_END
}

int ns_llm_glm5next_gemm_f32(ns_gpu* g, const float* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    GLM_BEGIN(T <= 0);
    if (C % 32 != 0) return ns_fail("ns_llm_glm5next_gemm_f32: the columns a multiple of 32");
    gemm_f32_k<<<dim3(blocks_for(R, 32), blocks_for(T, 32)), 1024, 0, g->q>>>(W, x, y, T, R, C);
    GLM_END
}

// (the prompt products' half GEMM, a product a head)
int ns_llm_glm5next_heads(ns_gpu* g, const void* W, const void* x, float* y, int64_t T, int64_t H, int64_t R, int64_t C) {
    GLM_BEGIN(T <= 0);
    if (int r = ns_hgemm_batch(g->q, W, C, R * C, x, H * C, C, y, H * R, R, T, R, C, 1.f, H, 1)) return r;
    GLM_END
}

int ns_llm_glm5next_layer_norm(ns_gpu* g, const float* x, const float* w, const float* b, float* y, int64_t T, int64_t C, float eps) {
    GLM_BEGIN(T <= 0);
    layer_norm_k<<<(unsigned) T, 128, 0, g->q>>>(x, w, b, y, C, eps);
    GLM_END
}

int ns_llm_glm5next_conv(ns_gpu* g, const float* x, int64_t xt, const float* state, const float* w, float* out, float* state_out, int64_t T, int64_t D, int k) {
    GLM_BEGIN(T <= 0);
    // (the new state may go over the old one: a thread has read its column before it writes it)
    if (k < 2 || k > 8 || T > xt) return ns_fail("ns_llm_glm5next_conv: 2 to 8 taps, no more rows than their stride");
    conv_k<<<blocks_for(3 * D, 256), 256, 0, g->q>>>(x, xt, state, w, out, state_out, T, D, k);
    GLM_END
}

int ns_llm_glm5next_l2_norm(ns_gpu* g, float* x, int64_t rows, int64_t n, float eps) {
    GLM_BEGIN(rows <= 0);
    l2_norm_k<<<blocks_for(rows, 4), 128, 0, g->q>>>(x, rows, n, eps);
    GLM_END
}

int ns_llm_glm5next_kda_gate(ns_gpu* g, float* gate, const float* dt_bias, const float* A, float* beta, int64_t T, int64_t H, int64_t D, float low) {
    GLM_BEGIN(T <= 0);
    kda_gate_k<<<blocks_for(T * H * D, 256), 256, 0, g->q>>>(gate, dt_bias, A, T * H * D, H * D, D, low);
    NS_LAUNCH_CHECK();
    sigmoid_k<<<blocks_for(T * H, 64), 64, 0, g->q>>>(beta, T * H);
    GLM_END
}

int ns_llm_glm5next_kda_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* decay, const float* beta, const float* S_in, float* S_out,
                             float* o, int64_t T, int64_t H) {
    GLM_BEGIN(T <= 0);
    kda_scan_k<<<(unsigned) (4 * H), 128, 0, g->q>>>(q, k, v, decay, beta, S_in, S_out, o, T, H);
    GLM_END
}

int ns_llm_glm5next_kda_out(ns_gpu* g, const float* o, const float* gate, const float* w, float* y, int64_t T, int64_t H, int64_t D, float eps) {
    GLM_BEGIN(T <= 0);
    kda_out_k<<<blocks_for(T * H, 4), 128, 0, g->q>>>(o, gate, w, y, T * H, D, eps);
    GLM_END
}

int ns_llm_glm5next_swiglu(ns_gpu* g, const float* gate, const float* up, float* out, int64_t n, float c) {
    GLM_BEGIN(n <= 0);
    swiglu_k<float><<<blocks_for(n, 256), 256, 0, g->q>>>(gate, up, out, n, c);
    GLM_END
}
int ns_llm_glm5next_swiglu_half(ns_gpu* g, const float* gate, const float* up, void* out, int64_t n, float c) {
    GLM_BEGIN(n <= 0);
    swiglu_k<__half><<<blocks_for(n, 256), 256, 0, g->q>>>(gate, up, (__half*) out, n, c);
    GLM_END
}

int64_t ns_llm_glm5next_latent_bytes(void) { return LAT_BYTES; }
int ns_llm_glm5next_latent_put(ns_gpu* g, const float* x, void* rows, int64_t n) {
    GLM_BEGIN(n <= 0);
    latent_put_k<<<blocks_for(n * (LAT / 32), 128), 128, 0, g->q>>>(x, (uint8_t*) rows, n);
    GLM_END
}

int64_t ns_llm_glm5next_attend_max(void) { return MAXN; }
int ns_llm_glm5next_attend(ns_gpu* g, const float* qa, const void* cache, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                           const int32_t* cnt, int64_t K) {
    GLM_BEGIN(T <= 0);
    if (H % HG != 0) return ns_fail("ns_llm_glm5next_attend: a multiple of 4 heads");
    if (!cnt && pos0 + T > MAXN) return ns_fail("ns_llm_glm5next_attend: rows past 2560 positions need the indexer's selection");
    if (cnt && 4 * K + 3 > MAXN) return ns_fail("ns_llm_glm5next_attend: too many pools a row");
    attend_k<<<(unsigned) (T * (H / HG)), 256, 0, g->q>>>(qa, (const uint8_t*) cache, u, H, pos0, scale, sel, cnt, K);
    GLM_END
}

int ns_llm_glm5next_attend_many(ns_gpu* g, const float* qa, const void* cache, float* u, int64_t T, int64_t H, int64_t pos0, float scale, const int32_t* sel,
                                const int32_t* cnt, int64_t K) {
    GLM_BEGIN(T <= 0);
    if (H % 64 != 0) return ns_fail("ns_llm_glm5next_attend_many: a multiple of 64 heads");
    static bool sized[64] = {};
    if (!sized[g->dev & 63]) {
        NS_CU(cudaFuncSetAttribute(attend_many_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ATTEND_MANY_SMEM));
        sized[g->dev & 63] = true;
    }
    attend_many_k<<<(unsigned) (T * (H / 64)), 256, ATTEND_MANY_SMEM, g->q>>>(qa, (const uint8_t*) cache, u, H, pos0, scale, sel, cnt, K);
    GLM_END
}

int ns_llm_glm5next_idx_pool(ns_gpu* g, float* ring, const float* ik, const float* ig, const void* ape, float* pooled, int64_t pos0, int64_t T, int64_t D) {
    GLM_BEGIN(T <= 0);
    const int64_t j0 = pos0 / 4, n = (pos0 + T) / 4 - j0;
    if (n > 0) idx_pool_k<<<blocks_for(n * D, 256), 256, 0, g->q>>>(ring, ik, ig, (const __half*) ape, pooled, pos0, j0, n, D);
    NS_LAUNCH_CHECK();
    const int64_t first = T > 8 ? pos0 + T - 8 : pos0;
    idx_ring_k<<<blocks_for((pos0 + T - first) * D, 256), 256, 0, g->q>>>(ring, ik, ig, pos0, first, pos0 + T - first, D);
    GLM_END
}

int ns_llm_glm5next_idx_score(ns_gpu* g, const float* iq, const float* w, const float* pooled, float* score, int64_t T, int64_t H, int64_t D, int64_t n,
                              int64_t ld, int64_t pos0) {
    GLM_BEGIN(T <= 0 || n <= 0);
    if (H > 32 || D % 4 != 0 || H * D > 4096 || T > 65535) return ns_fail("ns_llm_glm5next_idx_score: up to 32 heads of 128 values");
    idx_score_k<<<dim3(blocks_for(n, 256), (unsigned) T), 256, 0, g->q>>>(iq, w, pooled, score, (int) H, (int) D, n, ld, pos0);
    GLM_END
}

int ns_llm_glm5next_topk(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K) {
    GLM_BEGIN(T <= 0);
    if (n < K) return ns_fail("ns_llm_glm5next_topk: fewer values than asked for");
    topk_k<<<(unsigned) T, TKT, 0, g->q>>>(score, sel, n, ld, K);
    GLM_END
}

int ns_llm_glm5next_combine(ns_gpu* g, float* y, const float* rows, const int32_t* tp, const int32_t* ent, const float* w, int64_t T, int64_t C) {
    GLM_BEGIN(T <= 0);
    combine_k<<<(unsigned) T, 256, 0, g->q>>>(y, rows, tp, ent, w, C);
    GLM_END
}

}  // extern "C"
