// nh.cu: the nemotronh engine's own kernels (nh.h) - what Nemotron-H has that the shared ones do not: the Mamba-2
// mixer's conv (with its bias), its scan and its gated group norm, relu^2 for the experts, attention without positions
// (head 128) against a half cache, and the small passes between the products (RMS norm, residual add, the router's
// float32 product, the MoE combine). After llama.cpp's nemotron-h / mamba-base graphs and ggml's ssm_conv / ssm_scan.
// Plain kernels on purpose (one thread block a unit of work, no tiling): first it has to be right.
#include "ns.h"
#include "ns_internal.hpp"
#include "nh.h"

#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cfloat>
#include <vector>
#include <string>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>

namespace {

constexpr int WG = 256;

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a block's sum, every thread getting it (blockDim.x a multiple of 32, at most 1024)
__device__ float block_sum(float v) {
    __shared__ float s[32];
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += s[i];
    return t;
}

__device__ float block_max(float v) {
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s[w] = v;
    __syncthreads();
    float t = s[0];
    for (int i = 1; i < nw; ++i) t = fmaxf(t, s[i]);
    return t;
}

// a thread a channel: its k-1 inputs before, then the rows in order (the state's last k-1 written back)
__global__ void conv_k(const float* x, int64_t xs, float* state, const float* w, const float* b, float* out, int64_t T, int64_t C, int k) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float win[8];
    for (int j = 0; j < k - 1; ++j) win[j] = state[j * C + c];
    const float bias = b ? b[c] : 0.0f;
    for (int64_t t = 0; t < T; ++t) {
        win[k - 1] = x[t * xs + c];
        float s = bias;
        for (int j = 0; j < k; ++j) s += win[j] * w[c * k + j];
        out[t * C + c] = s / (1.0f + __expf(-s));
        for (int j = 0; j < k - 1; ++j) win[j] = win[j + 1];
    }
    for (int j = 0; j < k - 1; ++j) state[j * C + c] = win[j];
}

// a block a (head, p): its threads the state's N values; the rows in order, C . S reduced over the block
__global__ void ssm_k(const float* xbc, int64_t xs, const float* dt, int64_t dts, const float* dt_bias, const float* A, const float* Dp, float* S, float* y,
                      int64_t T, int64_t H, int64_t P, int64_t N, int64_t G) {
    const int64_t hp = blockIdx.x, h = hp / P, p = hp % P, gr = h / (H / G);
    const int n = threadIdx.x;
    const int64_t xd = H * P;
    float* sp = S + (h * P + p) * N;
    float s = n < N ? sp[n] : 0.0f;
    const float a = A[h], dd = Dp[h], bias = dt_bias[h];
    for (int64_t t = 0; t < T; ++t) {
        const float* row = xbc + t * xs;
        float d = dt[t * dts + h] + bias;
        d = d <= 20.0f ? log1pf(expf(d)) : d;
        const float dA = expf(d * a);
        const float xv = row[h * P + p];
        float part = 0.0f;
        if (n < N) {
            s = s * dA + row[xd + gr * N + n] * (xv * d);
            part = s * row[xd + G * N + gr * N + n];
        }
        const float acc = block_sum(part);
        if (n == 0) y[t * xd + h * P + p] = acc + dd * xv;
    }
    if (n < N) sp[n] = s;
}

// the scan for decode rows (N = 128): a warp a (head, p), its 128 state values four a lane in registers, the dot with C
// by shuffles - no block-wide sums (ssm_k's two barriers a row cost more than the row's arithmetic at T = 1)
__global__ void __launch_bounds__(256) ssm_warp_k(const float* xbc, int64_t xs, const float* dt, int64_t dts, const float* dt_bias, const float* A, const float* Dp,
                                                   float* S, float* y, int64_t T, int64_t H, int64_t P, int64_t G) {
    constexpr int N = 128;
    const int64_t hp = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (hp >= H * P) return;
    const int lane = threadIdx.x & 31;
    const int64_t h = hp / P, gr = h / (H / G), xd = H * P;
    float* sp = S + hp * N;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = sp[lane + 32 * i];
    const float a = A[h], dd = Dp[h], bias = dt_bias[h];
    for (int64_t t = 0; t < T; ++t) {
        const float* row = xbc + t * xs;
        float d = dt[t * dts + h] + bias;
        d = d <= 20.0f ? log1pf(expf(d)) : d;
        const float dA = expf(d * a);
        const float xv = row[hp];
        const float* B = row + xd + gr * N;
        const float* C = row + xd + G * N + gr * N;
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int n = lane + 32 * i;
            s[i] = s[i] * dA + B[n] * (xv * d);
            part += s[i] * C[n];
        }
        part = warp_sum(part);
        if (lane == 0) y[t * xd + hp] = part + dd * xv;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sp[lane + 32 * i] = s[i];
}

// the scan for prompt rows: a block a head (P = 64 p, N = 128), 256 threads: thread (p, q) holds 32 of the state's N values of
// its p in registers; B, C, x and the decays of 16 rows at a time in shared memory; the dot with C is reduced over the four threads
// of a p by shuffles (no block-wide sums in the recurrence)
constexpr int TT = 16;
__global__ void __launch_bounds__(256) ssm_tile_k(const float* xbc, int64_t xs, const float* dt, int64_t dts, const float* dt_bias, const float* A, const float* Dp, float* S, float* y,
                                                   int64_t T, int64_t H, int64_t G) {
    constexpr int P = 64, N = 128;
    __shared__ float sB[TT][N], sC[TT][N], sx[TT][P], sd[TT], sa[TT];
    const int64_t h = blockIdx.x, gr = h / (H / G), xd = H * P;
    const int tid = threadIdx.x, p = tid >> 2, q = tid & 3;
    float* sp = S + (h * P + p) * N + q * 32;
    float s[32];
    for (int i = 0; i < 32; ++i) s[i] = sp[i];
    const float a = A[h], dd = Dp[h], bias = dt_bias[h];
    for (int64_t t0 = 0; t0 < T; t0 += TT) {
        const int tn = (int) min((int64_t) TT, T - t0);
        __syncthreads();
        for (int i = tid; i < tn * N; i += 256) {
            const int r = i / N, n = i % N;
            const float* row = xbc + (t0 + r) * xs;
            sB[r][n] = row[xd + gr * N + n];
            sC[r][n] = row[xd + G * N + gr * N + n];
        }
        for (int i = tid; i < tn * P; i += 256) sx[i / P][i % P] = xbc[(t0 + i / P) * xs + h * P + i % P];
        if (tid < tn) {
            float d = dt[(t0 + tid) * dts + h] + bias;
            d = d <= 20.0f ? log1pf(expf(d)) : d;
            sd[tid] = d;
            sa[tid] = expf(d * a);
        }
        __syncthreads();
        for (int r = 0; r < tn; ++r) {
            const float xv = sx[r][p], xdt = xv * sd[r], dA = sa[r];
            const float4* bp = reinterpret_cast<const float4*>(&sB[r][q * 32]);
            const float4* cp = reinterpret_cast<const float4*>(&sC[r][q * 32]);
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 bv = bp[i], cv = cp[i];
                s[4 * i + 0] = __fmaf_rn(bv.x, xdt, s[4 * i + 0] * dA);
                s[4 * i + 1] = __fmaf_rn(bv.y, xdt, s[4 * i + 1] * dA);
                s[4 * i + 2] = __fmaf_rn(bv.z, xdt, s[4 * i + 2] * dA);
                s[4 * i + 3] = __fmaf_rn(bv.w, xdt, s[4 * i + 3] * dA);
                part = __fmaf_rn(s[4 * i + 0], cv.x, part);
                part = __fmaf_rn(s[4 * i + 1], cv.y, part);
                part = __fmaf_rn(s[4 * i + 2], cv.z, part);
                part = __fmaf_rn(s[4 * i + 3], cv.w, part);
            }
            part += __shfl_xor_sync(0xffffffffu, part, 1);
            part += __shfl_xor_sync(0xffffffffu, part, 2);
            if (q == 0) sx[r][p] = part + dd * xv;
        }
        __syncthreads();
        for (int i = tid; i < tn * P; i += 256) y[(t0 + i / P) * xd + h * P + i % P] = sx[i / P][i % P];
    }
    for (int i = 0; i < 32; ++i) sp[i] = s[i];
}

// a block a (row, group of `group` channels)
__global__ void gated_norm_k(const float* y, const float* z, int64_t zs, const float* w, float* out, int64_t C, int64_t group, float eps) {
    const int64_t ng = C / group, t = blockIdx.x / ng, gi = blockIdx.x % ng;
    const float* yr = y + t * C + gi * group;
    const float* zr = z + t * zs + gi * group;
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < group; i += blockDim.x) {
        const float zv = zr[i];
        const float v = yr[i] * (zv / (1.0f + expf(-zv)));
        ss += v * v;
    }
    ss = block_sum(ss);
    const float inv = rsqrtf(ss / (float) group + eps);
    float* o = out + t * C + gi * group;
    for (int64_t i = threadIdx.x; i < group; i += blockDim.x) {
        const float zv = zr[i];
        o[i] = yr[i] * (zv / (1.0f + expf(-zv))) * inv * w[gi * group + i];
    }
}

__global__ void relu2_k(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = fmaxf(x[i], 0.0f);
        x[i] = v * v;
    }
}

__global__ void kv_store_k(const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap, int64_t p0, __half* ko, __half* vo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * Hkv * D) return;
    const int64_t d = i % D, h = (i / D) % Hkv, t = i / (D * Hkv);
    const int64_t at = (h * cap + p0 + t) * D + d;
    ko[at] = __float2half_rn(k[t * ks + h * D + d]);
    vo[at] = __float2half_rn(v[t * vs + h * D + d]);
}

constexpr int ATT_KEYS = 12288;   // 48 KiB of scores

// a block (128 threads) a (row, query head): the scores of the keys it may see in shared memory, softmax, the values
__global__ void attn_k(const float* q, int64_t qs, const __half* kc, const __half* vc, int64_t Hq, int64_t Hkv, int64_t cap, int64_t p0, float* out) {
    constexpr int D = 128;
    extern __shared__ float sc[];
    __shared__ float qv[D];
    const int64_t r = blockIdx.x / Hq, hq = blockIdx.x % Hq, hk = hq / (Hq / Hkv);
    const int64_t kv = p0 + r + 1;
    const float scale = rsqrtf((float) D);
    qv[threadIdx.x] = q[r * qs + hq * D + threadIdx.x] * scale;
    __syncthreads();
    const __half* kb = kc + hk * cap * D;
    const __half* vb = vc + hk * cap * D;
    float mx = -INFINITY;
    for (int64_t j = threadIdx.x; j < kv; j += blockDim.x) {
        float d = 0.0f;
        for (int i = 0; i < D; ++i) d += qv[i] * __half2float(kb[j * D + i]);
        sc[j] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx);
    float sum = 0.0f;
    for (int64_t j = threadIdx.x; j < kv; j += blockDim.x) {
        const float e = expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = block_sum(sum);
    __syncthreads();
    float acc = 0.0f;
    for (int64_t j = 0; j < kv; ++j) acc += sc[j] * __half2float(vb[j * D + threadIdx.x]);
    out[(r * Hq + hq) * D + threadIdx.x] = acc / sum;
}

__global__ void rms_k(const float* x, const float* w, float* y, int64_t C, float eps) {
    const float* xr = x + (int64_t) blockIdx.x * C;
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < C; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    const float inv = rsqrtf(ss / (float) C + eps);
    float* yr = y + (int64_t) blockIdx.x * C;
    for (int64_t i = threadIdx.x; i < C; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

// y = rms_norm(x += a) * w, a block a row: the residual add and the next layer's norm in one kernel (decode)
__global__ void add_rms_k(float* x, const float* a, const float* w, float* y, int64_t C, float eps) {
    float* xr = x + (int64_t) blockIdx.x * C;
    const float* ar = a + (int64_t) blockIdx.x * C;
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < C; i += blockDim.x) {
        const float v = xr[i] + ar[i];
        xr[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss);
    const float inv = rsqrtf(ss / (float) C + eps);
    float* yr = y + (int64_t) blockIdx.x * C;
    for (int64_t i = threadIdx.x; i < C; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

__global__ void add_k(float* y, const float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

// Tiled FP32 GEMM for prompt passes (T >= 16): y[T][R] = x[T][C] . W[R][C]^T without opening cuBLAS.
// 64 x 64 output tile, BK=16, 256 threads (16 x 16 grid of 4 x 4 register tiles), zero bank conflicts.
__global__ void __launch_bounds__(256, 2) gemm_f32_k(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                                     int64_t T, int64_t R, int64_t C) {
    constexpr int GM = 64, GN = 64, GK = 16;
    __shared__ float xs[GK][GM + 1];
    __shared__ float ws[GK][GN + 1];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int64_t t0 = (int64_t) blockIdx.y * GM;
    const int64_t r0 = (int64_t) blockIdx.x * GN;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int64_t k0 = 0; k0 < C; k0 += GK) {
        // Load 64 x 16 of x and W transposed into xs[k][m], ws[k][n] (4 floats per thread each)
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 256;
            const int row = idx >> 4, kk = idx & 15;
            xs[kk][row] = (t0 + row < T && k0 + kk < C) ? x[(t0 + row) * C + k0 + kk] : 0.0f;
            ws[kk][row] = (r0 + row < R && k0 + kk < C) ? W[(r0 + row) * C + k0 + kk] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GK; ++kk) {
            float xv[4], wv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                xv[i] = xs[kk][ty * 4 + i];
                wv[i] = ws[kk][tx * 4 + i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(xv[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t t = t0 + ty * 4 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t r = r0 + tx * 4 + j;
            if (r < R) y[t * R + r] = acc[i][j];
        }
    }
}

// a warp a (row of W): the tokens' dot products
__global__ void gemv_f32_k(const float* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= R) return;
    const int lane = threadIdx.x & 31;
    for (int64_t t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int64_t c = lane; c < C; c += 32) s += W[r * C + c] * x[t * C + c];
        s = warp_sum(s);
        if (lane == 0) y[t * R + r] = s;
    }
}

// one row a block: y[t][r] = W[r] . x[t] for t < T (at most 8), float4 reads, the block's sums reduced in shared memory
__global__ void __launch_bounds__(256) gemv_f32_rows_k(const float* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    const int64_t r = blockIdx.x;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float4* w4 = reinterpret_cast<const float4*>(W + r * C);
    for (int64_t c = threadIdx.x; c < C / 4; c += 256) {
        const float4 w = w4[c];
        for (int t = 0; t < T; ++t) {
            const float4 v = reinterpret_cast<const float4*>(x + t * C)[c];
            s[t] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
    }
    __shared__ float part[8][8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(s[t]);
        if (lane == 0) part[t][wid] = v;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0.0f;
        for (int k = 0; k < 8; ++k) v += part[threadIdx.x][k];
        y[threadIdx.x * R + r] = v;
    }
}

__global__ void combine_k(float* out, const float* dn, const int32_t* tp, const float* w, int64_t L) {
    const int64_t t = blockIdx.x;
    for (int64_t i = (int64_t) blockIdx.y * blockDim.x + threadIdx.x; i < L; i += (int64_t) blockDim.x * gridDim.y) {
        float s = 0.0f;
        for (int e = tp[t]; e < tp[t + 1]; ++e) s += w[e] * dn[(int64_t) e * L + i];
        out[t * L + i] = s;
    }
}

// The router's choice on the device (decode with every expert resident: no read back to the host). A block a token,
// a thread an expert: p = sigmoid(logit), the K highest of p + bias (the lower index on a tie, as the host's sort), their
// p renormalized (w_norm) and scaled (w_scale, fold[e]); entry j = t*K + i. Out: the experts' up and down addresses,
// each entry's token row, its place (seq: 0..T*K, one past for the row scaler), its weight, up's per-expert scale (us),
// and the tokens' first entries (tp [T + 1]).
__global__ void route_k(const float* logits, const float* bias, const float* fold, const float* up_scale, int E, int K, int w_norm, float w_scale,
                        const uint8_t* up_base, int64_t up_stride, const uint8_t* down_base, int64_t down_stride,
                        unsigned long long* up_ptrs, unsigned long long* down_ptrs, int32_t* rows, int32_t* seq, float* ws, float* us, int32_t* tp, int T) {
    extern __shared__ float sh[];
    float* key = sh;               // [E]
    float* prob = sh + E;          // [E]
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[64];
    const int t = blockIdx.x;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = logits[(int64_t) t * E + e];
        const float p = 1.0f / (1.0f + expf(-v));
        prob[e] = p;
        key[e] = p + bias[e];
    }
    __syncthreads();
    for (int i = 0; i < K; ++i) {
        float best = -FLT_MAX;
        int at = 0x7fffffff;
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            const float v = key[e];
            if (v > best || (v == best && e < at)) { best = v; at = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, at, o);
            if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
        }
        const int w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
        if ((threadIdx.x & 31) == 0) { bv[w] = best; bi[w] = at; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = bv[0];
            int a = bi[0];
            for (int j = 1; j < nw; ++j)
                if (bv[j] > b || (bv[j] == b && bi[j] < a)) { b = bv[j]; a = bi[j]; }
            pick[i] = a;
            key[a] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) sum += prob[pick[i]];
        for (int i = 0; i < K; ++i) {
            const int x = pick[i], j = t * K + i;
            float wt = prob[x];
            if (w_norm && sum > 0.0f) wt /= sum;
            ws[j] = wt * w_scale * (fold ? fold[x] : 1.0f);
            us[j] = up_scale ? up_scale[x] : 1.0f;
            up_ptrs[j] = (unsigned long long) (up_base + (int64_t) x * up_stride);
            down_ptrs[j] = (unsigned long long) (down_base + (int64_t) x * down_stride);
            rows[j] = t;
            seq[j] = j;
        }
        tp[t] = t * K;
        if (t == T - 1) { tp[T] = T * K; seq[T * K] = T * K; }
    }
}

// a row's largest value's index (the lowest on a tie): a block of 1,024 a row (greedy decode, the logits left on the GPU)
__global__ void argmax_k(const float* x, int32_t* out, int64_t n) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* xr = x + (int64_t) blockIdx.x * n;
    float best = -FLT_MAX;
    int at = 0x7fffffff;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        if (v > best) { best = v; at = (int) i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, at, o);
        if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = at; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (bv[w] > best || (bv[w] == best && bi[w] < at)) { best = bv[w]; at = bi[w]; }
        out[blockIdx.x] = at == 0x7fffffff ? 0 : at;
    }
}

// out row j = x row rows[j] (rows of `rb` bytes, copied as 4-byte words)
__global__ void gather_rows_k(const uint32_t* x, const int32_t* rows, uint32_t* out, int64_t rw, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rw) return;
    out[i] = x[(int64_t) rows[i / rw] * rw + i % rw];
}

// out [t] = sum over the token's entries e in [tp[t], tp[t+1]) of w[ids[e]] * dn[ids[e]] (entries in any order, ids their places)
__global__ void combine_ids_k(float* out, const float* dn, const int32_t* tp, const int32_t* ids, const float* w, int64_t L) {
    const int64_t t = blockIdx.x;
    for (int64_t i = threadIdx.x; i < L; i += blockDim.x) {
        float s = 0.0f;
        for (int e = tp[t]; e < tp[t + 1]; ++e) s += w[ids[e]] * dn[(int64_t) ids[e] * L + i];
        out[t * L + i] = s;
    }
}

__global__ void relu2_half_k(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = fmaxf(x[i], 0.0f);
        y[i] = __float2half_rn(v * v);
    }
}

// out row j = half(x row rows[j]) (rows of K floats)
__global__ void gather_half_k(const float* x, const int32_t* rows, __half* out, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * K) out[i] = __float2half_rn(x[(int64_t) rows[i / K] * K + i % K]);
}

}  // namespace
extern "C" int ns_hgemm(ns_gpu* g, const void* W, const void* X, float* Y, int64_t m, int64_t n, int64_t k);
namespace {

cublasHandle_t cublas_for(ns_gpu* g) {
    // NS_HGEMM=own: never cuBLAS (our half GEMM: ns_hgemm.cu); a handle that cannot be made (no cuBLAS) is not asked again
    static const bool own = [] { const char* e = getenv("NS_HGEMM"); return e && std::string(e) == "own"; }();
    static bool failed[16];
    if (own) return nullptr;
    static cublasHandle_t h[16];
    if (g->dev < 0 || g->dev >= 16) return nullptr;
    if (!h[g->dev]) {
        if (failed[g->dev]) return nullptr;
        cudaSetDevice(g->dev);
        if (cublasCreate(&h[g->dev]) != CUBLAS_STATUS_SUCCESS) {
            failed[g->dev] = true;
            return nullptr;
        }
    }
    cublasSetStream(h[g->dev], g->q);
    return h[g->dev];
}

}  // namespace

extern "C" {

int ns_nh_relu2_half(ns_gpu* g, const float* x, void* y, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) relu2_half_k<<<(unsigned) ((n + 255) / 256), 256, 0, g->q>>>(x, (__half*) y, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_gather_half(ns_gpu* g, const float* x, const int32_t* rows, void* out, int64_t K, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) gather_half_k<<<(unsigned) ((n * K + 255) / 256), 256, 0, g->q>>>(x, rows, (__half*) out, K, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// Y [m][n] (float32) = X [m][k] . W [n][k]^T, W and X half (row-major), accumulated in float32 on the tensor cores
int ns_nh_gemm_f16(ns_gpu* g, const void* W, const void* X, float* Y, int64_t m, int64_t n, int64_t k) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (m <= 0) return 0;
    cublasHandle_t h = cublas_for(g);
    // no cuBLAS (a program that ships without it) or NS_HGEMM=own: this library's own tensor-core GEMM
    if (!h) return ns_hgemm(g, W, X, Y, m, n, k);
    const float one = 1.0f, zero = 0.0f;
    // column-major: Y^T [n][m] = W [n x k as col-major k x n]^T . X [k x m]
    const cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) m, (int) k, &one, W, CUDA_R_16F, (int) k, X, CUDA_R_16F, (int) k, &zero, Y, CUDA_R_32F, (int) n,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return ns_fail("ns_nh_gemm_f16: cublasGemmEx failed (" + std::to_string((int) st) + ")");
    // NS_HGEMM_CHECK=1: our GEMM beside cuBLAS's on the same operands, the largest difference relative to the largest
    // output, once a shape (debug: syncs)
    static const bool chk = [] { const char* e = getenv("NS_HGEMM_CHECK"); return e && e[0] == '1'; }();
    if (chk) {
        float* y2 = nullptr;
        NS_CU(cudaMalloc(&y2, (size_t) m * n * 4));
        if (int r = ns_hgemm(g, W, X, y2, m, n, k)) return r;
        std::vector<float> a((size_t) m * n), b((size_t) m * n);
        NS_CU(cudaMemcpyAsync(a.data(), Y, a.size() * 4, cudaMemcpyDeviceToHost, g->q));
        NS_CU(cudaMemcpyAsync(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost, g->q));
        NS_CU(cudaStreamSynchronize(g->q));
        cudaFree(y2);
        double big = 0, diff = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            big = fmax(big, fabs((double) a[i]));
            diff = fmax(diff, fabs((double) a[i] - (double) b[i]));
        }
        static std::vector<std::string> seen;
        const std::string key = std::to_string(n) + "x" + std::to_string(k);
        bool first = true;
        for (auto& x : seen) first &= x != key;
        if (first) {
            seen.push_back(key);
            fprintf(stderr, "[hgemm check: m %lld, n %lld, k %lld: largest difference %.3e of outputs up to %.3e (%.2e)]\n", (long long) m, (long long) n,
                    (long long) k, diff, big, diff / fmax(big, 1e-30));
        }
    }
    return 0;
    NS_CATCH
}

int ns_nh_gather_rows(ns_gpu* g, const void* x, const int32_t* rows, void* out, int64_t row_bytes, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n <= 0) return 0;
    if (row_bytes % 4 != 0) return ns_fail("ns_nh_gather_rows: rows of whole words");
    const int64_t rw = row_bytes / 4;
    gather_rows_k<<<(unsigned) ((n * rw + 255) / 256), 256, 0, g->q>>>((const uint32_t*) x, rows, (uint32_t*) out, rw, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_moe_combine_ids(ns_gpu* g, float* out, const float* dn, const int32_t* tp, const int32_t* ids, const float* w, int64_t T, int64_t L) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    combine_ids_k<<<(unsigned) T, 256, 0, g->q>>>(out, dn, tp, ids, w, L);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_conv(ns_gpu* g, const float* x, int64_t xs, float* state, const float* w, const float* b, float* out, int64_t T, int64_t C, int k) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (k < 2 || k > 8) return ns_fail("ns_nh_conv: a kernel of 2 to 8");
    conv_k<<<(unsigned) ((C + 127) / 128), 128, 0, g->q>>>(x, xs, state, w, b, out, T, C, k);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// NS_NH_SSM_WARP=0: decode's scan by ssm_k (a block a row)
static bool ssm_warp_on() {
    static const bool on = [] { const char* v = std::getenv("NS_NH_SSM_WARP"); return !(v && v[0] == '0'); }();
    return on;
}

int ns_nh_ssm(ns_gpu* g, const float* xbc, int64_t xs, const float* dt, int64_t dts, const float* dt_bias, const float* A, const float* Dp, float* S,
              float* y, int64_t T, int64_t H, int64_t P, int64_t N, int64_t G) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (N % 32 != 0 || N > 256 || H % G != 0) return ns_fail("ns_nh_ssm: d_state a multiple of 32 up to 256, the heads a multiple of the groups");
    if (T >= 8 && P == 64 && N == 128) ssm_tile_k<<<(unsigned) H, 256, 0, g->q>>>(xbc, xs, dt, dts, dt_bias, A, Dp, S, y, T, H, G);
    else if (N == 128 && ssm_warp_on()) ssm_warp_k<<<(unsigned) ((H * P + 7) / 8), 256, 0, g->q>>>(xbc, xs, dt, dts, dt_bias, A, Dp, S, y, T, H, P, G);
    else ssm_k<<<(unsigned) (H * P), (unsigned) N, 0, g->q>>>(xbc, xs, dt, dts, dt_bias, A, Dp, S, y, T, H, P, N, G);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_gated_norm(ns_gpu* g, const float* y, const float* z, int64_t zs, const float* w, float* out, int64_t T, int64_t C, int64_t group, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (C % group != 0) return ns_fail("ns_nh_gated_norm: the channels a multiple of the group");
    gated_norm_k<<<(unsigned) (T * (C / group)), WG, 0, g->q>>>(y, z, zs, w, out, C, group, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_relu2(ns_gpu* g, float* x, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) relu2_k<<<(unsigned) ((n + 255) / 256), 256, 0, g->q>>>(x, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_kv_store(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t cap, int64_t p0,
                   void* kc, void* vc) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (p0 + T > cap) return ns_fail("ns_nh_kv_store: past the cache's capacity");
    const int64_t n = T * Hkv * D;
    kv_store_k<<<(unsigned) ((n + 255) / 256), 256, 0, g->q>>>(k, ks, v, vs, T, Hkv, D, cap, p0, (__half*) kc, (__half*) vc);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int64_t ns_nh_attn_max_keys(void) { return ATT_KEYS; }

int ns_nh_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap,
               int64_t p0, float* out) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (p0 + T > cap) return ns_fail("ns_nh_attn: past the cache's capacity");
    if (p0 + T > ATT_KEYS) return ns_fail("ns_nh_attn: more keys than the plain kernel holds scores for");
    if (D != 128 || Hq % Hkv != 0) return ns_fail("ns_nh_attn: head 128, query heads a multiple of the key heads");
    static bool raised = false;
    if (!raised) {
        NS_CU(cudaFuncSetAttribute(attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, ATT_KEYS * 4));
        raised = true;
    }
    attn_k<<<(unsigned) (T * Hq), 128, (size_t) (p0 + T) * 4, g->q>>>(q, qs, (const __half*) kc, (const __half*) vc, Hq, Hkv, cap, p0, out);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_rms_norm(ns_gpu* g, const float* x, const float* w, float* y, int64_t T, int64_t C, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    rms_k<<<(unsigned) T, WG, 0, g->q>>>(x, w, y, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// nemotronh's decode rows: rms_k at 1,024 threads (ns_nh_rms_norm stays at 256 for the other engines that share it)
int ns_nh_rms_norm_wide(ns_gpu* g, const float* x, const float* w, float* y, int64_t T, int64_t C, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    rms_k<<<(unsigned) T, 1024, 0, g->q>>>(x, w, y, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_add_rms(ns_gpu* g, float* x, const float* a, const float* w, float* y, int64_t T, int64_t C, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    // decode's few rows a block of 1,024 (a row of 2,688 at 256 threads: eleven dependent loads a pass, 6.4 us on the 3060;
    // ns_nh_rms_norm keeps 256: the other engines' norms the same bits)
    add_rms_k<<<(unsigned) T, T <= 8 ? 1024 : WG, 0, g->q>>>(x, a, w, y, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_add(ns_gpu* g, float* y, const float* x, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) add_k<<<(unsigned) ((n + 255) / 256), 256, 0, g->q>>>(y, x, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_gemv_f32(ns_gpu* g, const float* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (T >= 16) {
        const dim3 grid((unsigned) ((R + 63) / 64), (unsigned) ((T + 63) / 64));
        gemm_f32_k<<<grid, 256, 0, g->q>>>(W, x, y, T, R, C);
        NS_LAUNCH_CHECK();
        return 0;
    }
    if (R < 512 && T <= 8 && C % 4 == 0) {
        // few rows (Qwen3.8's DeltaNet alpha / beta: 48): a block a row, its 256 threads over the columns, so the
        // matrix is read by enough of the card
        gemv_f32_rows_k<<<(unsigned) R, 256, 0, g->q>>>(W, x, y, T, R, C);
        NS_LAUNCH_CHECK();
        return 0;
    }
    gemv_f32_k<<<(unsigned) ((R + 7) / 8), 256, 0, g->q>>>(W, x, y, T, R, C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_moe_combine(ns_gpu* g, float* out, const float* dn, const int32_t* tp, const float* w, int64_t T, int64_t L) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    // a block a token and 256 columns (one block a token left the card nearly idle at decode: 13 us for 6 x 2,688)
    combine_k<<<dim3((unsigned) T, (unsigned) std::min<int64_t>((L + 255) / 256, 64)), 256, 0, g->q>>>(out, dn, tp, w, L);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_route(ns_gpu* g, const float* logits, const float* bias, const float* fold, const float* up_scale, int64_t T, int64_t E, int64_t K, int w_norm,
                float w_scale, const void* up_base, int64_t up_stride, const void* down_base, int64_t down_stride, uint64_t* up_ptrs, uint64_t* down_ptrs,
                int32_t* rows, int32_t* seq, float* ws, float* us, int32_t* tp) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (E < 1 || E > 4096 || K < 1 || K > 64 || K > E) return ns_fail("ns_nh_route: 1 to 4096 experts, 1 to 64 chosen");
    const unsigned th = (unsigned) (E >= 1024 ? 1024 : ((E + 31) / 32) * 32);
    route_k<<<(unsigned) T, th, (size_t) E * 2 * sizeof(float), g->q>>>(logits, bias, fold, up_scale, (int) E, (int) K, w_norm, w_scale,
        (const uint8_t*) up_base, up_stride, (const uint8_t*) down_base, down_stride, (unsigned long long*) up_ptrs, (unsigned long long*) down_ptrs,
        rows, seq, ws, us, tp, (int) T);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_nh_argmax(ns_gpu* g, const float* x, int32_t* out, int64_t T, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    argmax_k<<<(unsigned) T, 1024, 0, g->q>>>(x, out, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
