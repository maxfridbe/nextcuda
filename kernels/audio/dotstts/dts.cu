// dts.cu: the dots.tts engine's own kernels (dts.h). The attention is a block a (query row, head); the LSTM a launch a
// step, a block a unit (its four gate rows a warp each); the rest are a thread an output. Ported from nextsycl's
// dts.cpp (the same names, arguments and arithmetic): its sub-groups of 16 are half-warps here, of 32 warps.
#include "ns.h"
#include "ns_internal.hpp"
#include "dts.h"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int SG = 32;
constexpr int AWG = 128;       // the plain attention's block
constexpr int64_t MAXK = 8192; // keys a query (its scores in shared memory)

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

__device__ inline float tof(float v) { return v; }
__device__ inline float tof(__half v) { return __half2float(v); }
template <typename CT> __device__ inline CT fromf(float v);
template <> __device__ inline float fromf<float>(float v) { return v; }
template <> __device__ inline __half fromf<__half>(float v) { return __float2half(v); }

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum / max (blockDim.x a multiple of 32, at most 1024); every thread gets it
__device__ float block_sum(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return warp_sum(lane < nw ? part[lane] : 0.0f);
}
__device__ float block_max(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return warp_max(lane < nw ? part[lane] : -INFINITY);
}

// The attention as the decode does it (after mm3's): a block a (query row, head), its NSA half-warps of 16 taking the
// keys in turn, each lane DL = D / 16 features; a running (max, sum, weighted values) a half-warp (the score a
// half-warp reduction), the half-warps' merged in shared memory. No scores in shared memory: any length.
constexpr int FSG = 16, NSA = 8;

template <typename CT, int DL>
__global__ void attn_fd_k(const float* q, int64_t qs, const CT* kh, const CT* vh, int64_t S, int64_t Hq, int64_t Hkv, int64_t T, int64_t p0, int causal,
                          float scale, float* out) {
    constexpr int D = FSG * DL;
    __shared__ float slm[NSA * (D + 2)];
    const int tid = threadIdx.x, lane = tid % FSG, sgi = tid / FSG;
    // the two half-warps of a warp take different numbers of keys: each shuffles within its own half alone
    const unsigned mask = ((tid & 31) < 16) ? 0x0000ffffu : 0xffff0000u;
    const int64_t grp = Hq / Hkv, width = Hq * D;
    const int64_t wg = blockIdx.x;
    const int64_t hq = wg % Hq, r = wg / Hq, gi = r / S, s = r % S, hk = hq / grp;
    const int64_t n = causal ? p0 + s + 1 : p0 + S;
    float qv[DL], acc[DL];
    const float* qr = q + r * qs + hq * D + lane * DL;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        qv[i] = qr[i] * scale;
        acc[i] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    const CT* kb = kh + (gi * Hkv + hk) * T * D + lane * DL;
    const CT* vb = vh + (gi * Hkv + hk) * T * D + lane * DL;
    for (int64_t j = sgi; j < n; j += NSA) {
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) d += qv[i] * tof(kb[j * D + i]);
        for (int o = 8; o > 0; o >>= 1) d += __shfl_xor_sync(mask, d, o, 16);
        const float mn = fmaxf(m, d);
        const float c = expf(m - mn), e = expf(d - mn);
#pragma unroll
        for (int i = 0; i < DL; ++i) acc[i] = acc[i] * c + e * tof(vb[j * D + i]);
        l = l * c + e;
        m = mn;
    }
    float* o = &slm[sgi * (D + 2)];
#pragma unroll
    for (int i = 0; i < DL; ++i) o[lane * DL + i] = acc[i];
    if (lane == 0) {
        o[D] = m;
        o[D + 1] = l;
    }
    __syncthreads();
    // the merge: a thread a feature
    const int f = tid;
    if (f < D) {
        float mx = -INFINITY;
        for (int k = 0; k < NSA; ++k) mx = fmaxf(mx, slm[k * (D + 2) + D]);
        float num = 0.0f, den = 0.0f;
        for (int k = 0; k < NSA; ++k) {
            const float mk = slm[k * (D + 2) + D];
            if (mk == -INFINITY) continue;
            const float w = expf(mk - mx);
            num += w * slm[k * (D + 2) + f];
            den += w * slm[k * (D + 2) + D + 1];
        }
        out[r * width + hq * D + f] = num / den;
    }
}

// the cache's type CT: half (the flow head's) or float (the LLM's and the patch encoder's); the scores in shared memory
template <typename CT>
__global__ void attn_t_k(const float* q, int64_t qs, const CT* kh, const CT* vh, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t T, int64_t p0,
                         int causal, float scale, float* out) {
    extern __shared__ float dyn[];
    float* qv = dyn;            // 128
    float* red = dyn + 128;     // AWG
    float* sc = dyn + 128 + AWG; // p0 + S
    __shared__ float part[32];
    const int64_t nk = causal ? 0 : p0 + S;
    const int64_t grp = Hq / Hkv, width = Hq * D;
    const int64_t wg = blockIdx.x;
    const int lid = threadIdx.x;
    const int64_t hq = wg % Hq, r = wg / Hq, gi = r / S, s = r % S, hk = hq / grp;
    const int64_t n = causal ? p0 + s + 1 : nk;
    const float* qr = q + r * qs + hq * D;
    for (int64_t d = lid; d < D; d += AWG) qv[d] = qr[d] * scale;
    __syncthreads();
    const CT* kb = kh + (gi * Hkv + hk) * T * D;
    const CT* vb = vh + (gi * Hkv + hk) * T * D;
    float mx = -INFINITY;
    for (int64_t j = lid; j < n; j += AWG) {
        const CT* kj = kb + j * D;
        float d = 0.0f;
        for (int64_t i = 0; i < D; i += 2) d += qv[i] * tof(kj[i]) + qv[i + 1] * tof(kj[i + 1]);
        sc[j] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx, part);
    float sum = 0.0f;
    for (int64_t j = lid; j < n; j += AWG) {
        const float e = expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = block_sum(sum, part);
    __syncthreads();
    const float inv = 1.0f / sum;
    // the values: a thread a feature of a slice of the keys (128 / D slices), the slices summed in shared memory
    const int64_t slices = AWG / D, d = lid % D, sl = lid / D;
    float acc = 0.0f;
    if (sl < slices)
        for (int64_t j = sl; j < n; j += slices) acc += sc[j] * tof(vb[j * D + d]);
    red[lid] = acc;
    __syncthreads();
    if (sl == 0) {
        float t = 0.0f;
        for (int64_t k = 0; k < slices; ++k) t += red[k * D + d];
        out[r * width + hq * D + d] = t * inv;
    }
}

// a warp a (row, head): the norm over its D values (q heads with qw, k heads with kw), then each pair rotated
__global__ void qk_rope_k(float* x, int64_t xs, int64_t S, int64_t Hq, int64_t Hk, int64_t D, const float* qw, const float* kw, float eps,
                          const float* inv_freq, int64_t p0) {
    const int lane = threadIdx.x;
    const int64_t H = Hq + Hk, half_d = D / 2;
    const int64_t r = blockIdx.x / H, h = blockIdx.x % H;
    float* p = x + r * xs + h * D;
    const float* w = h < Hq ? qw : kw;
    const float pos = (float) (p0 + r % S);
    float a[4], b[4];  // pairs (i, i + D/2), i = lane + 32 j: D <= 256
    const int np = (int) (half_d / SG);
    float ss = 0.0f;
    for (int j = 0; j < np; ++j) {
        const int64_t i = lane + SG * j;
        a[j] = p[i];
        b[j] = p[i + half_d];
        ss += a[j] * a[j] + b[j] * b[j];
    }
    float inv = 1.0f;
    if (w) inv = rsqrtf(warp_sum(ss) / (float) D + eps);
    for (int j = 0; j < np; ++j) {
        const int64_t i = lane + SG * j;
        float x1 = a[j], x2 = b[j];
        if (w) {
            x1 = x1 * inv * w[i];
            x2 = x2 * inv * w[i + half_d];
        }
        const float an = pos * inv_freq[i], c = cosf(an), sn = sinf(an);
        p[i] = x1 * c - x2 * sn;
        p[i + half_d] = x2 * c + x1 * sn;
    }
}

template <typename CT>
__global__ void kv_store_k(const float* k, const float* v, int64_t ks, int64_t S, int64_t Hkv, int64_t D, int64_t T, int64_t p0, CT* kh, CT* vh,
                           int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t w = Hkv * D;
    const int64_t e = id % w, r = id / w, gi = r / S, s = r % S, hd = e / D, d = e % D;
    const int64_t at = ((gi * Hkv + hd) * T + p0 + s) * D + d;
    kh[at] = fromf<CT>(k[r * ks + e]);
    vh[at] = fromf<CT>(v[r * ks + e]);
}

constexpr int LN_WG = 256;
__global__ void ln_mod_k(float* x, const float* y, const float* gate, int64_t gstride, int64_t C, int64_t rows_per_group, const float* mod,
                         int64_t mstride, float eps, float* out) {
    __shared__ float part[32];
    const int64_t r = blockIdx.x, grp = r / rows_per_group;
    const int lid = threadIdx.x;
    float* xr = x + r * C;
    float s = 0.0f;
    if (y) {
        // the gated residual first (each thread its own features: no barrier)
        const float* yr = y + r * C;
        const float* gr = gate + grp * gstride;
        for (int64_t c = lid; c < C; c += LN_WG) {
            const float v = xr[c] + yr[c] * gr[c];
            xr[c] = v;
            s += v;
        }
    } else {
        for (int64_t c = lid; c < C; c += LN_WG) s += xr[c];
    }
    const float mean = block_sum(s, part) / (float) C;
    float v = 0.0f;
    for (int64_t c = lid; c < C; c += LN_WG) {
        const float d = xr[c] - mean;
        v += d * d;
    }
    const float inv = rsqrtf(block_sum(v, part) / (float) C + eps);
    const float* sh = mod + grp * mstride;
    const float* scl = sh + C;
    for (int64_t c = lid; c < C; c += LN_WG) out[r * C + c] = (xr[c] - mean) * inv * (1.0f + scl[c]) + sh[c];
}

__global__ void aa_snake_k(const float* x, int64_t L, const float* log_alpha, const float* log_beta, const float* up, const float* down, int64_t fstride,
                           float* out, int64_t total) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const int64_t c = id / L, m = id % L;
    const float* xr = x + c * L;
    const float* fu = up + c * fstride;
    const float* fd = down + c * fstride;
    const float a = expf(log_alpha[c]), ib = 1.0f / (expf(log_beta[c]) + 1e-9f);
    // out[m] = sum_j fd[j] y[2m + j - 11], y at index < 0 the first sample y[0] (replicate)
    float acc = 0.0f;
    for (int j = 0; j < 12; ++j) {
        int64_t n = 2 * m + j - 11;
        if (n < 0) n = 0;
        // y[n] = 2 sum_i x[i] fu[n - 2i], 0 <= n - 2i < 12, i < L
        float u = 0.0f;
        const int64_t ihi = n / 2;
        for (int64_t i = ihi; i >= 0 && n - 2 * i < 12; --i) {
            if (i < L) u += xr[i] * fu[n - 2 * i];
        }
        u *= 2.0f;
        const float sn = sinf(u * a);
        acc += fd[j] * (u + ib * sn * sn);
    }
    out[id] = acc;
}

// a block a unit, its four gate rows a warp each
__global__ void lstm_step_k(const float* gx, const float* whh, int64_t H, const float* h_prev, float* c, float* h_out) {
    __shared__ float gates[4];
    const int64_t u = blockIdx.x;
    const int gate = threadIdx.x / SG, lane = threadIdx.x % SG;
    const int64_t row = gate * H + u;
    float s = 0.0f;
    if (h_prev) {
        const float* w = whh + row * H;
        for (int64_t k = lane; k < H; k += SG) s += w[k] * h_prev[k];
    }
    s = warp_sum(s);
    if (lane == 0) gates[gate] = s + gx[row];
    __syncthreads();
    if (threadIdx.x == 0) {
        const float ig = 1.0f / (1.0f + expf(-gates[0]));
        const float fg = 1.0f / (1.0f + expf(-gates[1]));
        const float gg = tanhf(gates[2]);
        const float og = 1.0f / (1.0f + expf(-gates[3]));
        const float cn = fg * (h_prev ? c[u] : 0.0f) + ig * gg;
        c[u] = cn;
        h_out[u] = og * tanhf(cn);
    }
}

__global__ void clamp_k(float* x, int64_t n, float lo, float hi) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fminf(fmaxf(x[i], lo), hi);
}

template <typename CT, int DL>
void attn_fd(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv, int64_t T, int64_t p0,
             int causal, float* out) {
    constexpr int D = FSG * DL;
    attn_fd_k<CT, DL><<<(unsigned) (G * S * Hq), FSG * NSA, 0, g->q>>>(q, qs, (const CT*) kc, (const CT*) vc, S, Hq, Hkv, T, p0, causal,
                                                                       1.0f / sqrtf((float) D), out);
}

template <typename CT>
void attn_t(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv, int64_t D,
            int64_t T, int64_t p0, int causal, float* out) {
    const size_t shm = (size_t) (128 + AWG + p0 + S) * sizeof(float);
    attn_t_k<CT><<<(unsigned) (G * S * Hq), AWG, shm, g->q>>>(q, qs, (const CT*) kc, (const CT*) vc, S, Hq, Hkv, D, T, p0, causal,
                                                             1.0f / sqrtf((float) D), out);
}
}  // namespace

extern "C" {

int ns_audio_dts_qk_rope(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t S, int64_t Hq, int64_t Hk, int64_t D, const float* qw, const float* kw,
                         float eps, const float* inv_freq, int64_t p0) {
    if (rows <= 0 || S <= 0) return 0;
    if (D % 64 != 0 || D > 256) return ns_fail("ns_audio_dts_qk_rope: heads of 64, 128, 192 or 256");
    NS_CU(cudaSetDevice(g->dev));
    qk_rope_k<<<(unsigned) (rows * (Hq + Hk)), SG, 0, g->q>>>(x, xs, S, Hq, Hk, D, qw, kw, eps, inv_freq, p0);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_dts_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, int64_t G, int64_t S, int64_t Hq, int64_t Hkv,
                      int64_t D, int64_t T, int64_t p0, int causal, int f32, float* out) {
    if (G <= 0 || S <= 0) return 0;
    if (D > 128 || D % 2 != 0 || Hq % Hkv != 0) return ns_fail("ns_audio_dts_attn: D <= 128 and even, query heads a multiple of the key heads");
    if (p0 + S > T) return ns_fail("ns_audio_dts_attn: the keys pass the cache");
    NS_CU(cudaSetDevice(g->dev));
    // heads of 64 or 128 (every one this engine has) on the half-warp kernel; others the shared-memory one
    static const bool plain = std::getenv("NS_DTS_ATTN") && std::strcmp(std::getenv("NS_DTS_ATTN"), "plain") == 0;
    const bool fd = (D == 64 || D == 128) && !plain;
    if (fd) {
        if (f32 && D == 64) attn_fd<float, 4>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, p0, causal, out);
        else if (f32) attn_fd<float, 8>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, p0, causal, out);
        else if (D == 64) attn_fd<__half, 4>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, p0, causal, out);
        else attn_fd<__half, 8>(g, q, qs, kc, vc, G, S, Hq, Hkv, T, p0, causal, out);
        NS_LAUNCH_CHECK();
        return 0;
    }
    if (p0 + S > MAXK) return ns_fail("ns_audio_dts_attn: the keys pass 8,192 (heads of 64 / 128 take any length)");
    if (f32) attn_t<float>(g, q, qs, kc, vc, G, S, Hq, Hkv, D, T, p0, causal, out);
    else attn_t<__half>(g, q, qs, kc, vc, G, S, Hq, Hkv, D, T, p0, causal, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_dts_kv_store(ns_gpu* g, const float* k, const float* v, int64_t ks, int64_t G, int64_t S, int64_t Hkv, int64_t D, int64_t T,
                          int64_t p0, int f32, void* kc, void* vc) {
    if (G <= 0 || S <= 0) return 0;
    if (p0 + S > T) return ns_fail("ns_audio_dts_kv_store: past the cache");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t n = G * S * Hkv * D;
    if (f32) kv_store_k<float><<<blocks(n, 256), 256, 0, g->q>>>(k, v, ks, S, Hkv, D, T, p0, (float*) kc, (float*) vc, n);
    else kv_store_k<__half><<<blocks(n, 256), 256, 0, g->q>>>(k, v, ks, S, Hkv, D, T, p0, (__half*) kc, (__half*) vc, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_dts_ln_mod(ns_gpu* g, float* x, const float* y, const float* gate, int64_t gstride, int64_t M, int64_t C, int64_t rows_per_group,
                        const float* mod, int64_t mstride, float eps, float* out) {
    if (M <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    ln_mod_k<<<(unsigned) M, LN_WG, 0, g->q>>>(x, y, gate, gstride, C, rows_per_group, mod, mstride, eps, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_dts_aa_snake(ns_gpu* g, const float* x, int64_t C, int64_t L, const float* log_alpha, const float* log_beta, const float* up,
                          const float* down, int64_t fstride, float* out) {
    if (C <= 0 || L <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    aa_snake_k<<<blocks(C * L, 256), 256, 0, g->q>>>(x, L, log_alpha, log_beta, up, down, fstride, out, C * L);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_dts_lstm_step(ns_gpu* g, const float* gx, const float* whh, int64_t H, const float* h_prev, float* c, float* h_out) {
    if (H <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    lstm_step_k<<<(unsigned) H, 4 * SG, 0, g->q>>>(gx, whh, H, h_prev, c, h_out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_dts_clamp(ns_gpu* g, float* x, int64_t n, float lo, float hi) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    clamp_k<<<blocks(n, 256), 256, 0, g->q>>>(x, n, lo, hi);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
