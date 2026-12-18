// aks.cu: AuK's silo (aks.h): the flow's kernels tuned for its shapes, each started as a copy of the shared kernel
// (auk.cu) and changed. Ported from nextsycl's aks.cpp (the same names, arguments and arithmetic; its sub-groups are
// warps here).
#include "ns.h"
#include "ns_internal.hpp"
#include "aks.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

namespace {

__device__ inline float mish(float x) {
    // torch: x * tanh(softplus(x)), softplus beta 1 threshold 20
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    return x * tanhf(sp);
}

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum / max (blockDim.x a multiple of 32); every thread gets it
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

// ---- the positional convolution: a block of GNS warps a (group, GTR rows); the rows its taps reach (GTR + K - 1 of
// them, the group's 96 channels) staged in shared memory once as float4, each lane keeping GTR x 3 sums in registers
// (outputs lane, lane + 32, lane + 64), reading 4 input channels of a row at once and each weight once for GTR rows. The
// warps split the taps (warp s takes taps s, s + GNS, ...) and their partial sums are added in shared memory. The
// weights are laid out [group, tap, in, out] (the checkpoint's [C, C / groups, K] reordered at load).
constexpr int GCG = 96;   // channels a group
constexpr int GTR = 16;   // rows a tile
constexpr int GNS = 4;    // warps a block (the taps split among them)
constexpr int GLANES = 32;
constexpr int GCB = 3;    // output channels a lane (32 x 3 = 96)

__global__ void gconv_k(const float* x, int64_t N, int64_t C, int64_t tiles, int64_t K, int64_t pad, const float* wt, const float* bias, int mish_after,
                        float* out) {
    extern __shared__ float slm[];
    const int64_t grp = blockIdx.x / tiles, n0 = (blockIdx.x % tiles) * GTR;
    const int64_t rows_in = GTR + K - 1;
    const int lid = threadIdx.x;
    const int sg = lid / GLANES, lane = lid % GLANES;
    const float* xg = x + grp * GCG;
    float4* tile = reinterpret_cast<float4*>(slm);
    // the rows the taps reach, zero outside the signal
    for (int64_t i = lid; i < rows_in * (GCG / 4); i += GNS * GLANES) {
        const int64_t r = i / (GCG / 4), c4 = i % (GCG / 4), n = n0 - pad + r;
        tile[i] = (n >= 0 && n < N) ? *reinterpret_cast<const float4*>(xg + n * C + c4 * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    float acc[GTR][GCB];
#pragma unroll
    for (int r = 0; r < GTR; ++r)
#pragma unroll
        for (int j = 0; j < GCB; ++j) acc[r][j] = 0.0f;
    for (int64_t k = sg; k < K; k += GNS) {
        const float* wk = wt + (grp * K + k) * GCG * GCG + lane;
        for (int c4 = 0; c4 < GCG / 4; ++c4) {
            float w[4][GCB];
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int j = 0; j < GCB; ++j) w[c][j] = wk[(c4 * 4 + c) * GCG + j * GLANES];
#pragma unroll
            for (int r = 0; r < GTR; ++r) {
                const float4 xv = tile[(r + k) * (GCG / 4) + c4];
#pragma unroll
                for (int j = 0; j < GCB; ++j) {
                    float a = acc[r][j];
                    a = fmaf(w[0][j], xv.x, a);
                    a = fmaf(w[1][j], xv.y, a);
                    a = fmaf(w[2][j], xv.z, a);
                    a = fmaf(w[3][j], xv.w, a);
                    acc[r][j] = a;
                }
            }
        }
    }
    __syncthreads();
    float* red = slm;
#pragma unroll
    for (int r = 0; r < GTR; ++r)
#pragma unroll
        for (int j = 0; j < GCB; ++j) red[((sg * GTR + r) * GCB + j) * GLANES + lane] = acc[r][j];
    __syncthreads();
    // warp s finishes the rows r = s, s + GNS, ...: the partial sums in order, the bias, the activation
    for (int r = sg; r < GTR; r += GNS) {
        const int64_t n = n0 + r;
        if (n >= N) break;
        for (int j = 0; j < GCB; ++j) {
            const int64_t co = grp * GCG + j * GLANES + lane;
            float v = bias ? bias[co] : 0.0f;
            for (int s2 = 0; s2 < GNS; ++s2) v += red[((s2 * GTR + r) * GCB + j) * GLANES + lane];
            out[n * C + co] = mish_after ? mish(v) : v;
        }
    }
}

// ---- attention over short sequences: a block a (sequence, head), its keys and values staged in shared memory as half,
// a thread a query row with an online softmax (the running max, sum and the 64-wide output in registers).
constexpr int AD = 64;
constexpr int ASMAX = 128;

__global__ void attn_short_k(const __half* hq, const __half* hk, const __half* hv, int64_t S, int64_t H, int64_t stride, float scale, __half* ho) {
    __shared__ __half ks[ASMAX * AD];
    __shared__ __half vs[ASMAX * AD];
    const int64_t b = blockIdx.x / H, head = blockIdx.x % H;
    const int i = threadIdx.x;
    const int64_t base = b * S * stride + head * AD;
    for (int idx = i; idx < S * AD; idx += ASMAX) {
        const int64_t r = idx / AD, d = idx % AD;
        ks[idx] = hk[base + r * stride + d];
        vs[idx] = hv[base + r * stride + d];
    }
    __syncthreads();
    if (i >= S) return;
    float qr[AD], acc[AD];
#pragma unroll
    for (int d = 0; d < AD; ++d) {
        qr[d] = __half2float(hq[base + (int64_t) i * stride + d]);
        acc[d] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int j = 0; j < S; ++j) {
        float s = 0.0f;
#pragma unroll
        for (int d = 0; d < AD; ++d) s += qr[d] * __half2float(ks[j * AD + d]);
        s *= scale;
        const float mn = fmaxf(m, s);
        const float c = expf(m - mn), p = expf(s - mn);
        l = l * c + p;
#pragma unroll
        for (int d = 0; d < AD; ++d) acc[d] = acc[d] * c + p * __half2float(vs[j * AD + d]);
        m = mn;
    }
    const float inv = 1.0f / l;
#pragma unroll
    for (int d = 0; d < AD; ++d) ho[(b * S + i) * (H * AD) + head * AD + d] = __float2half(acc[d] * inv);
}

// ---- the flow's gated residual add fused with the next adaptive layer norm: a block a row, 128 threads, each 4-wide
// vectors (C / 512 of them) held in registers across the two reductions.
constexpr int FWG = 128;
constexpr int FMAXV = 8;  // 4-wide vectors a thread: C up to 4096

__global__ void gate_adaln_k(float* x, const void* other, int other_half, const float* gate, int64_t C, int nv, const float* shift, const float* scale,
                             float eps, __half* ho) {
    __shared__ float part[32];
    const int64_t r = blockIdx.x;
    const int l = threadIdx.x;
    float4* xr = reinterpret_cast<float4*>(x + r * C);
    const float4* gt = reinterpret_cast<const float4*>(gate);
    float4 v[FMAXV];
    float s = 0.0f;
#pragma unroll
    for (int t = 0; t < FMAXV; ++t) {
        if (t < nv) {
            const int i = l + FWG * t;
            float4 o;
            if (other_half) {
                const __half2* h2 = reinterpret_cast<const __half2*>((const __half*) other + r * C) + 2 * i;
                const float2 a = __half22float2(h2[0]), b = __half22float2(h2[1]);
                o = make_float4(a.x, a.y, b.x, b.y);
            } else {
                o = *(reinterpret_cast<const float4*>((const float*) other + r * C) + i);
            }
            const float4 xi = xr[i], g4 = gt[i];
            v[t] = make_float4(xi.x + o.x * g4.x, xi.y + o.y * g4.y, xi.z + o.z * g4.z, xi.w + o.w * g4.w);
            xr[i] = v[t];
            s += v[t].x + v[t].y + v[t].z + v[t].w;
        }
    }
    if (!shift) return;  // uniform across the block: no thread is left at a barrier
    const float mean = block_sum(s, part) / (float) C;
    float sq = 0.0f;
#pragma unroll
    for (int t = 0; t < FMAXV; ++t) {
        if (t < nv) {
            const float dx = v[t].x - mean, dy = v[t].y - mean, dz = v[t].z - mean, dw = v[t].w - mean;
            sq += dx * dx + dy * dy + dz * dz + dw * dw;
        }
    }
    const float inv = rsqrtf(block_sum(sq, part) / (float) C + eps);
    const float4* sh = reinterpret_cast<const float4*>(shift);
    const float4* sc = reinterpret_cast<const float4*>(scale);
#pragma unroll
    for (int t = 0; t < FMAXV; ++t) {
        if (t < nv) {
            const int i = l + FWG * t;
            const float4 a = sc[i], b = sh[i];
            __half2* o2 = reinterpret_cast<__half2*>(ho + r * C + 4 * i);
            o2[0] = __floats2half2_rn((v[t].x - mean) * inv * (1.0f + a.x) + b.x, (v[t].y - mean) * inv * (1.0f + a.y) + b.y);
            o2[1] = __floats2half2_rn((v[t].z - mean) * inv * (1.0f + a.z) + b.z, (v[t].w - mean) * inv * (1.0f + a.w) + b.w);
        }
    }
}

// ---- q and k's RMS norm and rotary rotation in one launch: a warp takes 4 heads of one row's q or k, 8 lanes a head
// with 8 features each in a 16-byte load; the sum of squares a butterfly across the 8 lanes, a feature's rotary partner
// (feature + 32, the halves layout) the lane 4 away.
__global__ void qk_rope_k(__half* x, int64_t M1, int64_t period1, int64_t groups, int64_t H, int64_t stride, const float* qw1, const float* kw1,
                          const float* qw2, const float* kw2, float eps, const float* cs) {
    const int64_t gi = blockIdx.x;
    const int64_t r = gi / (2 * groups), rest = gi % (2 * groups);
    const int which = (int) (rest / groups);  // 0: q, 1: k
    const int lane = threadIdx.x;
    const int64_t head = (rest % groups) * 4 + lane / 8;
    const int j = lane % 8;
    const bool second = r >= M1;
    const int64_t pos = second ? r - M1 : r % period1;
    const float* w = which == 0 ? (second ? qw2 : qw1) : (second ? kw2 : kw1);
    __half* p = x + r * stride + (int64_t) which * H * 64 + head * 64 + 8 * j;
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __half* in = reinterpret_cast<const __half*>(&raw);
    float f[8];
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        f[e] = __half2float(in[e]);
        ss += f[e] * f[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float s = rsqrtf(ss / 64.0f + eps);
    uint4 oraw;
    __half* o = reinterpret_cast<__half*>(&oraw);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float v = f[e] * s * w[8 * j + e];
        const float other = __shfl_xor_sync(0xffffffffu, v, 4);
        const int i = 8 * (j & 3) + e;  // the pair's index 0..31
        const float co = cs[(pos * 32 + i) * 2], si = cs[(pos * 32 + i) * 2 + 1];
        o[e] = __float2half(j < 4 ? v * co - other * si : v * co + other * si);
    }
    *reinterpret_cast<uint4*>(p) = oraw;
}

// ---- int8 weights: a row of the (Hadamard-rotated) float32 matrix to int8 with a scale a row
constexpr int QWG = 256;
__global__ void quant_rows_k(const float* w, int64_t K, int8_t* q, float* scale) {
    __shared__ float part[32];
    const int64_t r = blockIdx.x;
    const int64_t l = threadIdx.x;
    const float* row = w + r * K;
    float mx = 0.0f;
    for (int64_t i = l; i < K; i += QWG) mx = fmaxf(mx, fabsf(row[i]));
    mx = block_max(mx, part);
    const float s = fmaxf(mx / 127.0f, 1e-30f);
    for (int64_t i = l; i < K; i += QWG) q[r * K + i] = (int8_t) fminf(fmaxf(rintf(row[i] / s), -127.0f), 127.0f);
    if (l == 0) scale[r] = s;
}

}  // namespace

extern "C" {

int ns_aks_gconv_supported(int64_t C, int64_t groups, int64_t K) {
    return groups > 0 && C == groups * GCG && K > 0 && K % 2 == 1 && K <= 63 ? 1 : 0;
}

int ns_aks_gconv(ns_gpu* g, const float* x, int64_t N, int64_t C, int64_t groups, int64_t K, const float* wt, const float* bias, int mish_after,
                 float* out) {
    if (N <= 0 || C <= 0) return 0;
    if (!ns_aks_gconv_supported(C, groups, K)) return ns_fail("ns_aks_gconv: 96 channels a group, an odd kernel up to 63");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t tiles = (N + GTR - 1) / GTR;
    const int64_t rows_in = GTR + K - 1;
    // the staged rows, then (reused once the taps are done) every warp's partial sums
    const size_t slm_f = std::max((size_t) (rows_in * GCG), (size_t) GNS * GTR * GCB * GLANES);
    gconv_k<<<(unsigned) (groups * tiles), GNS * GLANES, slm_f * sizeof(float), g->q>>>(x, N, C, tiles, K, K / 2, wt, bias, mish_after, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_aks_attn_short_supported(int64_t S, int64_t D) {
    return D == AD && S >= 1 && S <= ASMAX ? 1 : 0;
}

int ns_aks_attn_short(ns_gpu* g, const void* q, const void* k, const void* v, int64_t B, int64_t S, int64_t H, int64_t D, int64_t stride, void* out) {
    if (B <= 0) return 0;
    if (!ns_aks_attn_short_supported(S, D) || H <= 0 || stride < H * D) return ns_fail("ns_aks_attn_short: heads of 64, 1 to 128 rows");
    NS_CU(cudaSetDevice(g->dev));
    attn_short_k<<<(unsigned) (B * H), ASMAX, 0, g->q>>>((const __half*) q, (const __half*) k, (const __half*) v, S, H, stride, 1.0f / sqrtf((float) AD),
                                                        (__half*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_aks_gate_adaln_supported(int64_t C) {
    return C > 0 && C % (4 * FWG) == 0 && C / (4 * FWG) <= FMAXV ? 1 : 0;
}

int ns_aks_gate_adaln(ns_gpu* g, float* x, const void* other, int other_half, const float* gate, int64_t M, int64_t C, const float* shift,
                      const float* scale, float eps, void* out) {
    if (M <= 0 || C <= 0) return 0;
    if (!ns_aks_gate_adaln_supported(C)) return ns_fail("ns_aks_gate_adaln: C a multiple of 512, up to 4096");
    NS_CU(cudaSetDevice(g->dev));
    gate_adaln_k<<<(unsigned) M, FWG, 0, g->q>>>(x, other, other_half, gate, C, (int) (C / (4 * FWG)), shift, scale, eps, (__half*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_aks_qk_rope_supported(int64_t H, int64_t D) {
    return D == 64 && H > 0 && H % 4 == 0 ? 1 : 0;
}

int ns_aks_qk_rope(ns_gpu* g, void* qkv, int64_t M1, int64_t period1, int64_t M2, int64_t H, int64_t stride, const float* qw1, const float* kw1,
                   const float* qw2, const float* kw2, float eps, const float* cs) {
    const int64_t M = M1 + M2;
    if (M <= 0) return 0;
    if (!ns_aks_qk_rope_supported(H, 64) || stride < 3 * H * 64 || period1 <= 0) return ns_fail("ns_aks_qk_rope: heads of 64, a multiple of 4 of them");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t groups = H / 4;
    qk_rope_k<<<(unsigned) (M * 2 * groups), 32, 0, g->q>>>((__half*) qkv, M1, period1, groups, H, stride, qw1, kw1, qw2, kw2, eps, cs);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_aks_quant_rows(ns_gpu* g, const float* w, int64_t N, int64_t K, int8_t* q, float* scale) {
    if (N <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    quant_rows_k<<<(unsigned) N, QWG, 0, g->q>>>(w, K, q, scale);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
