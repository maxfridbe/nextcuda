// nc.cu: the nemochonk engine's own kernels (nc.h) - what NemoChonk has that the shared ones do not: its three static
// hyper-connection streams, the gated delta-product layers (the conv, the three-update delta rule, the gated head norm),
// the one-head attention without positions and its lightning indexer, the router, and the routed experts' int8
// products that match the host's bit for bit. After llama.cpp's src/models/nemochonk.cpp and ggml-cpu's ops (c6d7b7c1b).
// Plain kernels on purpose (a block a unit of work): first it has to be right. The tuned ones go in silo/.
#include <vector>
#include <algorithm>
#include "ns.h"
#include "ns_internal.hpp"
#include "nc.h"

#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mutex>
#include <string>
#include <cfloat>
#include <cmath>

namespace {

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a block's double sum, every thread getting it (blockDim.x a multiple of 32)
__device__ double block_sum_d(double v) {
    __shared__ double s[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s[w] = v;
    __syncthreads();
    double t = 0.0;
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
    float t = -FLT_MAX;
    for (int i = 0; i < nw; ++i) t = fmaxf(t, s[i]);
    return t;
}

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

__device__ inline float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- the activation the host computes the same: relu(16 tanh(u / 16))^2, every step rounded on its own ----

// e^x for -80 <= x <= 0 (Cephes' expf polynomial; 2^n as a float's exponent). x below -80: 0
__device__ __forceinline__ float nc_exp_neg(float x) {
    if (x < -80.0f) return 0.0f;
    const float n = rintf(__fmul_rn(x, 1.44269504088896341f));
    float r = __fmaf_rn(n, -0.693359375f, x);
    r = __fmaf_rn(n, 2.12194440e-4f, r);
    float p = 1.9875691500e-4f;
    p = __fmaf_rn(p, r, 1.3981999507e-3f);
    p = __fmaf_rn(p, r, 8.3334519073e-3f);
    p = __fmaf_rn(p, r, 4.1665795894e-2f);
    p = __fmaf_rn(p, r, 1.6666665459e-1f);
    p = __fmaf_rn(p, r, 5.0000001201e-1f);
    p = __fmaf_rn(__fmul_rn(p, r), r, r);
    p = __fadd_rn(p, 1.0f);
    return __fmul_rn(p, __int_as_float(((int) n + 127) << 23));
}

// tanh(z) for z >= 0: an odd series below 1/4, (1 - e^-2z) / (1 + e^-2z) above
__device__ __forceinline__ float nc_tanh_pos(float z) {
    if (z < 0.25f) {
        const float z2 = __fmul_rn(z, z);
        float p = -0.053968254f;              // -17/315
        p = __fmaf_rn(p, z2, 0.13333334f);    // 2/15
        p = __fmaf_rn(p, z2, -0.33333334f);   // -1/3
        p = __fmaf_rn(p, z2, 1.0f);
        return __fmul_rn(z, p);
    }
    const float e = nc_exp_neg(__fmul_rn(-2.0f, z));
    return __fdiv_rn(__fsub_rn(1.0f, e), __fadd_rn(1.0f, e));
}

__device__ __forceinline__ float nc_act(float u) {
    if (!(u > 0.0f)) return 0.0f;
    const float r = __fmul_rn(16.0f, nc_tanh_pos(__fmul_rn(u, 0.0625f)));
    return __fmul_rn(r, r);
}

// ---- hyper-connections ----

__global__ void hc_init_k(const float* e, float* x, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = e[i];
        x[3 * i] = v;
        x[3 * i + 1] = v;
        x[3 * i + 2] = v;
    }
}

// a block a row: the weighted sum (ggml's dot of 3: float products, a double sum), its mean square in double
__global__ void hc_read_k(const float* x, float w0, float w1, float w2, const float* norm, float* y, int64_t C, float eps) {
    extern __shared__ float sv[];
    const int64_t t = blockIdx.x;
    const float* xr = x + t * C * 3;
    double ss = 0.0;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
        const double s = (double) __fmul_rn(w0, xr[3 * c]) + (double) __fmul_rn(w1, xr[3 * c + 1]) + (double) __fmul_rn(w2, xr[3 * c + 2]);
        const float v = (float) s;
        sv[c] = v;
        ss += (double) __fmul_rn(v, v);
    }
    ss = block_sum_d(ss);
    const float scale = 1.0f / sqrtf((float) (ss / (double) C) + eps);
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) y[t * C + c] = __fmul_rn(__fmul_rn(sv[c], scale), norm[c]);
}

__global__ void hc_write_k(float* x, float m0, float m1, float m2, float m3, float m4, float m5, float m6, float m7, float m8, float w0, float w1,
                           float w2, const float* u, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* p = x + 3 * i;
    const float h0 = __half2float(__float2half_rn(p[0])), h1 = __half2float(__float2half_rn(p[1])), h2 = __half2float(__float2half_rn(p[2]));
    const float uu = u[i];
    const float a = (float) ((double) __fmul_rn(m0, h0) + (double) __fmul_rn(m1, h1) + (double) __fmul_rn(m2, h2));
    const float b = (float) ((double) __fmul_rn(m3, h0) + (double) __fmul_rn(m4, h1) + (double) __fmul_rn(m5, h2));
    const float c = (float) ((double) __fmul_rn(m6, h0) + (double) __fmul_rn(m7, h1) + (double) __fmul_rn(m8, h2));
    p[0] = __fadd_rn(a, __fmul_rn(w0, uu));
    p[1] = __fadd_rn(b, __fmul_rn(w1, uu));
    p[2] = __fadd_rn(c, __fmul_rn(w2, uu));
}

// ---- the delta-product layers ----

struct SnapPtrs {
    float* p[7];
};

// a thread a channel, over the rows in order: ggml's ssm_conv (a float sum over the 4 taps, oldest first), then silu.
// When WITH_SNAP is true (2..8 verify rows), writes the updated 3-row state after each row t < T - 1 into snaps.p[t].
template<bool WITH_SNAP>
__global__ void conv_k(const float* xq, const float* xk, const float* xv, float* state, const float* w, float* y, int64_t T, int64_t cq, int64_t ck,
                       int64_t cv, SnapPtrs snaps) {
    const int64_t C = cq + ck + cv;
    const int64_t c = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* src;
    int64_t cs, cc;
    if (c < cq) { src = xq; cs = cq; cc = c; }
    else if (c < cq + ck) { src = xk; cs = ck; cc = c - cq; }
    else { src = xv; cs = cv; cc = c - cq - ck; }
    float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c];
    const float4 w4 = *(const float4*) (w + 4 * c);
    for (int64_t t = 0; t < T; ++t) {
        const float in = src[t * cs + cc];
        float s = 0.0f;
        s = __fadd_rn(s, __fmul_rn(s0, w4.x));
        s = __fadd_rn(s, __fmul_rn(s1, w4.y));
        s = __fadd_rn(s, __fmul_rn(s2, w4.z));
        s = __fadd_rn(s, __fmul_rn(in, w4.w));
        y[t * C + c] = silu(s);
        s0 = s1;
        s1 = s2;
        s2 = in;
        if constexpr (WITH_SNAP) {
            if (t + 1 < T) {
                float* sn = snaps.p[t];
                sn[c] = s0;
                sn[C + c] = s1;
                sn[2 * C + c] = s2;
            }
        }
    }
    state[c] = s0;
    state[C + c] = s1;
    state[2 * C + c] = s2;
}

// 1 warp per (t, unit), 8 warps per block, coalesced float4 loads/stores and warp-level double reduction (zero __syncthreads):
// unit < H is a q head, else a k head (u, h) with its v head copied; unit 0 also computes beta and gdec.
__global__ void __launch_bounds__(256) gdp_prep_warp_k(const float* __restrict__ y, const float* __restrict__ alpha, const float* __restrict__ braw,
                                                       const float* __restrict__ dtb, const float* __restrict__ a, float* __restrict__ q,
                                                       float* __restrict__ k, float* __restrict__ v, float* __restrict__ beta, float* __restrict__ gdec,
                                                       int64_t T, int64_t H, float eps) {
    const int64_t wid = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t units = 4 * H;
    if (wid >= T * units) return;
    const int64_t t = wid / units;
    const int unit = (int) (wid % units);
    const int lane = threadIdx.x & 31;
    const int64_t C = H * 128 + 3 * H * 128 + 3 * H * 64;
    const float* yr = y + t * C;
    const float* src;
    float* dst;
    if (unit < H) {
        src = yr + (int64_t) unit * 128;
        dst = q + (t * H + unit) * 128;
    } else {
        const int uh = unit - (int) H;  // u * H + h
        src = yr + H * 128 + (int64_t) uh * 128;
        dst = k + (t * 3 * H + uh) * 128;
        if (lane < 16) {
            *(float4*) (v + (t * 3 * H + uh) * 64 + lane * 4) = *(const float4*) (yr + H * 128 * 4 + (int64_t) uh * 64 + lane * 4);
        }
    }
    const float4 xv = *(const float4*) (src + lane * 4);
    double ss = ((double) __fmul_rn(xv.x, xv.x) + (double) __fmul_rn(xv.y, xv.y))
              + ((double) __fmul_rn(xv.z, xv.z) + (double) __fmul_rn(xv.w, xv.w));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    // ggml: rms_norm(x, eps / n) then a scale of 1 / sqrt(n)
    const float rs = 1.0f / sqrtf((float) (ss / 128.0) + eps / 128.0f);
    constexpr float kInvSqrt128 = 0.088388347648318440f;
    const float4 ov = make_float4(__fmul_rn(__fmul_rn(xv.x, rs), kInvSqrt128), __fmul_rn(__fmul_rn(xv.y, rs), kInvSqrt128),
                                  __fmul_rn(__fmul_rn(xv.z, rs), kInvSqrt128), __fmul_rn(__fmul_rn(xv.w, rs), kInvSqrt128));
    *(float4*) (dst + lane * 4) = ov;
    if (unit == 0) {
        for (int j = lane; j < 3 * H; j += 32) beta[t * 3 * H + j] = sigm(braw[t * 3 * H + j]);
        for (int j = lane; j < H; j += 32) {
            const float z = __fadd_rn(alpha[t * H + j], dtb[j]);
            const float sp = z > 20.0f ? z : logf(1.0f + expf(z));
            gdec[t * H + j] = __fmul_rn(sp, a[j]);
        }
    }
}

// a warp a (head, value column): the column's 128 key weights 4 to a lane, single-token / 2-token verify path
// (snap0 nullable: when non-null with T == 2, writes state after token 0 directly without a SnapPtrs stack frame)
template<bool WITH_SNAP>
__global__ void gdp_scan_k(const float* q, const float* k, const float* v, const float* beta, const float* gdec, float* S, float* o, int64_t T,
                           int64_t H, float* snap0) {
    const int64_t wid = (blockIdx.x * (int64_t) blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= H * 64) return;
    const int64_t h = wid / 64, j = wid % 64;
    const int64_t off = (h * 64 + j) * 128;
    float* sp = S + off;
    float s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = sp[lane + 32 * r];
    for (int64_t t = 0; t < T; ++t) {
        const float dec = expf(gdec[t * H + h]);
#pragma unroll
        for (int r = 0; r < 4; ++r) s[r] *= dec;
        for (int u = 0; u < 3; ++u) {
            const float* kk = k + ((t * 3 + u) * H + h) * 128;
            float kv[4], dot = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                kv[r] = kk[lane + 32 * r];
                dot += s[r] * kv[r];
            }
            dot = warp_sum(dot);
            const float delta = (v[((t * 3 + u) * H + h) * 64 + j] - dot) * beta[(t * 3 + u) * H + h];
#pragma unroll
            for (int r = 0; r < 4; ++r) s[r] += kv[r] * delta;
        }
        const float* qq = q + (t * H + h) * 128;
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) dot += s[r] * qq[lane + 32 * r];
        dot = warp_sum(dot);
        if (lane == 0) o[(t * H + h) * 64 + j] = dot * 0.088388347648318440f;
        if constexpr (WITH_SNAP) {
            if (t == 0) {
                float* sn = snap0 + off;
#pragma unroll
                for (int r = 0; r < 4; ++r) sn[lane + 32 * r] = s[r];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) sp[lane + 32 * r] = s[r];
}

// Multi-token tiled scan (prompt & verify): grid (4, H) = 96 blocks for H=24; each block of 8 warps handles 16 value
// columns (2 per warp) and stages BT = 8 tokens of q, k, v, beta and expf(gdec) once in shared memory (16x fewer global
// loads of q/k, 512x fewer expf calls, 2x shared-mem reuse per warp), executing the exact same per-lane arithmetic as gdp_scan_k.
template<bool WITH_SNAP>
__global__ void __launch_bounds__(256, 2) gdp_scan_tiled_k(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                                           const float* __restrict__ beta, const float* __restrict__ gdec, float* __restrict__ S,
                                                           float* __restrict__ o, int64_t T, int64_t H, SnapPtrs snaps) {
    constexpr int BT = 8;
    __shared__ float sq[BT][128];
    __shared__ float sk[BT][3][128];
    __shared__ float sv[BT][3][16];
    __shared__ float sbeta[BT][3];
    __shared__ float sdec[BT];
    const int64_t h = blockIdx.y;
    const int j0 = (int) blockIdx.x * 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ja = j0 + warp, jb = j0 + 8 + warp;
    float* spa = S + (h * 64 + ja) * 128;
    float* spb = S + (h * 64 + jb) * 128;
    float sa[4], sb[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        sa[r] = spa[lane + 32 * r];
        sb[r] = spb[lane + 32 * r];
    }
    for (int64_t t0 = 0; t0 < T; t0 += BT) {
        const int tb = (int) min((int64_t) BT, T - t0);
        // Cooperative coalesced float4 loads of q (tb*32 float4s) and k (tb*96 float4s)
        for (int i = tid; i < tb * 32; i += 256) {
            const int tt = i >> 5, c4 = i & 31;
            *(float4*) &sq[tt][c4 * 4] = *(const float4*) (q + ((t0 + tt) * H + h) * 128 + c4 * 4);
        }
        for (int i = tid; i < tb * 96; i += 256) {
            const int tt = i / 96, rem = i % 96, u = rem >> 5, c4 = rem & 31;
            *(float4*) &sk[tt][u][c4 * 4] = *(const float4*) (k + (((t0 + tt) * 3 + u) * H + h) * 128 + c4 * 4);
        }
        for (int i = tid; i < tb * 3 * 16; i += 256) {
            const int tt = i / 48, rem = i % 48, u = rem >> 4, jj = rem & 15;
            sv[tt][u][jj] = v[(((t0 + tt) * 3 + u) * H + h) * 64 + j0 + jj];
        }
        if (tid < tb * 3) {
            const int tt = tid / 3, u = tid % 3;
            sbeta[tt][u] = beta[((t0 + tt) * 3 + u) * H + h];
        }
        if (tid < tb) {
            sdec[tid] = expf(gdec[(t0 + tid) * H + h]);
        }
        __syncthreads();
        for (int tt = 0; tt < tb; ++tt) {
            const float dec = sdec[tt];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sa[r] *= dec;
                sb[r] *= dec;
            }
#pragma unroll
            for (int u = 0; u < 3; ++u) {
                float kv[4], dota = 0.0f, dotb = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    kv[r] = sk[tt][u][lane + 32 * r];
                    dota += sa[r] * kv[r];
                    dotb += sb[r] * kv[r];
                }
                dota = warp_sum(dota);
                dotb = warp_sum(dotb);
                const float bt = sbeta[tt][u];
                const float da = (sv[tt][u][warp] - dota) * bt;
                const float db = (sv[tt][u][warp + 8] - dotb) * bt;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    sa[r] += kv[r] * da;
                    sb[r] += kv[r] * db;
                }
            }
            float oa = 0.0f, ob = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float qv = sq[tt][lane + 32 * r];
                oa += sa[r] * qv;
                ob += sb[r] * qv;
            }
            oa = warp_sum(oa);
            ob = warp_sum(ob);
            if (lane == 0) {
                const int64_t obase = ((t0 + tt) * H + h) * 64;
                o[obase + ja] = oa * 0.088388347648318440f;
                o[obase + jb] = ob * 0.088388347648318440f;
            }
            if constexpr (WITH_SNAP) {
                if (t0 + tt + 1 < T) {
                    float* sn = snaps.p[t0 + tt];
                    float* sna = sn + (h * 64 + ja) * 128;
                    float* snb = sn + (h * 64 + jb) * 128;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        sna[lane + 32 * r] = sa[r];
                        snb[lane + 32 * r] = sb[r];
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        spa[lane + 32 * r] = sa[r];
        spb[lane + 32 * r] = sb[r];
    }
}

// a block (D threads) a (row, head): o * silu(gate), its RMS norm over the head, times the weight
__global__ void gdp_out_k(const float* o, const float* gate, const float* w, float* y, int64_t H, int64_t D, float eps) {
    const int64_t t = blockIdx.x, h = blockIdx.y;
    const int i = threadIdx.x;
    const int64_t at = (t * H + h) * D + i;
    const float z = __fmul_rn(o[at], silu(gate[at]));
    const double ss = block_sum_d((double) __fmul_rn(z, z));
    const float rs = 1.0f / sqrtf((float) (ss / (double) D) + eps);
    y[at] = __fmul_rn(__fmul_rn(z, rs), w[h * D + i]);
}

// ---- attention and the indexer ----

__global__ void cache_put_k(const float* x, int64_t xs, __half* c, int64_t p0, int64_t D) {
    const int64_t t = blockIdx.x;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) c[(p0 + t) * D + i] = __float2half_rn(x[t * xs + i]);
}

// a block (D = 256 threads) a (row, head): the visible keys in tiles of 256, an online softmax, a thread an output value
// (ks / vs not null: the selected rows gathered, row t's j-th at [t K + j] - the same values in the same order)
__global__ void attn_k(const float* q, const __half* kc, const __half* vc, const int32_t* sel, int64_t K, float* out, int64_t H, int64_t p0, float scale,
                       const __half* ks, const __half* vs) {
    constexpr int D = 256;
    __shared__ float qs[D];
    __shared__ float ps[256];
    __shared__ int ks_[256];
    const int64_t t = blockIdx.x, h = blockIdx.y;
    const int i = threadIdx.x;
    const int64_t pos = p0 + t;
    qs[i] = q[(t * H + h) * D + i];
    __syncthreads();
    const int64_t n = sel ? K : pos + 1;
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int64_t base = 0; base < n; base += 256) {
        int64_t key = -1;
        if (base + i < n) {
            key = sel ? (int64_t) sel[t * K + base + i] : base + i;
            if (key < 0 || key > pos) key = -1;
        }
        float sc = -INFINITY;
        if (key >= 0) {
            const __half2* kr = (const __half2*) (ks ? ks + (t * K + base + i) * D : kc + key * D);
            float s = 0.0f;
            for (int d = 0; d < D / 2; ++d) {
                const float2 kv = __half22float2(kr[d]);
                s += qs[2 * d] * kv.x + qs[2 * d + 1] * kv.y;
            }
            sc = s * scale;
        }
        const float tmax = block_max(sc);
        const float mn = fmaxf(m, tmax);
        const float p = key >= 0 ? expf(sc - mn) : 0.0f;
        __syncthreads();
        ps[i] = p;
        ks_[i] = (int) key;
        const float psum = block_sum(p);
        const float corr = m == -INFINITY ? 0.0f : expf(m - mn);
        l = l * corr + psum;
        acc *= corr;
        const int cnt = (int) min((int64_t) 256, n - base);
        for (int j = 0; j < cnt; ++j) {
            if (ks_[j] >= 0) acc += ps[j] * __half2float(vs ? vs[(t * K + base + j) * D + i] : vc[(int64_t) ks_[j] * D + i]);
        }
        m = mn;
        __syncthreads();
    }
    out[(t * H + h) * D + i] = l > 0.0f ? acc / l : 0.0f;
}

// a long context's rows: key p in the ring [M][D] at p % M when p >= split, else in the host's rows [p][D] (mapped)
__device__ __forceinline__ const __half* kv_row(const __half* ring, const __half* host, int64_t M, int64_t split, int64_t p) {
    return p >= split ? ring + (p % M) * 256 : host + p * 256;
}

// a warp a selected row: its key and value rows (512 bytes each) into the staging rows [T][K][256]
__global__ void kv_gather_k(const int32_t* sel, int64_t K, int64_t T, const __half* kr, const __half* vr, int64_t M, int64_t split, const __half* kh,
                            const __half* vh, __half* ks, __half* vs, int64_t p0) {
    const int64_t w = (blockIdx.x * (int64_t) blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (w >= T * K) return;
    const int64_t t = w / K, key = sel[w];
    if (key < 0 || key > p0 + t) return;
    const uint4* a = (const uint4*) kv_row(kr, kh, M, split, key);
    const uint4* b = (const uint4*) kv_row(vr, vh, M, split, key);
    ((uint4*) (ks + w * 256))[lane] = a[lane];
    ((uint4*) (vs + w * 256))[lane] = b[lane];
}

// a prompt's attention over its selected keys: a block a row, every head (one key / value head: a key row read once
// for all of them), 32 keys a tile in shared memory; a thread two (head, key) scores, then a value column of all heads
constexpr int SPT = 32, SPH = 16, SPK = 129;   // keys a tile, heads, a key row's words in shared memory (odd: no conflicts)
__global__ void __launch_bounds__(256) attn_sparse_k(const float* q, const int32_t* sel, int64_t K, const __half* kr, const __half* vr, int64_t M,
                                                     int64_t split, const __half* kh, const __half* vh, float* out, int64_t p0, float scale) {
    extern __shared__ float sm[];
    float* qs = sm;                                  // [16][256]
    uint32_t* kt = (uint32_t*) (qs + SPH * 256);     // [32][129] words (half pairs)
    __half* vt = (__half*) (kt + SPT * SPK);         // [32][256]
    float* ps = (float*) (vt + SPT * 256);           // [16][32]
    float* cr = ps + SPH * SPT;                      // [16]
    __shared__ int64_t keys[SPT];
    const int64_t t = blockIdx.x, pos = p0 + t;
    const int i = threadIdx.x, lane = i & 31, wp = i >> 5;
    for (int j = i; j < SPH * 256; j += 256) qs[j] = q[t * SPH * 256 + j];
    float acc[SPH];
#pragma unroll
    for (int h = 0; h < SPH; ++h) acc[h] = 0.0f;
    // each warp keeps heads wp and wp + 8: their running max and sum (the same in every lane)
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    for (int64_t base = 0; base < K; base += SPT) {
        __syncthreads();
        if (i < SPT) {
            int64_t key = base + i < K ? (int64_t) sel[t * K + base + i] : -1;
            if (key < 0 || key > pos) key = -1;
            keys[i] = key;
        }
        __syncthreads();
        // the tile's rows: 32 keys x 32 pieces of 16 bytes, for keys and for values
        for (int c = i; c < SPT * 32; c += 256) {
            const int r = c >> 5, w = c & 31;
            const int64_t key = keys[r];
            uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
            if (key >= 0) {
                a = ((const uint4*) kv_row(kr, kh, M, split, key))[w];
                b = ((const uint4*) kv_row(vr, vh, M, split, key))[w];
            }
            uint32_t* kd = kt + r * SPK + w * 4;
            kd[0] = a.x; kd[1] = a.y; kd[2] = a.z; kd[3] = a.w;
            ((uint4*) (vt + r * 256))[w] = b;
        }
        __syncthreads();
        // scores: lane the key, heads wp and wp + 8
        const bool ok = keys[lane] >= 0;
        float s0 = 0.0f, s1 = 0.0f;
        {
            const uint32_t* kk = kt + lane * SPK;
            const float* q0 = qs + wp * 256;
            const float* q1 = qs + (wp + 8) * 256;
            for (int d = 0; d < 128; ++d) {
                const uint32_t u = kk[d];
                const float2 kv = __half22float2(*(const __half2*) &u);
                s0 += q0[2 * d] * kv.x + q0[2 * d + 1] * kv.y;
                s1 += q1[2 * d] * kv.x + q1[2 * d + 1] * kv.y;
            }
        }
        s0 = ok ? s0 * scale : -INFINITY;
        s1 = ok ? s1 * scale : -INFINITY;
        float t0 = s0, t1 = s1;
        for (int o = 16; o > 0; o >>= 1) {
            t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, o));
            t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, o));
        }
        const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
        const float p0v = ok && n0 != -INFINITY ? expf(s0 - n0) : 0.0f;
        const float p1v = ok && n1 != -INFINITY ? expf(s1 - n1) : 0.0f;
        float u0 = p0v, u1 = p1v;
        for (int o = 16; o > 0; o >>= 1) {
            u0 += __shfl_xor_sync(0xffffffffu, u0, o);
            u1 += __shfl_xor_sync(0xffffffffu, u1, o);
        }
        const float c0 = m0 == -INFINITY ? 0.0f : expf(m0 - n0), c1 = m1 == -INFINITY ? 0.0f : expf(m1 - n1);
        l0 = l0 * c0 + u0;
        l1 = l1 * c1 + u1;
        m0 = n0;
        m1 = n1;
        ps[wp * SPT + lane] = p0v;
        ps[(wp + 8) * SPT + lane] = p1v;
        if (lane == 0) {
            cr[wp] = c0;
            cr[wp + 8] = c1;
        }
        __syncthreads();
        // the values: thread i the column i of every head
#pragma unroll
        for (int h = 0; h < SPH; ++h) acc[h] *= cr[h];
        for (int j = 0; j < SPT; ++j) {
            const float v = __half2float(vt[j * 256 + i]);
#pragma unroll
            for (int h = 0; h < SPH; ++h) acc[h] += ps[h * SPT + j] * v;
        }
    }
    __syncthreads();
    // the sums: lane 0 of each warp to shared memory
    if (lane == 0) {
        cr[wp] = l0;
        cr[wp + 8] = l1;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < SPH; ++h) out[(t * SPH + h) * 256 + i] = cr[h] > 0.0f ? acc[h] / cr[h] : 0.0f;
}

// ---- the top-k of a few long rows (a decode step's indexer scores past tens of thousands of keys): glm5next's top-k
// (the K largest, the lowest places first among equals, written by place) with a row's work spread over many blocks:
// three radix passes of 11, 11 and 10 bits (block histograms added into the row's), then each block's share written in
// place order after the blocks before it
__device__ __forceinline__ uint32_t tk_key(float f) {
    const uint32_t u = __float_as_uint(f == 0.f ? 0.f : f);   // (-0 equals 0)
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
struct TkState { uint32_t prefix, mask, left, pad; };
constexpr int TKB = 256;

__global__ void __launch_bounds__(TKB) tkb_hist_k(const float* score, int64_t n, int64_t ld, int64_t seg, uint32_t* hist, const TkState* st, int shift, int bits) {
    __shared__ uint32_t h[2048];
    const int64_t t = blockIdx.y;
    const float* row = score + t * ld;
    const int nb = 1 << bits;
    for (int b = threadIdx.x; b < nb; b += TKB) h[b] = 0;
    __syncthreads();
    const uint32_t prefix = st[t].prefix, mask = st[t].mask;
    const int64_t j0 = blockIdx.x * seg, j1 = min(j0 + seg, n);
    for (int64_t j = j0 + threadIdx.x; j < j1; j += TKB) {
        const uint32_t k = tk_key(row[j]);
        if ((k & mask) == prefix) atomicAdd(&h[(k >> shift) & (nb - 1)], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < nb; b += TKB) {
        if (h[b]) atomicAdd(&hist[t * 2048 + b], h[b]);
    }
}

__global__ void tkb_init_k(uint32_t* hist, TkState* st, uint32_t K) {
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) hist[blockIdx.x * 2048 + b] = 0;
    if (threadIdx.x == 0) st[blockIdx.x] = TkState{0, 0, K, 0};
}

// a block a row: the digit the K-th largest has, the row's histogram zeroed for the next pass
__global__ void __launch_bounds__(TKB) tkb_select_k(uint32_t* hist, TkState* st, int shift, int bits) {
    __shared__ uint32_t h[2048];
    const int64_t t = blockIdx.x;
    const int nb = 1 << bits;
    for (int b = threadIdx.x; b < nb; b += TKB) {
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
__global__ void __launch_bounds__(TKB) tkb_count_k(const float* score, int64_t n, int64_t ld, int64_t seg, const TkState* st, uint32_t* cnt) {
    __shared__ uint32_t g[TKB / 32], e[TKB / 32];
    const int64_t t = blockIdx.y;
    const float* row = score + t * ld;
    const uint32_t kth = st[t].prefix;
    const int64_t j0 = blockIdx.x * seg, j1 = min(j0 + seg, n);
    uint32_t gt = 0, eq = 0;
    for (int64_t j = j0 + threadIdx.x; j < j1; j += TKB) {
        const uint32_t k = tk_key(row[j]);
        gt += k > kth;
        eq += k == kth;
    }
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if ((threadIdx.x & 31) == 0) { g[threadIdx.x >> 5] = gt; e[threadIdx.x >> 5] = eq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t a = 0, b = 0;
        for (int w = 0; w < TKB / 32; ++w) { a += g[w]; b += e[w]; }
        cnt[(t * gridDim.x + blockIdx.x) * 2] = a;
        cnt[(t * gridDim.x + blockIdx.x) * 2 + 1] = b;
    }
}

// each block's places in order, after the blocks before it (the equals the K still has room for, lowest places first)
__global__ void __launch_bounds__(TKB) tkb_write_k(const float* score, int64_t n, int64_t ld, int64_t seg, const TkState* st, const uint32_t* cnt,
                                                   int32_t* sel, int64_t K) {
    __shared__ uint32_t wq[TKB / 32], we[TKB / 32];
    __shared__ uint32_t base_out, base_eq;
    const int64_t t = blockIdx.y;
    const float* row = score + t * ld;
    const uint32_t kth = st[t].prefix, ties = st[t].left;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (threadIdx.x == 0) {
        uint32_t gb = 0, eb = 0;
        for (unsigned b = 0; b < blockIdx.x; ++b) { gb += cnt[(t * gridDim.x + b) * 2]; eb += cnt[(t * gridDim.x + b) * 2 + 1]; }
        base_out = gb + min(eb, ties);
        base_eq = eb;
    }
    __syncthreads();
    uint32_t out = base_out, eqs = base_eq;
    int32_t* o = sel + t * K;
    const int64_t j0 = blockIdx.x * seg, j1 = min(j0 + seg, n);
    for (int64_t c = j0; c < j1; c += TKB) {
        const int64_t j = c + threadIdx.x;
        uint32_t k = 0;
        bool isg = false, ise = false;
        if (j < j1) {
            k = tk_key(row[j]);
            isg = k > kth;
            ise = k == kth;
        }
        // the equals before this one (in place order): its rank among them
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
        if (take && at < (uint32_t) K) o[at] = (int32_t) j;
        uint32_t tq = 0, te = 0;
        for (int w = 0; w < TKB / 32; ++w) { tq += wq[w]; te += we[w]; }
        out += tq;
        eqs += te;
        __syncthreads();
    }
}

// the same scores for long rows (4 heads of 128): four lanes a key, each 32 of its values (another order of sums), the key
// rows read whole by the warp
__global__ void __launch_bounds__(256) idx_score4_k(const float* q, const float* w, float ws, const __half* keys, float* score, int64_t n, int64_t ld,
                                                    int64_t p0) {
    __shared__ float qs[4][4 * 33];
    const int64_t t = blockIdx.y;
    for (int i = threadIdx.x; i < 512; i += 256) {
        const int h = i >> 7, d = i & 127;
        qs[h][(d >> 5) * 33 + (d & 31)] = q[t * 512 + i];
    }
    __syncthreads();
    const int part = threadIdx.x & 3;
    const int64_t j = blockIdx.x * 64 + (threadIdx.x >> 2);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    const bool live = j < n && j <= p0 + t;
    if (live) {
        const uint4* kr = (const uint4*) (keys + j * 128 + part * 32);
        const float* q0 = &qs[0][part * 33];
        const float* q1 = &qs[1][part * 33];
        const float* q2 = &qs[2][part * 33];
        const float* q3 = &qs[3][part * 33];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 u = kr[c];
            const uint32_t wv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 kv = __half22float2(*(const __half2*) &wv[e]);
                const int d = c * 8 + e * 2;
                a0 += q0[d] * kv.x + q0[d + 1] * kv.y;
                a1 += q1[d] * kv.x + q1[d + 1] * kv.y;
                a2 += q2[d] * kv.x + q2[d + 1] * kv.y;
                a3 += q3[d] * kv.x + q3[d + 1] * kv.y;
            }
        }
    }
    for (int o = 1; o < 4; o <<= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
    if (part == 0 && j < n) {
        const float* wr = w + t * 4;
        score[t * ld + j] = live ? fmaxf(a0, 0.f) * __fmul_rn(wr[0], ws) + fmaxf(a1, 0.f) * __fmul_rn(wr[1], ws) + fmaxf(a2, 0.f) * __fmul_rn(wr[2], ws)
                                       + fmaxf(a3, 0.f) * __fmul_rn(wr[3], ws)
                                 : -INFINITY;
    }
}

// 100% bit-exact tiled indexer scorer for H == 4, D == 128: cooperatively loads 64 key rows via coalesced uint4 reads
// into padded shared memory (zero bank conflicts), then each thread accumulates all 4 heads in the exact d = 0..127 order
// of idx_score_k (4x fewer global reads, fully coalesced).
__global__ void __launch_bounds__(64) idx_score_tiled4_k(const float* __restrict__ q, const float* __restrict__ w, float ws,
                                                         const __half* __restrict__ keys, float* __restrict__ score, int64_t n, int64_t ld, int64_t p0) {
    __shared__ float qs[4][128];
    __shared__ uint32_t kt[64][65];
    const int64_t t = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t j0 = (int64_t) blockIdx.x * 64;
    for (int i = tid; i < 512; i += 64) qs[i >> 7][i & 127] = q[t * 512 + i];
    for (int c = tid; c < 64 * 16; c += 64) {
        const int kl = c >> 4, v = c & 15;
        const int64_t kj = j0 + kl;
        uint4 a = make_uint4(0, 0, 0, 0);
        if (kj < n && kj <= p0 + t) a = ((const uint4*) (keys + kj * 128))[v];
        uint32_t* dst = kt[kl] + v * 4;
        dst[0] = a.x;
        dst[1] = a.y;
        dst[2] = a.z;
        dst[3] = a.w;
    }
    __syncthreads();
    const int64_t j = j0 + tid;
    if (j >= n) return;
    if (j > p0 + t) {
        score[t * ld + j] = -INFINITY;
        return;
    }
    const uint32_t* kr = kt[tid];
    float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
#pragma unroll 8
    for (int d = 0; d < 64; ++d) {
        const uint32_t u = kr[d];
        const float2 kv = __half22float2(*(const __half2*) &u);
        qk0 += qs[0][2 * d] * kv.x;
        qk0 += qs[0][2 * d + 1] * kv.y;
        qk1 += qs[1][2 * d] * kv.x;
        qk1 += qs[1][2 * d + 1] * kv.y;
        qk2 += qs[2][2 * d] * kv.x;
        qk2 += qs[2][2 * d + 1] * kv.y;
        qk3 += qs[3][2 * d] * kv.x;
        qk3 += qs[3][2 * d + 1] * kv.y;
    }
    const float* wr = w + t * 4;
    float s = 0.0f;
    s += fmaxf(qk0, 0.0f) * __fmul_rn(wr[0], ws);
    s += fmaxf(qk1, 0.0f) * __fmul_rn(wr[1], ws);
    s += fmaxf(qk2, 0.0f) * __fmul_rn(wr[2], ws);
    s += fmaxf(qk3, 0.0f) * __fmul_rn(wr[3], ws);
    score[t * ld + j] = s;
}

// a thread a (row, key): ggml's lightning indexer (each head's dot, relu, times its weight, summed over the heads)
__global__ void idx_score_k(const float* q, const float* w, float ws, const __half* keys, float* score, int64_t H, int64_t D, int64_t n, int64_t ld, int64_t p0) {
    extern __shared__ float qs[];
    const int64_t t = blockIdx.y;
    for (int64_t i = threadIdx.x; i < H * D; i += blockDim.x) qs[i] = q[t * H * D + i];
    __syncthreads();
    const int64_t j = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (j >= n) return;
    if (j > p0 + t) {
        score[t * ld + j] = -INFINITY;
        return;
    }
    const __half* kr = keys + j * D;
    float s = 0.0f;
    for (int64_t hh = 0; hh < H; ++hh) {
        float qk = 0.0f;
        for (int64_t d = 0; d < D; ++d) qk += qs[hh * D + d] * __half2float(kr[d]);
        s += fmaxf(qk, 0.0f) * __fmul_rn(w[t * H + hh], ws);
    }
    score[t * ld + j] = s;
}


// ---- a prompt pass's attention and indexer through products (cuBLAS, half in, float32 sums) ----

// a block a row of S [R][ld] (row r: token r / H of the block, at position pos0 + r / H): the keys past its position, and
// past those its selection lists (sel [R / H][K], nullable) leave out, masked; P [R][ld] half = softmax(S scale) (0 where
// masked and at columns n..ld)
__global__ void att_soft_k(const float* S, __half* P, int64_t H, int64_t n, int64_t ld, int64_t pos0, const int32_t* sel, int64_t K, float scale) {
    extern __shared__ uint32_t bits[];
    const int64_t r = blockIdx.x, tt = r / H, pos = pos0 + tt;
    const int i = threadIdx.x, nt = blockDim.x;
    const int64_t nw = (ld + 31) / 32;
    const float* srow = S + r * ld;
    __half* prow = P + r * ld;
    if (sel) {
        for (int64_t w = i; w < nw; w += nt) bits[w] = 0;
        __syncthreads();
        for (int64_t j = i; j < K; j += nt) {
            const int32_t key = sel[tt * K + j];
            if (key >= 0 && key <= pos && key < n) atomicOr(&bits[key >> 5], 1u << (key & 31));
        }
        __syncthreads();
    }
    auto ok = [&](int64_t j) { return j < n && j <= pos && (!sel || ((bits[j >> 5] >> (j & 31)) & 1)); };
    float m = -INFINITY;
    for (int64_t j = i; j < ld; j += nt)
        if (ok(j)) m = fmaxf(m, srow[j] * scale);
    m = block_max(m);
    float sum = 0.0f;
    for (int64_t j = i; j < ld; j += nt)
        if (ok(j)) sum += expf(srow[j] * scale - m);
    sum = block_sum(sum);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int64_t j = i; j < ld; j += nt) prow[j] = __float2half_rn(ok(j) ? expf(srow[j] * scale - m) * inv : 0.0f);
}

// dst [D][ld] = src [n][D]^T (half), zeros at columns n..ld
__global__ void tr_h_k(const __half* src, __half* dst, int64_t n, int64_t D, int64_t ld) {
    __shared__ __half tile[32][33];
    const int64_t j0 = blockIdx.x * 32, d0 = blockIdx.y * 32;
    const int tx = threadIdx.x, ty = threadIdx.y;
    for (int k = ty; k < 32; k += 8) {
        const int64_t j = j0 + k, d = d0 + tx;
        tile[k][tx] = (j < n && d < D) ? src[j * D + d] : __float2half(0.0f);
    }
    __syncthreads();
    for (int k = ty; k < 32; k += 8) {
        const int64_t d = d0 + k, j = j0 + tx;
        if (d < D && j < ld) dst[d * ld + j] = tile[tx][k];
    }
}

// the indexer's scores from its heads' products S [T][H][ld]: score [T][ld] = sum over heads of relu(S) w ws (-inf past
// each row's position)
__global__ void idx_red_k(const float* S, const float* w, float ws, float* score, int64_t H, int64_t n, int64_t ld, int64_t pos0) {
    const int64_t t = blockIdx.y;
    const int64_t j = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (j >= ld) return;
    if (j >= n || j > pos0 + t) {
        score[t * ld + j] = -INFINITY;
        return;
    }
    float s = 0.0f;
    for (int64_t hh = 0; hh < H; ++hh) s += fmaxf(S[(t * H + hh) * ld + j], 0.0f) * __fmul_rn(w[t * H + hh], ws);
    score[t * ld + j] = s;
}

// dst row pos[k] = src row k (rows of D floats)
__global__ void rows_put_k(const float* src, const int32_t* pos, float* dst, int64_t D) {
    const int64_t k = blockIdx.y;
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < D) dst[(int64_t) pos[k] * D + i] = src[k * D + i];
}

// ---- the MoE ----

// a block (256 threads) a row: sigmoid, the biased scores, K rounds of the block's largest (the lower index on a tie)
__global__ void route_k(const float* logits, const float* bias, int32_t* ids, float* w, int64_t E, int64_t K, float scale) {
    __shared__ float sel_s[256];
    __shared__ int sel_i[256];
    __shared__ int picked[32];
    __shared__ float pw[32];
    const int64_t t = blockIdx.x;
    const int i = threadIdx.x;
    float p[4], s[4];
    bool taken[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int64_t e = i + 256 * r;
        taken[r] = e >= E;
        p[r] = e < E ? sigm(logits[t * E + e]) : 0.0f;
        s[r] = e < E ? p[r] + bias[e] : -INFINITY;
    }
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int bi = 1 << 30;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = i + 256 * r;
            if (!taken[r] && (s[r] > best || (s[r] == best && e < bi))) { best = s[r]; bi = e; }
        }
        sel_s[i] = best;
        sel_i[i] = bi;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (i < st) {
                const float o = sel_s[i + st];
                const int oi = sel_i[i + st];
                if (o > sel_s[i] || (o == sel_s[i] && oi < sel_i[i])) { sel_s[i] = o; sel_i[i] = oi; }
            }
            __syncthreads();
        }
        const int win = sel_i[0];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (i + 256 * r == win) {
                taken[r] = true;
                picked[k] = win;
                pw[k] = p[r];
            }
        }
        __syncthreads();
    }
    if (i == 0) {
        double sd = 0.0;
        for (int k = 0; k < K; ++k) sd += (double) pw[k];
        const float sum = fmaxf((float) sd, 6.103515625e-5f);
        for (int k = 0; k < K; ++k) {
            ids[t * K + k] = picked[k];
            w[t * K + k] = __fmul_rn(pw[k] / sum, scale);
        }
    }
}

__global__ void act_k(float* x, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) x[i] = nc_act(x[i]);
}

// a block (256 threads) a block of 256 values
__global__ void q8k_k(const float* x, int8_t* q, float* d, int64_t n) {
    const int64_t b = blockIdx.x;  // over T * n / 256
    const float v = x[b * 256 + threadIdx.x];
    const float amax = block_max(fabsf(v));
    if (amax > 0.0f) {
        const float inv = __fdiv_rn(127.0f, amax);
        int qi = __float2int_rn(__fmul_rn(v, inv));
        qi = max(-127, min(127, qi));
        q[b * 256 + threadIdx.x] = (int8_t) qi;
        if (threadIdx.x == 0) d[b] = __fdiv_rn(amax, 127.0f);
    } else {
        q[b * 256 + threadIdx.x] = 0;
        if (threadIdx.x == 0) d[b] = 0.0f;
    }
}

__device__ __forceinline__ uint32_t u16_at(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t u32_at(const uint8_t* p) { return u16_at(p) | (u16_at(p + 2) << 16); }

// Q3_K: hmask [32], qs [64], 12 scale bytes (6 bits, minus 32), half d. Sub s (32 values): its two halves' scales
__device__ __forceinline__ int q3_scale(const uint8_t* sc, int k) {
    const int lo = k < 8 ? (sc[k] & 15) : (sc[k - 8] >> 4);
    const int hi = (sc[8 + (k & 3)] >> (2 * (k >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// Q4_K's 6-bit scale and min j of 8 from the 12 bytes at q
__device__ __forceinline__ void scale_min_k4(const uint8_t* q, int j, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// The int8 products: grid (rows / 8, tiles), 8 warps a block, a warp a row; lane l of an iteration takes block
// 4 it + l / 8, sub l % 8; the block's integers summed over its 8 lanes, the floats in order by lane 0
template<int TYPE>
__global__ void xmv_k(const void* const* wptrs, const int32_t* tiles, const int32_t* arow, const int8_t* q, const float* d, float* y, int64_t rows,
                      int64_t cols) {
    const int64_t row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int e0 = tiles[2 * blockIdx.y], cnt = tiles[2 * blockIdx.y + 1];
    constexpr int BB = TYPE == 11 ? 110 : 144;
    const int nb = (int) (cols / 256);
    const uint8_t* wr = (const uint8_t*) wptrs[e0] + row * (int64_t) nb * BB;
    float bv[4][8];
    const int s = lane & 7;
    for (int it = 0; it < 4; ++it) {
        const int blk = it * 4 + (lane >> 3);
        int vals[8];
        int sc0 = 0, sc1 = 0, mn = 0;
        float dw = 0.0f, dmw = 0.0f;
        if (blk < nb) {
            const uint8_t* b = wr + blk * BB;
            if (TYPE == 11) {
                const int n = s / 4, j = s % 4;
                sc0 = q3_scale(b + 96, 8 * n + 2 * j);
                sc1 = q3_scale(b + 96, 8 * n + 2 * j + 1);
                dw = __half2float(*(const __half*) (b + 108));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t qq = (u32_at(b + 32 + 32 * n + 4 * i) >> (2 * j)) & 0x03030303u;
                    const uint32_t hh = (u32_at(b + 4 * i) >> (4 * n + j)) & 0x01010101u;
                    vals[i] = (int) __vsub4(qq | (hh << 2), 0x04040404u);
                }
            } else {
                scale_min_k4(b + 4, s, sc0, mn);
                dw = __half2float(*(const __half*) b);
                dmw = __half2float(*(const __half*) (b + 2));
#pragma unroll
                for (int i = 0; i < 8; ++i) vals[i] = (int) ((u32_at(b + 16 + 32 * (s / 2) + 4 * i) >> (4 * (s & 1))) & 0x0f0f0f0fu);
            }
        }
        for (int r = 0; r < 8; ++r) {
            const bool on = r < cnt && blk < nb;
            int64_t ar = 0;
            int isc = 0, imn = 0;
            if (on) {
                ar = arow ? arow[e0 + r] : e0 + r;
                const int* a = (const int*) (q + ar * cols + blk * 256 + s * 32);
                int i0 = 0, i1 = 0, as = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    i0 = __dp4a(vals[i], a[i], i0);
                    i1 = __dp4a(vals[i + 4], a[i + 4], i1);
                }
                if (TYPE == 11) {
                    isc = sc0 * i0 + sc1 * i1;
                } else {
                    isc = sc0 * (i0 + i1);
#pragma unroll
                    for (int i = 0; i < 8; ++i) as = __dp4a(0x01010101, a[i], as);
                    imn = mn * as;
                }
            }
            // (every lane takes part in the shuffles; the integers' sum is the same in any order)
            isc += __shfl_xor_sync(0xffffffffu, isc, 1);
            isc += __shfl_xor_sync(0xffffffffu, isc, 2);
            isc += __shfl_xor_sync(0xffffffffu, isc, 4);
            imn += __shfl_xor_sync(0xffffffffu, imn, 1);
            imn += __shfl_xor_sync(0xffffffffu, imn, 2);
            imn += __shfl_xor_sync(0xffffffffu, imn, 4);
            float v = 0.0f;
            if (on) {
                const float da = d[ar * (cols / 256) + blk];
                if (TYPE == 11) v = __fmul_rn(__fmul_rn(dw, da), __int2float_rn(isc));
                else v = __fmul_rn(da, __fsub_rn(__fmul_rn(dw, __int2float_rn(isc)), __fmul_rn(dmw, __int2float_rn(imn))));
            }
            bv[it][r] = v;
        }
    }
    for (int r = 0; r < 8; ++r) {
        float acc = 0.0f;
        for (int it = 0; it < 4; ++it) {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const float v = __shfl_sync(0xffffffffu, bv[it][r], qq * 8);
                if (it * 4 + qq < nb) acc = __fadd_rn(acc, v);
            }
        }
        if (lane == 0 && r < cnt) y[(int64_t) (e0 + r) * rows + row] = acc;
    }
}

__global__ void combine_k(const float* y, const int32_t* at, const float* w, float* out, int64_t K, int64_t C, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t t = i / C, c = i % C;
    float acc = __fmul_rn(w[t * K], y[(int64_t) at[t * K] * C + c]);
    for (int64_t k = 1; k < K; ++k) acc = __fadd_rn(acc, __fmul_rn(w[t * K + k], y[(int64_t) at[t * K + k] * C + c]));
    out[i] = acc;
}

// (NS_NC_ROUTER=f16) y[t][r] = half row W[r] . x[t] for t < T (at most 8): a block of 128 a row, half2 reads, the
// block's sums reduced in shared memory (not the float router's bits)
__global__ void __launch_bounds__(128) gemv_h_k(const __half* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    const int64_t r = blockIdx.x;
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const __half2* w2 = reinterpret_cast<const __half2*>(W + r * C);
    for (int64_t c = threadIdx.x; c < C / 2; c += 128) {
        const float2 w = __half22float2(w2[c]);
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < T) {
                const float2 v = reinterpret_cast<const float2*>(x + t * C)[c];
                s[t] = fmaf(w.x, v.x, fmaf(w.y, v.y, s[t]));
            }
    }
    __shared__ float part[4][8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        float v = s[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) part[wid][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < T) y[threadIdx.x * R + r] = part[0][threadIdx.x] + part[1][threadIdx.x] + part[2][threadIdx.x] + part[3][threadIdx.x];
}

__global__ void i2f_k(const int32_t* x, float* y, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) y[i] = (float) x[i];
}

__global__ void add2_k(const float* a, const float* b, float* y, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) y[i] = __fadd_rn(a[i], b[i]);
}

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

}  // namespace

extern "C" {

int ns_llm_nemochonk_hc_init(ns_gpu* g, const float* e, float* x, int64_t T, int64_t C) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T * C > 0) hc_init_k<<<blocks(T * C, 256), 256, 0, g->q>>>(e, x, T * C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_hc_read(ns_gpu* g, const float* x, float w0, float w1, float w2, const float* norm, float* y, int64_t T, int64_t C, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (C > 8192) return ns_fail("hc_read: rows of at most 8192");
    if (T > 0) hc_read_k<<<(unsigned) T, 256, C * sizeof(float), g->q>>>(x, w0, w1, w2, norm, y, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_hc_write(ns_gpu* g, float* x, const float* m, float w0, float w1, float w2, const float* u, int64_t T, int64_t C) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T * C > 0) hc_write_k<<<blocks(T * C, 256), 256, 0, g->q>>>(x, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], w0, w1, w2, u, T * C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_conv(ns_gpu* g, const float* xq, const float* xk, const float* xv, float* state, const float* w, float* y, int64_t T, int64_t cq,
                          int64_t ck, int64_t cv) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    SnapPtrs empty{};
    if (T > 0) conv_k<false><<<blocks(cq + ck + cv, 128), 128, 0, g->q>>>(xq, xk, xv, state, w, y, T, cq, ck, cv, empty);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_conv_snap(ns_gpu* g, const float* xq, const float* xk, const float* xv, float* state, const float* w, float* y, int64_t T, int64_t cq,
                               int64_t ck, int64_t cv, float* const* snaps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T < 1 || T > 8) return ns_fail("conv_snap: 1..8 rows");
    SnapPtrs sp{};
    for (int64_t r = 0; r + 1 < T; ++r) sp.p[r] = snaps[r];
    if (T == 1) conv_k<false><<<blocks(cq + ck + cv, 128), 128, 0, g->q>>>(xq, xk, xv, state, w, y, T, cq, ck, cv, sp);
    else conv_k<true><<<blocks(cq + ck + cv, 128), 128, 0, g->q>>>(xq, xk, xv, state, w, y, T, cq, ck, cv, sp);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_gdp_prep(ns_gpu* g, const float* y, const float* alpha, const float* braw, const float* dtb, const float* a, float* q, float* k,
                              float* v, float* beta, float* gdec, int64_t T, int64_t H, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T > 0) {
        const int64_t warps = T * 4 * H;
        // Spread small T across all SMs (2 warps/block -> 48 blocks at T=1, H=24) and use 8 warps/block for larger T
        if (warps <= 192) gdp_prep_warp_k<<<blocks(warps, 2), 64, 0, g->q>>>(y, alpha, braw, dtb, a, q, k, v, beta, gdec, T, H, eps);
        else gdp_prep_warp_k<<<blocks(warps, 8), 256, 0, g->q>>>(y, alpha, braw, dtb, a, q, k, v, beta, gdec, T, H, eps);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_gdp_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* beta, const float* gdec, float* S, float* o,
                              int64_t T, int64_t H) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T == 1) {
        gdp_scan_k<false><<<blocks(H * 64 * 32, 256), 256, 0, g->q>>>(q, k, v, beta, gdec, S, o, T, H, nullptr);
    } else if (T > 1) {
        SnapPtrs empty{};
        gdp_scan_tiled_k<false><<<dim3(4, (unsigned) H), 256, 0, g->q>>>(q, k, v, beta, gdec, S, o, T, H, empty);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_gdp_scan_snap(ns_gpu* g, const float* q, const float* k, const float* v, const float* beta, const float* gdec, float* S, float* o,
                                   int64_t T, int64_t H, float* const* snaps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T < 1 || T > 8) return ns_fail("gdp_scan_snap: 1..8 rows");
    if (T == 1) {
        gdp_scan_k<false><<<blocks(H * 64 * 32, 256), 256, 0, g->q>>>(q, k, v, beta, gdec, S, o, T, H, nullptr);
    } else if (T == 2) {
        gdp_scan_k<true><<<blocks(H * 64 * 32, 256), 256, 0, g->q>>>(q, k, v, beta, gdec, S, o, T, H, snaps[0]);
    } else {
        SnapPtrs sp{};
        for (int64_t r = 0; r + 1 < T; ++r) sp.p[r] = snaps[r];
        gdp_scan_tiled_k<true><<<dim3(4, (unsigned) H), 256, 0, g->q>>>(q, k, v, beta, gdec, S, o, T, H, sp);
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_gdp_out(ns_gpu* g, const float* o, const float* gate, const float* w, float* y, int64_t T, int64_t H, int64_t D, float eps) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (D % 32 || D > 1024) return ns_fail("gdp_out: a head of a multiple of 32, at most 1024");
    if (T > 0) gdp_out_k<<<dim3((unsigned) T, (unsigned) H), (unsigned) D, 0, g->q>>>(o, gate, w, y, H, D, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_cache_put(ns_gpu* g, const float* x, int64_t xs, void* cache, int64_t cap, int64_t p0, int64_t T, int64_t D) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (p0 + T > cap) return ns_fail("cache_put: past the cache");
    if (T > 0) cache_put_k<<<(unsigned) T, 128, 0, g->q>>>(x, xs, (__half*) cache, p0, D);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_attn(ns_gpu* g, const float* q, const void* kc, const void* vc, const int32_t* sel, int64_t K, float* out, int64_t T, int64_t H,
                          int64_t D, int64_t p0, float scale) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (D != 256) return ns_fail("attn: heads of 256");
    if (T > 0) attn_k<<<dim3((unsigned) T, (unsigned) H), 256, 0, g->q>>>(q, (const __half*) kc, (const __half*) vc, sel, K, out, H, p0, scale, nullptr, nullptr);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_attn_staged(ns_gpu* g, const float* q, const void* ks, const void* vs, const int32_t* sel, int64_t K, float* out, int64_t T,
                                 int64_t H, int64_t D, int64_t p0, float scale) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (D != 256 || !sel) return ns_fail("attn_staged: heads of 256, selected rows");
    if (T > 0) attn_k<<<dim3((unsigned) T, (unsigned) H), 256, 0, g->q>>>(q, nullptr, nullptr, sel, K, out, H, p0, scale, (const __half*) ks, (const __half*) vs);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_kv_gather(ns_gpu* g, const int32_t* sel, int64_t K, int64_t T, const void* kr, const void* vr, int64_t M, int64_t split,
                               const void* kh, const void* vh, void* ks, void* vs, int64_t p0) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (split > 0 && !kh) return ns_fail("kv_gather: rows before the ring without the host's");
    if (T > 0 && K > 0) kv_gather_k<<<blocks(T * K * 32, 256), 256, 0, g->q>>>(sel, K, T, (const __half*) kr, (const __half*) vr, M, split, (const __half*) kh,
                                                                            (const __half*) vh, (__half*) ks, (__half*) vs, p0);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_attn_sparse(ns_gpu* g, const float* q, const int32_t* sel, int64_t K, const void* kr, const void* vr, int64_t M, int64_t split,
                                 const void* kh, const void* vh, float* out, int64_t T, int64_t H, int64_t D, int64_t p0, float scale) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (D != 256 || H != SPH) return ns_fail("attn_sparse: 16 heads of 256");
    if (split > 0 && !kh) return ns_fail("attn_sparse: rows before the ring without the host's");
    const size_t smem = (SPH * 256) * 4 + SPT * SPK * 4 + SPT * 256 * 2 + SPH * SPT * 4 + SPH * 4;
    static bool attr[64] = {};
    if (!attr[g->dev & 63]) {
        NS_CU(cudaFuncSetAttribute(attn_sparse_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        attr[g->dev & 63] = true;
    }
    if (T > 0) attn_sparse_k<<<(unsigned) T, 256, smem, g->q>>>(q, sel, K, (const __half*) kr, (const __half*) vr, M, split, (const __half*) kh,
                                                               (const __half*) vh, out, p0, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int64_t ns_llm_nemochonk_topk_big_scratch(int64_t T) { return T * (2048 * 4 + (int64_t) sizeof(TkState) + 256 * 8); }

int ns_llm_nemochonk_topk_big(ns_gpu* g, const float* score, int32_t* sel, int64_t T, int64_t n, int64_t ld, int64_t K, void* scratch) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n < K) return ns_fail("topk_big: fewer values than asked for");
    if (T <= 0) return 0;
    const int64_t nb = std::min<int64_t>(256, std::max<int64_t>(1, n / 4096));
    const int64_t seg = ((n + nb - 1) / nb + TKB - 1) / TKB * TKB;
    const unsigned blk = (unsigned) ((n + seg - 1) / seg);
    uint32_t* hist = (uint32_t*) scratch;
    TkState* st = (TkState*) (hist + T * 2048);
    uint32_t* cnt = (uint32_t*) (st + T);
    tkb_init_k<<<(unsigned) T, TKB, 0, g->q>>>(hist, st, (uint32_t) K);
    const int sh[3] = {21, 10, 0}, bits[3] = {11, 11, 10};
    for (int p = 0; p < 3; ++p) {
        tkb_hist_k<<<dim3(blk, (unsigned) T), TKB, 0, g->q>>>(score, n, ld, seg, hist, st, sh[p], bits[p]);
        tkb_select_k<<<(unsigned) T, TKB, 0, g->q>>>(hist, st, sh[p], bits[p]);
    }
    tkb_count_k<<<dim3(blk, (unsigned) T), TKB, 0, g->q>>>(score, n, ld, seg, st, cnt);
    tkb_write_k<<<dim3(blk, (unsigned) T), TKB, 0, g->q>>>(score, n, ld, seg, st, cnt, sel, K);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_idx_score4(ns_gpu* g, const float* q, const float* w, float ws, const void* keys, float* score, int64_t T, int64_t n, int64_t ld,
                                int64_t p0) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T > 0 && n > 0) idx_score4_k<<<dim3(blocks(n, 64), (unsigned) T), 256, 0, g->q>>>(q, w, ws, (const __half*) keys, score, n, ld, p0);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_idx_score(ns_gpu* g, const float* q, const float* w, float ws, const void* keys, float* score, int64_t T, int64_t H, int64_t D,
                               int64_t n, int64_t ld, int64_t p0) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (H * D > 4096) return ns_fail("idx_score: H D up to 4096");
    if (T > 0 && n > 0) {
        if (H == 4 && D == 128) {
            idx_score_tiled4_k<<<dim3(blocks(n, 64), (unsigned) T), 64, 0, g->q>>>(q, w, ws, (const __half*) keys, score, n, ld, p0);
        } else {
            idx_score_k<<<dim3(blocks(n, 128), (unsigned) T), 128, H * D * sizeof(float), g->q>>>(q, w, ws, (const __half*) keys, score, H, D, n, ld, p0);
        }
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_route(ns_gpu* g, const float* logits, const float* bias, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K, float scale) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (E > 1024 || K > 32) return ns_fail("route: E up to 1024, K up to 32");
    if (T > 0) route_k<<<(unsigned) T, 256, 0, g->q>>>(logits, bias, ids, w, E, K, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_act(ns_gpu* g, float* x, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) act_k<<<blocks(n, 256), 256, 0, g->q>>>(x, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_q8k(ns_gpu* g, const float* x, int8_t* q, float* d, int64_t T, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n % 256) return ns_fail("q8k: rows of a multiple of 256");
    if (T > 0) q8k_k<<<(unsigned) (T * n / 256), 256, 0, g->q>>>(x, q, d, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_xmv(ns_gpu* g, int type, const void* wptrs, const int32_t* tiles, int64_t ntiles, const int32_t* arow, const int8_t* q,
                         const float* d, float* y, int64_t rows, int64_t cols) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (cols % 256 || cols > 4096) return ns_fail("xmv: columns a multiple of 256, at most 4096");
    if (ntiles <= 0) return 0;
    if (ntiles > 65535) return ns_fail("xmv: at most 65535 tiles a launch");
    const dim3 grid(blocks(rows, 8), (unsigned) ntiles);
    if (type == 11) xmv_k<11><<<grid, 256, 0, g->q>>>((const void* const*) wptrs, tiles, arow, q, d, y, rows, cols);
    else if (type == 12) xmv_k<12><<<grid, 256, 0, g->q>>>((const void* const*) wptrs, tiles, arow, q, d, y, rows, cols);
    else return ns_fail("xmv: Q3_K or Q4_K");
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_combine(ns_gpu* g, const float* y, const int32_t* at, const float* w, float* out, int64_t T, int64_t K, int64_t C) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T * C > 0) combine_k<<<blocks(T * C, 256), 256, 0, g->q>>>(y, at, w, out, K, C, T * C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// this GPU's cuBLAS handle on its stream
static cublasHandle_t nc_blas(ns_gpu* g) {
    static std::mutex mu;
    static cublasHandle_t h[64] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (g->dev < 0 || g->dev >= 64) return nullptr;
    if (!h[g->dev] && cublasCreate(&h[g->dev]) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetStream(h[g->dev], g->q);
    return h[g->dev];
}

int ns_llm_nemochonk_mm_f32(ns_gpu* g, const float* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    NS_TRY
    if (T <= 0 || R <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    cublasHandle_t h = nc_blas(g);
    if (!h) return ns_fail("ns_llm_nemochonk_mm_f32: no cuBLAS handle");
    const float one = 1.0f, zero = 0.0f;
    // column-major: Y^T [R, T] = W^T (W is C x R column-major) . X^T [C, T]; float32 sums (no TF32)
    const cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) R, (int) T, (int) C, &one, W, CUDA_R_32F, (int) C, x, CUDA_R_32F, (int) C,
                                           &zero, y, CUDA_R_32F, (int) R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return ns_fail("ns_llm_nemochonk_mm_f32: cublasGemmEx failed (" + std::to_string((int) st) + ")");
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_att_soft(ns_gpu* g, const float* S, void* P, int64_t R, int64_t H, int64_t n, int64_t ld, int64_t pos0, const int32_t* sel, int64_t K,
                              float scale) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    const size_t smem = sel ? (size_t) ((ld + 31) / 32) * 4 : 0;
    if (smem > 48 * 1024) return ns_fail("att_soft: up to 393216 keys with a selection");
    if (R > 0) att_soft_k<<<(unsigned) R, 256, smem, g->q>>>(S, (__half*) P, H, n, ld, pos0, sel, K, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_tr_h(ns_gpu* g, const void* src, void* dst, int64_t n, int64_t D, int64_t ld) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (ld > 0 && D > 0) tr_h_k<<<dim3((unsigned) ((ld + 31) / 32), (unsigned) ((D + 31) / 32)), dim3(32, 8), 0, g->q>>>((const __half*) src, (__half*) dst, n, D, ld);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_idx_red(ns_gpu* g, const float* S, const float* w, float ws, float* score, int64_t T, int64_t H, int64_t n, int64_t ld, int64_t pos0) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T > 0 && ld > 0) idx_red_k<<<dim3(blocks(ld, 256), (unsigned) T), 256, 0, g->q>>>(S, w, ws, score, H, n, ld, pos0);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_gemv_h(ns_gpu* g, const void* W, const float* x, float* y, int64_t T, int64_t R, int64_t C) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T > 8 || C % 2 != 0) return ns_fail("gemv_h: at most 8 rows of even length");
    if (T > 0 && R > 0) gemv_h_k<<<(unsigned) R, 128, 0, g->q>>>((const __half*) W, x, y, T, R, C);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_rows_put(ns_gpu* g, const float* src, const int32_t* pos, int64_t n, int64_t D, float* dst) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0 && D > 0) rows_put_k<<<dim3(blocks(D, 256), (unsigned) n), 256, 0, g->q>>>(src, pos, dst, D);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_i2f(ns_gpu* g, const int32_t* x, float* y, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) i2f_k<<<blocks(n, 256), 256, 0, g->q>>>(x, y, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_llm_nemochonk_add2(ns_gpu* g, const float* a, const float* b, float* y, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) add2_k<<<blocks(n, 256), 256, 0, g->q>>>(a, b, y, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
