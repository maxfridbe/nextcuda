// aam.cu: AnimateAnyMesh's kernels (aam.h): the norms, activations, attention (dense and over a mesh's neighbours),
// farthest point sampling and the flow solver's steps, all float32 as the reference runs, on the GPU's own stream;
// the linear layers are the shared diffusion kernels' (nsd.h). nextsycl's aam.cpp in CUDA, the same names, arguments
// and arithmetic: its work-group reductions are shared-memory block reductions, its local accessors shared arrays,
// and where it turned floating-point contraction off the products and sums are the _rn intrinsics (never fused).
#include "ns.h"
#include "ns_internal.hpp"
#include "aam.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {

unsigned blocks(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

__device__ __forceinline__ float gelu_erf(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
}

// reductions over the block, every thread given the result (blockDim.x a multiple of 32, at most 1024); red: 32 slots
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__device__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = red[0];
    for (int i = 1; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}

constexpr int LN_WG = 256, LN_PER = 32;  // a row of up to 8,192 values held in registers

__global__ void __launch_bounds__(LN_WG) ln_k(const float* x, int64_t C, float eps, int64_t S, int64_t T, const float* w0, const float* b0,
                                              const float* scale0, const float* shift0, const float* w1, const float* b1,
                                              const float* scale1, const float* shift1, float* out) {
    __shared__ float red[32];
    const int64_t r = blockIdx.x;
    const int l = threadIdx.x;
    const bool s1 = (r % S) >= T;
    const float* w = s1 ? w1 : w0;
    const float* b = s1 ? b1 : b0;
    const float* sc = s1 ? scale1 : scale0;
    const float* sh = s1 ? shift1 : shift0;
    const float* row = x + r * C;
    float v[LN_PER];
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < LN_PER; ++j) {
        const int64_t i = (int64_t) j * LN_WG + l;
        v[j] = i < C ? row[i] : 0.0f;
        s += v[j];
    }
    const float mean = block_sum(s, red) / (float) C;
    float s2 = 0.0f;
#pragma unroll
    for (int j = 0; j < LN_PER; ++j) {
        const int64_t i = (int64_t) j * LN_WG + l;
        const float d = i < C ? v[j] - mean : 0.0f;
        s2 += d * d;
    }
    const float inv = rsqrtf(block_sum(s2, red) / (float) C + eps);
    __syncthreads();  // every lane has read its row before any writes it (out may be x)
#pragma unroll
    for (int j = 0; j < LN_PER; ++j) {
        const int64_t i = (int64_t) j * LN_WG + l;
        if (i < C) {
            float y = (v[j] - mean) * inv;
            if (w) y = y * w[i];
            if (b) y = y + b[i];
            if (sc) y = y * (1.0f + sc[i]);
            if (sh) y = y + sh[i];
            out[r * C + i] = y;
        }
    }
}

__global__ void gated_add_k(float* x, const float* y, int64_t C, int64_t S, int64_t T, const float* gate0, const float* gate1, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t r = id / C, c = id % C;
    const float* gt = (r % S) >= T ? gate1 : gate0;
    const float add = gt ? gt[c] * y[r * C + c] : y[r * C + c];
    x[r * C + c] = x[r * C + c] + add;
}

__global__ void act_k(float* x, int64_t n, int kind) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    float y;
    if (kind == 0) y = gelu_erf(v);
    else if (kind == 1) y = v / (1.0f + expf(-v));
    else y = v / (1.0f + expf(-1.702f * v));
    x[i] = y;
}

__global__ void geglu_k(const float* x, int64_t C, float* out, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t r = id / C, c = id % C;
    out[r * C + c] = x[r * 2 * C + c] * gelu_erf(x[r * 2 * C + C + c]);
}

constexpr int ATT_WG = 256, ATT_MAXD = 1024;

__global__ void __launch_bounds__(ATT_WG) attention_k(const float* q, int64_t q_row, int64_t q_head, const float* k, int64_t k_row,
                                                      int64_t k_head, const float* v, int64_t v_row, int64_t v_head, int64_t Sq, int64_t Skv,
                                                      int64_t H, int64_t D, int64_t Dv, float scale, int causal, float* scratch, float* out,
                                                      int64_t out_row, int64_t g0) {
    __shared__ float qv[ATT_MAXD];
    __shared__ float red[32];
    const int64_t gr = blockIdx.x, gi = g0 + gr;
    const int64_t i = gi % Sq, hh = (gi / Sq) % H, b = gi / (Sq * H);
    const int l = threadIdx.x;
    const float* qr = q + (b * Sq + i) * q_row + hh * q_head;
    for (int64_t d = l; d < D; d += ATT_WG) qv[d] = qr[d];
    __syncthreads();
    const int64_t nk = causal ? i + 1 : Skv;
    float* sc = scratch + gr * Skv;
    float mx = -INFINITY;
    for (int64_t j = l; j < nk; j += ATT_WG) {
        const float* kr = k + (b * Skv + j) * k_row + hh * k_head;
        float s = 0.0f;
        for (int64_t d = 0; d < D; ++d) s += qv[d] * kr[d];
        s *= scale;
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int64_t j = l; j < nk; j += ATT_WG) {
        const float e = expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    // every lane's weights (global memory) seen by every lane
    __threadfence_block();
    __syncthreads();
    const float inv = 1.0f / sum;
    for (int64_t d = l; d < Dv; d += ATT_WG) {
        const float* vc = v + b * Skv * v_row + hh * v_head + d;
        float acc = 0.0f;
        for (int64_t j = 0; j < nk; ++j) acc += sc[j] * vc[j * v_row];
        out[(b * Sq + i) * out_row + hh * Dv + d] = acc * inv;
    }
}

constexpr int FA_Q = 128, FA_K = 32, FA_D = 64;

// Attention of 64-wide heads in one pass (FlashAttention's online softmax, float32): a thread a query row, its q and
// its sums in registers, the keys and values a tile of FA_K rows at a time in shared memory (read by every thread at
// once: broadcasts). The scores never leave the chip; the score table a cuBLAS attention writes and reads back was
// two thirds of the flow's time at 30,000 vertices.
__global__ void __launch_bounds__(FA_Q) flash64_k(const float* q, int64_t qs, const float* k, const float* v, int64_t kvs, int64_t Sq,
                                                  int64_t Skv, int64_t H, float scale, float* out) {
    __shared__ float4 ks[FA_K][FA_D / 4];
    __shared__ float4 vs[FA_K][FA_D / 4];
    const int64_t b = blockIdx.y / H, h = blockIdx.y % H;
    const int64_t i = (int64_t) blockIdx.x * FA_Q + threadIdx.x;
    const bool live = i < Sq;
    float qr[FA_D], acc[FA_D];
#pragma unroll
    for (int d = 0; d < FA_D; ++d) {
        qr[d] = live ? q[(b * Sq + i) * qs + h * FA_D + d] : 0.0f;
        acc[d] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    const float* kb = k + b * Skv * kvs + h * FA_D;
    const float* vb = v + b * Skv * kvs + h * FA_D;
    for (int64_t j0 = 0; j0 < Skv; j0 += FA_K) {
        for (int t = threadIdx.x; t < FA_K * FA_D / 4; t += FA_Q) {
            const int r = t / (FA_D / 4), c = t % (FA_D / 4);
            const bool in = j0 + r < Skv;
            ks[r][c] = in ? *(const float4*) (kb + (j0 + r) * kvs + 4 * c) : make_float4(0, 0, 0, 0);
            vs[r][c] = in ? *(const float4*) (vb + (j0 + r) * kvs + 4 * c) : make_float4(0, 0, 0, 0);
        }
        __syncthreads();
        float sc[FA_K];
        float mt = -INFINITY;
#pragma unroll
        for (int r = 0; r < FA_K; ++r) {
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < FA_D / 4; ++c) {
                const float4 kv = ks[r][c];
                s += qr[4 * c] * kv.x + qr[4 * c + 1] * kv.y + qr[4 * c + 2] * kv.z + qr[4 * c + 3] * kv.w;
            }
            s = j0 + r < Skv ? s * scale : -INFINITY;
            sc[r] = s;
            mt = fmaxf(mt, s);
        }
        const float mn = fmaxf(m, mt);
        const float corr = m == -INFINITY ? 0.0f : expf(m - mn);
        l *= corr;
#pragma unroll
        for (int d = 0; d < FA_D; ++d) acc[d] *= corr;
#pragma unroll
        for (int r = 0; r < FA_K; ++r) {
            const float p = sc[r] == -INFINITY ? 0.0f : expf(sc[r] - mn);
            l += p;
#pragma unroll
            for (int c = 0; c < FA_D / 4; ++c) {
                const float4 vv = vs[r][c];
                acc[4 * c] += p * vv.x;
                acc[4 * c + 1] += p * vv.y;
                acc[4 * c + 2] += p * vv.z;
                acc[4 * c + 3] += p * vv.w;
            }
        }
        m = mn;
        __syncthreads();
    }
    if (!live) return;
    const float inv = 1.0f / l;
    float* o = out + (b * Sq + i) * H * FA_D + h * FA_D;
#pragma unroll
    for (int d = 0; d < FA_D; ++d) o[d] = acc[d] * inv;
}

constexpr int CSR_WG = 128, CSR_MAXN = 1024;

__global__ void __launch_bounds__(CSR_WG) csr_attention_k(const float* q, const float* k, const float* v, int64_t D, const int32_t* rowptr,
                                                          const int32_t* cols, float scale, float* out) {
    __shared__ float sc[CSR_MAXN];
    __shared__ float red[32];
    const int64_t i = blockIdx.x;
    const int l = threadIdx.x;
    const int64_t a = rowptr[i];
    const int64_t n = min((int64_t) rowptr[i + 1] - a, (int64_t) CSR_MAXN);
    float mx = -INFINITY;
    for (int64_t e = 0; e < n; ++e) {
        const float* kr = k + (int64_t) cols[a + e] * D;
        float s = 0.0f;
        for (int64_t d = l; d < D; d += CSR_WG) s += q[i * D + d] * kr[d];
        s = block_sum(s, red) * scale;
        if (l == 0) sc[e] = s;
        mx = fmaxf(mx, s);
    }
    __syncthreads();
    float sum = 0.0f;
    for (int64_t e = 0; e < n; ++e) sum += expf(sc[e] - mx);
    for (int64_t d = l; d < D; d += CSR_WG) {
        float acc = 0.0f;
        for (int64_t e = 0; e < n; ++e) acc += expf(sc[e] - mx) * v[(int64_t) cols[a + e] * D + d];
        out[i * D + d] = n > 0 ? acc / sum : 0.0f;
    }
}

constexpr int FPS_WG = 256, FPS_MAXD = 1024;

// Farthest point sampling over the whole card, one launch a pick: a thread a row, its squared distance summed feature
// by feature with neither fusion nor reordering (_rn intrinsics: the one-work-group kernel's arithmetic, so the same
// picks), the rows read from x transposed [D, N] (a feature's reads coalesced across the rows). Each block's farthest
// row goes into the pick's key by one atomicMax: the distance's bits above (non-negative floats order as their bits),
// the row's complement below (the first row wins a tie).
__device__ __forceinline__ unsigned long long fps_key(float d, int64_t p) {
    return ((unsigned long long) __float_as_uint(d) << 32) | (unsigned long long) (0xffffffffu - (unsigned) p);
}

__device__ __forceinline__ int64_t fps_row(unsigned long long key) {
    return (int64_t) (0xffffffffu - (unsigned) (key & 0xffffffffull));
}

__global__ void fps_t_k(const float* x, int64_t N, int64_t D, float* xt, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    xt[(id % D) * N + id / D] = x[id];
}

__global__ void fps_init_k(float* dist, int64_t N, unsigned long long* keys, int64_t K) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id < N) dist[id] = FLT_MAX;
    if (id < K) keys[id] = id == 0 ? fps_key(0.0f, 0) : 0ull;
}

__global__ void __launch_bounds__(FPS_WG) fps_step_k(const float* xt, int64_t N, int64_t D, float* dist, unsigned long long* keys, int32_t* idx,
                                                     int64_t kk) {
    __shared__ float sel[FPS_MAXD];
    __shared__ unsigned long long red[FPS_WG / 32];
    const int64_t cur = fps_row(keys[kk - 1]);
    for (int64_t d = threadIdx.x; d < D; d += FPS_WG) sel[d] = xt[d * N + cur];
    if (blockIdx.x == 0 && threadIdx.x == 0) idx[kk - 1] = (int32_t) cur;
    __syncthreads();
    const int64_t p = (int64_t) blockIdx.x * FPS_WG + threadIdx.x;
    unsigned long long best = 0;
    if (p < N) {
        float s = 0.0f;
        for (int64_t d = 0; d < D; ++d) {
            const float diff = __fsub_rn(sel[d], xt[d * N + p]);
            const float sq = __fmul_rn(diff, diff);
            s = __fadd_rn(s, sq);
        }
        const float dd = fminf(s, dist[p]);
        dist[p] = dd;
        best = fps_key(dd, p);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long t = __shfl_xor_sync(0xffffffffu, best, o);
        best = t > best ? t : best;
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < FPS_WG / 32; ++i) best = red[i] > best ? red[i] : best;
        atomicMax(keys + kk, best);
    }
}

__global__ void fps_last_k(const unsigned long long* keys, int32_t* idx, int64_t K) {
    idx[K - 1] = (int32_t) fps_row(keys[K - 1]);
}

// the work's parts: x transposed [D, N], the distances [N], then (8-byte aligned) the picks' keys [K]
int64_t fps_keys_at(int64_t N, int64_t D) {
    return (N * D + N + 1) / 2 * 2;
}


__global__ void gather_k(const float* x, const int32_t* idx, int64_t C, float* out, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t r = id / C, c = id % C;
    out[r * C + c] = x[(int64_t) idx[r] * C + c];
}

__global__ void flow_in_k(const float* f0, const float* y, int64_t K, int64_t C, int64_t F, float* out, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t r = id / C, c = id % C, kk = r % K;
    out[r * C + c] = c < F ? f0[kk * F + c] : y[kk * C + c];
}

__global__ void cfg_k(const float* flow, int64_t n, float scale, float* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c = flow[i], u = flow[n + i];
    const float d = __fsub_rn(c, u);
    const float s = __fmul_rn(scale, d);
    out[i] = __fadd_rn(u, s);
}

__global__ void axpy_k(const float* y, const float* f, float a, int64_t n, float* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = __fmul_rn(f[i], a);
    out[i] = __fadd_rn(y[i], s);
}

}  // namespace

extern "C" {

int ns_model3d_aam_ln(ns_gpu* g, const float* x, int64_t M, int64_t C, float eps, int64_t S, int64_t T,
                      const float* w0, const float* b0, const float* scale0, const float* shift0,
                      const float* w1, const float* b1, const float* scale1, const float* shift1, float* out) {
    if (C > (int64_t) LN_WG * LN_PER) return ns_fail("ns_model3d_aam_ln: rows longer than 8192");
    if (S <= 0 || T <= 0 || T > S) return ns_fail("ns_model3d_aam_ln: 0 < T <= S");
    if (M <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    ln_k<<<(unsigned) M, LN_WG, 0, g->q>>>(x, C, eps, S, T, w0, b0, scale0, shift0, w1, b1, scale1, shift1, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_gated_add(ns_gpu* g, float* x, const float* y, int64_t M, int64_t C, int64_t S, int64_t T, const float* gate0,
                             const float* gate1) {
    if (S <= 0 || T <= 0 || T > S) return ns_fail("ns_model3d_aam_gated_add: 0 < T <= S");
    if (M <= 0 || C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    gated_add_k<<<blocks(M * C), 256, 0, g->q>>>(x, y, C, S, T, gate0, gate1, M * C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_act(ns_gpu* g, float* x, int64_t n, int kind) {
    if (kind < 0 || kind > 2) return ns_fail("ns_model3d_aam_act: kind 0 (gelu), 1 (silu) or 2 (quick gelu)");
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    act_k<<<blocks(n), 256, 0, g->q>>>(x, n, kind);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_geglu(ns_gpu* g, const float* x, int64_t M, int64_t C, float* out) {
    if (M <= 0 || C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    geglu_k<<<blocks(M * C), 256, 0, g->q>>>(x, C, out, M * C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_attention(ns_gpu* g, const float* q, int64_t q_row, int64_t q_head, const float* k, int64_t k_row, int64_t k_head,
                             const float* v, int64_t v_row, int64_t v_head, int64_t B, int64_t Sq, int64_t Skv, int64_t H, int64_t D,
                             int64_t Dv, float scale, int causal, float* scratch, int64_t scratch_n, float* out, int64_t out_row) {
    if (B <= 0 || Sq <= 0 || Skv <= 0 || H <= 0) return 0;
    if (D > ATT_MAXD || D <= 0 || Dv <= 0) return ns_fail("ns_model3d_aam_attention: 0 < D <= 1024, Dv > 0");
    if (scratch_n < Skv) return ns_fail("ns_model3d_aam_attention: the scratch holds less than one row of scores");
    if (causal && Sq != Skv) return ns_fail("ns_model3d_aam_attention: a causal mask needs Sq = Skv");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t total = B * H * Sq;
    const int64_t per = std::max<int64_t>(1, std::min<int64_t>(total, scratch_n / Skv));
    for (int64_t g0 = 0; g0 < total; g0 += per) {
        const int64_t n = std::min(per, total - g0);
        attention_k<<<(unsigned) n, ATT_WG, 0, g->q>>>(q, q_row, q_head, k, k_row, k_head, v, v_row, v_head, Sq, Skv, H, D, Dv, scale, causal,
                                                       scratch, out, out_row, g0);
        NS_LAUNCH_CHECK();
    }
    return 0;
}

int ns_model3d_aam_flash64(ns_gpu* g, const float* q, int64_t qs, const float* k, const float* v, int64_t kvs, int64_t B, int64_t Sq,
                           int64_t Skv, int64_t H, float scale, float* out) {
    if (B <= 0 || Sq <= 0 || H <= 0) return 0;
    if (Skv <= 0 || kvs % 4 || ((uintptr_t) k | (uintptr_t) v) % 16)
        return ns_fail("ns_model3d_aam_flash64: Skv > 0, k and v 16-byte aligned with rows a multiple of 4 floats apart");
    if (B * H > 65535) return ns_fail("ns_model3d_aam_flash64: at most 65535 sequences x heads");
    NS_CU(cudaSetDevice(g->dev));
    flash64_k<<<dim3(blocks(Sq, FA_Q), (unsigned) (B * H)), FA_Q, 0, g->q>>>(q, qs, k, v, kvs, Sq, Skv, H, scale, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_csr_attention(ns_gpu* g, const float* q, const float* k, const float* v, int64_t N, int64_t D, const int32_t* rowptr,
                                 const int32_t* cols, float scale, float* out) {
    if (D <= 0 || D > 1024) return ns_fail("ns_model3d_aam_csr_attention: 0 < D <= 1024");
    if (N <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    csr_attention_k<<<(unsigned) N, CSR_WG, 0, g->q>>>(q, k, v, D, rowptr, cols, scale, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int64_t ns_model3d_aam_fps_work(int64_t N, int64_t D, int64_t K) {
    return fps_keys_at(N, D) + 2 * K;
}

int ns_model3d_aam_fps_begin(ns_gpu* g, const float* x, int64_t N, int64_t D, int64_t K, float* work) {
    if (K <= 0 || N <= 0) return 0;
    if (K > N || N > INT_MAX || D <= 0 || D > FPS_MAXD) return ns_fail("ns_model3d_aam_fps_begin: K <= N <= 2^31 - 1, 0 < D <= 1024");
    NS_CU(cudaSetDevice(g->dev));
    fps_t_k<<<blocks(N * D), 256, 0, g->q>>>(x, N, D, work, N * D);
    NS_LAUNCH_CHECK();
    fps_init_k<<<blocks(N), 256, 0, g->q>>>(work + N * D, N, (unsigned long long*) (work + fps_keys_at(N, D)), K);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_fps_steps(ns_gpu* g, int64_t N, int64_t D, int64_t K, float* work, int32_t* idx, int64_t from, int64_t to) {
    if (K <= 0 || N <= 0) return 0;
    if (from < 1 || from > to || to > K || K > N || D <= 0 || D > FPS_MAXD)
        return ns_fail("ns_model3d_aam_fps_steps: 1 <= from <= to <= K <= N, 0 < D <= 1024");
    NS_CU(cudaSetDevice(g->dev));
    auto* keys = (unsigned long long*) (work + fps_keys_at(N, D));
    for (int64_t kk = from; kk < to; ++kk) {
        fps_step_k<<<blocks(N, FPS_WG), FPS_WG, 0, g->q>>>(work, N, D, work + N * D, keys, idx, kk);
        NS_LAUNCH_CHECK();
    }
    if (to == K) {
        fps_last_k<<<1, 1, 0, g->q>>>(keys, idx, K);
        NS_LAUNCH_CHECK();
    }
    return 0;
}

int ns_model3d_aam_gather(ns_gpu* g, const float* x, const int32_t* idx, int64_t R, int64_t C, float* out) {
    if (R <= 0 || C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    gather_k<<<blocks(R * C), 256, 0, g->q>>>(x, idx, C, out, R * C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_flow_in(ns_gpu* g, const float* f0, const float* y, int64_t K, int64_t C, int64_t F, float* out) {
    if (K <= 0 || C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    flow_in_k<<<blocks(2 * K * C), 256, 0, g->q>>>(f0, y, K, C, F, out, 2 * K * C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_cfg(ns_gpu* g, const float* flow, int64_t n, float scale, float* out) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    cfg_k<<<blocks(n), 256, 0, g->q>>>(flow, n, scale, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_model3d_aam_axpy(ns_gpu* g, const float* y, const float* f, float a, int64_t n, float* out) {
    if (n <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    axpy_k<<<blocks(n), 256, 0, g->q>>>(y, f, a, n, out);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
