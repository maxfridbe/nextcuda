// qw4.cu: the qwen4 engine's own kernels (qw4.h) - Qwen4-35B-A3B's pieces no other engine has: the hyper-connections,
// the per-layer n-gram embedding's gate and dilated convolution, the softmax router and the NVFP4 experts through a
// table of addresses (so an expert may sit in VRAM or in page-locked host memory the GPU reads over PCIe), the
// DeltaNet's sigmoid output gate, and the QSA indexer (its compressed keys, scores, selection and the attention over
// the selected keys). Written from transformers' modeling_qwen4_moe.py (the formulas are quoted beside each kernel);
// the NVFP4 block layout is ggml's (= Basalt's experts section). Nothing vendored.
#include <cstdlib>
#include <cstdio>
#include <vector>
#include "ns.h"
#include "ns_internal.hpp"
#include "qw4.h"
#include "sjkv.cuh"
#include <mma.h>

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace {

constexpr int WS = 32;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_min(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// a block's sum (every thread gets it); sh: 32 floats of shared memory, blockDim a multiple of 32
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = blockDim.x / WS;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = blockDim.x / WS;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = -INFINITY;
    for (int i = 0; i < nw; ++i) r = fmaxf(r, sh[i]);
    __syncthreads();
    return r;
}

__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

unsigned blocks(int64_t n, int t) {
    return (unsigned) ((n + t - 1) / t);
}

// ---- norms and element-wise ----

// a block a (row, group): Qwen4MoeTextRMSNorm(group_size=C) with its "1 +" folded into w by the converter
__global__ void rms_groups_k(const float* x, const float* w, float* y, int64_t G, int64_t C, float eps) {
    __shared__ float sh[32];
    const int64_t rg = blockIdx.x;
    const float* xr = x + rg * C;
    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < C; i += blockDim.x) s += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(s, sh) / (float) C + eps);
    const float* wr = w ? w + (rg % G) * C : nullptr;
    for (int64_t i = threadIdx.x; i < C; i += blockDim.x) y[rg * C + i] = xr[i] * inv * (wr ? wr[i] : 1.0f);
}

__global__ void act_k(float* x, int64_t n, int mode, float s) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i] * s;
    x[i] = mode == 0 ? silu(v) : mode == 1 ? sigm(v) : 2.0f * sigm(v);
}

__global__ void repeat_k(const float* src, float* dst, int64_t T, int64_t G, int64_t C) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= T * G * C) return;
    const int64_t t = i / (G * C), c = i % C;
    dst[i] = src[t * C + c];
}

// Qwen4MoeTextGatedResidual: (sigmoid(up(...)) * normed).mean(dim=-2)
__global__ void hc_mix_k(const float* u, const float* nrm, float* out, int64_t T, int64_t G, int64_t C) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    const int64_t t = i / C, c = i % C;
    float s = 0.0f;
    for (int64_t g = 0; g < G; ++g) {
        const int64_t j = (t * G + g) * C + c;
        s += sigm(u[j]) * nrm[j];
    }
    out[i] = s / (float) G;
}

// hidden = hyper_input + (out.unsqueeze(-2) * injection_weights.unsqueeze(-1)).flatten(-2)
__global__ void hc_add_k(float* x, const float* o, const float* inj, int64_t T, int64_t G, int64_t C) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= T * G * C) return;
    const int64_t t = i / (G * C), g = (i / C) % G, c = i % C;
    x[i] += o[t * C + c] * inj[t * G + g];
}

// Qwen4MoeTextRMSNormGated: weight * (o * rsqrt(mean(o^2) + eps)) * act(z); a block a (row, head)
__global__ void gdn_out_k(const float* o, const float* z, int64_t zs, const float* w, float* y, int64_t H, int64_t d, float eps, int mode) {
    __shared__ float sh[32];
    const int64_t t = blockIdx.x / H, h = blockIdx.x % H;
    const float* orow = o + (t * H + h) * d;
    const float* zrow = z + t * zs + h * d;
    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) s += orow[i] * orow[i];
    const float inv = rsqrtf(block_sum(s, sh) / (float) d + eps);
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float gt = mode == 1 ? sigm(zrow[i]) : silu(zrow[i]);
        y[(t * H + h) * d + i] = w[i] * (orow[i] * inv) * gt;
    }
}

// ---- the router ----

// a warp a row: softmax(logits) -> topk(K) -> / sum (norm_topk_prob); the selection is the logits' (softmax keeps the
// order), the weights the softmax over the chosen K when normalized. Templated on PER = ceil(E / 32) so E <= 256
// keeps v[8] in registers (0 bytes stack frame, bit-exact).
template <int PER>
__global__ void route_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ w, int64_t T, int64_t E, int64_t K, int norm) {
    const int64_t t = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    const int lane = threadIdx.x % WS;
    if (t >= T) return;
    const float* l = logits + t * E;
    float v[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int64_t e = lane + (int64_t) i * WS;
        v[i] = e < E ? l[e] : -INFINITY;
        mx = fmaxf(mx, v[i]);
    }
    mx = warp_max(mx);
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) total += (lane + (int64_t) i * WS < E) ? expf(v[i] - mx) : 0.0f;
    total = warp_sum(total);
    float chosen_sum = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        // the largest left, the lowest index on a tie
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = lane + i * WS;
            if (e < E && (v[i] > bv || (v[i] == bv && e < bi))) {
                bv = v[i];
                bi = e;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if (bi == lane + i * WS) v[i] = -INFINITY;
        const float p = expf(bv - mx);
        chosen_sum += p;
        if (lane == 0) {
            ids[t * K + k] = bi;
            w[t * K + k] = p / total;
        }
    }
    if (norm && lane == 0) {
        const float scale = total / chosen_sum;   // p / total -> p / chosen_sum
        for (int64_t k = 0; k < K; ++k) w[t * K + k] *= scale;
    }
}

// ---- NVFP4 experts ----

// E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 (bit 3 the sign)
__device__ __forceinline__ float e2m1_calc(uint32_t c) {
    const uint32_t m = c & 7u;
    const float v = m < 4u ? 0.5f * (float) m : m == 4u ? 2.0f : m == 5u ? 3.0f : m == 6u ? 4.0f : 6.0f;
    return (c & 8u) ? -v : v;
}
// UE4M3: (8 + m) 2^(e - 10), subnormal m 2^-9; 0x7F (NaN) as 0 (bit-exact IEEE-754 float construction)
__device__ __forceinline__ float ue4m3_calc(uint32_t x) {
    x &= 0xffu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu, m = x & 7u;
    return e == 0u ? (float) m * (1.0f / 512.0f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
}
// both as a block's table in shared memory (16 E2M1 values, then the 256 scale bytes): the same numbers, a load each instead of
// branches and ldexpf per value (the expert products were bound by that arithmetic, not by their reads)
constexpr int FP4_LUT = 16 + 256;
__device__ __forceinline__ void fp4_lut_fill(float* lut) {
    for (int i = threadIdx.x; i < FP4_LUT; i += blockDim.x) lut[i] = i < 16 ? e2m1_calc((uint32_t) i) : ue4m3_calc((uint32_t) (i - 16));
    __syncthreads();
}

// sub-block s (16 values) of the 64-value block at p: its scale and its 16 values (value j in the low nibble of byte
// 8 s + j, j + 8 in the high one)
__device__ __forceinline__ void fp4_sub(const uint8_t* p, int s, float* w, const float* lut) {
    const float d = lut[16 + p[s]];
    const uint32_t a = *(const uint32_t*) (p + 4 + 8 * s), b = *(const uint32_t*) (p + 8 + 8 * s);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t ca = (a >> (8 * j)) & 0xFFu, cb = (b >> (8 * j)) & 0xFFu;
        w[j] = lut[ca & 15u] * d;
        w[j + 8] = lut[ca >> 4] * d;
        w[j + 4] = lut[cb & 15u] * d;
        w[j + 12] = lut[cb >> 4] * d;
    }
}

constexpr int MAXR = 16;     // rows an entry
constexpr int MOE_W = 8;     // warps a block

// a warp's row bytes copied to its shared memory first, 16 bytes a lane a step: whole 512-byte runs, which PCIe reads of
// host memory need to be fast (scattered 4-byte loads of mapped memory ran at half the link's rate)
__device__ __forceinline__ void stage(const uint8_t* src, uint8_t* dst, int64_t bytes) {
    const int lane = threadIdx.x % WS;
    const uint4* s = (const uint4*) src;
    uint4* d = (uint4*) dst;
    for (int64_t i = lane; i < bytes / 16; i += WS) d[i] = s[i];
    __syncwarp();
}

// a warp an output row of the gate and the up matrices together, for the entry's rows; each lane takes sub-blocks of 16
template <int R>
__device__ void gate_up_rows(const uint8_t* blob, const int32_t* tok, const int32_t* slot, int n, const float* x, float* act, int64_t H,
                             int64_t F, int64_t up_off, int64_t scale_off, int64_t r, uint8_t* sm, const float* lut) {
    const int lane = threadIdx.x % WS;
    const int64_t row_bytes = H / 64 * 36;
    stage(blob + r * row_bytes, sm, row_bytes);
    stage(blob + up_off + r * row_bytes, sm + row_bytes, row_bytes);
    const uint8_t* gr = sm;
    const uint8_t* ur = sm + row_bytes;
    float ag[R], au[R];
#pragma unroll
    for (int i = 0; i < R; ++i) ag[i] = au[i] = 0.0f;
    for (int64_t sb = lane; sb < H / 16; sb += WS) {
        const int64_t blk = sb / 4;
        const int s = (int) (sb % 4);
        float wg[16], wu[16];
        fp4_sub(gr + blk * 36, s, wg, lut);
        fp4_sub(ur + blk * 36, s, wu, lut);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (i >= n) break;
            const float4* xp = (const float4*) (x + (int64_t) tok[i] * H + sb * 16);
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 xv = xp[q];
                g += wg[4 * q] * xv.x + wg[4 * q + 1] * xv.y + wg[4 * q + 2] * xv.z + wg[4 * q + 3] * xv.w;
                u += wu[4 * q] * xv.x + wu[4 * q + 1] * xv.y + wu[4 * q + 2] * xv.z + wu[4 * q + 3] * xv.w;
            }
            ag[i] += g;
            au[i] += u;
        }
    }
    const float* sc = (const float*) (blob + scale_off);
    const float sg = sc[0], su = sc[1];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (i >= n) break;
        const float g = warp_sum(ag[i]) * sg, u = warp_sum(au[i]) * su;
        if (lane == 0) act[(int64_t) slot[i] * F + r] = silu(g) * u;
    }
}

__global__ void moe_gate_up_k(const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* tok, const int32_t* slot,
                              const float* x, float* act, int64_t H, int64_t F, int64_t up_off, int64_t scale_off) {
    extern __shared__ uint8_t smem[];
    __shared__ float lut[FP4_LUT];
    fp4_lut_fill(lut);
    const int64_t j = blockIdx.y;
    const int64_t r = (int64_t) blockIdx.x * MOE_W + threadIdx.x / WS;
    if (r >= F) return;
    uint8_t* sm = smem + (threadIdx.x / WS) * 2 * (H / 64 * 36);
    const uint8_t* blob = (const uint8_t*) ptrs[j];
    const int n = cnt[j];
    const int32_t* tk = tok + beg[j];
    const int32_t* sl = slot + beg[j];
    if (n <= 1) gate_up_rows<1>(blob, tk, sl, n, x, act, H, F, up_off, scale_off, r, sm, lut);
    else if (n <= 4) gate_up_rows<4>(blob, tk, sl, n, x, act, H, F, up_off, scale_off, r, sm, lut);
    else gate_up_rows<MAXR>(blob, tk, sl, n, x, act, H, F, up_off, scale_off, r, sm, lut);
}

template <int R>
__device__ void down_rows(const uint8_t* blob, const int32_t* slot, int n, const float* act, float* y, int64_t H, int64_t F, int64_t down_off,
                          int64_t scale_off, int64_t r, uint8_t* sm, const float* lut) {
    const int lane = threadIdx.x % WS;
    const int64_t row_bytes = F / 64 * 36;
    stage(blob + down_off + r * row_bytes, sm, row_bytes);
    float a[R];
#pragma unroll
    for (int i = 0; i < R; ++i) a[i] = 0.0f;
    for (int64_t sb = lane; sb < F / 16; sb += WS) {
        float w[16];
        fp4_sub(sm + sb / 4 * 36, (int) (sb % 4), w, lut);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (i >= n) break;
            const float4* xp = (const float4*) (act + (int64_t) slot[i] * F + sb * 16);
            float s = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 xv = xp[q];
                s += w[4 * q] * xv.x + w[4 * q + 1] * xv.y + w[4 * q + 2] * xv.z + w[4 * q + 3] * xv.w;
            }
            a[i] += s;
        }
    }
    const float sd = ((const float*) (blob + scale_off))[2];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (i >= n) break;
        const float s = warp_sum(a[i]) * sd;
        if (lane == 0) y[(int64_t) slot[i] * H + r] = s;
    }
}

__global__ void moe_down_k(const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* slot, const float* act, float* y,
                           int64_t H, int64_t F, int64_t down_off, int64_t scale_off) {
    extern __shared__ uint8_t smem[];
    __shared__ float lut[FP4_LUT];
    fp4_lut_fill(lut);
    const int64_t j = blockIdx.y;
    const int64_t r = (int64_t) blockIdx.x * MOE_W + threadIdx.x / WS;
    if (r >= H) return;
    uint8_t* sm = smem + (threadIdx.x / WS) * (F / 64 * 36);
    const uint8_t* blob = (const uint8_t*) ptrs[j];
    const int n = cnt[j];
    const int32_t* sl = slot + beg[j];
    if (n <= 1) down_rows<1>(blob, sl, n, act, y, H, F, down_off, scale_off, r, sm, lut);
    else if (n <= 4) down_rows<4>(blob, sl, n, act, y, H, F, down_off, scale_off, r, sm, lut);
    else down_rows<MAXR>(blob, sl, n, act, y, H, F, down_off, scale_off, r, sm, lut);
}

__global__ void moe_pairs_k(const int32_t* ids, const uint64_t* table, const void** ptrs, int32_t* beg, int32_t* cnt, int32_t* tok, int32_t* slot,
                            int64_t n, int64_t K, int32_t* counts, uint64_t* pu = nullptr, int64_t up_off = 0, uint64_t* pd = nullptr, int64_t down_off = 0) {
    const int64_t p = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (p >= n) return;
    const int32_t e = ids[p];
    ptrs[p] = (const void*) table[e];
    // (the up and down matrices' addresses too, the blob's offsets added: what two ptr_offset launches did)
    if (pu) pu[p] = table[e] + (uint64_t) up_off;
    if (pd) pd[p] = table[e] + (uint64_t) down_off;
    beg[p] = (int32_t) p;
    cnt[p] = 1;
    tok[p] = (int32_t) (p / K);
    slot[p] = (int32_t) p;
    if (counts) atomicAdd(counts + e, 1);
}

// a grouped expert's rows: y [n][2F] (gate | up) -> half silu(gate) x up [n][F]
__global__ void swiglu_rows_half_k(const float* y, __half* out, int64_t n, int64_t F) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n * F) return;
    const int64_t r = i / F, j = i % F;
    const float g = y[r * 2 * F + j], u = y[r * 2 * F + F + j];
    out[i] = __float2half(silu(g) * u);
}

// rows src [n][C] to dst rows slot[i]
__global__ void scatter_rows_k(const float* src, const int32_t* slot, float* dst, int64_t n, int64_t C) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n * C) return;
    const int64_t r = i / C, c = i % C;
    dst[(int64_t) slot[r] * C + c] = src[i];
}

__global__ void ptr_offset_k(const uint64_t* src, uint64_t* dst, int64_t n, int64_t off) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] + (uint64_t) off;
}

// expert_output + sigmoid(shared_expert_gate(x)) * shared_expert(x), then into the streams with the injection weights
__global__ void moe_finish_k(float* x, const float* e, const float* w, const float* sh, const float* shg, const float* inj, const float* extra,
                             const int32_t* has, int64_t T, int64_t K, int64_t G, int64_t C) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    if (has && *has == 0) extra = nullptr;
    const int64_t t = i / C, c = i % C;
    float v = 0.0f;
    for (int64_t k = 0; k < K; ++k) v += w[t * K + k] * e[(t * K + k) * C + c];
    if (sh) v += sigm(shg[t]) * sh[t * C + c];
    if (extra) v += extra[t * C + c];
    for (int64_t g = 0; g < G; ++g) x[(t * G + g) * C + c] += v * inj[t * G + g];
}

// ---- the CPU's experts through a ring (a slow link): the GPU posts a layer's routing and rows to pinned memory and
// rings, the host's ring thread computes and rings back, the GPU waits for that alone - the host never stops the queue

// one block: ids [n] and weights [n] (4 bytes each) then the rows [nx] floats into dst (pinned, its device address),
// then posted = seq, released to the system
__global__ void ring_post_k(const int32_t* ids, const float* w, const float* x, uint8_t* dst, int64_t n, int64_t nx, uint32_t* posted, const uint32_t* seqp) {
    int32_t* di = (int32_t*) dst;
    float* dw = (float*) (dst + 4 * n);
    float* dx = (float*) (dst + 8 * n);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        di[i] = ids[i];
        dw[i] = w[i];
    }
    for (int64_t i = threadIdx.x; i < nx; i += blockDim.x) dx[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) posted = *(const volatile uint32_t*) seqp;
    }
}

// one thread: until done says seq (done = seq << 1 | the CPU had work), or abort, or ~10 s (a lost host thread: the
// pass goes on and the host reports it); whether there is CPU work into has (device memory, for the finish)
__global__ void ring_wait_k(const uint32_t* done, const uint32_t* abort, const uint32_t* seqp, int32_t* has) {
    const uint32_t seq = *(const volatile uint32_t*) seqp;
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (;;) {
        const uint32_t v = *(const volatile uint32_t*) done;
        if ((v >> 1) == (seq & 0x7FFFFFFFu)) {
            __threadfence_system();
            *has = (int32_t) (v & 1u);
            return;
        }
        if (*(const volatile uint32_t*) abort) break;
        uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > 10000000000ull) break;
        __nanosleep(200);
    }
    *has = 0;
}

// ---- PLE ----

// Qwen4MoeTextPLELayer: gate = (key_normed * query_normed).sum(-1) / sqrt(hidden); gate = sqrt(|gate|) sign(gate);
// sigmoid(gate) * value; a block a (row, stream)
__global__ void ple_gate_k(const float* kn, const float* qn, const float* v, float* gv, int64_t G, int64_t C) {
    __shared__ float sh[32];
    const int64_t tg = blockIdx.x, t = tg / G;
    const float* a = kn + tg * C;
    const float* b = qn + tg * C;
    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < C; i += blockDim.x) s += a[i] * b[i];
    const float dot = block_sum(s, sh) / sqrtf((float) C);
    const float sgn = dot > 0.0f ? 1.0f : dot < 0.0f ? -1.0f : 0.0f;
    const float gate = sigm(sqrtf(fmaxf(fabsf(dot), 1e-6f)) * sgn);
    for (int64_t i = threadIdx.x; i < C; i += blockDim.x) gv[tg * C + i] = gate * v[t * C + i];
}

// causal_conv1d_fn(..., activation="silu", dilation): out[t] = silu(sum_j w[j] in[t - (k - 1 - j) dil])
__global__ void ple_conv_k(float* x, const float* gv, const float* gvn, const float* state, const float* w, int64_t T, int64_t D, int k, int dil) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = i % D;
    const int64_t L = (int64_t) (k - 1) * dil;
    float s = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int64_t src = t - (int64_t) (k - 1 - j) * dil;   // row of the input, < 0: the state's (L + src)
        const float in = src >= 0 ? gvn[src * D + c] : state[(L + src) * D + c];
        s += w[c * k + j] * in;
    }
    x[i] += gv[i] + silu(s);
}

// the state after the pass: the last L rows of (state, gvn)
__global__ void ple_state_k(const float* gvn, const float* old, float* state, int64_t T, int64_t D, int64_t L) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= L * D) return;
    const int64_t r = i / D, c = i % D;
    const int64_t src = T + r - L;   // row of gvn, < 0: the old state's
    state[i] = src >= 0 ? gvn[src * D + c] : old[(L + src) * D + c];
}

// ---- QSA indexer ----

// Qwen4MoeTextQSAIndexer: k_layernorm(keys.mean(group)) then rope at the group's first position (cos_groups[:, :, 0]);
// a block a group, a thread a feature pair
// ppos (nullable): the groups' first cells' M-RoPE positions [3][ng] (a picture's): pair k turns by section k % 3
__global__ void idx_compress_k(const float* raw, __half* ck, const float* w, int64_t g0, int64_t gsz, int64_t d, float eps, int64_t n_rot,
                               float theta, const int64_t* p0d = nullptr, int64_t T = 0, int64_t ring = 0, const int32_t* ppos = nullptr,
                               int64_t ng = 0) {
    __shared__ float sh[32];
    __shared__ float m[512];
    int64_t gi = g0 + blockIdx.x;
    if (p0d) {
        // the device position: the groups completed by rows p0 .. p0 + T, none past them
        const int64_t a = *p0d / gsz, b = (*p0d + T) / gsz;
        gi = a + blockIdx.x;
        if (gi >= b) return;
    }
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
        float s = 0.0f;
        for (int64_t r = 0; r < gsz; ++r) s += raw[(ring ? (gi * gsz + r) % ring : gi * gsz + r) * d + i];
        m[i] = s / (float) gsz;
    }
    __syncthreads();
    float s = 0.0f;
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) s += m[i] * m[i];
    const float inv = rsqrtf(block_sum(s, sh) / (float) d + eps);
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) m[i] = m[i] * inv * w[i];
    __syncthreads();
    const float pos = (float) (gi * gsz);
    const int64_t half = n_rot / 2;
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
        float v = m[i];
        if (i < n_rot) {
            const int64_t p = i < half ? i : i - half;
            const float at = ppos ? (float) ppos[(p % 3) * ng + blockIdx.x] : pos;
            const float ang = at * powf(theta, -2.0f * (float) p / (float) n_rot);
            float sn, cs;
            sincosf(ang, &sn, &cs);
            v = i < half ? m[i] * cs - m[i + half] * sn : m[i] * cs + m[i - half] * sn;
        }
        ck[gi * d + i] = __float2half(v);
    }
}

// a warp a (row, group): sum over heads of relu(q_h . ck_g) / sqrt(d)
__global__ void idx_scores_k(const float* q, int64_t qs, const __half* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t p0,
                             int64_t gsz, const int64_t* p0d = nullptr) {
    if (p0d) p0 += *p0d;
    const int64_t wid = blockIdx.x * (int64_t) (blockDim.x / WS) + threadIdx.x / WS;
    const int lane = threadIdx.x % WS;
    if (wid >= T * ng) return;
    const int64_t t = wid / ng, gi = wid % ng;
    const int64_t complete = (p0 + t + 1) / gsz;
    if (gi >= complete) {
        if (lane == 0) s[t * ng + gi] = -INFINITY;
        return;
    }
    float total = 0.0f;
    for (int64_t h = 0; h < Hi; ++h) {
        float a = 0.0f;
        for (int64_t i = lane; i < d; i += WS) a += q[t * qs + h * d + i] * __half2float(ck[gi * d + i]);
        a = warp_sum(a);
        total += fmaxf(a, 0.0f);
    }
    if (lane == 0) s[t * ng + gi] = total / sqrtf((float) d);
}

// The same scores on the tensor cores (prompt rows): a block 32 rows x 64 groups; the rows' Hi heads (Hi * 32 query
// rows of d) and the 64 group keys as halves in shared memory, their products (wmma 16x16x16, float sums) into a float
// tile, then each (row, group): the heads' ReLUs summed / sqrt(d), -inf past the row's complete groups. Hi * 32 <= 128,
// d = 128.
constexpr int ISD = 128, ISP = ISD + 8;
// R rows x G groups a block (prompt: 32 x 64; decode rows: 8 x 128, the keys read once for all the pass's rows); p0d:
// the device position (a replayed graph's)
template <int R, int G>
__global__ void __launch_bounds__(256) idx_scores_mma_k(const float* q, int64_t qs, const __half* ck, float* s, int64_t T, int64_t Hi, int64_t ng,
                                                        int64_t p0, int64_t gsz, const int64_t* p0d, int tiles) {
    using namespace nvcuda;
    constexpr int ISC = G + 4;
    extern __shared__ __align__(16) unsigned char is_sm[];
    __half* Qs = (__half*) is_sm;                 // [4 R][ISP]: row h * R + r
    __half* Ks = Qs + 4 * R * ISP;                // [G][ISP]
    float* C = (float*) (Ks + G * ISP);           // [4 R][ISC]
    const bool dev = p0d != nullptr;
    if (p0d) p0 += *p0d;
    const int64_t r0 = (int64_t) blockIdx.y * R;
    const int tid = threadIdx.x, w = tid >> 5;
    const int QR = (int) Hi * R;
    // the block's last row's complete groups: past them every score of the block is unread (a prompt's selection reads
    // a row's own complete groups) - not computed nor written; a decode pass's (p0 on the device) written -inf as before
    const int64_t rl = (r0 + R < T ? r0 + R : T) - 1;
    const int64_t glim = dev ? ng : ((p0 + rl + 1) / gsz < ng ? (p0 + rl + 1) / gsz : ng);
    const int64_t gb = (int64_t) blockIdx.x * G * tiles;
    if (gb >= glim) return;
    for (int i = tid; i < QR * (ISD / 4); i += 256) {
        const int qr = i / (ISD / 4), c4 = (i % (ISD / 4)) * 4, h = qr / R, r = qr % R;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r0 + r < T) v = *(const float4*) (q + (r0 + r) * qs + h * ISD + c4);
        __half2* d2 = (__half2*) (Qs + qr * ISP + c4);
        d2[0] = __floats2half2_rn(v.x, v.y);
        d2[1] = __floats2half2_rn(v.z, v.w);
    }
    const float inv = rsqrtf((float) ISD);
    // `tiles` tiles of G groups with the queries loaded once (a block a tile loaded its 32 rows' queries for every tile)
    for (int tt = 0; tt < tiles; ++tt) {
        const int64_t g0 = gb + (int64_t) tt * G;
        if (g0 >= glim) break;
        __syncthreads();   // (the last tile's C and Ks read)
        for (int i = tid; i < G * (ISD / 8); i += 256) {
            const int gr = i / (ISD / 8), c8 = (i % (ISD / 8)) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g0 + gr < ng) v = *(const uint4*) (ck + (g0 + gr) * ISD + c8);
            *(uint4*) (Ks + gr * ISP + c8) = v;
        }
        __syncthreads();
        // the (16-row, 16-group) tiles shared over the 8 warps: warp w the m-tile w % Mt, n-tiles from w / Mt in steps of 8 / Mt
        const int Mt = QR / 16;
        constexpr int Nt = G / 16;
        if (Mt > 0 && w < (8 / Mt) * Mt) {
            const int m = w % Mt, n0 = w / Mt, step = 8 / Mt;
            for (int n = n0; n < Nt; n += step) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
#pragma unroll
                for (int k = 0; k < ISD; k += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, Qs + (m * 16) * ISP + k, ISP);
                    wmma::load_matrix_sync(fb, Ks + (n * 16) * ISP + k, ISP);
                    wmma::mma_sync(acc, fa, fb, acc);
                }
                wmma::store_matrix_sync(C + (m * 16) * ISC + n * 16, acc, ISC, wmma::mem_row_major);
            }
        }
        __syncthreads();
        for (int i = tid; i < R * G; i += 256) {
            const int r = i / G, gg = i % G;
            const int64_t t = r0 + r, gi = g0 + gg;
            if (t >= T || gi >= ng) continue;
            float total = 0.0f;
            for (int h = 0; h < Hi; ++h) total += fmaxf(C[(h * R + r) * ISC + gg], 0.0f);
            s[t * ng + gi] = gi < (p0 + t + 1) / gsz ? total * inv : -INFINITY;
        }
    }
}

template <int R, int G>
static int idx_scores_mma_launch(ns_gpu* g, const float* q, int64_t qs, const void* ck, float* s, int64_t T, int64_t Hi, int64_t ng, int64_t p0,
                                 int64_t gsz, const int64_t* p0d) {
    const size_t shm = (size_t) (4 * R + G) * ISP * 2 + (size_t) 4 * R * (G + 4) * 4;
    static bool attr = false;
    if (!attr) {
        NS_CU(cudaFuncSetAttribute(idx_scores_mma_k<R, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
        attr = true;
    }
    // a prompt's rows: 8 tiles a block (NS_QW4_IDX_TILES); a decode pass's: one
    static const int tl = [] { const char* e = getenv("NS_QW4_IDX_TILES"); return e && atoi(e) > 0 ? atoi(e) : 8; }();
    const int tiles = p0d ? 1 : tl;
    const int64_t span = (int64_t) G * tiles;
    idx_scores_mma_k<R, G><<<dim3((unsigned) ((ng + span - 1) / span), (unsigned) ((T + R - 1) / R)), 256, shm, g->q>>>(q, qs, (const __half*) ck, s, T, Hi,
                                                                                                                  ng, p0, gsz, p0d, tiles);
    NS_LAUNCH_CHECK();
    return 0;
}

// ---- a prompt's indexer scores, Basalt's block_scores_bf16_kernel (after NInfer's indexer_score_tile) on our half keys:
// a block 32 rows' 4 heads as A fragments in registers (warp w the rows (query, head) w 16 ..), walking stages of 64
// groups (half rows staged through registers, double-buffered), relu a head, the heads summed by two shuffles; only a
// row's complete groups written (what its selection reads). Two blocks an SM where idx_scores_mma_k's 87 KiB ran one.
constexpr int IT_QT = 32, IT_NB = 64, IT_KS = ISD + 8, IT_STAGES = 8;
__device__ __forceinline__ void it_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__global__ void __launch_bounds__(256, 2) idx_scores_tc_k(const float* __restrict__ q, int64_t qs, const __half* __restrict__ ck, float* __restrict__ s,
                                                          int64_t T, int64_t ng, int64_t p0, int64_t gsz) {
    __shared__ __align__(16) __half ks[2][IT_NB * IT_KS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * IT_QT;
    const int64_t ql = (q0 + IT_QT < T ? q0 + IT_QT : T) - 1;
    const int64_t hi = (p0 + ql + 1) / gsz < ng ? (p0 + ql + 1) / gsz : ng;   // the tile's last row's complete groups
    const int64_t first = (int64_t) blockIdx.x * IT_NB, stride = (int64_t) gridDim.x * IT_NB;
    if (first >= hi) return;
    uint32_t qa[ISD / 16][4];
    int64_t qrow[2], nvalid[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + r / 4;
        nvalid[half] = qrow[half] < T ? (p0 + qrow[half] + 1) / gsz : 0;
        const float* qp = q + (qrow[half] < T ? qrow[half] : 0) * qs + (r % 4) * ISD;
#pragma unroll
        for (int k = 0; k < ISD / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < T) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                const __half2 h = __floats2half2_rn(v.x, v.y);
                qa[k][half + 2 * col] = *reinterpret_cast<const uint32_t*>(&h);
            }
    }
    constexpr int PF = IT_NB * ISD / 8 / 256;   // 16-byte pieces a thread a stage
    uint4 pf[PF];
    auto load = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (ISD / 8), c = (e % (ISD / 8)) * 8;
            pf[i] = b0 + row < hi ? __ldg(reinterpret_cast<const uint4*>(ck + (b0 + row) * ISD + c)) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (ISD / 8), c = (e % (ISD / 8)) * 8;
            *reinterpret_cast<uint4*>(&ks[buf][row * IT_KS + c]) = pf[i];
        }
    };
    const float inv = rsqrtf((float) ISD);
    load(first);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) load(b0 + stride);
        const __half* keys = ks[buf];
        float acc[IT_NB / 8][4];
#pragma unroll
        for (int n = 0; n < IT_NB / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < ISD / 16; ++k)
#pragma unroll
            for (int n = 0; n < IT_NB / 8; ++n) {
                const __half* kr = keys + (n * 8 + gid) * IT_KS + k * 16 + lid * 2;
                it_mma(acc[n], qa[k], *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        // acc[n][j]: row gid + 8 (j / 2) (head gid % 4), group b0 + 8 n + 2 lid + j % 2
#pragma unroll
        for (int n = 0; n < IT_NB / 8; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = fmaxf(acc[n][j], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int half = j / 2;
                const int64_t b = b0 + n * 8 + lid * 2 + (j & 1);
                if ((gid & 3) == 0 && b < nvalid[half]) s[qrow[half] * ng + b] = v * inv;
            }
        if (more) store(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
}

// the tensor-core scores apply (NS_QW4_IDX_MMA=0: the warp kernel): 128-wide heads, at most 4 of them
static bool idx_mma_ok(int64_t d, int64_t Hi, int64_t qs) {
    static const bool off = [] { const char* e = getenv("NS_QW4_IDX_MMA"); return e && atoi(e) == 0; }();
    return !off && d == ISD && (Hi == 2 || Hi == 4) && qs % 4 == 0;
}

// a float's order as an unsigned key (larger float, larger key)
__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// a block a row: the k largest finite scores (the lower group first on a tie) by a search for the k-th key, then the
// chosen groups in order, expanded to tokens, then the tail (select_compression_indices with include_tail)
// (the bisection select it replaced: NS_QW4_SELECT_OLD=1, a check)
__global__ void idx_select_old_k(const float* s, int32_t* idx, int32_t* nout, int64_t ng, int64_t k, int64_t p0, int64_t gsz, int64_t cap_idx,
                             const int64_t* p0d = nullptr) {
    __shared__ float sh[32];
    __shared__ int base;
    if (p0d) p0 += *p0d;
    const int64_t t = blockIdx.x;
    const float* r = s + t * ng;
    int32_t* out = idx + t * cap_idx;
    const int64_t count = p0 + t + 1, complete = count / gsz;
    const int64_t valid = complete < ng ? complete : ng;
    // the k-th largest key: the largest key K with #(key >= K) >= k (all the valid ones when fewer)
    uint32_t thr = 0;
    int64_t take_eq = 0;   // ties at thr taken (the lowest groups first)
    if (valid > k) {
        uint32_t lo = 0;
        for (int bit = 31; bit >= 0; --bit) {
            const uint32_t cand = lo | (1u << bit);
            float c = 0.0f;
            for (int64_t i = threadIdx.x; i < valid; i += blockDim.x) c += fkey(r[i]) >= cand ? 1.0f : 0.0f;
            if (block_sum(c, sh) >= (float) k) lo = cand;
        }
        thr = lo;
        float gt = 0.0f;
        for (int64_t i = threadIdx.x; i < valid; i += blockDim.x) gt += fkey(r[i]) > thr ? 1.0f : 0.0f;
        take_eq = k - (int64_t) block_sum(gt, sh);
    }
    // in order: a group is taken when its key > thr, or == thr among the first take_eq such
    if (threadIdx.x == 0) base = 0;
    __syncthreads();
    int64_t eq_seen = 0;
    __shared__ int pre_sel[1024], pre_eq[1024];
    for (int64_t c0 = 0; c0 < valid; c0 += blockDim.x) {
        const int64_t i = c0 + threadIdx.x;
        const bool in = i < valid;
        const uint32_t key = in ? fkey(r[i]) : 0u;
        const bool all = valid <= k;
        const int is_eq = (!all && in && key == thr) ? 1 : 0;
        pre_eq[threadIdx.x] = is_eq;
        __syncthreads();
        // inclusive scan (blockDim at most 1024: a simple Hillis-Steele over shared memory)
        for (int o = 1; o < (int) blockDim.x; o <<= 1) {
            const int v = threadIdx.x >= (unsigned) o ? pre_eq[threadIdx.x - o] : 0;
            __syncthreads();
            pre_eq[threadIdx.x] += v;
            __syncthreads();
        }
        const int64_t eq_rank = eq_seen + pre_eq[threadIdx.x] - is_eq;   // ties before this one
        const int sel = in && (all || key > thr || (is_eq && eq_rank < take_eq)) ? 1 : 0;
        pre_sel[threadIdx.x] = sel;
        __syncthreads();
        for (int o = 1; o < (int) blockDim.x; o <<= 1) {
            const int v = threadIdx.x >= (unsigned) o ? pre_sel[threadIdx.x - o] : 0;
            __syncthreads();
            pre_sel[threadIdx.x] += v;
            __syncthreads();
        }
        if (sel) {
            const int64_t at = (int64_t) (base + pre_sel[threadIdx.x] - 1) * gsz;
            for (int64_t o = 0; o < gsz; ++o) out[at + o] = (int32_t) (i * gsz + o);
        }
        eq_seen += pre_eq[blockDim.x - 1];
        __syncthreads();
        if (threadIdx.x == 0) base += pre_sel[blockDim.x - 1];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int64_t n = (int64_t) base * gsz;
        for (int64_t o = 0; o < gsz - 1; ++o)
            if (complete * gsz + o < count) out[n++] = (int32_t) (complete * gsz + o);
        nout[t] = (int32_t) n;
    }
}

__global__ void idx_select_k(const float* s, int32_t* idx, int32_t* nout, int64_t ng, int64_t k, int64_t p0, int64_t gsz, int64_t cap_idx,
                             const int64_t* p0d = nullptr) {
    // the k-th largest key by a radix select, 8 bits a pass (4 passes of a 256-bin histogram; was 32 bisection steps,
    // each a block reduction over every group: ~50 us a layer at 2.8K of context), then the groups in order with
    // ballot prefix sums: a group taken when its key > thr, or == thr among the first take_eq such (lowest first)
    __shared__ int hist[256];
    __shared__ int wsum[32], wsum2[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    __shared__ int base;
    if (p0d) p0 += *p0d;
    const int64_t t = blockIdx.x;
    const float* r = s + t * ng;
    int32_t* out = idx + t * cap_idx;
    const int64_t count = p0 + t + 1, complete = count / gsz;
    const int64_t valid = complete < ng ? complete : ng;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const bool all = valid <= k;
    uint32_t thr = 0;
    int64_t take_eq = 0;
    if (!all) {
        if (threadIdx.x == 0) { s_prefix = 0; s_need = (int) k; }
        uint32_t mask = 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            for (int64_t i = threadIdx.x; i < valid; i += blockDim.x) {
                const uint32_t key = fkey(r[i]);
                if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
            }
            __syncthreads();
            if (wp == 0) {
                // lane l: bins 255 - 8 l down to 248 - 8 l; the first lane (from the top) where the running count reaches need
                int v[8], sum = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) { v[q] = hist[255 - 8 * lane - q]; sum += v[q]; }
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int u = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += u;
                }
                const int need = s_need;
                const uint32_t hit = __ballot_sync(0xffffffffu, incl >= need);
                const int fl = __ffs(hit) - 1;
                if (lane == fl) {
                    int cum = incl - sum;
                    int d = 0;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if (cum + v[q] >= need) { d = 255 - 8 * lane - q; break; }
                        cum += v[q];
                    }
                    s_prefix = prefix | ((uint32_t) d << shift);
                    s_need = need - cum;
                }
            }
            mask |= 255u << shift;
            __syncthreads();
        }
        thr = s_prefix;
        take_eq = s_need;
    }
    if (threadIdx.x == 0) base = 0;
    __syncthreads();
    int64_t eq_seen = 0;
    const uint32_t lt = (1u << lane) - 1u;
    for (int64_t c0 = 0; c0 < valid; c0 += blockDim.x) {
        const int64_t i = c0 + threadIdx.x;
        const bool in = i < valid;
        const uint32_t key = in ? fkey(r[i]) : 0u;
        const int is_eq = (!all && in && key == thr) ? 1 : 0;
        const uint32_t eqm = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) wsum[wp] = __popc(eqm);
        __syncthreads();
        int eq_before = 0, eq_total = 0;
        for (int w = 0; w < nw; ++w) { const int c = wsum[w]; eq_total += c; if (w < wp) eq_before += c; }
        const int64_t eq_rank = eq_seen + eq_before + __popc(eqm & lt);
        const int sel = in && (all || key > thr || (is_eq && eq_rank < take_eq)) ? 1 : 0;
        const uint32_t selm = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) wsum2[wp] = __popc(selm);
        __syncthreads();
        int sel_before = 0, sel_total = 0;
        for (int w = 0; w < nw; ++w) { const int c = wsum2[w]; sel_total += c; if (w < wp) sel_before += c; }
        if (sel) {
            const int64_t at = (int64_t) (base + sel_before + __popc(selm & lt)) * gsz;
            for (int64_t o = 0; o < gsz; ++o) out[at + o] = (int32_t) (i * gsz + o);
        }
        eq_seen += eq_total;
        __syncthreads();
        if (threadIdx.x == 0) base += sel_total;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int64_t n = (int64_t) base * gsz;
        for (int64_t o = 0; o < gsz - 1; ++o)
            if (complete * gsz + o < count) out[n++] = (int32_t) (complete * gsz + o);
        nout[t] = (int32_t) n;
    }
}

// ---- the split selection (llamAmpere's two-stage top-K): a decode pass has ~5 rows, so a block a row left most SMs idle
// over 100K+ groups. Stage 1: a block a (row, chunk of the groups) keeps its chunk's k best (the same radix select and
// the lowest group first on a tie) in order; stage 2: a block a row, the same select over the chunks' candidates. Exact:
// a group in the row's k best has fewer than k better (or tied lower) groups in its own chunk.
// key(i): the order key (0: never taken), live(i): a real entry, emit(rank, i): the rank-th taken in order
template <class KeyF, class LiveF, class EmitF>
__device__ int sel_core(int64_t n, int64_t k, KeyF key, LiveF live, EmitF emit) {
    __shared__ int hist[256];
    __shared__ int wsum[32], wsum2[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need, base;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int64_t nlive = 0;
    {
        // the live entries' count decides "take all"
        int c = 0;
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) c += live(i) ? 1 : 0;
        c = warp_sum_i(c);
        if (lane == 0) wsum[wp] = c;
        __syncthreads();
        for (int w = 0; w < nw; ++w) nlive += wsum[w];
        __syncthreads();
    }
    const bool all = nlive <= k;
    uint32_t thr = 0;
    int64_t take_eq = 0;
    if (!all) {
        if (threadIdx.x == 0) { s_prefix = 0; s_need = (int) k; }
        uint32_t mask = 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
                if (!live(i)) continue;
                const uint32_t kk = key(i);
                if ((kk & mask) == prefix) atomicAdd(&hist[(kk >> shift) & 255], 1);
            }
            __syncthreads();
            if (wp == 0) {
                int v[8], sum = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) { v[q] = hist[255 - 8 * lane - q]; sum += v[q]; }
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int u = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += u;
                }
                const int need = s_need;
                const uint32_t hit = __ballot_sync(0xffffffffu, incl >= need);
                const int fl = __ffs(hit) - 1;
                if (lane == fl) {
                    int cum = incl - sum, d = 0;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if (cum + v[q] >= need) { d = 255 - 8 * lane - q; break; }
                        cum += v[q];
                    }
                    s_prefix = prefix | ((uint32_t) d << shift);
                    s_need = need - cum;
                }
            }
            mask |= 255u << shift;
            __syncthreads();
        }
        thr = s_prefix;
        take_eq = s_need;
    }
    if (threadIdx.x == 0) base = 0;
    __syncthreads();
    int64_t eq_seen = 0;
    const uint32_t lt = (1u << lane) - 1u;
    for (int64_t c0 = 0; c0 < n; c0 += blockDim.x) {
        const int64_t i = c0 + threadIdx.x;
        const bool in = i < n && live(i);
        const uint32_t kk = in ? key(i) : 0u;
        const int is_eq = (!all && in && kk == thr) ? 1 : 0;
        const uint32_t eqm = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) wsum[wp] = __popc(eqm);
        __syncthreads();
        int eq_before = 0, eq_total = 0;
        for (int w = 0; w < nw; ++w) { const int c = wsum[w]; eq_total += c; if (w < wp) eq_before += c; }
        const int64_t eq_rank = eq_seen + eq_before + __popc(eqm & lt);
        const int sel = in && (all || kk > thr || (is_eq && eq_rank < take_eq)) ? 1 : 0;
        const uint32_t selm = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) wsum2[wp] = __popc(selm);
        __syncthreads();
        int sel_before = 0, sel_total = 0;
        for (int w = 0; w < nw; ++w) { const int c = wsum2[w]; sel_total += c; if (w < wp) sel_before += c; }
        if (sel) emit(base + sel_before + __popc(selm & lt), i);
        eq_seen += eq_total;
        __syncthreads();
        if (threadIdx.x == 0) base += sel_total;
        __syncthreads();
    }
    return base;
}

// the stages' candidates (a device buffer: a captured graph never allocates): 8 MiB, rows x chunks x k
constexpr int64_t SEL_BUF = 8 << 20;
__device__ __align__(16) uint8_t g_sel_buf[SEL_BUF];

// stage 1: block (chunk c, row t) over groups [c L, min((c + 1) L, valid)): its k best into cs/cg [t][nsplit][k], cn
__global__ void idx_sel1_k(const float* s, int64_t ng, int64_t k, int64_t L, int64_t gsz, const int64_t* p0d, int64_t T) {
    const int64_t c = blockIdx.x, t = blockIdx.y, nsplit = gridDim.x;
    float* cs = (float*) g_sel_buf;
    int32_t* cg = (int32_t*) (cs + T * nsplit * k);
    int32_t* cn = cg + T * nsplit * k;
    const int64_t p0 = *p0d, complete = (p0 + t + 1) / gsz, valid = complete < ng ? complete : ng;
    const int64_t a = c * L, b = (c + 1) * L < valid ? (c + 1) * L : valid;
    const float* r = s + t * ng;
    float* os = cs + (t * nsplit + c) * k;
    int32_t* og = cg + (t * nsplit + c) * k;
    const int64_t n = b > a ? b - a : 0;
    const int got = sel_core(n, k, [&](int64_t i) { return fkey(r[a + i]); }, [&](int64_t) { return true; },
                             [&](int64_t rank, int64_t i) { os[rank] = r[a + i]; og[rank] = (int32_t) (a + i); });
    if (threadIdx.x == 0) cn[t * nsplit + c] = got;
}

// stage 2: block t over the chunks' candidates (in group order), the groups expanded to tokens, then the tail
__global__ void idx_sel2_k(int64_t nsplit, int64_t k, int64_t gsz, int64_t cap_idx, const int64_t* p0d, int32_t* idx, int32_t* nout) {
    const int64_t t = blockIdx.x, T = gridDim.x;
    const float* cs = (const float*) g_sel_buf;
    const int32_t* cg = (const int32_t*) (cs + T * nsplit * k);
    const int32_t* cn = cg + T * nsplit * k;
    const int64_t count = *p0d + t + 1, complete = count / gsz;
    const float* rs = cs + t * nsplit * k;
    const int32_t* rg = cg + t * nsplit * k;
    const int32_t* rn = cn + t * nsplit;
    int32_t* out = idx + t * cap_idx;
    const int got = sel_core(nsplit * k, k, [&](int64_t i) { return fkey(rs[i]); }, [&](int64_t i) { return (i % k) < rn[i / k]; },
                             [&](int64_t rank, int64_t i) {
                                 const int64_t gi = rg[i];
                                 for (int64_t o = 0; o < gsz; ++o) out[rank * gsz + o] = (int32_t) (gi * gsz + o);
                             });
    if (threadIdx.x == 0) {
        int64_t n = (int64_t) got * gsz;
        for (int64_t o = 0; o < gsz - 1; ++o)
            if (complete * gsz + o < count) out[n++] = (int32_t) (complete * gsz + o);
        nout[t] = (int32_t) n;
    }
}

// a block a (row, query head): softmax over the selected keys of the head's KV head, then their values; scores in
// shared memory
__global__ void sparse_attn_k(const float* q, int64_t qs, const __half* kc, const __half* vc, const int32_t* idx, const int32_t* nsel,
                              int64_t cap_idx, float* out, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap) {
    extern __shared__ float sc[];
    __shared__ float sh[32];
    const int64_t t = blockIdx.x / Hq, h = blockIdx.x % Hq, kvh = h / (Hq / Hkv);
    const int n = nsel[t];
    const int32_t* id = idx + t * cap_idx;
    const float* qr = q + t * qs + h * D;
    const __half* kb = kc + kvh * cap * D;
    const __half* vb = vc + kvh * cap * D;
    const int lane = threadIdx.x % WS, wp = threadIdx.x / WS, nw = blockDim.x / WS;
    const float scale = rsqrtf((float) D);
    for (int j = wp; j < n; j += nw) {
        const __half* kr = kb + (int64_t) id[j] * D;
        float a = 0.0f;
        for (int64_t i = lane; i < D; i += WS) a += qr[i] * __half2float(kr[i]);
        a = warp_sum(a);
        if (lane == 0) sc[j] = a * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, sc[j]);
    mx = block_max(mx, sh);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float p = expf(sc[j] - mx);
        sc[j] = p;
        sum += p;
    }
    sum = block_sum(sum, sh);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < n; ++j) a += sc[j] * __half2float(vb[(int64_t) id[j] * D + i]);
        out[(t * Hq + h) * D + i] = a * inv;
    }
}

// The same sparse attention, a block for a query and a KV head: the G query heads that share it (GQA, 8 here) read each
// selected key and value row once, not once a head (sparse_attn_k read ~68 GB a layer for a 2048-row prompt chunk at 16 /
// 2 heads of 256 and 2,051 keys a row: 100 ms on the A5000). D = 256: a lane holds 8 values of a row (one 16-byte load).
// Scores [G][cap_idx] and the queries [G][D] in shared memory; 512 threads: 16 warps over the keys, then a thread a
// dimension for half the heads over the values (the values summed in the same order as sparse_attn_k).
constexpr int SPG_MAX = 8;
__global__ void __launch_bounds__(512) sparse_attn_gqa_k(const float* q, int64_t qs, const __half* kc, const __half* vc, const int32_t* idx,
                                                         const int32_t* nsel, int64_t cap_idx, float* out, int64_t Hq, int64_t Hkv, int64_t cap,
                                                         SjView sj = {}) {
    constexpr int D = 256;
    extern __shared__ float spg_sm[];
    __shared__ float red[SPG_MAX][2];
    const int G = (int) (Hq / Hkv);
    float* qsh = spg_sm;                  // [G][D]
    float* sc = spg_sm + G * D;           // [G][cap_idx]
    const int64_t t = blockIdx.x / Hkv, kvh = blockIdx.x % Hkv;
    const int n = nsel[t];
    const int32_t* id = idx + t * cap_idx;
    const __half* kb = kc + kvh * cap * D;
    const __half* vb = vc + kvh * cap * D;
    const int lane = threadIdx.x % WS, wp = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int i = threadIdx.x; i < G * D; i += blockDim.x) qsh[i] = q[t * qs + (kvh * G + i / D) * D + i % D];
    __syncthreads();
    const float scale = rsqrtf((float) D);
    const int64_t se = sj.rec ? sj_end(sj) : 0;
    for (int j = wp; j < n; j += nw) {
        float k8[8];
        if (sj.rec) {
            sj_row8<false>(sj, kvh, id[j], lane, se, k8);
        } else {
        const uint4 kv = *reinterpret_cast<const uint4*>(kb + (int64_t) id[j] * D + lane * 8);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kv);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(k2[e]); k8[2 * e] = f.x; k8[2 * e + 1] = f.y; }
        }
        for (int hh = 0; hh < G; ++hh) {
            const float* qr = qsh + hh * D + lane * 8;
            float a = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) a += qr[e] * k8[e];
            a = warp_sum(a);
            if (lane == 0) sc[hh * cap_idx + j] = a * scale;
        }
    }
    __syncthreads();
    // softmax per head: warp hh (16 warps, G <= 8)
    if (wp < G) {
        float* s = sc + wp * cap_idx;
        float mx = -INFINITY;
        for (int j = lane; j < n; j += WS) mx = fmaxf(mx, s[j]);
#pragma unroll
        for (int o = WS / 2; o > 0; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.0f;
        for (int j = lane; j < n; j += WS) { const float p = expf(s[j] - mx); s[j] = p; sum += p; }
        sum = warp_sum(sum);
        if (lane == 0) red[wp][0] = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
    __syncthreads();
    // values: thread -> dimension i, heads h0 .. h0 + G/2 (512 threads = 2 x 256 dimensions)
    const int i = threadIdx.x % D, half = threadIdx.x / D, hn = (G + 1) / 2, h0 = half * hn, h1 = min(G, h0 + hn);
    float acc[SPG_MAX / 2] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < n; ++j) {
        const float v = sj.rec ? sj_v1(sj, kvh, id[j], i, se) : __half2float(vb[(int64_t) id[j] * D + i]);
#pragma unroll
        for (int hh = 0; hh < SPG_MAX / 2; ++hh)
            if (h0 + hh < h1) acc[hh] += sc[(h0 + hh) * cap_idx + j] * v;
    }
#pragma unroll
    for (int hh = 0; hh < SPG_MAX / 2; ++hh)
        if (h0 + hh < h1) out[(t * Hq + kvh * G + h0 + hh) * D + i] = acc[hh] * red[h0 + hh][0];
}

// Decode / verify rows (T small): the selected keys of a (row, KV head) split SPS ways, a block a split (flash
// decoding). The grouped kernel above runs T x Hkv blocks - 2 at decode, so 2 of the card's SMs walked ~2,051 keys
// one after another (717 us a QSA layer at 10K context). Each block: the G heads' scores of its keys, their max and
// sum, the values weighted (relative to its own max) - partials [T][Hkv][SPS][G][D] and (max, sum); then
// sparse_combine_k joins the splits. D = 256, G <= 8.
constexpr int SPS = 32;
__global__ void __launch_bounds__(256) sparse_attn_split_k(const float* q, int64_t qs, const __half* kc, const __half* vc, const int32_t* idx,
                                                           const int32_t* nsel, int64_t cap_idx, float* part, float2* ml, int64_t Hq, int64_t Hkv,
                                                           int64_t cap, int per_max, SjView sj = {}) {
    constexpr int D = 256;
    extern __shared__ float sps_sm[];
    __shared__ float2 mls[SPG_MAX];
    const int G = (int) (Hq / Hkv);
    float* qsh = sps_sm;           // [G][D]
    float* sc = sps_sm + G * D;    // [G][per_max]
    int* ids = (int*) (sc + G * per_max);   // [per_max] the block's key positions (the value loop's loads issued 8 at once)
    // a sealed cache: each key's record (null: a half row of the sink or ring at kh), its token in it, V's scale and zero
    const uint8_t** krec = (const uint8_t**) (((uintptr_t) (ids + per_max) + 15) & ~(uintptr_t) 15);
    const __half** kh = (const __half**) (krec + per_max);
    const __half** vh = kh + per_max;
    float* kt = (float*) (vh + per_max);
    float* vsc = kt + per_max;
    float* vzp = vsc + per_max;
    int* ktk = (int*) (vzp + per_max);
    const int s = blockIdx.x % SPS;
    const int64_t tk = blockIdx.x / SPS, t = tk / Hkv, kvh = tk % Hkv;
    const int n = nsel[t], per = (n + SPS - 1) / SPS, j0 = s * per, cnt = max(0, min(n, j0 + per) - j0);
    const int32_t* id = idx + t * cap_idx + j0;
    const __half* kb = kc + kvh * cap * D;
    const __half* vb = vc + kvh * cap * D;
    const int lane = threadIdx.x % WS, wp = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int i = threadIdx.x; i < G * D; i += blockDim.x) qsh[i] = q[t * qs + (kvh * G + i / D) * D + i % D];
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
        ids[j] = id[j];
        if (sj.rec) {
            const int64_t p = id[j], se = sj_end(sj);
            if (p < SJ_S || p >= se) {
                krec[j] = nullptr;
                const size_t row = p < SJ_S ? ((size_t) kvh * SJ_S + p) * SJ_D : ((size_t) kvh * sj.R + p % sj.R) * SJ_D;
                kh[j] = (p < SJ_S ? sj.sk : sj.rk) + row;
                vh[j] = (p < SJ_S ? sj.sv : sj.rv) + row;
            } else {
                const int64_t gg = (p - SJ_S) / SJ_G;
                const int t = (int) ((p - SJ_S) % SJ_G);
                const uint8_t* r = sj.rec + ((size_t) gg * sj.Hkv + kvh) * SJ_REC;
                krec[j] = r;
                ktk[j] = t;
                kt[j] = __half2float(((const __half*) (r + SJ_KT))[t]);
                vsc[j] = __half2float(((const __half*) (r + SJ_VS))[t]);
                vzp[j] = __half2float(((const __half*) (r + SJ_VZ))[t]);
            }
        }
    }
    __syncthreads();
    const float scale = rsqrtf((float) D);
    // the G heads' query slices in registers (read once; from shared memory, a lane's 8 consecutive floats were an 8-way
    // bank conflict every key), the G dot products reduced together (their shuffles interleaved, not G chains in a row)
    float qr[SPG_MAX][8];
#pragma unroll
    for (int hh = 0; hh < SPG_MAX; ++hh)
#pragma unroll
        for (int e = 0; e < 8; ++e) qr[hh][e] = hh < G ? qsh[hh * D + lane * 8 + e] : 0.0f;
    const int64_t se = sj.rec ? sj_end(sj) : 0;
    for (int j = wp; j < cnt; j += nw) {
        float k8[8];
        if (sj.rec) {
            const uint8_t* r = krec[j];
            if (!r) {
                sj_h8(kh[j] + lane * 8, k8);
            } else {
                const uint32_t c = *reinterpret_cast<const uint32_t*>(r + SJ_KP + ktk[j] * (SJ_D / 2) + lane * 4);
                float a8[8], z8[8];
                sj_h8(reinterpret_cast<const __half*>(r + SJ_KS) + lane * 8, a8);
                sj_h8(reinterpret_cast<const __half*>(r + SJ_KZ) + lane * 8, z8);
                const float tok = kt[j];
#pragma unroll
                for (int e = 0; e < 8; ++e) k8[e] = fmaf((float) ((c >> (4 * e)) & 15u), a8[e], z8[e]) * tok;
            }
        } else {
        const uint4 kv = *reinterpret_cast<const uint4*>(kb + (int64_t) ids[j] * D + lane * 8);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kv);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(k2[e]); k8[2 * e] = f.x; k8[2 * e + 1] = f.y; }
        }
        float a[SPG_MAX];
#pragma unroll
        for (int hh = 0; hh < SPG_MAX; ++hh) {
            a[hh] = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) a[hh] += qr[hh][e] * k8[e];
        }
#pragma unroll
        for (int o = WS / 2; o > 0; o /= 2)
#pragma unroll
            for (int hh = 0; hh < SPG_MAX; ++hh) a[hh] += __shfl_xor_sync(0xffffffffu, a[hh], o);
        if (lane == 0)
#pragma unroll
            for (int hh = 0; hh < SPG_MAX; ++hh)
                if (hh < G) sc[hh * per_max + j] = a[hh] * scale;
    }
    __syncthreads();
    if (wp < G) {
        float* r = sc + wp * per_max;
        float mx = -INFINITY;
        for (int j = lane; j < cnt; j += WS) mx = fmaxf(mx, r[j]);
#pragma unroll
        for (int o = WS / 2; o > 0; o /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.0f;
        for (int j = lane; j < cnt; j += WS) { const float p = expf(r[j] - mx); r[j] = p; sum += p; }
        sum = warp_sum(sum);
        if (lane == 0) mls[wp] = make_float2(mx, sum);
    }
    __syncthreads();
    const int i = threadIdx.x;  // a thread a dimension
    // value i of key j (a sealed cache)
    auto sjv = [&](int j) -> float {
        const uint8_t* r = krec[j];
        if (!r) return __half2float(vh[j][i]);
        const unsigned c = (r[SJ_VP + ktk[j] * (SJ_D / 2) + i / 2] >> (4 * (i & 1))) & 15u;
        return fmaf((float) c, vsc[j], vzp[j]) * __half2float(reinterpret_cast<const __half*>(r + SJ_VC)[i]);
    };
    float acc[SPG_MAX] = {};
    // 8 keys' values loaded before their sums: one key at a time, each load waited for in turn, was most of the kernel
    int j = 0;
    for (; j + 8 <= cnt; j += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = sj.rec ? sjv(j + u) : __half2float(vb[(int64_t) ids[j + u] * D + i]);
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int hh = 0; hh < SPG_MAX; ++hh)
                if (hh < G) acc[hh] += sc[hh * per_max + j + u] * v[u];
    }
    for (; j < cnt; ++j) {
        const float v = sj.rec ? sjv(j) : __half2float(vb[(int64_t) ids[j] * D + i]);
#pragma unroll
        for (int hh = 0; hh < SPG_MAX; ++hh)
            if (hh < G) acc[hh] += sc[hh * per_max + j] * v;
    }
    const int64_t b = tk * SPS + s;
#pragma unroll
    for (int hh = 0; hh < SPG_MAX; ++hh)
        if (hh < G) part[(b * G + hh) * D + i] = acc[hh];
    if (i < G) ml[b * G + i] = mls[i];
}

// the splits joined: a block a (row, head), a thread a dimension
__global__ void sparse_combine_k(const float* part, const float2* ml, float* out, int64_t Hq, int64_t Hkv) {
    constexpr int D = 256;
    const int64_t t = blockIdx.x / Hq, h = blockIdx.x % Hq;
    const int G = (int) (Hq / Hkv), kvh = (int) (h / G), hh = (int) (h % G);
    const int64_t b0 = (t * Hkv + kvh) * SPS;
    float M = -INFINITY;
    for (int s = 0; s < SPS; ++s) M = fmaxf(M, ml[(b0 + s) * G + hh].x);
    float num = 0.0f, den = 0.0f;
    if (M > -INFINITY)
        for (int s = 0; s < SPS; ++s) {
            const float2 m = ml[(b0 + s) * G + hh];
            if (m.y <= 0.0f) continue;
            const float w = expf(m.x - M);
            num += w * part[((b0 + s) * G + hh) * D + threadIdx.x];
            den += w * m.y;
        }
    out[(t * Hq + h) * D + threadIdx.x] = den > 0.0f ? num / den : 0.0f;
}

#define Q(g) (g)->q
#define SETDEV(g) NS_CU(cudaSetDevice((g)->dev))

// ---- decode products: y [T][n_out] = W [n_out][n_in] . x [T][n_in], float32 rows, T at most 16 ----
// Tall matrices (the head, the up-projections): a warp a row. Wide, short ones (the hyper-connections' gate: 256 rows of
// 8,192; the injection: 4): a block a row, its warps splitting the row, so a few rows still fill the GPU. F32, BF16
// (8 values a lane a step, one 16-byte load) and Q8_0 (8 values of a block a lane a step); the sums in float32.
__device__ __forceinline__ uint32_t ld32_2(const uint8_t* p) {   // 4 bytes from a 2-byte aligned address
    return (uint32_t) __ldg((const uint16_t*) p) | ((uint32_t) __ldg((const uint16_t*) (p + 2)) << 16);
}

template <int TY>
__device__ __forceinline__ void mv_load(const uint8_t* row, int64_t i, float* w) {
    if constexpr (TY == 30) {
        const uint4 v = *(const uint4*) (row + i * 2);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[2 * j] = __uint_as_float(u[j] << 16);
            w[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
        }
    } else if constexpr (TY == 0) {
        const float4 a = *(const float4*) (row + i * 4), b = *(const float4*) (row + i * 4 + 16);
        w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w, w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
    } else if constexpr (TY == 14) {
        // Q6_K (ggml's dequantize_row_q6_K): a block of 256 is ql[128], qh[64], 16 int8 scales, a half d; value j is in
        // half n = j / 128, quarter q = (j % 128) / 32, at l = j % 32: the low (q < 2) or high nibble of ql[64 n + l +
        // 32 (q & 1)], two bits of qh[32 n + l] at 2 q, the scale of 16 values sc[8 n + l / 16 + 2 q]
        const uint8_t* b = row + (i / 256) * 210;
        const int j = (int) (i % 256), n = j / 128, q = (j % 128) / 32, l0 = j % 32;
        const float d = __half2float(__ushort_as_half(__ldg((const uint16_t*) (b + 208))));
        const float dl = d * (float) (int8_t) __ldg(b + 192 + 8 * n + l0 / 16 + 2 * q);
        const uint8_t* ql = b + 64 * n + 32 * (q & 1) + l0;
        const uint8_t* qh = b + 128 + 32 * n + l0;
        const uint32_t l0w = ld32_2(ql), l1w = ld32_2(ql + 4);
        const uint32_t h0w = ld32_2(qh), h1w = ld32_2(qh + 4);
        const int nib = (q >> 1) * 4, sh = 2 * q;
        const uint32_t v0 = ((l0w >> nib) & 0x0F0F0F0Fu) | (((h0w >> sh) & 0x03030303u) << 4);
        const uint32_t v1 = ((l1w >> nib) & 0x0F0F0F0Fu) | (((h1w >> sh) & 0x03030303u) << 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = dl * (float) ((int) ((v0 >> (8 * e)) & 0x3Fu) - 32);
            w[e + 4] = dl * (float) ((int) ((v1 >> (8 * e)) & 0x3Fu) - 32);
        }
    } else if constexpr (TY == 2) {
        // Q4_0 (ggml's): a block of 32 is a half d and 16 bytes, value j the low nibble of qs[j] (j < 16) or the high one
        // of qs[j - 16], (q - 8) d; 8 values at i % 32 in {0, 8, 16, 24}
        const uint8_t* p = row + (i / 32) * 18;
        const float d = __half2float(__ushort_as_half(__ldg((const uint16_t*) p)));
        const int k = (int) (i % 32), sh = k >= 16 ? 4 : 0;
        const uint8_t* q = p + 2 + (k % 16);   // 2-byte aligned
        const uint32_t w0 = ld32_2(q), w1 = ld32_2(q + 4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            w[e] = d * (float) ((int) ((w0 >> (8 * e + sh)) & 15u) - 8);
            w[e + 4] = d * (float) ((int) ((w1 >> (8 * e + sh)) & 15u) - 8);
        }
    } else {
        // Q8_0: 8 values of a block of 32 (34 bytes: a half d, 32 int8), so the lanes of a warp read 8 consecutive
        // blocks, 272 bytes, per load (a lane a whole block put 32 lanes' loads 34 bytes apart: 17 x the L1 traffic)
        const uint8_t* p = row + (i / 32) * 34;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) p));
        const uint16_t* q = (const uint16_t*) (p + 2 + (i % 32));   // 2-byte aligned
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t v = q[j];
            w[2 * j] = d * (float) (int8_t) (v & 0xFF);
            w[2 * j + 1] = d * (float) (int8_t) (v >> 8);
        }
    }
}
template <int TY>
__host__ __device__ constexpr int64_t mv_row_bytes(int64_t n) {
    return TY == 30 ? n * 2 : TY == 0 ? n * 4 : TY == 14 ? n / 256 * 210 : TY == 2 ? n / 32 * 18 : n / 32 * 34;
}

// partial sums of row r over the steps [s0, n_in) step `stride` (in values), for R input rows
template <int TY, int R>
__device__ __forceinline__ void mv_part(const uint8_t* row, const float* x, int64_t n_in, int T, int64_t s0, int64_t stride, float* acc) {
    constexpr int S = 8;
    float w[S];
    for (int64_t i = s0; i < n_in; i += stride) {
        mv_load<TY>(row, i, w);
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t >= T) break;
            const float4* xp = (const float4*) (x + (int64_t) t * n_in + i);
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < S / 4; ++q) {
                const float4 v = xp[q];
                a += w[4 * q] * v.x + w[4 * q + 1] * v.y + w[4 * q + 2] * v.z + w[4 * q + 3] * v.w;
            }
            acc[t] += a;
        }
    }
}

// a decode product's epilogue (split >= 0): rows below split silu(s v), the rest 2 sigmoid(s v) - the hyper-connection
// gate's rank rows and its injection rows in one product
// where an epilogue product's output row r of input row t goes: [T][n_out], or (sl, the split layout) the rows below
// split [T][split] and then the rest [T][n_out - split] - the hyper-connection gate's injection weights contiguous
__device__ __forceinline__ int64_t ep_at(int64_t t, int64_t r, int64_t n_out, int64_t split, int T, int sl) {
    if (!sl || split < 0) return t * n_out + r;
    return r < split ? t * split + r : (int64_t) T * split + t * (n_out - split) + (r - split);
}
__device__ __forceinline__ float mv_ep(float v, int64_t r, int64_t split, float s) {
    if (split < 0) return v;
    return r < split ? silu(s * v) : 2.0f * sigm(s * v);
}

template <int TY, int R>
__global__ void mv_warp_k(const uint8_t* w, const float* x, float* y, int64_t n_in, int64_t n_out, int T, int64_t split = -1, float es = 1.0f, int sl = 0) {
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    const int lane = threadIdx.x % WS;
    if (r >= n_out) return;
    constexpr int S = 8;
    float acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;
    mv_part<TY, R>(w + r * mv_row_bytes<TY>(n_in), x, n_in, T, (int64_t) lane * S, (int64_t) WS * S, acc);
#pragma unroll
    for (int t = 0; t < R; ++t) {
        if (t >= T) break;
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[ep_at(t, r, n_out, split, T, sl)] = mv_ep(v, r, split, es);
    }
}

template <int TY, int R>
__global__ void mv_split_k(const uint8_t* w, const float* x, float* y, int64_t n_in, int64_t n_out, int T, int64_t split = -1, float es = 1.0f, int sl = 0) {
    __shared__ float sh[R][32];
    const int64_t r = blockIdx.x;
    const int lane = threadIdx.x % WS, wp = threadIdx.x / WS, nw = blockDim.x / WS;
    constexpr int S = 8;
    float acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;
    mv_part<TY, R>(w + r * mv_row_bytes<TY>(n_in), x, n_in, T, (int64_t) threadIdx.x * S, (int64_t) blockDim.x * S, acc);
#pragma unroll
    for (int t = 0; t < R; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) sh[t][wp] = v;
    }
    __syncthreads();
    if (threadIdx.x < (unsigned) T) {
        float v = 0.0f;
        for (int i = 0; i < nw; ++i) v += sh[threadIdx.x][i];
        y[ep_at(threadIdx.x, r, n_out, split, T, sl)] = mv_ep(v, r, split, es);
    }
}

// as mv_split_k for RO output rows a block: each step's activations read once (from L2) for all RO rows - at T > 1
// mv_split_k's blocks each read all T rows of x, the reads, not the weights, the bound (Q8_0 HC 8192 -> 260: 9.8 us at
// T=1, 24.2 at T=4)
template <int TY, int R, int RO>
__global__ void mv_split_ro_k(const uint8_t* w, const float* x, float* y, int64_t n_in, int64_t n_out, int T, int64_t split, float es, int sl = 0) {
    __shared__ float sh[RO * R][8];
    const int64_t r0 = (int64_t) blockIdx.x * RO;
    const int lane = threadIdx.x % WS, wp = threadIdx.x / WS, nw = blockDim.x / WS;
    constexpr int S = 8;
    float acc[RO][R];
#pragma unroll
    for (int o = 0; o < RO; ++o)
#pragma unroll
        for (int t = 0; t < R; ++t) acc[o][t] = 0.0f;
    const int64_t rb = mv_row_bytes<TY>(n_in);
    for (int64_t i = (int64_t) threadIdx.x * S; i < n_in; i += (int64_t) blockDim.x * S) {
        float xv[R][S];
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t < T) {
                const float4* xp = (const float4*) (x + (int64_t) t * n_in + i);
                const float4 a = xp[0], b = xp[1];
                xv[t][0] = a.x; xv[t][1] = a.y; xv[t][2] = a.z; xv[t][3] = a.w; xv[t][4] = b.x; xv[t][5] = b.y; xv[t][6] = b.z; xv[t][7] = b.w;
            }
        }
#pragma unroll
        for (int o = 0; o < RO; ++o) {
            if (r0 + o >= n_out) break;
            float wv[S];
            mv_load<TY>(w + (r0 + o) * rb, i, wv);
#pragma unroll
            for (int t = 0; t < R; ++t) {
                if (t >= T) break;
                float a = 0.0f;
#pragma unroll
                for (int q = 0; q < S; ++q) a += wv[q] * xv[t][q];
                acc[o][t] += a;
            }
        }
    }
#pragma unroll
    for (int o = 0; o < RO; ++o)
#pragma unroll
        for (int t = 0; t < R; ++t) {
            const float v = warp_sum(acc[o][t]);
            if (lane == 0) sh[o * R + t][wp] = v;
        }
    __syncthreads();
    if (threadIdx.x < (unsigned) (RO * R)) {
        const int o = threadIdx.x / R, t = threadIdx.x % R;
        if (t < T && r0 + o < n_out) {
            float v = 0.0f;
            for (int i = 0; i < nw; ++i) v += sh[threadIdx.x][i];
            y[ep_at(t, r0 + o, n_out, split, T, sl)] = mv_ep(v, r0 + o, split, es);
        }
    }
}

// 5 rows (four drafts and the token) the common verify pass: exact-size templates there, not the 8-row ones
// (NS_QW4_EXACT5=0: the 8-row ones)
static bool ex5() { static const bool on = [] { const char* e = getenv("NS_QW4_EXACT5"); return !e || atoi(e) != 0; }(); return on; }

// ---- Q6_K decode products on int8 activations (dp4a): the float path read ~5x the weights' bytes in activations a step
// and ran at ~400 GB/s; the activations are rounded once to Q8_1 (nemotronh's quantizer) and each lane takes 8 values of
// a 256-value super-block - one 16-value group's scale, one 32-value activation block - as two int8 words. Origin: the
// integer dot of llama.cpp's mmvq (vec_dot_q6_K_q8_1, MIT), written here for a lane's 8 values.
void* decode_scratch(ns_gpu* g, int k);
}  // namespace
// (nemotronh's quantizer, declared outside the unnamed namespace: inside it the references are hidden, and the linker
// then hid the library's own definitions from its exports)
extern "C" size_t ns_nh_q8_1_bytes(int64_t C, int64_t T);
extern "C" int ns_nh_quantize(ns_gpu* g, const float* x, int64_t T, int64_t C, void* out);
namespace {
struct Q81 { __half2 ds; int8_t qs[32]; };

template <int R>
__global__ void __launch_bounds__(256) mv_q6k_k(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int T,
                                                int64_t split, float es, int sl) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n_out) return;
    const int nsb = n_in / 256, nsub = n_in / 32;
    const uint8_t* row = w + (int64_t) r * nsb * 210;
    // ggml's block_q6_K: ql[128] (low nibbles), qh[64] (two high bits), scales[16] (int8, a 16-value group), d (half).
    // Value j: half n = j / 128, quarter q = j % 128 / 32, l = j % 32: ql[64 n + l + 32 (q & 1)] (its high nibble for q >= 2),
    // qh[32 n + l] >> 2q, scale 8 n + l / 16 + 2q; (low | high << 4) - 32
    const int j0 = lane * 8, n = j0 >> 7, q = (j0 & 127) >> 5, l0 = j0 & 31;
    const int qlo = 64 * n + l0 + 32 * (q & 1), nib = (q >> 1) * 4, qho = 128 + 32 * n + l0, sh = 2 * q, sco = 192 + 8 * n + (l0 >> 4) + 2 * q;
    float acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;
    // (4 super-blocks in flight a warp: a 2,048-wide row is 8 of them, and one at a time left the loads latency-bound)
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = row + (int64_t) sb * 210;
        const uint32_t l_0 = ld32_2(b + qlo), l_1 = ld32_2(b + qlo + 4), h_0 = ld32_2(b + qho), h_1 = ld32_2(b + qho + 4);
        const int v0 = (int) (((l_0 >> nib) & 0x0F0F0F0Fu) | (((h_0 >> sh) & 0x03030303u) << 4));
        const int v1 = (int) (((l_1 >> nib) & 0x0F0F0F0Fu) | (((h_1 >> sh) & 0x03030303u) << 4));
        const float ds = __half2float(__ushort_as_half(__ldg((const uint16_t*) (b + 208)))) * (float) (int8_t) b[sco];
        const int xb = sb * 8 + (j0 >> 5), xo = j0 & 31;
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t >= T) break;
            const Q81* xp = x + (int64_t) t * nsub + xb;
            const int x0 = __ldg((const int*) (xp->qs + xo)), x1 = __ldg((const int*) (xp->qs + xo + 4));
            const int dot = __dp4a(v1, x1, __dp4a(v0, x0, 0));
            const int sx = __dp4a(0x01010101, x1, __dp4a(0x01010101, x0, 0));
            acc[t] += ds * __low2float(xp->ds) * (float) (dot - 32 * sx);
        }
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
        if (t >= T) break;
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[ep_at(t, r, n_out, split, T, sl)] = mv_ep(v, r, split, es);
    }
}

// NS_QW4_Q6_DP4A=1: Q6_K decode products on int8 activations (5070, the NVFP4 pack: prose 110.9 -> 116.8 tok/s; KL to
// transformers 0.0221 -> 0.0270 through 8-row passes). Off by default: the GGUF's drafts are sensitive to the rounding
// (NS_QW4_HC_Q8's note); the NVFP4 card turns it on
static bool q6_dp4a_on() { static const bool on = [] { const char* e = getenv("NS_QW4_Q6_DP4A"); return e && atoi(e) != 0; }(); return on; }

// -1: not taken (the float path then)
int mv_q6k(ns_gpu* g, const uint8_t* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split, float es, int sl) {
    if (!q6_dp4a_on() || T > 8 || n_in % 256 != 0) return -1;
    void* scratch = decode_scratch(g, 0);
    if (!scratch || ns_nh_q8_1_bytes(n_in, T) > (1u << 20)) return -1;
    if (int r = ns_nh_quantize(g, x, T, n_in, scratch)) return r;
    const Q81* xq = (const Q81*) scratch;
    const unsigned nb = (unsigned) ((n_out + 7) / 8);
    const int ni = (int) n_in, no = (int) n_out, t = (int) T;
    if (T == 1) mv_q6k_k<1><<<nb, 256, 0, Q(g)>>>(w, xq, y, ni, no, t, split, es, sl);
    else if (T <= 4) mv_q6k_k<4><<<nb, 256, 0, Q(g)>>>(w, xq, y, ni, no, t, split, es, sl);
    else mv_q6k_k<8><<<nb, 256, 0, Q(g)>>>(w, xq, y, ni, no, t, split, es, sl);
    NS_LAUNCH_CHECK();
    return 0;
}

template <int TY>
int mv_launch(ns_gpu* g, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split = -1, float es = 1.0f, int sl = 0) {
    const uint8_t* wb = (const uint8_t*) w;
    const int t = (int) T;
    // few rows, long ones: a block a row; else a warp a row
    if (n_out < 2048 && n_in >= 2048) {
        static const int ro = getenv("NS_QW4_MV_RO") ? atoi(getenv("NS_QW4_MV_RO")) : 0;
        if (T == 1) mv_split_k<TY, 1><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T <= 4 && ro == 1) mv_split_k<TY, 4><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T <= 4 && ro == 4) mv_split_ro_k<TY, 4, 4><<<(unsigned) ((n_out + 3) / 4), 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T <= 4) mv_split_ro_k<TY, 4, 2><<<(unsigned) ((n_out + 1) / 2), 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        // 5-8 rows: four output rows a block halve the activations' L2 reads (HC gate at 5 rows: 0.15-0.25 ms a pass)
        else if (T <= 8 && ro == 1) mv_split_k<TY, 8><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T <= 8 && ro == 2) mv_split_ro_k<TY, 8, 2><<<(unsigned) ((n_out + 1) / 2), 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T == 5 && ex5()) mv_split_ro_k<TY, 5, 4><<<(unsigned) ((n_out + 3) / 4), 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T <= 8) mv_split_ro_k<TY, 8, 4><<<(unsigned) ((n_out + 3) / 4), 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else mv_split_k<TY, 16><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
    } else {
        if constexpr (TY == 14) {
            const int r = mv_q6k(g, wb, x, y, n_in, n_out, T, split, es, sl);
            if (r >= 0) return r;
        }
        const unsigned nb = blocks(n_out, 8);
        if (T == 1) mv_warp_k<TY, 1><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T <= 4) mv_warp_k<TY, 4><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T == 5 && ex5()) mv_warp_k<TY, 5><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else if (T <= 8) mv_warp_k<TY, 8><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
        else mv_warp_k<TY, 16><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es, sl);
    }
    NS_LAUNCH_CHECK();
    return 0;
}

// the hyper-connection read's second half for one row: mixed[c] = mean over s of sigmoid(U[s C + c] . low) x
// nrm[s C + c], U the up matrix [G C][rank]; a block a column c, a warp a stream
// (T rows, at most R: each weight row read once for all of them; row t's low at low + t ls, nrm at nrm + t ns, out at
// out + t os)
template <int TY, int R>
__global__ void hc_upmix_k(const uint8_t* w, const float* low, const float* nrm, float* out, int64_t C, int64_t rank, int G, int T, int64_t ls,
                           int64_t ns, int64_t os) {
    __shared__ float part[R][8];
    const int64_t c = blockIdx.x;
    const int s = threadIdx.x / WS, lane = threadIdx.x % WS;
    constexpr int S = 8;
    if (s < G) {
        const int64_t r = (int64_t) s * C + c;
        const uint8_t* row = w + r * mv_row_bytes<TY>(rank);
        float acc[R];
#pragma unroll
        for (int t = 0; t < R; ++t) acc[t] = 0.0f;
        float wv[S];
        for (int64_t i = (int64_t) lane * S; i < rank; i += (int64_t) WS * S) {
            mv_load<TY>(row, i, wv);
#pragma unroll
            for (int t = 0; t < R; ++t) {
                if (t >= T) break;
                const float4* xp = (const float4*) (low + t * ls + i);
                const float4 a = xp[0], b = xp[1];
                acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t >= T) break;
            const float v = warp_sum(acc[t]);
            if (lane == 0) part[t][s] = sigm(v) * nrm[t * ns + r];
        }
    }
    __syncthreads();
    if (threadIdx.x < (unsigned) T) {
        float m = 0.0f;
        for (int i = 0; i < G; ++i) m += part[threadIdx.x][i];
        out[threadIdx.x * os + c] = m / (float) G;
    }
}

// the DeltaNet's q, k, v for one pass: rows cv [T][2 kd + vd] (q heads, k heads, v heads), q and k L2-normalized per head
// and expanded to the value heads (head h reads key head h % Hk), v copied: qx, kx, vx [T][Hv][d]; a block a (row, value
// head), a thread a feature
__global__ void gdn_prep_k(const float* cv, int64_t cs, float* qx, float* kx, float* vx, int64_t Hk, int64_t Hv, int64_t d, float eps) {
    __shared__ float sh[32];
    const int64_t t = blockIdx.x / Hv, h = blockIdx.x % Hv;
    const float* row = cv + t * cs;
    const int64_t kd = Hk * d, hk = h % Hk;
    float sq = 0.0f, sk = 0.0f;
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float a = row[hk * d + i], b = row[kd + hk * d + i];
        sq += a * a;
        sk += b * b;
    }
    const float iq = rsqrtf(block_sum(sq, sh) + eps), ik = rsqrtf(block_sum(sk, sh) + eps);
    const int64_t o = (t * Hv + h) * d;
    for (int64_t i = threadIdx.x; i < d; i += blockDim.x) {
        qx[o + i] = row[hk * d + i] * iq;
        kx[o + i] = row[kd + hk * d + i] * ik;
        vx[o + i] = row[2 * kd + h * d + i];
    }
}


// a decode product's epilogue over y [T][n_out] after the AI+ product (mv_ep's, as its own pass)
// ---- the hyper-connection read's two products, llamAmpere's layout (hc-q4p.cu): ~10x the parallelism of a block a row
// The gate / injection product (Q8_0, n_in a multiple of 512) split over K: a block 32 output rows x a 512-column chunk,
// the rows' activations for the chunk in shared memory, a warp 4 rows, a lane 2 x 8 columns (8 consecutive lanes 256
// contiguous bytes of shared memory); the chunks' partial sums [T][nch][n_out], then hc_gate_fin_k their sum and epilogue
constexpr int HCG_ROWS = 32, HCG_K = 512, HCG_PART = 8 * 64 * 1024;
__device__ float g_hc_part[HCG_PART];
template <int R>
__global__ void __launch_bounds__(256) hc_gate_part_k(const uint8_t* __restrict__ w, const float* __restrict__ x, int64_t n_in, int64_t n_out, int T) {
    __shared__ __align__(16) float xs[R][HCG_K];
    const int64_t ch = blockIdx.y, k0 = ch * HCG_K, nch = gridDim.y;
    for (int i = threadIdx.x; i < T * (HCG_K / 4); i += 256) {
        const int t = i / (HCG_K / 4), c4 = (i % (HCG_K / 4)) * 4;
        *(float4*) &xs[t][c4] = *(const float4*) (x + (int64_t) t * n_in + k0 + c4);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t rb = n_in / 32 * 34;
#pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
        const int64_t r = (int64_t) blockIdx.x * HCG_ROWS + warp * 4 + rr;
        if (r >= n_out) break;
        const uint8_t* row = w + r * rb;
        float acc[R];
#pragma unroll
        for (int t = 0; t < R; ++t) acc[t] = 0.0f;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int c = hh * 256 + lane * 8;
            float wv[8];
            mv_load<8>(row, k0 + c, wv);
#pragma unroll
            for (int t = 0; t < R; ++t) {
                if (t >= T) break;
                const float4 a = *(const float4*) &xs[t][c], b = *(const float4*) &xs[t][c + 4];
                acc[t] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t >= T) break;
            const float v = warp_sum(acc[t]);
            if (lane == 0) g_hc_part[((int64_t) t * nch + ch) * n_out + r] = v;
        }
    }
}
__global__ void hc_gate_fin_k(float* y, int64_t n_out, int nch, int T, int64_t split, float s) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= T * n_out) return;
    const int64_t t = i / n_out, r = i % n_out;
    float v = 0.0f;
    for (int c = 0; c < nch; ++c) v += g_hc_part[(t * nch + c) * n_out + r];
    y[i] = mv_ep(v, r, split, s);
}

// The up-mix (Q8_0 [G C][256], G = 4): a warp a column c, 8 lanes a stream; lane l8 takes weights 4 l8 .. 4 l8 + 3 of
// each of the row's 8 blocks (8 lanes 32 contiguous bytes), the rows' low [T][256] in shared memory; the 8 lanes'
// sums, sigmoid x the normed stream, the 4 streams' mean
template <int R>
__global__ void __launch_bounds__(256) hc_upmix8_k(const uint8_t* __restrict__ w, const float* __restrict__ low, int64_t ls, const float* __restrict__ nrm,
                                                   int64_t ns, float* __restrict__ out, int64_t os, int64_t C, int T, const float* __restrict__ nw = nullptr,
                                                   const float* __restrict__ sc = nullptr) {
    __shared__ __align__(16) float lw[R][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, st = lane >> 3, l8 = lane & 7;
    const int64_t c = (int64_t) blockIdx.x * 8 + warp;
    const int64_t r = (int64_t) st * C + (c < C ? c : C - 1);
    const uint8_t* row = w + r * (256 / 32 * 34);
    // the weights first (in flight while the activations are staged)
    uint16_t qd[8], q0[8], q1[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const uint16_t* p = (const uint16_t*) (row + m * 34);
        qd[m] = __ldg(p);
        q0[m] = __ldg(p + 1 + 2 * l8);
        q1[m] = __ldg(p + 2 + 2 * l8);
    }
    for (int i = threadIdx.x; i < T * 64; i += 256) {
        const int t = i / 64, c4 = (i % 64) * 4;
        *(float4*) &lw[t][c4] = *(const float4*) (low + t * ls + c4);
    }
    __syncthreads();
    if (c >= C) return;
    float acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float d = __half2float(__ushort_as_half(qd[m]));
        const uint16_t v0 = q0[m], v1 = q1[m];
        const float w0 = d * (float) (int8_t) (v0 & 0xFF), w1 = d * (float) (int8_t) (v0 >> 8);
        const float w2 = d * (float) (int8_t) (v1 & 0xFF), w3 = d * (float) (int8_t) (v1 >> 8);
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t >= T) break;
            const float4 a = *(const float4*) &lw[t][m * 32 + 4 * l8];
            acc[t] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w;
        }
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
        if (t >= T) break;
        float v = acc[t];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        // (fused: nrm is the raw streams, normed here by the norm weight and the gate's scales)
        float g = sigm(v) * (nw ? nrm[t * ns + r] * sc[t * 4 + st] * nw[r] : nrm[t * ns + r]);
        g += __shfl_xor_sync(0xffffffffu, g, 8);
        g += __shfl_xor_sync(0xffffffffu, g, 16);
        if (lane == 0) out[t * os + c] = g * 0.25f;
    }
}
static thread_local bool hc_force_old = false;
// NS_QW4_HC_SPLIT: a bit mask of the new kernels used (1 the gate, 2 the up-mix), by rows: HC_SPLIT_MIN_T the fewest rows
static int hc_new_mask() {
    static const int m = [] { const char* e = getenv("NS_QW4_HC_SPLIT"); return e ? atoi(e) : 2; }();
    return hc_force_old ? 0 : m;
}
static int hc_new_min_t() {
    static const int m = [] { const char* e = getenv("NS_QW4_HC_SPLIT_MIN_T"); return e ? atoi(e) : 2; }();
    return m;
}
// NS_QW4_HC_CHECK=1: each new-kernel result against the old kernel's (max abs and relative RMS difference, stderr)
static bool hc_check_on() {
    static const bool on = [] { const char* e = getenv("NS_QW4_HC_CHECK"); return e && atoi(e) == 1; }();
    return on;
}
static void hc_compare(const char* what, const float* a, const float* b, int64_t rows, int64_t n, int64_t stride) {
    cudaDeviceSynchronize();
    static int shown = 0;
    if (shown >= 24) return;
    ++shown;
    double se = 0, sr = 0, mx = 0;
    float* ha = (float*) malloc(n * sizeof(float));
    float* hb = (float*) malloc(n * sizeof(float));
    for (int64_t t = 0; t < rows; ++t) {
        cudaMemcpy(ha, a + t * stride, n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(hb, b + t * stride, n * sizeof(float), cudaMemcpyDeviceToHost);
        for (int64_t i = 0; i < n; ++i) {
            const double d = (double) ha[i] - hb[i];
            se += d * d; sr += (double) hb[i] * hb[i]; if (fabs(d) > mx) mx = fabs(d);
        }
    }
    free(ha); free(hb);
    fprintf(stderr, "[hc check] %s rows %lld x %lld: max abs %.3g, rel rms %.3g\n", what, (long long) rows, (long long) n, mx, sqrt(se / (sr + 1e-30)));
}

// ---- the hyper-connection read fused (llamAmpere's hc-q4p.cu down + inject with its norm and atomic-arrival finish):
// the streams' RMS norm folded into the gate product. A block 32 output rows x a 512-column chunk of the [G C] input:
// x times the norm weight staged in shared memory with the chunk's sum of squares, the rows' partial sums
// part [T][nch][n_out] and ss [T][nch] in scratch; the last block to arrive (cnt, reset by it) scales each stream's
// partials by 1 / rms and writes low [T][n_out] with the gate's epilogue, and the streams' scales sc [T][G] for the up-mix
template <int R>
__global__ void __launch_bounds__(256) hc_gfused_k(const uint8_t* __restrict__ w, const float* __restrict__ x, const float* __restrict__ nw, float* scratch,
                                                   unsigned* cnt, float* low, int64_t n_in, int64_t n_out, int T, int G, int64_t C, int64_t split, float s,
                                                   float eps) {
    __shared__ __align__(16) float xs[R][HCG_K];
    __shared__ float red[8][R];
    __shared__ float scs[R * 8];
    __shared__ bool last;
    const int nch = gridDim.y, ch = blockIdx.y;
    const int64_t k0 = (int64_t) ch * HCG_K;
    float* part = scratch;
    float* ssp = part + (int64_t) T * nch * n_out;
    float* sc = ssp + (int64_t) T * nch;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // the weights first (their loads in flight while the activations are staged)
    const int64_t rb = n_in / 32 * 34;
    const int64_t r0 = (int64_t) blockIdx.x * HCG_ROWS + warp * 4;
    float wv[4][2][8];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int64_t r = r0 + rr < n_out ? r0 + rr : n_out - 1;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) mv_load<8>(w + r * rb, k0 + hh * 256 + lane * 8, wv[rr][hh]);
    }
    // stage: thread i a float4 of row t = i / 128 (each warp's 32 float4s one row)
    float ssl[R];
#pragma unroll
    for (int t = 0; t < R; ++t) ssl[t] = 0.0f;
    for (int i = threadIdx.x; i < T * (HCG_K / 4); i += 256) {
        const int t = i / (HCG_K / 4), c4 = (i % (HCG_K / 4)) * 4;
        const float4 v = *(const float4*) (x + (int64_t) t * n_in + k0 + c4);
        const float4 nv = *(const float4*) (nw + k0 + c4);
        *(float4*) &xs[t][c4] = make_float4(v.x * nv.x, v.y * nv.y, v.z * nv.z, v.w * nv.w);
        const float q = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
        for (int tt = 0; tt < R; ++tt)
            if (tt == t) ssl[tt] += q;
    }
    if (blockIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t >= T) break;
            const float v = warp_sum(ssl[t]);
            if (lane == 0) red[warp][t] = v;
        }
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x < (unsigned) T) {
        float v = 0.0f;
        for (int i = 0; i < 8; ++i) v += red[i][threadIdx.x];
        ssp[(int64_t) threadIdx.x * nch + ch] = v;
    }
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        float acc[R];
#pragma unroll
        for (int t = 0; t < R; ++t) acc[t] = 0.0f;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int c = hh * 256 + lane * 8;
            const float* q = wv[rr][hh];
#pragma unroll
            for (int t = 0; t < R; ++t) {
                if (t >= T) break;
                const float4 a = *(const float4*) &xs[t][c], b = *(const float4*) &xs[t][c + 4];
                acc[t] += q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y + q[6] * b.z + q[7] * b.w;
            }
        }
        const int64_t r = r0 + rr;
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t >= T) break;
            const float v = warp_sum(acc[t]);
            if (lane == 0 && r < n_out) part[((int64_t) t * nch + ch) * n_out + r] = v;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    constexpr int NCH = 16, CPG = 4;   // chunks of the input, a stream (G = 4, C = 2048: the host checks)
    for (int i = threadIdx.x; i < T * G; i += 256) {
        const int t = i / G, gg = i % G;
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < CPG; ++c) v += __ldcg(ssp + (int64_t) t * NCH + gg * CPG + c);
        const float inv = rsqrtf(v / (float) C + eps);
        scs[i] = inv;
        sc[i] = inv;
    }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < (int64_t) T * n_out; i += 256) {
        const int64_t t = i / n_out, r = i % n_out;
        float pv[NCH];
#pragma unroll
        for (int c = 0; c < NCH; ++c) pv[c] = __ldcg(part + (t * NCH + c) * n_out + r);
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < NCH; ++c) v += pv[c] * scs[t * G + c / CPG];
        low[i] = mv_ep(v, r, split, s);
    }
    if (threadIdx.x == 0) *cnt = 0;
}

__global__ void mv_ep_k(float* y, int64_t n_out, int64_t n, int64_t split, float s) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) y[i] = mv_ep(y[i], i % n_out, split, s);
}

// a Q8_0 epilogue product (the hyper-connection gate) on Q8_1 activations (nemotronh's layout: half2 (d, sum), 32
// int8): a block an output row, its 4 warps splitting K, a lane a whole 34-byte weight block at a time (8 dp4a a
// column); the epilogue and the split layout as mv_split_ro_k's
struct HcQ81 { __half2 ds; int8_t qs[32]; };
template <int NC>
__global__ void __launch_bounds__(128) hc_q8_k(const uint8_t* __restrict__ w, const HcQ81* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int T,
                                               int64_t split, float s, int sl) {
    __shared__ float part[4][NC];
    const int row = blockIdx.x, ks = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nsub = n_in / 32;
    const uint8_t* wr = w + (size_t) row * nsub * 34;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int j = lane + 32 * ks; j < nsub; j += 128) {
        const uint16_t* b = (const uint16_t*) (wr + (size_t) j * 34);
        const float d = __half2float(__ushort_as_half(__ldg(b)));
        int v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (int) ((uint32_t) __ldg(b + 1 + 2 * i) | ((uint32_t) __ldg(b + 2 + 2 * i) << 16));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= T) break;
            const HcQ81* xb = x + (size_t) c * nsub + j;
            const int* xq = (const int*) xb->qs;
            int si = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) si = __dp4a(v[i], __ldg(xq + i), si);
            acc[c] += d * __low2float(xb->ds) * (float) si;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_sum(acc[c]);
        if (lane == 0) part[ks][c] = v;
    }
    __syncthreads();
    if (threadIdx.x < (unsigned) T) {
        const int c = threadIdx.x;
        const float v = part[0][c] + part[1][c] + part[2][c] + part[3][c];
        y[ep_at(c, row, n_out, split, T, sl)] = mv_ep(v, row, split, s);
    }
}

}  // namespace


// ---- prompt rows of sparse attention on the tensor cores (ns_q35_attn_masked): each row's selected keys as a bit mask
// [T][mw] (from the selection's lists idx [T][cap] of nsel [T] keys), then each block of 16 rows' tiles of 32 keys that
// any of its rows selected, in order (live [T/16][mw], nlive [T/16])
__global__ void qsa_mask_k(const int32_t* __restrict__ idx, const int32_t* __restrict__ nsel, int64_t cap, int64_t mw, uint32_t* __restrict__ mask) {
    extern __shared__ uint32_t mrow[];
    const int64_t r = blockIdx.x;
    for (int64_t i = threadIdx.x; i < mw; i += blockDim.x) mrow[i] = 0u;
    __syncthreads();
    const int n = nsel[r];
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const int key = idx[r * cap + j];
        if (key >= 0 && key < mw * 32) atomicOr(&mrow[key >> 5], 1u << (key & 31));
    }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < mw; i += blockDim.x) mask[r * mw + i] = mrow[i];
}

// the same for rows past shared memory: the mask cleared first, the bits set in place
__global__ void qsa_mask_g_k(const int32_t* __restrict__ idx, const int32_t* __restrict__ nsel, int64_t cap, int64_t mw, uint32_t* __restrict__ mask) {
    const int64_t r = blockIdx.x;
    const int n = nsel[r];
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const int key = idx[r * cap + j];
        if (key >= 0 && key < mw * 32) atomicOr(&mask[r * mw + (key >> 5)], 1u << (key & 31));
    }
}

__global__ void qsa_live_k(const uint32_t* __restrict__ mask, int64_t T, int64_t mw, int32_t* __restrict__ live, int32_t* __restrict__ nlive) {
    const int64_t rb = blockIdx.x, r0 = rb * 16;
    const int lane = threadIdx.x;
    const int rows = (int) min((int64_t) 16, T - r0);
    int cnt = 0;
    for (int64_t w0 = 0; w0 < mw; w0 += 32) {
        const int64_t w = w0 + lane;
        uint32_t o = 0;
        if (w < mw)
            for (int r = 0; r < rows; ++r) o |= mask[(r0 + r) * mw + w];
        const uint32_t b = __ballot_sync(0xffffffffu, o != 0u);
        if (o) live[rb * mw + cnt + __popc(b & ((1u << lane) - 1u))] = (int32_t) w;
        cnt += __popc(b);
    }
    if (lane == 0) nlive[rb] = cnt;
}

extern "C" {
// the AI+ products (nemotronh/nh_ait.cu, the same library): rotate + Q8_1 the inputs, then the product
int ns_nh_ait_type(int type);
int ns_nh_quantize_for(ns_gpu* g, int type, const float* x, int64_t T, int64_t C, void* out);
int ns_nh_ait_mmvq(ns_gpu* g, int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t ncols);
size_t ns_nh_ait_prep_bytes(int64_t C, int64_t T);
int ns_nh_ait_prep(ns_gpu* g, const float* x, int64_t T, int64_t C, void* out);
int ns_nh_ait_prep_frag(ns_gpu* g, const float* x, int64_t T, int64_t C, void* out);
int ns_nh_ait_mma(ns_gpu* g, int type, const void* w, const void* xp, float* y, int64_t n_in, int64_t n_out, int64_t T);
size_t ns_nh_q8_1_bytes(int64_t C, int64_t T);
int ns_nh_quantize(ns_gpu* g, const float* x, int64_t T, int64_t C, void* out);
}

namespace {
bool mv_native(int type, int64_t n_in) {
    return (type == 0 || type == 30) ? n_in % 8 == 0 : (type == 8 || type == 2) ? n_in % 32 == 0 : type == 14 ? n_in % 256 == 0 : false;
}
// llamAmpere's AI+ types at decode (its ATX files): a device's Q8_1 scratch for the rotated inputs, made on first use
// (a row count's first pass is never a graph capture)
// a device's decode scratch (k 0: the AI+ products' Q8_1 rows, 1 MiB; 1: the split attention's partials, 8 MiB): made
// by ns_qw4_decode_scratch at load, else on a first use outside a graph capture; nullptr inside one before that
constexpr size_t SCR_BYTES[2] = {1u << 20, 8u << 20};
void* decode_scratch(ns_gpu* g, int k) {
    static void* scr[64][2] = {};
    if (g->dev < 0 || g->dev >= 64) return nullptr;
    if (!scr[g->dev][k]) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(g->q, &cs);
        if (cs != cudaStreamCaptureStatusNone || cudaMalloc(&scr[g->dev][k], SCR_BYTES[k]) != cudaSuccess) return nullptr;
    }
    return scr[g->dev][k];
}
// NS_QW4_HC_Q8=N (N rows and more): a Q8_0 epilogue product (the hyper-connection gate) on Q8_1 activations
// (hc_q8_k). Off by default: 0.15-0.3 ms a pass faster at 3-5 rows, but the activations' int8 rounding (0.3-0.5% relative
// on the gate) cost chat drafts (812 -> 769 of ~1030 accepted). Int16 activations (dp2a, 2e-5) and float ones in this
// layout were no faster than mv_split_ro_k. A return of -1: not taken
static int hc_q8_min() { static const int m = [] { const char* e = getenv("NS_QW4_HC_Q8"); return e ? atoi(e) : 0; }(); return m; }
int mv_ep_q8(ns_gpu* g, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split, float s, int sl) {
    if (hc_q8_min() <= 0 || T < hc_q8_min() || n_in % 32 != 0 || T > 8 || hc_force_old) return -1;
    uint8_t* scratch = (uint8_t*) decode_scratch(g, 0);
    const size_t qb = (ns_nh_q8_1_bytes(n_in, T) + 255) / 256 * 256;
    if (!scratch || qb > SCR_BYTES[0]) return -1;
    if (int r = ns_nh_quantize(g, x, T, n_in, scratch)) return r;
    {
        const HcQ81* xq = (const HcQ81*) scratch;
        const int ni = (int) n_in, no = (int) n_out, t = (int) T;
        switch (T) {
            case 1: hc_q8_k<1><<<no, 128, 0, Q(g)>>>((const uint8_t*) w, xq, y, ni, no, t, split, s, sl); break;
            case 2: hc_q8_k<2><<<no, 128, 0, Q(g)>>>((const uint8_t*) w, xq, y, ni, no, t, split, s, sl); break;
            case 3: hc_q8_k<3><<<no, 128, 0, Q(g)>>>((const uint8_t*) w, xq, y, ni, no, t, split, s, sl); break;
            case 4: hc_q8_k<4><<<no, 128, 0, Q(g)>>>((const uint8_t*) w, xq, y, ni, no, t, split, s, sl); break;
            case 5: hc_q8_k<5><<<no, 128, 0, Q(g)>>>((const uint8_t*) w, xq, y, ni, no, t, split, s, sl); break;
            default: hc_q8_k<8><<<no, 128, 0, Q(g)>>>((const uint8_t*) w, xq, y, ni, no, t, split, s, sl); break;
        }
    }
    NS_LAUNCH_CHECK();
    if (hc_check_on()) {
        float* ref; cudaMalloc(&ref, T * n_out * sizeof(float));
        hc_force_old = true; mv_launch<8>(g, w, x, ref, n_in, n_out, T, split, s, sl); hc_force_old = false;
        hc_compare("gate q8", y, ref, 1, T * n_out, 0); cudaFree(ref);
    }
    return 0;
}
int mv_ait(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T) {
    void* scratch = decode_scratch(g, 0);
    // AIT5_U, 1..8 rows: the tensor cores (llamAmpere's verify kernel; NS_QW4_AIT_MMA=0: the dp4a products), the rows
    // as int8 with a scale a 256
    static const bool mma_off = [] { const char* e = getenv("NS_QW4_AIT_MMA"); return e && atoi(e) == 0; }();
    if (!mma_off && scratch && T <= 8 && ns_nh_ait_prep_bytes(n_in, T) <= SCR_BYTES[0]) {
        if (int r = ns_nh_ait_prep_frag(g, x, T, n_in, scratch)) return r;
        const int r = ns_nh_ait_mma(g, type, w, scratch, y, n_in, n_out, T);
        if (r != 1) return r;
    }
    if (ns_nh_q8_1_bytes(n_in, T) > SCR_BYTES[0] || !scratch) return ns_fail("ns_qw4_mv: no scratch for an AI+ input (too big, or first used in a capture)");
    if (int r = ns_nh_quantize_for(g, type, x, T, n_in, scratch)) return r;
    return ns_nh_ait_mmvq(g, type, w, scratch, y, n_in, n_out, T);
}
}  // namespace

extern "C" {

// the decode scratch made now (at load: never first inside a graph capture)
int ns_qw4_decode_scratch(ns_gpu* g) {
    SETDEV(g);
    for (int k = 0; k < 2; ++k)
        if (!decode_scratch(g, k)) return ns_fail("ns_qw4_decode_scratch: cudaMalloc failed");
    return 0;
}

int ns_qw4_mv_supported(int type, int64_t n_in) {
    return mv_native(type, n_in) || (ns_nh_ait_type(type) && n_in % 256 == 0);
}

int ns_qw4_mv(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T) {
    if (T <= 0 || n_out <= 0) return 0;
    if (T > 16 || !ns_qw4_mv_supported(type, n_in)) return ns_fail("ns_qw4_mv: F32 / BF16 / Q8_0 / Q6_K rows, at most 16 inputs");
    SETDEV(g);
    if (!mv_native(type, n_in)) return n_out % 16 == 0 ? mv_ait(g, type, w, x, y, n_in, n_out, T) : ns_fail("ns_qw4_mv: AI+ rows a multiple of 16");
    switch (type) {
        case 0: return mv_launch<0>(g, w, x, y, n_in, n_out, T);
        case 30: return mv_launch<30>(g, w, x, y, n_in, n_out, T);
        case 14: return mv_launch<14>(g, w, x, y, n_in, n_out, T);
        case 2: return mv_launch<2>(g, w, x, y, n_in, n_out, T);
        default: return mv_launch<8>(g, w, x, y, n_in, n_out, T);
    }
}

int ns_qw4_mv_ep(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split, float s) {
    if (T <= 0 || n_out <= 0) return 0;
    // the hyper-connection gate (Q8_0, split-K; NS_QW4_HC_SPLIT=0: the block-a-row kernel)
    if (type == 8 && (hc_new_mask() & 1) && T >= hc_new_min_t() && T <= 8 && n_in % HCG_K == 0 && T * (n_in / HCG_K) * n_out <= HCG_PART && (uintptr_t) x % 16 == 0) {
        SETDEV(g);
        const dim3 grid((unsigned) ((n_out + HCG_ROWS - 1) / HCG_ROWS), (unsigned) (n_in / HCG_K));
        if (T == 1) hc_gate_part_k<1><<<grid, 256, 0, Q(g)>>>((const uint8_t*) w, x, n_in, n_out, (int) T);
        else if (T <= 4) hc_gate_part_k<4><<<grid, 256, 0, Q(g)>>>((const uint8_t*) w, x, n_in, n_out, (int) T);
        else hc_gate_part_k<8><<<grid, 256, 0, Q(g)>>>((const uint8_t*) w, x, n_in, n_out, (int) T);
        hc_gate_fin_k<<<(unsigned) ((T * n_out + 255) / 256), 256, 0, Q(g)>>>(y, n_out, (int) (n_in / HCG_K), (int) T, split, s);
        NS_LAUNCH_CHECK();
        if (hc_check_on()) {
            float* ref; cudaMalloc(&ref, T * n_out * sizeof(float));
            hc_force_old = true; ns_qw4_mv_ep(g, type, w, x, ref, n_in, n_out, T, split, s); hc_force_old = false;
            hc_compare("gate", y, ref, 1, T * n_out, 0); cudaFree(ref);
        }
        return 0;
    }
    if (T > 16 || !ns_qw4_mv_supported(type, n_in)) return ns_fail("ns_qw4_mv_ep: F32 / BF16 / Q8_0 / Q6_K rows, at most 16 inputs");
    SETDEV(g);
    if (!mv_native(type, n_in)) {
        if (n_out % 16 != 0) return ns_fail("ns_qw4_mv_ep: AI+ rows a multiple of 16");
        if (int r = mv_ait(g, type, w, x, y, n_in, n_out, T)) return r;
        mv_ep_k<<<(unsigned) ((T * n_out + 255) / 256), 256, 0, Q(g)>>>(y, n_out, T * n_out, split, s);
        NS_LAUNCH_CHECK();
        return 0;
    }
    switch (type) {
        case 0: return mv_launch<0>(g, w, x, y, n_in, n_out, T, split, s);
        case 30: return mv_launch<30>(g, w, x, y, n_in, n_out, T, split, s);
        case 14: return mv_launch<14>(g, w, x, y, n_in, n_out, T, split, s);
        case 2: return mv_launch<2>(g, w, x, y, n_in, n_out, T, split, s);
        default:
            if (split >= 0) { const int r = mv_ep_q8(g, w, x, y, n_in, n_out, T, split, s, 0); if (r >= 0) return r; }
            return mv_launch<8>(g, w, x, y, n_in, n_out, T, split, s);
    }
}

// ns_qw4_mv_ep in the split layout (see ep_at): rows below split [T][split], then [T][n_out - split]; the decode
// products' native types only
int ns_qw4_mv_ep_sl(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split, float s) {
    if (T <= 0 || n_out <= 0) return 0;
    if (T > 16 || split < 0 || !ns_qw4_mv_supported(type, n_in) || !mv_native(type, n_in)) return ns_fail("ns_qw4_mv_ep_sl: native decode types, at most 16 inputs");
    SETDEV(g);
    switch (type) {
        case 0: return mv_launch<0>(g, w, x, y, n_in, n_out, T, split, s, 1);
        case 30: return mv_launch<30>(g, w, x, y, n_in, n_out, T, split, s, 1);
        case 14: return mv_launch<14>(g, w, x, y, n_in, n_out, T, split, s, 1);
        case 2: return mv_launch<2>(g, w, x, y, n_in, n_out, T, split, s, 1);
        default: { const int r = mv_ep_q8(g, w, x, y, n_in, n_out, T, split, s, 1); if (r >= 0) return r; }
            return mv_launch<8>(g, w, x, y, n_in, n_out, T, split, s, 1);
    }
}

int ns_qw4_hc_upmix_rows(ns_gpu* g, int type, const void* w, const float* low, int64_t ls, const float* nrm, int64_t ns, float* out, int64_t os,
                         int64_t T, int64_t C, int64_t rank, int64_t G);
int ns_qw4_hc_upmix(ns_gpu* g, int type, const void* w, const float* low, const float* nrm, float* out, int64_t C, int64_t rank, int64_t G) {
    if (G > 8 || !mv_native(type, rank)) return ns_fail("ns_qw4_hc_upmix: at most 8 streams, rows the decode products take");
    SETDEV(g);
    return ns_qw4_hc_upmix_rows(g, type, w, low, 0, nrm, 0, out, 0, 1, C, rank, G);
}

// as ns_qw4_hc_upmix for T rows (at most 8) in one launch: row t's low [rank] at low + t ls, its normed streams at
// nrm + t ns, its mixed row at out + t os
int ns_qw4_hc_upmix_rows(ns_gpu* g, int type, const void* w, const float* low, int64_t ls, const float* nrm, int64_t ns, float* out, int64_t os,
                         int64_t T, int64_t C, int64_t rank, int64_t G) {
    if (G > 8 || T < 1 || T > 8 || !mv_native(type, rank)) return ns_fail("ns_qw4_hc_upmix_rows: at most 8 streams and 8 rows, rows the decode products take");
    SETDEV(g);
    if (type == 8 && rank == 256 && G == 4 && C % 8 == 0 && ls % 4 == 0 && (hc_new_mask() & 2) && T >= hc_new_min_t() && (uintptr_t) low % 16 == 0) {
        const unsigned nb8 = (unsigned) (C / 8);
        if (T == 1) hc_upmix8_k<1><<<nb8, 256, 0, Q(g)>>>((const uint8_t*) w, low, ls, nrm, ns, out, os, C, (int) T);
        else if (T <= 4) hc_upmix8_k<4><<<nb8, 256, 0, Q(g)>>>((const uint8_t*) w, low, ls, nrm, ns, out, os, C, (int) T);
        else if (T == 5 && ex5()) hc_upmix8_k<5><<<nb8, 256, 0, Q(g)>>>((const uint8_t*) w, low, ls, nrm, ns, out, os, C, (int) T);
        else hc_upmix8_k<8><<<nb8, 256, 0, Q(g)>>>((const uint8_t*) w, low, ls, nrm, ns, out, os, C, (int) T);
        NS_LAUNCH_CHECK();
        if (hc_check_on()) {
            float* ref; cudaMalloc(&ref, T * os * sizeof(float));
            hc_force_old = true; ns_qw4_hc_upmix_rows(g, type, w, low, ls, nrm, ns, ref, os, T, C, rank, G); hc_force_old = false;
            hc_compare("upmix", out, ref, T, C, os); cudaFree(ref);
        }
        return 0;
    }
    const unsigned nb = (unsigned) C, nt = (unsigned) (G * WS);
    const uint8_t* wb = (const uint8_t*) w;
    const int t = (int) T;
#define UPMIX(TY) (T == 1 ? (hc_upmix_k<TY, 1><<<nb, nt, 0, Q(g)>>>(wb, low, nrm, out, C, rank, (int) G, t, ls, ns, os), 0) \
                 : T <= 4 ? (hc_upmix_k<TY, 4><<<nb, nt, 0, Q(g)>>>(wb, low, nrm, out, C, rank, (int) G, t, ls, ns, os), 0) \
                          : (hc_upmix_k<TY, 8><<<nb, nt, 0, Q(g)>>>(wb, low, nrm, out, C, rank, (int) G, t, ls, ns, os), 0))
    switch (type) {
        case 0: UPMIX(0); break;
        case 30: UPMIX(30); break;
        case 14: UPMIX(14); break;
        default: UPMIX(8); break;
    }
#undef UPMIX
    NS_LAUNCH_CHECK();
    return 0;
}

// a verify pass's DeltaNet inputs in one launch: the qkv part of the qkvz rows made contiguous (rows of ch, T > 1; at
// T = 1 q2 is null and the conv reads y as it is), beta's sigmoid and the gates exp(softplus(alpha + dt) a) from the
// beta | alpha rows - 3 strided copies + the gates' 2 kernels before (ns_q35_gdn_gates)
__global__ void gdn_unpack_k(const float* y, int64_t ys, const float* bab, int64_t bs, float* q2, float* b2, float* eg, const float* dt, const float* a,
                             int64_t T, int64_t ch, int64_t hv, int64_t d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (q2 && i < T * ch) q2[i] = y[(i / ch) * ys + i % ch];
    if (i < T * hv * d) {
        const int64_t h = (i / d) % hv, t = i / (d * hv);
        const float x = bab[t * bs + hv + h] + dt[h];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        eg[i] = expf(sp * a[h]);
    }
    if (i < T * hv) b2[i] = 1.0f / (1.0f + expf(-bab[(i / hv) * bs + i % hv]));
}

int ns_qw4_gdn_unpack(ns_gpu* g, const float* y, int64_t ys, const float* bab, int64_t bs, float* q2, float* b2, float* eg, const float* dt, const float* a,
                      int64_t T, int64_t ch, int64_t hv, int64_t d) {
    if (T <= 0) return 0;
    SETDEV(g);
    const int64_t n = (q2 && T * ch > T * hv * d) ? T * ch : T * hv * d;
    gdn_unpack_k<<<blocks(n, 256), 256, 0, Q(g)>>>(y, ys, bab, bs, q2, b2, eg, dt, a, T, ch, hv, d);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_gdn_prep(ns_gpu* g, const float* cv, int64_t cs, float* qx, float* kx, float* vx, int64_t T, int64_t Hk, int64_t Hv, int64_t d, float eps) {
    if (T <= 0) return 0;
    SETDEV(g);
    gdn_prep_k<<<(unsigned) (T * Hv), 128, 0, Q(g)>>>(cv, cs, qx, kx, vx, Hk, Hv, d, eps);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_rms_groups(ns_gpu* g, const float* x, const float* w, float* y, int64_t rows, int64_t G, int64_t C, float eps) {
    if (rows <= 0) return 0;
    SETDEV(g);
    rms_groups_k<<<(unsigned) (rows * G), 256, 0, Q(g)>>>(x, w, y, G, C, eps);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_act(ns_gpu* g, float* x, int64_t n, int mode, float s) {
    if (n <= 0) return 0;
    SETDEV(g);
    act_k<<<blocks(n, 256), 256, 0, Q(g)>>>(x, n, mode, s);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_repeat(ns_gpu* g, const float* src, float* dst, int64_t T, int64_t G, int64_t C) {
    if (T <= 0) return 0;
    SETDEV(g);
    repeat_k<<<blocks(T * G * C, 256), 256, 0, Q(g)>>>(src, dst, T, G, C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_hc_mix(ns_gpu* g, const float* u, const float* nrm, float* out, int64_t T, int64_t G, int64_t C) {
    if (T <= 0) return 0;
    SETDEV(g);
    hc_mix_k<<<blocks(T * C, 256), 256, 0, Q(g)>>>(u, nrm, out, T, G, C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_hc_add(ns_gpu* g, float* x, const float* o, const float* inj, int64_t T, int64_t G, int64_t C) {
    if (T <= 0) return 0;
    SETDEV(g);
    hc_add_k<<<blocks(T * G * C, 256), 256, 0, Q(g)>>>(x, o, inj, T, G, C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_gdn_out(ns_gpu* g, const float* o, const float* z, int64_t zs, const float* w, float* y, int64_t T, int64_t H, int64_t d, float eps,
                   int mode) {
    if (T <= 0) return 0;
    SETDEV(g);
    gdn_out_k<<<(unsigned) (T * H), 128, 0, Q(g)>>>(o, z, zs, w, y, H, d, eps, mode);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_route(ns_gpu* g, const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K, int norm) {
    if (T <= 0) return 0;
    if (E > 32 * WS || K > E) return ns_fail("ns_qw4_route: at most 1024 experts, K of them");
    SETDEV(g);
    if (E <= 8 * WS) route_k<8><<<blocks(T, 4), 4 * WS, 0, Q(g)>>>(logits, ids, w, T, E, K, norm);
    else route_k<32><<<blocks(T, 4), 4 * WS, 0, Q(g)>>>(logits, ids, w, T, E, K, norm);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_moe_gate_up(ns_gpu* g, const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* tok, const int32_t* slot,
                       int64_t n_entries, const float* x, float* act, int64_t H, int64_t F, int64_t up_off, int64_t scale_off) {
    if (n_entries <= 0) return 0;
    if (H % 64 || F % 64 || (H / 64 * 36) % 16 || up_off % 16) return ns_fail("ns_qw4_moe_gate_up: widths of whole NVFP4 blocks, rows 16-byte aligned");
    SETDEV(g);
    dim3 grid(blocks(F, MOE_W), (unsigned) n_entries);
    const size_t shm = (size_t) MOE_W * 2 * (H / 64 * 36);
    static size_t set[64] = {};
    if (shm > 48 * 1024 && set[g->dev & 63] < shm) {
        NS_CU(cudaFuncSetAttribute(moe_gate_up_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
        set[g->dev & 63] = shm;
    }
    moe_gate_up_k<<<grid, MOE_W * WS, shm, Q(g)>>>(ptrs, beg, cnt, tok, slot, x, act, H, F, up_off, scale_off);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_moe_down(ns_gpu* g, const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* slot, int64_t n_entries,
                    const float* act, float* y, int64_t H, int64_t F, int64_t down_off, int64_t scale_off) {
    if (n_entries <= 0) return 0;
    if (H % 64 || F % 64 || (F / 64 * 36) % 16 || down_off % 16) return ns_fail("ns_qw4_moe_down: widths of whole NVFP4 blocks, rows 16-byte aligned");
    SETDEV(g);
    dim3 grid(blocks(H, MOE_W), (unsigned) n_entries);
    const size_t shm = (size_t) MOE_W * (F / 64 * 36);
    static size_t set[64] = {};
    if (shm > 48 * 1024 && set[g->dev & 63] < shm) {
        NS_CU(cudaFuncSetAttribute(moe_down_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
        set[g->dev & 63] = shm;
    }
    moe_down_k<<<grid, MOE_W * WS, shm, Q(g)>>>(ptrs, beg, cnt, slot, act, y, H, F, down_off, scale_off);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_moe_pairs(ns_gpu* g, const int32_t* ids, const uint64_t* table, const void** ptrs, int32_t* beg, int32_t* cnt, int32_t* tok, int32_t* slot,
                     int64_t T, int64_t K, int32_t* counts) {
    if (T <= 0) return 0;
    SETDEV(g);
    moe_pairs_k<<<blocks(T * K, 128), 128, 0, Q(g)>>>(ids, table, ptrs, beg, cnt, tok, slot, T * K, K, counts);
    NS_LAUNCH_CHECK();
    return 0;
}
// ns_qw4_moe_pairs and the up / down address tables (pu, pd: either may be null) in one launch
int ns_qw4_moe_pairs_ud(ns_gpu* g, const int32_t* ids, const uint64_t* table, const void** ptrs, int32_t* beg, int32_t* cnt, int32_t* tok, int32_t* slot,
                        int64_t T, int64_t K, int32_t* counts, uint64_t* pu, int64_t up_off, uint64_t* pd, int64_t down_off) {
    if (T <= 0) return 0;
    SETDEV(g);
    moe_pairs_k<<<blocks(T * K, 128), 128, 0, Q(g)>>>(ids, table, ptrs, beg, cnt, tok, slot, T * K, K, counts, pu, up_off, pd, down_off);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_swiglu_rows_half(ns_gpu* g, const float* y, void* out, int64_t n, int64_t F) {
    if (n <= 0) return 0;
    SETDEV(g);
    swiglu_rows_half_k<<<blocks(n * F, 256), 256, 0, Q(g)>>>(y, (__half*) out, n, F);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_scatter_rows(ns_gpu* g, const float* src, const int32_t* slot, float* dst, int64_t n, int64_t C) {
    if (n <= 0) return 0;
    SETDEV(g);
    scatter_rows_k<<<blocks(n * C, 256), 256, 0, Q(g)>>>(src, slot, dst, n, C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_ptr_offset(ns_gpu* g, const uint64_t* src, uint64_t* dst, int64_t n, int64_t off) {
    if (n <= 0) return 0;
    SETDEV(g);
    ptr_offset_k<<<blocks(n, 128), 128, 0, Q(g)>>>(src, dst, n, off);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_moe_finish(ns_gpu* g, float* x, const float* e, const float* w, const float* sh, const float* shg, const float* inj, const float* extra,
                      const int32_t* has, int64_t T, int64_t K, int64_t G, int64_t C) {
    if (T <= 0) return 0;
    SETDEV(g);
    moe_finish_k<<<blocks(T * C, 256), 256, 0, Q(g)>>>(x, e, w, sh, shg, inj, extra, has, T, K, G, C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_ring_post(ns_gpu* g, const int32_t* ids, const float* w, const float* x, void* dst, int64_t n, int64_t nx, uint32_t* posted, const uint32_t* seqp) {
    SETDEV(g);
    ring_post_k<<<1, 256, 0, Q(g)>>>(ids, w, x, (uint8_t*) dst, n, nx, posted, seqp);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_ring_wait(ns_gpu* g, const uint32_t* done, const uint32_t* abort, const uint32_t* seqp, int32_t* has) {
    SETDEV(g);
    ring_wait_k<<<1, 1, 0, Q(g)>>>(done, abort, seqp, has);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_ple_gate(ns_gpu* g, const float* kn, const float* qn, const float* v, float* gv, int64_t T, int64_t G, int64_t C) {
    if (T <= 0) return 0;
    SETDEV(g);
    ple_gate_k<<<(unsigned) (T * G), 256, 0, Q(g)>>>(kn, qn, v, gv, G, C);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_ple_conv(ns_gpu* g, float* x, const float* gv, const float* gvn, float* state, float* old, const float* w, int64_t T, int64_t D, int k,
                    int dil) {
    if (T <= 0) return 0;
    SETDEV(g);
    const int64_t L = (int64_t) (k - 1) * dil;
    ple_conv_k<<<blocks(T * D, 256), 256, 0, Q(g)>>>(x, gv, gvn, state, w, T, D, k, dil);
    NS_LAUNCH_CHECK();
    // the state moves after every row has read it: through a copy of the old one (old: L x D floats of scratch)
    NS_CU(cudaMemcpyAsync(old, state, (size_t) (L * D) * sizeof(float), cudaMemcpyDeviceToDevice, Q(g)));
    ple_state_k<<<blocks(L * D, 256), 256, 0, Q(g)>>>(gvn, old, state, T, D, L);
    NS_LAUNCH_CHECK();
    return 0;
}

// a rollback's n-gram convolution state: the last L rows of (the state before the pass, the pass's first T rows)
int ns_qw4_ple_state(ns_gpu* g, const float* gvn, const float* old, float* state, int64_t T, int64_t D, int64_t L) {
    SETDEV(g);
    ple_state_k<<<blocks(L * D, 256), 256, 0, Q(g)>>>(gvn, old, state, T, D, L);
    NS_LAUNCH_CHECK();
    return 0;
}

// x [T][G][C] += e [T][C]: one row added to every stream (the draft layer's input: the token's part)
__global__ void add_bcast_k(float* x, const float* e, int64_t T, int64_t G, int64_t C) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= T * G * C) return;
    x[i] += e[(i / (G * C)) * C + i % C];
}

// the MTP input's rows for eh_proj kept in its own type: out [T][G][2C], row (t, s) = [a[t] | b[t][s]] (a one row a
// token, b one a stream; swap: [b | a])
__global__ void eh_concat_k(const float* a, const float* b, float* out, int64_t T, int64_t G, int64_t C, int swap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * G * 2 * C) return;
    const int64_t c = i % (2 * C), ts = i / (2 * C), t = ts / G;
    const bool first = c < C;
    const int64_t cc = first ? c : c - C;
    out[i] = (first != (swap != 0)) ? a[t * C + cc] : b[ts * C + cc];
}

int ns_qw4_eh_concat(ns_gpu* g, const float* a, const float* b, float* out, int64_t T, int64_t G, int64_t C, int swap) {
    if (T <= 0) return 0;
    SETDEV(g);
    eh_concat_k<<<blocks(T * G * 2 * C, 256), 256, 0, Q(g)>>>(a, b, out, T, G, C, swap);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_add_bcast(ns_gpu* g, float* x, const float* e, int64_t T, int64_t G, int64_t C) {
    if (T <= 0) return 0;
    SETDEV(g);
    add_bcast_k<<<blocks(T * G * C, 256), 256, 0, Q(g)>>>(x, e, T, G, C);
    NS_LAUNCH_CHECK();
    return 0;
}

// the index of each row's largest value (the first of equals): a block a row
__global__ void argmax_k(const float* x, int64_t n, int* out) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float* r = x + blockIdx.x * n;
    float v = -INFINITY;
    int b = 0x7fffffff;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float y = r[i];
        if (y > v) { v = y; b = (int) i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = b;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float o = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (o > bv[threadIdx.x] || (o == bv[threadIdx.x] && oi < bi[threadIdx.x])) { bv[threadIdx.x] = o; bi[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}

// as argmax_k for one row, with the softmax probability of the winner after it (out[1], a float's bits): the draft's
// confidence, llamAmpere's PIPESTOP q_used (top-1 under argmax drafting). Two stages: AP_B blocks each a chunk's
// (max, first index, sum of exp(x - max)), then one block combining them (one block over 65,536 logits took ~40 us)
constexpr int AP_B = 64;
__device__ float g_ap_part[2 * AP_B];
__device__ int g_ap_idx[AP_B];
__global__ void argmax_p1_k(const float* r, int64_t n) {
    __shared__ float bv[256];
    __shared__ int bi[256];
    const int64_t per = (n + AP_B - 1) / AP_B, lo = blockIdx.x * per, hi = min(n, lo + per);
    float v = -INFINITY;
    int b = 0x7fffffff;
    for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const float y = r[i];
        if (y > v) { v = y; b = (int) i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = b;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float o = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (o > bv[threadIdx.x] || (o == bv[threadIdx.x] && oi < bi[threadIdx.x])) { bv[threadIdx.x] = o; bi[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    const float m = bv[0];
    const int best = bi[0];
    __syncthreads();
    float e = 0.0f;
    if (m > -INFINITY)
        for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) e += __expf(r[i] - m);
    bv[threadIdx.x] = e;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) bv[threadIdx.x] += bv[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        g_ap_part[blockIdx.x] = m;
        g_ap_part[AP_B + blockIdx.x] = bv[0];
        g_ap_idx[blockIdx.x] = best;
    }
}
__global__ void argmax_p2_k(int* out) {
    // one warp, AP_B = 64 parts: two a lane
    const int l = threadIdx.x;
    float m = g_ap_part[l];
    int b = g_ap_idx[l];
    {
        const float o = g_ap_part[l + 32];
        const int oi = g_ap_idx[l + 32];
        if (o > m || (o == m && oi < b)) { m = o; b = oi; }
    }
    for (int s = 16; s > 0; s >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, m, s);
        const int oi = __shfl_xor_sync(0xffffffffu, b, s);
        if (o > m || (o == m && oi < b)) { m = o; b = oi; }
    }
    float e = 0.0f;
    for (int i = l; i < AP_B; i += 32) {
        const float mi = g_ap_part[i];
        if (mi > -INFINITY) e += g_ap_part[AP_B + i] * __expf(mi - m);
    }
    for (int s = 16; s > 0; s >>= 1) e += __shfl_xor_sync(0xffffffffu, e, s);
    if (l == 0) {
        out[0] = b;
        out[1] = __float_as_int(1.0f / e);
    }
}

int ns_qw4_argmax_p(ns_gpu* g, const float* x, int64_t n, int* out) {
    SETDEV(g);
    argmax_p1_k<<<AP_B, 256, 0, Q(g)>>>(x, n);
    argmax_p2_k<<<1, 32, 0, Q(g)>>>(out);
    NS_LAUNCH_CHECK();
    return 0;
}

// a compact draft head's block column cb (llamAmpere's DRAFT_HEAD_Q4: the shortlisted rows as Q4_0): cols [32][n_rows],
// the head's columns 32 cb .. 32 cb + 31 (as products of the head with unit rows); row s of the compact matrix is row
// ids[s] of the head; ggml's quantize_row_q4_0 (d = the value of largest magnitude / -8, q = min(15, x / d + 8.5))
__global__ void q4_0_cols_k(const float* cols, int64_t n_rows, const int* ids, int64_t n_sel, uint8_t* out, int64_t row_bytes, int64_t cb) {
    const int64_t sidx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (sidx >= n_sel) return;
    const int64_t r = ids[sidx];
    float v[32], amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        v[c] = cols[(int64_t) c * n_rows + r];
        if (fabsf(v[c]) > amax) { amax = fabsf(v[c]); mx = v[c]; }
    }
    const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* b = out + sidx * row_bytes + cb * 18;
    const uint16_t dh = __half_as_ushort(__float2half(d));
    b[0] = (uint8_t) (dh & 0xFF);
    b[1] = (uint8_t) (dh >> 8);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int lo = min(15, (int) (v[j] * id + 8.5f)), hi = min(15, (int) (v[j + 16] * id + 8.5f));
        b[2 + j] = (uint8_t) (lo | (hi << 4));
    }
}

int ns_qw4_q4_0_cols(ns_gpu* g, const float* cols, int64_t n_rows, const int* ids, int64_t n_sel, void* out, int64_t row_bytes, int64_t cb) {
    SETDEV(g);
    q4_0_cols_k<<<blocks(n_sel, 128), 128, 0, Q(g)>>>(cols, n_rows, ids, n_sel, (uint8_t*) out, row_bytes, cb);
    NS_LAUNCH_CHECK();
    return 0;
}

} // extern "C"

// Direct shortlisted draft-head builder: gathers only ids[0..n_sel) from `head` (F32/Q4_0/Q8_0/Q6_K/BF16) in one pass
// and quantizes each 32-value block directly to Q4_0 with q4_0_cols_k's exact arithmetic (reads ~230 MB once vs 138 GB).
template <int TY>
__global__ void draft_head_q4_0_k(const uint8_t* __restrict__ head, int64_t cols, const int* __restrict__ ids, int64_t n_sel,
                                  uint8_t* __restrict__ out) {
    const int64_t cb_tot = cols / 32;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_sel * cb_tot) return;
    const int64_t sidx = idx / cb_tot, cb = idx % cb_tot;
    const int64_t r = ids[sidx];
    const uint8_t* row = head + r * mv_row_bytes<TY>(cols);
    float v[32], amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) mv_load<TY>(row, cb * 32 + 8 * q, &v[8 * q]);
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        if (fabsf(v[c]) > amax) { amax = fabsf(v[c]); mx = v[c]; }
    }
    const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* b = out + (sidx * cb_tot + cb) * 18;
    const uint16_t dh = __half_as_ushort(__float2half(d));
    b[0] = (uint8_t) (dh & 0xFF);
    b[1] = (uint8_t) (dh >> 8);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int lo = min(15, (int) (v[j] * id + 8.5f)), hi = min(15, (int) (v[j + 16] * id + 8.5f));
        b[2 + j] = (uint8_t) (lo | (hi << 4));
    }
}

extern "C" {

int ns_qw4_draft_head_q4_0(ns_gpu* g, int ty, const void* head, int64_t cols, const int* ids, int64_t n_sel, void* out) {
    if (cols % 32 != 0 || (ty == 14 && cols % 256 != 0)) return 1;
    if (ty != 0 && ty != 2 && ty != 8 && ty != 14 && ty != 30) return 1;
    if (n_sel <= 0) return 0;
    SETDEV(g);
    const int64_t total = n_sel * (cols / 32);
    const unsigned nb = blocks(total, 256);
    const uint8_t* h = (const uint8_t*) head;
    uint8_t* o = (uint8_t*) out;
    switch (ty) {
        case 0: draft_head_q4_0_k<0><<<nb, 256, 0, Q(g)>>>(h, cols, ids, n_sel, o); break;
        case 2: draft_head_q4_0_k<2><<<nb, 256, 0, Q(g)>>>(h, cols, ids, n_sel, o); break;
        case 8: draft_head_q4_0_k<8><<<nb, 256, 0, Q(g)>>>(h, cols, ids, n_sel, o); break;
        case 14: draft_head_q4_0_k<14><<<nb, 256, 0, Q(g)>>>(h, cols, ids, n_sel, o); break;
        case 30: draft_head_q4_0_k<30><<<nb, 256, 0, Q(g)>>>(h, cols, ids, n_sel, o); break;
    }
    NS_LAUNCH_CHECK();
    return 0;
}

// ---- the verify rows' draws on the GPU (Sampler::device): inkling2's sample_k's draw (the 256 largest - ties to the
// lower index - sorted, the temperature, top-p, a splitmix uniform from the seed and the row's position) with the row's
// passes spread over SMP_NB blocks a row: the blocks' maxima, their counts within 69 windows under the row's largest
// (smp_win), the (key, index) pairs inside the narrowest window holding 256 into a list,
// then a block a row: an 8-bit radix select of the 256th key over the list in shared memory, the sort and the draw. A
// window over SMP_CAP (a flat row) or none holding 256: that row's select over the whole row (slow, rare). sample_k
// itself was one block a row for every pass: ~500 us for 2 rows of 248K, this ~60 (argmax ~57)
#define SMP_NB 64
#define SMP_K 256
#define SMP_CAP 8192
#define SMP_ND 69
#define SMP_MAXT 16
#define SMP_TIES 1024
static __device__ uint32_t g_smp_bmax[SMP_MAXT * SMP_NB];
static __device__ int g_smp_bcnt[SMP_MAXT * SMP_NB * SMP_ND];
static __device__ int g_smp_n[SMP_MAXT];
static __device__ uint32_t g_smp_key[SMP_MAXT * SMP_CAP];
static __device__ int g_smp_idx[SMP_MAXT * SMP_CAP];
__device__ __forceinline__ uint32_t smp_key(float v) { const uint32_t b = __float_as_uint(v); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
__device__ __forceinline__ float smp_val(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
// the windows (how far under the row's largest): 0.5 .. 32 by halves (a row's bulk lies 10-25 under its largest, its
// counts climbing from hundreds to most of the row within a few units), 40, 48, 64, 90, then the whole row; a value's
// window from its distance d at once (2 d exact in float, so the same test as d <= smp_win)
__device__ __forceinline__ float smp_win(int j) {
    return j < 64 ? 0.5f * (float) (j + 1) : j == 64 ? 40.0f : j == 65 ? 48.0f : j == 66 ? 64.0f : j == 67 ? 90.0f : INFINITY;
}
__device__ __forceinline__ int smp_bin(float d) {
    if (d <= 32.0f) return d <= 0.5f ? 0 : (int) ceilf(2.0f * d) - 1;
    return d <= 40.0f ? 64 : d <= 48.0f ? 65 : d <= 64.0f ? 66 : d <= 90.0f ? 67 : 68;
}
__device__ __forceinline__ void smp_chunk(int64_t n, int b, int64_t& i0, int64_t& i1) {
    const int64_t ch = (n + SMP_NB - 1) / SMP_NB;
    i0 = b * ch;
    i1 = i0 + ch < n ? i0 + ch : n;
}
__global__ void smp_max_k(const float* __restrict__ x, int64_t n) {
    __shared__ uint32_t sh[8];
    const int b = blockIdx.x, r = blockIdx.y;
    int64_t i0, i1;
    smp_chunk(n, b, i0, i1);
    uint32_t m = 0;
    for (int64_t i = i0 + threadIdx.x; i < i1; i += blockDim.x) m = max(m, smp_key(x[r * n + i]));
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w) m = max(m, sh[w]);
        g_smp_bmax[r * SMP_NB + b] = m;
    }
}
// (each warp alike: its lanes read the blocks' maxima, a shuffle reduction)
__device__ __forceinline__ float smp_rowmax(int r) {
    uint32_t m = 0;
    for (int b = threadIdx.x & 31; b < SMP_NB; b += 32) m = max(m, g_smp_bmax[r * SMP_NB + b]);
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    return smp_val(m);
}
__global__ void smp_count_k(const float* __restrict__ x, int64_t n) {
    __shared__ int sh[SMP_ND];
    const int b = blockIdx.x, r = blockIdx.y;
    for (int j = threadIdx.x; j < SMP_ND; j += blockDim.x) sh[j] = 0;
    __syncthreads();
    const float mx = smp_rowmax(r);
    int64_t i0, i1;
    smp_chunk(n, b, i0, i1);
    // (a warp's lanes in one window add once: most of a row lands in a few windows)
    const int64_t span = (i1 - i0 + blockDim.x - 1) / blockDim.x * blockDim.x;
    for (int64_t o = threadIdx.x; o < span; o += blockDim.x) {
        const int64_t i = i0 + o;
        const int j = i < i1 ? smp_bin(mx - x[r * n + i]) : -1;
        const unsigned same = __match_any_sync(0xffffffffu, j);
        if (j >= 0 && (threadIdx.x & 31) == __ffs(same) - 1) atomicAdd(&sh[j], __popc(same));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < SMP_ND; j += blockDim.x) g_smp_bcnt[(r * SMP_NB + b) * SMP_ND + j] = sh[j];
    if (b == 0 && threadIdx.x == 0) g_smp_n[r] = 0;
}
// the narrowest window holding SMP_K (its index, or -1) and its count, into dsel and cnt, by the whole block (at least
// SMP_ND threads): thread j sums window j's own counts over the blocks, thread 0 the running sums (the blocks' counts
// are a window's own: values in it and not in the one before; summed up to j, those in window j)
__device__ __forceinline__ void smp_window(int r, int& dsel, int& cnt) {
    __shared__ int own[SMP_ND];
    if (threadIdx.x < SMP_ND) {
        int c = 0;
        for (int b = 0; b < SMP_NB; ++b) c += g_smp_bcnt[(r * SMP_NB + b) * SMP_ND + threadIdx.x];
        own[threadIdx.x] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int c = 0, d = -1;
        for (int j = 0; j < SMP_ND; ++j) {
            c += own[j];
            if (c >= SMP_K) {
                d = j;
                break;
            }
        }
        dsel = d;
        cnt = d < 0 ? 0 : c;
    }
    __syncthreads();
}
__global__ void smp_collect_k(const float* __restrict__ x, int64_t n) {
    __shared__ int dsel, cnt;
    const int b = blockIdx.x, r = blockIdx.y;
    smp_window(r, dsel, cnt);
    if (dsel < 0 || cnt > SMP_CAP) return;
    // (the counting's own test: the same values, an upper set of the row)
    const float mx = smp_rowmax(r), w = smp_win(dsel);
    int64_t i0, i1;
    smp_chunk(n, b, i0, i1);
    for (int64_t i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float v = x[r * n + i];
        if (mx - v <= w) {
            const int at = atomicAdd(&g_smp_n[r], 1);
            if (at < SMP_CAP) {
                g_smp_key[r * SMP_CAP + at] = smp_key(v);
                g_smp_idx[r * SMP_CAP + at] = (int) i;
            }
        }
    }
}
// a block a row (SMP_K threads); dynamic shared memory: the list's keys and indices (SMP_CAP each)
__global__ void __launch_bounds__(256) smp_tail_k(const float* __restrict__ x, int64_t n, int32_t* __restrict__ out, float temp, float top_p, uint64_t seed,
                                                   int64_t pos0) {
    extern __shared__ __align__(16) uint32_t sk[];
    int* si = (int*) (sk + SMP_CAP);
    __shared__ int hist[256];
    __shared__ float cv[SMP_K];
    __shared__ int ci[SMP_K];
    __shared__ int tie_i[SMP_TIES];
    __shared__ int dsel, cnt, digit, need, ngt, ntie;
    __shared__ uint32_t prefix, mask;
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + r * n;
    smp_window(r, dsel, cnt);
    if (tid == 0) {
        prefix = 0;
        mask = 0;
        need = SMP_K;
        ngt = 0;
        ntie = 0;
    }
    __syncthreads();
    const bool list = dsel >= 0 && cnt <= SMP_CAP && g_smp_n[r] == cnt;
    const int64_t nn = list ? (int64_t) cnt : n;
    if (list)
        for (int i = tid; i < cnt; i += blockDim.x) {
            sk[i] = g_smp_key[r * SMP_CAP + i];
            si[i] = g_smp_idx[r * SMP_CAP + i];
        }
    __syncthreads();
    auto key_at = [&](int64_t i) { return list ? sk[i] : smp_key(xr[i]); };
    auto idx_at = [&](int64_t i) { return list ? si[i] : (int) i; };
    // the SMP_K-th largest key, 8 bits at a time from the top
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t pf = prefix, mk = mask;
        for (int64_t i = tid; i < nn; i += blockDim.x) {
            const uint32_t k = key_at(i);
            if ((k & mk) == pf) atomicAdd(&hist[(k >> sh) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                if (cum + hist[d] >= need) {
                    digit = d;
                    need -= cum;
                    break;
                }
                cum += hist[d];
            }
            prefix |= (uint32_t) digit << sh;
            mask |= 255u << sh;
        }
        __syncthreads();
    }
    // the keys above it, then (of those equal to it) the lowest indices: SMP_K in all
    const uint32_t kth = prefix;
    for (int64_t i = tid; i < nn; i += blockDim.x) {
        const uint32_t k = key_at(i);
        if (k > kth) {
            const int at = atomicAdd(&ngt, 1);
            cv[at] = smp_val(k);
            ci[at] = idx_at(i);
        } else if (k == kth) {
            const int at = atomicAdd(&ntie, 1);
            if (at < SMP_TIES) tie_i[at] = idx_at(i);
        }
    }
    __syncthreads();
    const int nt = ntie < SMP_TIES ? ntie : SMP_TIES, take = SMP_K - ngt;
    const float kv = smp_val(kth);
    // (over SMP_TIES ties - a degenerate row - the slots left unfilled weigh nothing)
    for (int a = ngt + nt + tid; a < SMP_K; a += blockDim.x) {
        cv[a] = -INFINITY;
        ci[a] = 0;
    }
    for (int a = tid; a < nt; a += blockDim.x) {
        int rank = 0;
        for (int b2 = 0; b2 < nt; ++b2) rank += tie_i[b2] < tie_i[a];
        if (rank < take) {
            cv[ngt + rank] = kv;
            ci[ngt + rank] = tie_i[a];
        }
    }
    __syncthreads();
    for (int size = 2; size <= SMP_K; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < SMP_K) {
                const int partner = tid ^ stride;
                if (partner > tid) {
                    const bool up = (tid & size) == 0;
                    const float va = cv[tid], vb = cv[partner];
                    const int ia = ci[tid], ib = ci[partner];
                    const bool a_first = va > vb || (va == vb && ia < ib);
                    if (a_first != up) {
                        cv[tid] = vb;
                        cv[partner] = va;
                        ci[tid] = ib;
                        ci[partner] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
    // the draw: the probabilities' running sums by one warp (8 a lane, then a scan of the lanes' sums): the nucleus is
    // the shortest prefix reaching top_p, the draw the first of it whose running sum reaches u of the nucleus's mass
    // (sample_k's chain; its sums in another order)
    if (tid < 32) {
        const float m0 = cv[0];
        float e[8], c[8];
        float run = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            e[q] = expf((cv[tid * 8 + q] - m0) / temp);
            run += e[q];
            c[q] = run;
        }
        float pre = run;
        for (int o = 1; o < 32; o <<= 1) {
            const float v = __shfl_up_sync(0xffffffffu, pre, o);
            if (tid >= o) pre += v;
        }
        const float before = pre - run, sum = __shfl_sync(0xffffffffu, pre, 31);
#pragma unroll
        for (int q = 0; q < 8; ++q) c[q] += before;
        // the nucleus: the first k with c[k] >= top_p sum (all of them if none)
        int first = 8;
#pragma unroll
        for (int q = 7; q >= 0; --q)
            if (c[q] >= top_p * sum) first = q;
        const unsigned hit = __ballot_sync(0xffffffffu, first < 8);
        const int kl = hit ? __ffs(hit) - 1 : 31;
        const int keep = hit ? kl * 8 + __shfl_sync(0xffffffffu, first, kl) + 1 : SMP_K;
        const float total = __shfl_sync(0xffffffffu, c[(keep - 1) & 7], (keep - 1) >> 3);
        uint64_t z = (uint64_t) seed + (uint64_t) (pos0 + r) * 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        const float u = (float) (z >> 40) / (float) (1u << 24);
        int dq = 8;
#pragma unroll
        for (int q = 7; q >= 0; --q)
            if (tid * 8 + q < keep && c[q] >= u * total) dq = q;
        const unsigned dh = __ballot_sync(0xffffffffu, dq < 8);
        const int dl = dh ? __ffs(dh) - 1 : -1;
        const int dqs = __shfl_sync(0xffffffffu, dq, dl < 0 ? 0 : dl);
        if (tid == 0) out[r] = ci[dl < 0 ? keep - 1 : dl * 8 + dqs];
    }
}

// ---- the DeltaNet prompt scan, row by row (ns_q35_kda_scan's recurrence) with one decay a head (eg's first copy) and the
// next row's operands loaded while this row's state is updated: the row loop no longer waits on memory every row. A
// warp: NC value columns of one head, its lanes 4 keys each
}  // extern "C" (a template)
// four columns' sums over a warp at once: halves traded at 16 and 8, then the rest - each lane ends with column
// (lane >> 4 & 1) * 2 + (lane >> 3 & 1)'s total (6 shuffles, not 20)
__device__ __forceinline__ float gd_sum4(const float a[4], int lane) {
    const bool u16 = lane & 16, u8 = lane & 8;
    float k0 = u16 ? a[2] : a[0], k1 = u16 ? a[3] : a[1];
    k0 += __shfl_xor_sync(0xffffffffu, u16 ? a[0] : a[2], 16);
    k1 += __shfl_xor_sync(0xffffffffu, u16 ? a[1] : a[3], 16);
    float x = u8 ? k1 : k0;
    x += __shfl_xor_sync(0xffffffffu, u8 ? k0 : k1, 8);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x;
}
template <int NC>
__global__ void __launch_bounds__(256) gdn_scan_k(const float* __restrict__ qv, const float* __restrict__ kv, const float* __restrict__ vv,
                                                  const float* __restrict__ eg, const float* __restrict__ beta, float* __restrict__ S,
                                                  float* __restrict__ o, int64_t T, int64_t H) {
    const int64_t c0 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) / 32 * NC;
    if (c0 >= H * 128) return;
    const int64_t hd = c0 / 128;
    const int j0 = (int) (c0 % 128), lane = threadIdx.x & 31, i0 = lane * 4;
    float* Sh = S + hd * 128 * 128;
    float col[NC][4];
#pragma unroll
    for (int n = 0; n < NC; ++n) {
        const float4 c = *reinterpret_cast<const float4*>(Sh + (j0 + n) * 128 + i0);
        col[n][0] = c.x, col[n][1] = c.y, col[n][2] = c.z, col[n][3] = c.w;
    }
    const float scale = rsqrtf(128.0f);
    // row t's operands, then row t + 1's fetched as row t is worked
    auto fetch = [&](int64_t t, float4& kq, float4& qq, float& gd, float& bt, float (&vx)[NC]) {
        const int64_t base = (t * H + hd) * 128;
        kq = *reinterpret_cast<const float4*>(kv + base + i0);
        qq = *reinterpret_cast<const float4*>(qv + base + i0);
        gd = eg[base];
        bt = beta[t * H + hd];
#pragma unroll
        for (int n = 0; n < NC; ++n) vx[n] = vv[base + j0 + n];
    };
    float4 kq, qq, kq2, qq2;
    float gd = 0.f, bt = 0.f, gd2 = 0.f, bt2 = 0.f, vx[NC], vx2[NC];
    if (T > 0) fetch(0, kq, qq, gd, bt, vx);
    for (int64_t t = 0; t < T; ++t) {
        if (t + 1 < T) fetch(t + 1, kq2, qq2, gd2, bt2, vx2);
        const float kk[4] = {kq.x, kq.y, kq.z, kq.w}, qx[4] = {qq.x, qq.y, qq.z, qq.w};
        float dot[NC], outv[NC];
#pragma unroll
        for (int n = 0; n < NC; ++n) {
            dot[n] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                col[n][i] *= gd;
                dot[n] += col[n][i] * kk[i];
            }
        }
        if constexpr (NC == 4) {
            const float x = gd_sum4(dot, lane);
#pragma unroll
            for (int n = 0; n < 4; ++n) dot[n] = __shfl_sync(0xffffffffu, x, ((n >> 1) << 4) | ((n & 1) << 3));
        } else {
#pragma unroll
            for (int n = 0; n < NC; ++n) dot[n] = warp_sum(dot[n]);
        }
#pragma unroll
        for (int n = 0; n < NC; ++n) {
            const float delta = (vx[n] - dot[n]) * bt;
            outv[n] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                col[n][i] += kk[i] * delta;
                outv[n] += col[n][i] * qx[i];
            }
        }
        if constexpr (NC == 4) {
            const float x = gd_sum4(outv, lane);
            if ((lane & 7) == 0) o[(t * H + hd) * 128 + j0 + ((lane >> 4 & 1) << 1 | (lane >> 3 & 1))] = x * scale;
        } else {
#pragma unroll
            for (int n = 0; n < NC; ++n) outv[n] = warp_sum(outv[n]);
            if (lane < NC) {
                float mine = outv[0];
#pragma unroll
                for (int n = 1; n < NC; ++n) mine = lane == n ? outv[n] : mine;
                o[(t * H + hd) * 128 + j0 + lane] = mine * scale;
            }
        }
        kq = kq2, qq = qq2, gd = gd2, bt = bt2;
#pragma unroll
        for (int n = 0; n < NC; ++n) vx[n] = vx2[n];
    }
#pragma unroll
    for (int n = 0; n < NC; ++n) *reinterpret_cast<float4*>(Sh + (j0 + n) * 128 + i0) = make_float4(col[n][0], col[n][1], col[n][2], col[n][3]);
}

extern "C" {
int ns_qw4_gdn_scan(ns_gpu* g, const float* q, const float* k, const float* v, const float* eg, const float* beta, float* S, float* o,
                     int64_t T, int64_t H, int64_t d) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (T <= 0) return 0;
    if (d != 128) return ns_fail("ns_qw4_gdn_scan: head size 128 only");
    // columns a warp (NS_QW4_GDN_COLS: 1, 2, 4 or 8)
    static const int env = [] { const char* e = std::getenv("NS_QW4_GDN_COLS"); return e ? std::atoi(e) : 0; }();
    const int nc = env ? env : 4;
    const unsigned grid = (unsigned) ((H * 128 / nc * 32 + 255) / 256);
    switch (nc) {
        case 1: gdn_scan_k<1><<<grid, 256, 0, g->q>>>(q, k, v, eg, beta, S, o, T, H); break;
        case 2: gdn_scan_k<2><<<grid, 256, 0, g->q>>>(q, k, v, eg, beta, S, o, T, H); break;
        case 8: gdn_scan_k<8><<<grid, 256, 0, g->q>>>(q, k, v, eg, beta, S, o, T, H); break;
        default: gdn_scan_k<4><<<grid, 256, 0, g->q>>>(q, k, v, eg, beta, S, o, T, H); break;
    }
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_qw4_sample(ns_gpu* g, const float* x, int32_t* out, int64_t T, int64_t n, float temp, float top_p, uint64_t seed, int64_t pos0) {
    if (T <= 0) return 0;
    if (n < SMP_K) return ns_fail("ns_qw4_sample: fewer than 256 values a row");
    SETDEV(g);
    static bool attr[64] = {};
    if (!attr[g->dev & 63]) {
        cudaFuncSetAttribute(smp_tail_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * SMP_CAP * 4);
        attr[g->dev & 63] = true;
    }
    for (int64_t r0 = 0; r0 < T; r0 += SMP_MAXT) {
        const int64_t m = T - r0 < SMP_MAXT ? T - r0 : SMP_MAXT;
        const float* xr = x + r0 * n;
        const dim3 grid(SMP_NB, (unsigned) m);
        smp_max_k<<<grid, 256, 0, Q(g)>>>(xr, n);
        smp_count_k<<<grid, 256, 0, Q(g)>>>(xr, n);
        smp_collect_k<<<grid, 256, 0, Q(g)>>>(xr, n);
        smp_tail_k<<<(unsigned) m, SMP_K, 2 * SMP_CAP * 4, Q(g)>>>(xr, n, out + r0, temp, top_p, seed, pos0 + r0);
    }
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_argmax(ns_gpu* g, const float* x, int64_t T, int64_t n, int* out) {
    if (T <= 0) return 0;
    SETDEV(g);
    argmax_k<<<(unsigned) T, 1024, 0, Q(g)>>>(x, n, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_compress(ns_gpu* g, const float* raw, void* ck, const float* w, int64_t g0, int64_t g1, int64_t gsz, int64_t d, float eps,
                        int64_t n_rot, float theta) {
    if (g1 <= g0) return 0;
    if (d > 512) return ns_fail("ns_qw4_idx_compress: heads of at most 512");
    SETDEV(g);
    idx_compress_k<<<(unsigned) (g1 - g0), 128, 0, Q(g)>>>(raw, (__half*) ck, w, g0, gsz, d, eps, n_rot, theta);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_compress_pos(ns_gpu* g, const float* raw, void* ck, const float* w, int64_t g0, int64_t g1, int64_t gsz, int64_t d, float eps,
                            int64_t n_rot, float theta, int64_t ring, const int32_t* ppos) {
    if (g1 <= g0) return 0;
    if (d > 512 || !ppos) return ns_fail("ns_qw4_idx_compress_pos: heads of at most 512, the positions given");
    SETDEV(g);
    idx_compress_k<<<(unsigned) (g1 - g0), 128, 0, Q(g)>>>(raw, (__half*) ck, w, g0, gsz, d, eps, n_rot, theta, nullptr, 0, ring, ppos, g1 - g0);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_scores(ns_gpu* g, const float* q, int64_t qs, const void* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t p0,
                      int64_t gsz) {
    if (T <= 0 || ng <= 0) return 0;
    SETDEV(g);
    // on the tensor cores (idx_mma_ok): prompt rows 32 a block, a few rows 8 a block
    static const bool tc_off = getenv("NS_QW4_IDX_TC") && atoi(getenv("NS_QW4_IDX_TC")) == 0;
    if (!tc_off && idx_mma_ok(d, Hi, qs) && Hi == 4 && T >= 16 && qs % 2 == 0) {
        // (a prompt's rows: Basalt's scorer; IT_STAGES stages a block)
        const int64_t gx = std::max<int64_t>(1, (std::min(ng, (p0 + T) / std::max<int64_t>(gsz, 1)) + (int64_t) IT_NB * IT_STAGES - 1) / ((int64_t) IT_NB * IT_STAGES));
        idx_scores_tc_k<<<dim3((unsigned) gx, (unsigned) ((T + IT_QT - 1) / IT_QT)), 256, 0, Q(g)>>>(q, qs, (const __half*) ck, s, T, ng, p0, gsz);
        NS_LAUNCH_CHECK();
        return 0;
    }
    if (idx_mma_ok(d, Hi, qs)) {
        if (T >= 16) return idx_scores_mma_launch<32, 64>(g, q, qs, ck, s, T, Hi, ng, p0, gsz, nullptr);
        return idx_scores_mma_launch<8, 128>(g, q, qs, ck, s, T, Hi, ng, p0, gsz, nullptr);
    }
    idx_scores_k<<<blocks(T * ng, 8), 8 * WS, 0, Q(g)>>>(q, qs, (const __half*) ck, s, T, Hi, d, ng, p0, gsz);
    NS_LAUNCH_CHECK();
    return 0;
}

// the indexer's steps at the device position *p0d (+ p0): a replayed graph's (ng: a bucket's groups, the scores' row
// stride; the groups past a row's complete ones scored -inf and never taken)
int ns_qw4_idx_compress_dp(ns_gpu* g, const float* raw, void* ck, const float* w, int64_t T, int64_t gsz, int64_t d, float eps, int64_t n_rot,
                           float theta, const int64_t* p0d) {
    if (T <= 0) return 0;
    if (d > 512) return ns_fail("ns_qw4_idx_compress_dp: heads of at most 512");
    SETDEV(g);
    idx_compress_k<<<(unsigned) ((T + gsz - 1) / gsz + 1), 128, 0, Q(g)>>>(raw, (__half*) ck, w, 0, gsz, d, eps, n_rot, theta, p0d, T);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_scores_dp(ns_gpu* g, const float* q, int64_t qs, const void* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t gsz,
                         const int64_t* p0d) {
    if (T <= 0 || ng <= 0) return 0;
    SETDEV(g);
    if (idx_mma_ok(d, Hi, qs)) {
        if (T >= 16) return idx_scores_mma_launch<32, 64>(g, q, qs, ck, s, T, Hi, ng, 0, gsz, p0d);
        return idx_scores_mma_launch<8, 128>(g, q, qs, ck, s, T, Hi, ng, 0, gsz, p0d);
    }
    idx_scores_k<<<blocks(T * ng, 8), 8 * WS, 0, Q(g)>>>(q, qs, (const __half*) ck, s, T, Hi, d, ng, 0, gsz, p0d);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_select_dp(ns_gpu* g, const float* s, int32_t* idx, int32_t* n, int64_t T, int64_t ng, int64_t k, int64_t gsz, int64_t cap_idx,
                         const int64_t* p0d) {
    if (T <= 0) return 0;
    if (cap_idx < k * gsz + gsz - 1) return ns_fail("ns_qw4_idx_select_dp: room for k groups and a tail");
    SETDEV(g);
    static const bool old_sel = getenv("NS_QW4_SELECT_OLD") && atoi(getenv("NS_QW4_SELECT_OLD")) != 0;
    // split (NS_QW4_SELECT_SPLIT=0: a block a row): chunks of at least 4 k groups, ~4 blocks an SM for the pass's rows
    static const bool no_split = getenv("NS_QW4_SELECT_SPLIT") && atoi(getenv("NS_QW4_SELECT_SPLIT")) == 0;
    int64_t nsplit = 0;
    if (!old_sel && !no_split && ng >= 16 * k) {
        static int sms_by_dev[64] = {};
        const int di = g->dev & 63;
        int sms = sms_by_dev[di];
        if (!sms) {
            int v = 0;
            cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, g->dev);
            sms = v > 0 ? v : 46;
            sms_by_dev[di] = sms;
        }
        nsplit = (int64_t) sms * 4 / T;
        const int64_t most = ng / (4 * k);
        if (nsplit > most) nsplit = most;
        if (nsplit > 256) nsplit = 256;
    }
    if (nsplit >= 2 && T * nsplit * k * 8 + T * nsplit * 4 <= SEL_BUF) {
        const int64_t L = (ng + nsplit - 1) / nsplit;
        idx_sel1_k<<<dim3((unsigned) nsplit, (unsigned) T), 256, 0, Q(g)>>>(s, ng, k, L, gsz, p0d, T);
        idx_sel2_k<<<(unsigned) T, 1024, 0, Q(g)>>>(nsplit, k, gsz, cap_idx, p0d, idx, n);
    } else if (old_sel) idx_select_old_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, 0, gsz, cap_idx, p0d);
    else idx_select_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, 0, gsz, cap_idx, p0d);
    NS_LAUNCH_CHECK();
    return 0;
}

// n floats of src into dst at row *p0d (rows of `row` floats)
__global__ void copy_at_k(float* dst, const float* src, int64_t n, int64_t row, const int64_t* p0d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[*p0d * row + i] = src[i];
}

// rows [n / row][row] into a ring of `ring` rows at position p0 (+ the device's, p0d)
__global__ void copy_ring_k(float* dst, const float* src, int64_t n, int64_t row, int64_t ring, int64_t p0, const int64_t* p0d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (p0d) p0 += *p0d;
    dst[((p0 + i / row) % ring) * row + i % row] = src[i];
}

int ns_qw4_copy_ring(ns_gpu* g, float* dst, const float* src, int64_t n, int64_t row, int64_t ring, int64_t p0, const int64_t* p0d) {
    if (n <= 0) return 0;
    SETDEV(g);
    if (n / row > ring) return ns_fail("ns_qw4_copy_ring: more rows than the ring");
    copy_ring_k<<<blocks(n, 256), 256, 0, Q(g)>>>(dst, src, n, row, ring, p0, p0d);
    NS_LAUNCH_CHECK();
    return 0;
}

// idx_compress(_dp) over a ring of raw keys (row p at p % ring); p0d null: the groups [g0, g1), else the device's
int ns_qw4_idx_compress_ring(ns_gpu* g, const float* raw, void* ck, const float* w, int64_t g0, int64_t g1, int64_t T, int64_t gsz, int64_t d, float eps,
                             int64_t n_rot, float theta, int64_t ring, const int64_t* p0d) {
    if (d > 512) return ns_fail("ns_qw4_idx_compress_ring: heads of at most 512");
    SETDEV(g);
    if (p0d) {
        if (T <= 0) return 0;
        idx_compress_k<<<(unsigned) ((T + gsz - 1) / gsz + 1), 128, 0, Q(g)>>>(raw, (__half*) ck, w, 0, gsz, d, eps, n_rot, theta, p0d, T, ring);
    } else {
        if (g1 <= g0) return 0;
        idx_compress_k<<<(unsigned) (g1 - g0), 128, 0, Q(g)>>>(raw, (__half*) ck, w, g0, gsz, d, eps, n_rot, theta, nullptr, 0, ring);
    }
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_copy_at(ns_gpu* g, float* dst, const float* src, int64_t n, int64_t row, const int64_t* p0d) {
    if (n <= 0) return 0;
    SETDEV(g);
    copy_at_k<<<blocks(n, 256), 256, 0, Q(g)>>>(dst, src, n, row, p0d);
    NS_LAUNCH_CHECK();
    return 0;
}

__global__ void set_i64_k(int64_t* p, int64_t v) {
    *p = v;
}

__global__ void copy_bytes_k(unsigned char* __restrict__ dst, const unsigned char* __restrict__ src, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x, v = n / 16;
    if (i < v) reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    else if (i - v < n % 16) dst[v * 16 + (i - v)] = src[v * 16 + (i - v)];
}

// n bytes src -> dst by the SMs, in stream order (src mapped host memory: a few hundred KiB of tables that would otherwise
// wait on the one host-to-device copy engine behind the experts' staging); both 16-byte aligned
int ns_qw4_copy_bytes(ns_gpu* g, void* dst, const void* src, int64_t n) {
    if (n <= 0) return 0;
    SETDEV(g);
    const int64_t items = n / 16 + 16;
    copy_bytes_k<<<blocks(items, 256), 256, 0, Q(g)>>>((unsigned char*) dst, (const unsigned char*) src, n);
    NS_LAUNCH_CHECK();
    return 0;
}

// *p = v in stream order (a kernel: its argument copied at the launch, nothing for the host to keep alive)
int ns_qw4_set_i64(ns_gpu* g, int64_t* p, int64_t v) {
    SETDEV(g);
    set_i64_k<<<1, 1, 0, Q(g)>>>(p, v);
    NS_LAUNCH_CHECK();
    return 0;
}

size_t ns_qw4_idx_select_scratch(int64_t, int64_t) {
    return 0;
}

}  // extern "C"

// ---- a prompt's selection in partitions (Basalt's qsa_topk_part, after NInfer's indexer_partition_select): a 256-thread
// block a (row, 4,096 groups) keeps its partition's k best in registers by a radix select of unique 64-bit keys (the
// score's order bits over the complement of the group: a tie to the lower group, as idx_select_k), then a block a row
// selects among the partitions' candidates and writes the groups in order. idx_select_k's block of 1,024 threads a row
// ran one block an SM through ~40 barriers: 0.70 s of a 115K prompt.
constexpr int XP_T = 256, XP_PART = 4096, XP_KMAX = 512, XP_PARTS = 8;
__device__ __forceinline__ uint64_t xp_key(float sc, int64_t i) {
    return ((uint64_t) fkey(sc) << 32) | (uint32_t) (0xffffffffu - (uint32_t) i);
}
__device__ __forceinline__ int64_t xp_id(uint64_t key) { return (int64_t) (0xffffffffu - (uint32_t) key); }

struct XpSmem {
    int hist[256];
    uint64_t prefix;
    int need, done, base;
    int wsum[XP_T / 32];
};

// the smallest key of the K largest of the nonzero keys (unique), 8 bits a pass from the top; all of them (1) when fewer
template <int IT>
__device__ uint64_t xp_kth(const uint64_t (&keys)[IT], int K, XpSmem& m) {
    const int tid = threadIdx.x, lane = tid & 31;
    int have = 0;
#pragma unroll
    for (int j = 0; j < IT; ++j) have += keys[j] != 0;
    // (the count of nonzero keys: a block sum)
    for (int o = 16; o; o >>= 1) have += __shfl_xor_sync(0xffffffffu, have, o);
    if (tid == 0) { m.prefix = 0; m.need = K; m.done = 0; m.base = 0; }
    __syncthreads();
    if (lane == 0) atomicAdd(&m.base, have);
    __syncthreads();
    if (m.base <= K) return 1;
    uint64_t mask = 0;
    for (int pass = 0; pass < 8; ++pass) {
        const int shift = 56 - 8 * pass;
        for (int b = tid; b < 256; b += XP_T) m.hist[b] = 0;
        __syncthreads();
        const uint64_t prefix = m.prefix;
#pragma unroll
        for (int j = 0; j < IT; ++j)
            if (keys[j] != 0 && (keys[j] & mask) == prefix) atomicAdd(&m.hist[(keys[j] >> shift) & 255], 1);
        __syncthreads();
        if (tid < 32) {
            int v[8], sum = 0;
#pragma unroll
            for (int q = 0; q < 8; ++q) { v[q] = m.hist[255 - 8 * lane - q]; sum += v[q]; }
            int incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += u;
            }
            const int need = m.need;
            const uint32_t hit = __ballot_sync(0xffffffffu, incl >= need);
            const int fl = __ffs(hit) - 1;
            if (lane == fl) {
                int cum = incl - sum, d = 0, vd = 0;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (cum + v[q] >= need) { d = 255 - 8 * lane - q; vd = v[q]; break; }
                    cum += v[q];
                }
                m.prefix = prefix | ((uint64_t) d << shift);
                m.need = need - cum;
                if (vd == need - cum) m.done = 1;   // the whole bin taken: the keys from its smallest on
            }
        }
        mask |= 255ull << shift;
        __syncthreads();
        if (m.done) break;
    }
    return m.prefix;
}

__device__ __forceinline__ void xp_row(int64_t t, int64_t p0, int64_t gsz, int64_t ng, int64_t& count, int64_t& complete, int64_t& valid) {
    count = p0 + t + 1;
    complete = count / gsz;
    valid = complete < ng ? complete : ng;
}

// a block a (row, partition) of a row past one partition: its K best (pairs of score and group) to cand [row][part][K]
__global__ void __launch_bounds__(XP_T) idx_part_k(const float* __restrict__ s, float2* __restrict__ cand, int64_t ng, int k, int64_t p0, int64_t gsz,
                                                   int parts) {
    __shared__ XpSmem m;
    const int64_t t = blockIdx.x / parts;
    const int part = blockIdx.x % parts;
    int64_t count, complete, valid;
    xp_row(t, p0, gsz, ng, count, complete, valid);
    const int64_t first = (int64_t) part * XP_PART;
    if (valid <= XP_PART || first >= valid) return;   // (finish reads such rows' scores itself)
    const int cnt = (int) min((int64_t) XP_PART, valid - first);
    const float* r = s + t * ng + first;
    constexpr int IT = XP_PART / XP_T;
    uint64_t keys[IT];
#pragma unroll
    for (int j = 0; j < IT; ++j) {
        const int i = j * XP_T + threadIdx.x;
        keys[j] = i < cnt ? xp_key(r[i], first + i) : 0ull;
    }
    const uint64_t thr = xp_kth(keys, k, m);
    float2* out = cand + (t * parts + part) * XP_KMAX;
    // the kept keys compacted (any order)
    if (threadIdx.x == 0) m.base = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < IT; ++j) {
        if (keys[j] != 0 && keys[j] >= thr) {
            const int at = atomicAdd(&m.base, 1);
            if (at < XP_KMAX) out[at] = make_float2(r[j * XP_T + threadIdx.x], __int_as_float((int) xp_id(keys[j])));
        }
    }
}

// a block a row: the K best of its partitions' candidates (or of its scores, one partition), the groups in order, the tail
__global__ void __launch_bounds__(XP_T) idx_finish_k(const float* __restrict__ s, const float2* __restrict__ cand, int32_t* __restrict__ idx,
                                                     int32_t* __restrict__ nout, int64_t ng, int k, int64_t p0, int64_t gsz, int64_t cap_idx, int parts) {
    __shared__ XpSmem m;
    __shared__ uint32_t bits[XP_PARTS * XP_PART / 32];
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    int64_t count, complete, valid;
    xp_row(t, p0, gsz, ng, count, complete, valid);
    int32_t* out = idx + t * cap_idx;
    const int words = (int) ((valid + 31) / 32);
    for (int w = tid; w < words; w += XP_T) bits[w] = 0;
    __syncthreads();
    if (valid <= k) {
        for (int w = tid; w < words; w += XP_T) bits[w] = w * 32 + 32 <= valid ? 0xffffffffu : (1u << (valid - w * 32)) - 1u;
    } else {
        constexpr int IT = XP_PARTS * XP_KMAX / XP_T;   // 16 (one partition's 4,096 scores: 16 a thread too)
        static_assert(XP_PART / XP_T == IT, "one partition's keys fit the candidates' registers");
        uint64_t keys[IT];
        if (valid <= XP_PART) {
            const float* r = s + t * ng;
#pragma unroll
            for (int j = 0; j < IT; ++j) {
                const int i = j * XP_T + tid;
                keys[j] = i < valid ? xp_key(r[i], i) : 0ull;
            }
        } else {
            const int qp = (int) ((valid + XP_PART - 1) / XP_PART);
            const float2* c = cand + t * parts * XP_KMAX;
#pragma unroll
            for (int j = 0; j < IT; ++j) {
                const int i = j * XP_T + tid, pp = i / XP_KMAX, rr = i % XP_KMAX;
                const int pc = pp < qp ? (int) min((int64_t) k, min((int64_t) XP_PART, valid - (int64_t) pp * XP_PART)) : 0;
                if (rr < pc) {
                    const float2 v = c[pp * XP_KMAX + rr];
                    keys[j] = xp_key(v.x, __float_as_int(v.y));
                } else {
                    keys[j] = 0ull;
                }
            }
        }
        const uint64_t thr = xp_kth(keys, k, m);
#pragma unroll
        for (int j = 0; j < IT; ++j)
            if (keys[j] != 0 && keys[j] >= thr) {
                const int64_t id = xp_id(keys[j]);
                atomicOr(&bits[id >> 5], 1u << (id & 31));
            }
    }
    __syncthreads();
    // the groups in order: a thread 4 consecutive words, a block scan of their counts
    constexpr int WPT = XP_PARTS * XP_PART / 32 / XP_T;   // 4
    uint32_t wv[WPT];
    int mine = 0;
#pragma unroll
    for (int q = 0; q < WPT; ++q) {
        const int w = tid * WPT + q;
        wv[q] = w < words ? bits[w] : 0u;
        mine += __popc(wv[q]);
    }
    int incl = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += u;
    }
    if (lane == 31) m.wsum[wp] = incl;
    __syncthreads();
    int before = incl - mine, total = 0;
    for (int w = 0; w < XP_T / 32; ++w) {
        if (w < wp) before += m.wsum[w];
        total += m.wsum[w];
    }
    int64_t at = before;
#pragma unroll
    for (int q = 0; q < WPT; ++q) {
        uint32_t b = wv[q];
        while (b) {
            const int bit = __ffs(b) - 1;
            b &= b - 1;
            const int64_t grp = (int64_t) (tid * WPT + q) * 32 + bit;
            for (int64_t o = 0; o < gsz; ++o) out[at * gsz + o] = (int32_t) (grp * gsz + o);
            ++at;
        }
    }
    if (tid == 0) {
        int64_t n = (int64_t) total * gsz;
        for (int64_t o = 0; o < gsz - 1; ++o)
            if (complete * gsz + o < count) out[n++] = (int32_t) (complete * gsz + o);
        nout[t] = (int32_t) n;
    }
}

extern "C" {
int ns_qw4_idx_select(ns_gpu* g, const float* s, int32_t* idx, int32_t* n, int64_t T, int64_t ng, int64_t k, int64_t p0, int64_t gsz, int64_t cap_idx,
                      void*) {
    if (T <= 0) return 0;
    if (cap_idx < k * gsz + gsz - 1) return ns_fail("ns_qw4_idx_select: room for k groups and a tail");
    SETDEV(g);
    static const bool old_sel = getenv("NS_QW4_SELECT_OLD") && atoi(getenv("NS_QW4_SELECT_OLD")) != 0;
    static const bool part_off = getenv("NS_QW4_SELECT_PART") && atoi(getenv("NS_QW4_SELECT_PART")) == 0;
    // the partitioned selection: k up to 512, rows up to 8 partitions (32,768 groups); its candidates in a buffer of the
    // GPU's own, grown as needed
    const int64_t gmax = std::min(ng, (p0 + T) / std::max<int64_t>(gsz, 1));   // the last row's complete groups
    const int64_t parts = std::max<int64_t>(1, (gmax + XP_PART - 1) / XP_PART);
    if (!old_sel && !part_off && k <= XP_KMAX && ng <= (int64_t) XP_PARTS * XP_PART) {
        static void* buf[64] = {};
        static size_t have[64] = {};
        const size_t want = (size_t) T * parts * XP_KMAX * sizeof(float2);
        const int dv = g->dev & 63;
        bool can_part = true;
        if (parts > 1 && have[dv] < want) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(Q(g), &cs);
            if (cs != cudaStreamCaptureStatusNone) {
                can_part = false;
            } else {
                if (buf[dv]) NS_CU(cudaFree(buf[dv]));
                NS_CU(cudaMalloc(&buf[dv], want));
                have[dv] = want;
            }
        }
        if (can_part) {
            if (parts > 1) idx_part_k<<<(unsigned) (T * parts), XP_T, 0, Q(g)>>>(s, (float2*) buf[dv], ng, (int) k, p0, gsz, (int) parts);
            idx_finish_k<<<(unsigned) T, XP_T, 0, Q(g)>>>(s, (const float2*) buf[dv], idx, n, ng, (int) k, p0, gsz, cap_idx, (int) parts);
        } else {
            idx_select_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, p0, gsz, cap_idx);
        }
        static const bool check = getenv("NS_QW4_SELECT_CHECK") && atoi(getenv("NS_QW4_SELECT_CHECK")) != 0;
        if (check) {
            // (a check: idx_select_k's selection beside it, every row compared)
            int32_t *i2, *n2;
            NS_CU(cudaMalloc(&i2, (size_t) T * cap_idx * 4));
            NS_CU(cudaMalloc(&n2, (size_t) T * 4));
            idx_select_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, i2, n2, ng, k, p0, gsz, cap_idx);
            NS_CU(cudaStreamSynchronize(Q(g)));
            std::vector<int32_t> a1((size_t) T * cap_idx), a2((size_t) T * cap_idx), c1(T), c2(T);
            NS_CU(cudaMemcpy(a1.data(), idx, a1.size() * 4, cudaMemcpyDeviceToHost));
            NS_CU(cudaMemcpy(a2.data(), i2, a2.size() * 4, cudaMemcpyDeviceToHost));
            NS_CU(cudaMemcpy(c1.data(), n, T * 4, cudaMemcpyDeviceToHost));
            NS_CU(cudaMemcpy(c2.data(), n2, T * 4, cudaMemcpyDeviceToHost));
            int64_t bad = 0, first_bad = -1;
            for (int64_t r = 0; r < T; ++r) {
                bool ok = c1[r] == c2[r];
                for (int64_t j = 0; ok && j < c1[r]; ++j) ok = a1[r * cap_idx + j] == a2[r * cap_idx + j];
                if (!ok) { ++bad; if (first_bad < 0) first_bad = r; }
            }
            fprintf(stderr, "[select check] p0 %lld rows %lld parts %lld: %lld differ (first %lld: n %d vs %d)\n", (long long) p0, (long long) T, (long long) parts,
                    (long long) bad, (long long) first_bad, first_bad >= 0 ? c1[first_bad] : 0, first_bad >= 0 ? c2[first_bad] : 0);
            NS_CU(cudaFree(i2));
            NS_CU(cudaFree(n2));
        }
    } else if (old_sel) idx_select_old_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, p0, gsz, cap_idx);
    else idx_select_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, p0, gsz, cap_idx);
    NS_LAUNCH_CHECK();
    return 0;
}


int ns_qw4_qsa_mask(ns_gpu* g, const int32_t* idx, const int32_t* nsel, int64_t cap, int64_t T, int64_t mw, uint32_t* mask, int32_t* live, int32_t* nlive) {
    if (T <= 0) return 0;
    SETDEV(g);
    if (mw * 4 > 48 * 1024) {
        // a row past 48 KiB (past 393K keys): built in global memory
        NS_CU(cudaMemsetAsync(mask, 0, (size_t) T * mw * 4, Q(g)));
        qsa_mask_g_k<<<(unsigned) T, 256, 0, Q(g)>>>(idx, nsel, cap, mw, mask);
    } else {
        qsa_mask_k<<<(unsigned) T, 256, (size_t) mw * 4, Q(g)>>>(idx, nsel, cap, mw, mask);
    }
    NS_LAUNCH_CHECK();
    qsa_live_k<<<(unsigned) ((T + 15) / 16), 32, 0, Q(g)>>>(mask, T, mw, live, nlive);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
// ---- prompt rows over their own selected keys on the tensor cores (llamAmpere's per-row prefill: the cost a row
// stays its ~2,051 keys at any context, where a 16-row block over its rows' union grew with the context, 8-20x a row's
// keys). A block a (row, KV head), 4 warps over the row's keys in tiles of 16: the 8 query heads one m16 A operand
// (rows 8-15 zero), the keys' and values' rows staged in shared memory (ldmatrix), an online softmax a warp, the 4 merged
// at the end. kc, vc: half rows [Hkv][cap][256] (the packed union), idx: the rows' slots
constexpr int SR_W = 4, SR_KT = 16, SR_P = 256 + 8;
__device__ __forceinline__ void sr_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void sr_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const __half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void sr_ldsm4t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const __half* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ uint32_t sr_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void __launch_bounds__(SR_W * 32) sparse_rows_mma_k(const float* __restrict__ q, int64_t qs, const __half* __restrict__ kc,
                                                              const __half* __restrict__ vc, const int32_t* __restrict__ idx, const int32_t* __restrict__ nsel,
                                                              int64_t cap_idx, float* __restrict__ out, int64_t Hq, int64_t Hkv, int64_t cap) {
    extern __shared__ __align__(16) unsigned char sr_sm[];
    const int64_t t = blockIdx.x / Hkv, h = blockIdx.x % Hkv;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gr = lane >> 2, tq = lane & 3;
    __half* Ks = (__half*) sr_sm + (size_t) w * 2 * SR_KT * SR_P;
    __half* Vs = Ks + SR_KT * SR_P;
    const int n = nsel[t];
    const int32_t* id = idx + t * cap_idx;
    const __half* kb = kc + (size_t) h * cap * 256;
    const __half* vb = vc + (size_t) h * cap * 256;
    // the queries: head h * 8 + gr's features as the A operand (16 k-steps of two registers; rows 8-15 zero)
    uint32_t qa[16][2];
    {
        const float* qr = q + t * qs + (h * 8 + gr) * 256;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float2 x0 = *(const float2*) (qr + k * 16 + tq * 2), x1 = *(const float2*) (qr + k * 16 + 8 + tq * 2);
            qa[k][0] = sr_h2(x0.x * 0.0625f, x0.y * 0.0625f);   // 1 / sqrt(256)
            qa[k][1] = sr_h2(x1.x * 0.0625f, x1.y * 0.0625f);
        }
    }
    float o[32][4];
#pragma unroll
    for (int f = 0; f < 32; ++f) o[f][0] = o[f][1] = o[f][2] = o[f][3] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    // a warp's tiles j0 = w 16, + 64, ...: its K and V rows by cp.async, two groups a tile (K, then V), so the next tile's
    // keys stream in during this one's softmax and p.v, and its values during the next scores (Basalt's v3 warp kernel)
    const unsigned ks_a = (unsigned) __cvta_generic_to_shared(Ks), vs_a = (unsigned) __cvta_generic_to_shared(Vs);
    auto issue = [&](int j0, const __half* base, unsigned dst) {
        const int j = j0 + (lane & 15);
        const int64_t mine = j < n ? (int64_t) id[j] : -1;
#pragma unroll
        for (int r = 0; r < SR_KT; ++r) {
            const int64_t pp = __shfl_sync(0xffffffffu, mine, r);
            const int sz = pp >= 0 ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst + (unsigned) (r * SR_P + lane * 8) * 2),
                         "l"(base + (pp >= 0 ? pp : 0) * 256 + lane * 8), "r"(sz));
        }
    };
    if (w * SR_KT < n) issue(w * SR_KT, kb, ks_a);
    asm volatile("cp.async.commit_group;\n");
    if (w * SR_KT < n) issue(w * SR_KT, vb, vs_a);
    asm volatile("cp.async.commit_group;\n");
    for (int j0 = w * SR_KT; j0 < n; j0 += SR_W * SR_KT) {
        const int jn = j0 + SR_W * SR_KT;
        asm volatile("cp.async.wait_group 1;\n");   // this tile's K
        __syncwarp();
        // scores: 2 n-tiles of 8 keys
        float sc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint32_t b0, b1, b2, b3;
            sr_ldsm4(b0, b1, b2, b3, Ks + ((lane & 7) + (lane >> 4) * 8) * SR_P + k * 16 + ((lane >> 3) & 1) * 8);
            sr_mma(sc[0], qa[k][0], 0u, qa[k][1], 0u, b0, b1);
            sr_mma(sc[1], qa[k][0], 0u, qa[k][1], 0u, b2, b3);
        }
        __syncwarp();
        if (jn < n) issue(jn, kb, ks_a);
        asm volatile("cp.async.commit_group;\n");
        // the online softmax of row gr (its 4 lanes)
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                if (j0 + nt * 8 + tq * 2 + e >= n) sc[nt][e] = -INFINITY;
                mx = fmaxf(mx, sc[nt][e]);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m, mx);
        const float cf = m == -INFINITY ? 0.0f : __expf(m - mn);
        float ps = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sc[nt][e] = sc[nt][e] == -INFINITY ? 0.0f : __expf(sc[nt][e] - mn);
                ps += sc[nt][e];
            }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        l = l * cf + ps;
        m = mn;
        const uint32_t pa0 = sr_h2(sc[0][0], sc[0][1]), pa2 = sr_h2(sc[1][0], sc[1][1]);
        asm volatile("cp.async.wait_group 1;\n");   // this tile's V (the next K may be in flight)
        __syncwarp();
        // the values: 32 n-tiles of 8 features, two a ldmatrix
#pragma unroll
        for (int f = 0; f < 32; f += 2) {
            o[f][0] *= cf; o[f][1] *= cf; o[f + 1][0] *= cf; o[f + 1][1] *= cf;
            uint32_t b0, b1, b2, b3;
            sr_ldsm4t(b0, b1, b2, b3, Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * SR_P + f * 8 + (lane >> 4) * 8);
            sr_mma(o[f], pa0, 0u, pa2, 0u, b0, b1);
            sr_mma(o[f + 1], pa0, 0u, pa2, 0u, b2, b3);
        }
        __syncwarp();
        if (jn < n) issue(jn, vb, vs_a);
        asm volatile("cp.async.commit_group;\n");
    }
    asm volatile("cp.async.wait_group 0;\n");
    // merge the warps: each its (m, l) of its 8 rows and its unnormalized outputs
    __syncthreads();
    float* mo = (float*) sr_sm;                  // [SR_W][8][256]
    float* ml = mo + SR_W * 8 * 256;             // [SR_W][8][2]
#pragma unroll
    for (int f = 0; f < 32; ++f) *(float2*) (mo + ((size_t) w * 8 + gr) * 256 + f * 8 + tq * 2) = make_float2(o[f][0], o[f][1]);
    if (tq == 0) { ml[(w * 8 + gr) * 2] = m; ml[(w * 8 + gr) * 2 + 1] = l; }
    __syncthreads();
    for (int i = threadIdx.x; i < 8 * 256; i += SR_W * 32) {
        const int hh = i >> 8, d = i & 255;
        float M = -INFINITY;
        for (int ww = 0; ww < SR_W; ++ww) M = fmaxf(M, ml[(ww * 8 + hh) * 2]);
        float num = 0.0f, den = 0.0f;
        for (int ww = 0; ww < SR_W; ++ww) {
            const float mw = ml[(ww * 8 + hh) * 2];
            if (mw == -INFINITY) continue;
            const float c = __expf(mw - M);
            num += c * mo[((size_t) ww * 8 + hh) * 256 + d];
            den += c * ml[(ww * 8 + hh) * 2 + 1];
        }
        out[(t * Hq + h * 8 + hh) * 256 + d] = den > 0.0f ? num / den : 0.0f;
    }
}

int ns_qw4_sparse_rows(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* idx, const int32_t* n, int64_t cap_idx, float* out,
                       int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap) {
    if (T <= 0) return 0;
    if (D != 256 || Hkv <= 0 || Hq != 8 * Hkv || qs % 2) return ns_fail("ns_qw4_sparse_rows: heads of 256, 8 query heads a key head");
    SETDEV(g);
    const size_t shm = (size_t) SR_W * 2 * SR_KT * SR_P * 2;
    static_assert((size_t) SR_W * 2 * SR_KT * SR_P * 2 >= (size_t) SR_W * 8 * 256 * 4 + SR_W * 16 * 4, "the merge fits the stages");
    static bool attr = false;
    if (!attr) {
        NS_CU(cudaFuncSetAttribute(sparse_rows_mma_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
        attr = true;
    }
    sparse_rows_mma_k<<<(unsigned) (T * Hkv), SR_W * 32, shm, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, out, Hq, Hkv, cap);
    NS_LAUNCH_CHECK();
    return 0;
}

// Decode / verify rows on the tensor cores: sparse_rows_mma_k's tiles over one split of a (row, KV head)'s selected keys
// (sparse_attn_split_k's grid and partials, joined by sparse_combine_k). Each key row staged to half in shared memory -
// a sealed record's 4-bit key and value decoded there (key: (c KS[d] + KZ[d]) kt[token]; value: (c vs + vz) VC[d]),
// the sink and ring rows copied - then the scores (m16: the 8 heads, rows 8-15 zero), the online softmax and the
// values as m16n8k16 products. SSW warps a block, 8 query heads a key head, D = 256.
constexpr int SSW = 2;
__global__ void __launch_bounds__(SSW * 32) sparse_split_mma_k(const float* __restrict__ q, int64_t qs, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                              const int32_t* __restrict__ idx, const int32_t* __restrict__ nsel, int64_t cap_idx, float* __restrict__ part,
                                                              float2* __restrict__ mlo, int64_t Hq, int64_t Hkv, int64_t cap, SjView sj) {
    extern __shared__ __align__(16) unsigned char ss_sm[];
    const int s = blockIdx.x % SPS;
    const int64_t tk = blockIdx.x / SPS, t = tk / Hkv, h = tk % Hkv;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gr = lane >> 2, tq = lane & 3;
    __half* Ks = (__half*) ss_sm + (size_t) w * 2 * SR_KT * SR_P;
    __half* Vs = Ks + SR_KT * SR_P;
    const int n = nsel[t], per = (n + SPS - 1) / SPS, js = min(n, s * per), je = min(n, js + per);
    const int32_t* id = idx + t * cap_idx;
    const __half* kb = kc + (size_t) h * cap * 256;
    const __half* vb = vc + (size_t) h * cap * 256;
    const int64_t se = sj.rec ? sj_end(sj) : 0;
    uint32_t qa[16][2];
    {
        const float* qr = q + t * qs + (h * 8 + gr) * 256;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float2 x0 = *(const float2*) (qr + k * 16 + tq * 2), x1 = *(const float2*) (qr + k * 16 + 8 + tq * 2);
            qa[k][0] = sr_h2(x0.x * 0.0625f, x0.y * 0.0625f);
            qa[k][1] = sr_h2(x1.x * 0.0625f, x1.y * 0.0625f);
        }
    }
    float o[32][4];
#pragma unroll
    for (int f = 0; f < 32; ++f) o[f][0] = o[f][1] = o[f][2] = o[f][3] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int j0 = js + w * SR_KT; j0 < je; j0 += SSW * SR_KT) {
        // stage the tile's 16 key and value rows: a lane 8 features of a row a step
#pragma unroll 2
        for (int r = 0; r < SR_KT; ++r) {
            const int j = j0 + r;
            const int64_t p = j < je ? id[j] : 0;
            uint4 kv, vv;
            if (!sj.rec) {
                kv = *(const uint4*) (kb + p * 256 + lane * 8);
                vv = *(const uint4*) (vb + p * 256 + lane * 8);
            } else if (p < SJ_S || p >= se) {
                const size_t row = p < SJ_S ? ((size_t) h * SJ_S + p) * SJ_D : ((size_t) h * sj.R + p % sj.R) * SJ_D;
                kv = *(const uint4*) ((p < SJ_S ? sj.sk : sj.rk) + row + lane * 8);
                vv = *(const uint4*) ((p < SJ_S ? sj.sv : sj.rv) + row + lane * 8);
            } else {
                const int64_t gg = (p - SJ_S) / SJ_G;
                const int tt = (int) ((p - SJ_S) % SJ_G);
                const uint8_t* rr = sj.rec + ((size_t) gg * sj.Hkv + h) * SJ_REC;
                // (the codes from the hot pool when there is one)
                const uint8_t* pc = sj.pmap ? sj.pool + ((size_t) sj.pmap[p] * sj.Hkv + h) * SJ_D : nullptr;
                const uint32_t ck = *(const uint32_t*) (pc ? pc + lane * 4 : rr + SJ_KP + tt * (SJ_D / 2) + lane * 4);
                const uint32_t cv = *(const uint32_t*) (pc ? pc + SJ_D / 2 + lane * 4 : rr + SJ_VP + tt * (SJ_D / 2) + lane * 4);
                const uint8_t* rs = sj_hbase(sj, rr, gg, h);
                const uint4 ka = *(const uint4*) (rs + SJ_KS + lane * 16), kz = *(const uint4*) (rs + SJ_KZ + lane * 16);
                const uint4 vcs = *(const uint4*) (rs + SJ_VC + lane * 16);
                const float kt = __half2float(((const __half*) (rs + SJ_KT))[tt]);
                const float vs = __half2float(((const __half*) (rr + SJ_VS))[tt]), vz = __half2float(((const __half*) (rr + SJ_VZ))[tt]);
                const __half* a8 = (const __half*) &ka;
                const __half* z8 = (const __half*) &kz;
                const __half* c8 = (const __half*) &vcs;
                __half kh[8], vh[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    kh[e] = __float2half(fmaf((float) ((ck >> (4 * e)) & 15u), __half2float(a8[e]), __half2float(z8[e])) * kt);
                    vh[e] = __float2half(fmaf((float) ((cv >> (4 * e)) & 15u), vs, vz) * __half2float(c8[e]));
                }
                kv = *(const uint4*) kh;
                vv = *(const uint4*) vh;
            }
            *(uint4*) (Ks + r * SR_P + lane * 8) = kv;
            *(uint4*) (Vs + r * SR_P + lane * 8) = vv;
        }
        __syncwarp();
        float sc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint32_t b0, b1, b2, b3;
            sr_ldsm4(b0, b1, b2, b3, Ks + ((lane & 7) + (lane >> 4) * 8) * SR_P + k * 16 + ((lane >> 3) & 1) * 8);
            sr_mma(sc[0], qa[k][0], 0u, qa[k][1], 0u, b0, b1);
            sr_mma(sc[1], qa[k][0], 0u, qa[k][1], 0u, b2, b3);
        }
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                if (j0 + nt * 8 + tq * 2 + e >= je) sc[nt][e] = -INFINITY;
                mx = fmaxf(mx, sc[nt][e]);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m, mx);
        const float cf = m == -INFINITY ? 0.0f : __expf(m - mn);
        float ps = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sc[nt][e] = sc[nt][e] == -INFINITY ? 0.0f : __expf(sc[nt][e] - mn);
                ps += sc[nt][e];
            }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        l = l * cf + ps;
        m = mn;
        const uint32_t pa0 = sr_h2(sc[0][0], sc[0][1]), pa2 = sr_h2(sc[1][0], sc[1][1]);
#pragma unroll
        for (int f = 0; f < 32; f += 2) {
            o[f][0] *= cf; o[f][1] *= cf; o[f + 1][0] *= cf; o[f + 1][1] *= cf;
            uint32_t b0, b1, b2, b3;
            sr_ldsm4t(b0, b1, b2, b3, Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * SR_P + f * 8 + (lane >> 4) * 8);
            sr_mma(o[f], pa0, 0u, pa2, 0u, b0, b1);
            sr_mma(o[f + 1], pa0, 0u, pa2, 0u, b2, b3);
        }
        __syncwarp();
    }
    __syncthreads();
    float* mo = (float*) ss_sm;                  // [SSW][8][256]
    float* ml = mo + SSW * 8 * 256;              // [SSW][8][2]
#pragma unroll
    for (int f = 0; f < 32; ++f) *(float2*) (mo + ((size_t) w * 8 + gr) * 256 + f * 8 + tq * 2) = make_float2(o[f][0], o[f][1]);
    if (tq == 0) { ml[(w * 8 + gr) * 2] = m; ml[(w * 8 + gr) * 2 + 1] = l; }
    __syncthreads();
    // this split's partials, as sparse_attn_split_k's: the outputs relative to its max, (max, sum)
    const int64_t b = tk * SPS + s;
    for (int i = threadIdx.x; i < 8 * 256; i += SSW * 32) {
        const int hh = i >> 8, d = i & 255;
        float M = -INFINITY;
#pragma unroll
        for (int ww = 0; ww < SSW; ++ww) M = fmaxf(M, ml[(ww * 8 + hh) * 2]);
        float num = 0.0f, den = 0.0f;
#pragma unroll
        for (int ww = 0; ww < SSW; ++ww) {
            const float mw = ml[(ww * 8 + hh) * 2];
            if (mw == -INFINITY) continue;
            const float c = __expf(mw - M);
            num += c * mo[((size_t) ww * 8 + hh) * 256 + d];
            den += c * ml[(ww * 8 + hh) * 2 + 1];
        }
        part[(b * 8 + hh) * 256 + d] = num;
        if (d == 0) mlo[b * 8 + hh] = make_float2(M, den);
    }
}

// The sealed records' hot pool (records in host memory): st[0] the CLOCK hand, st[1] the pass's epoch. A pass's
// selections stamp the cells they hit; each sealed position missing claims a cell - the hand's next one not stamped this
// pass (its old position's entry dropped) - and its codes are copied in from the record
__global__ void sj_pool_epoch_k(int32_t* st) {
    st[1] += 1;
}
__global__ void sj_pool_hit_k(const int32_t* idx, const int32_t* nsel, int64_t cap_idx, const int32_t* sealed, const int32_t* pmap, int32_t* stamp,
                              const int32_t* st) {
    const int r = blockIdx.x, m = nsel[r], ep = st[1];
    const int64_t se = SJ_S + (int64_t) *sealed * SJ_G;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        const int p = idx[r * cap_idx + i];
        if (p >= SJ_S && p < se) {
            const int c = pmap[p];
            if (c >= 0) stamp[c] = ep;
        }
    }
}
// a warp a selection (blockIdx.x the row)
__global__ void __launch_bounds__(256) sj_pool_fill_k(const int32_t* idx, const int32_t* nsel, int64_t cap_idx, const int32_t* sealed, const uint8_t* rec,
                                                      int Hkv, uint8_t* pool, int32_t* pmap, int32_t* owner, int32_t* stamp, int32_t* st, int64_t P) {
    const int r = blockIdx.x, m = nsel[r], ep = st[1];
    const int64_t se = SJ_S + (int64_t) *sealed * SJ_G;
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = blockIdx.y * nw + (threadIdx.x >> 5); i < m; i += gridDim.y * nw) {
        const int p = idx[r * cap_idx + i];
        if (p < SJ_S || p >= se) continue;
        int c = -1;
        if (lane == 0 && *(volatile int32_t*) &pmap[p] == -1 && atomicCAS(&pmap[p], -1, -2) == -1) {
            for (;;) {
                c = (int) ((unsigned) atomicAdd(&st[0], 1) % (unsigned) P);
                if (stamp[c] != ep) break;
            }
            stamp[c] = ep;
            const int o = owner[c];
            if (o >= 0) atomicCAS(&pmap[o], c, -1);
            owner[c] = p;
        }
        c = __shfl_sync(0xffffffffu, c, 0);
        if (c < 0) continue;
        const int64_t gg = (p - SJ_S) / SJ_G;
        const int t = (int) ((p - SJ_S) % SJ_G), l = lane & 15;
        // two heads a step: 16 lanes a head's 256 bytes (K's 128, V's 128)
        for (int h = lane >> 4; h < Hkv; h += 2) {
            const uint8_t* rr = rec + ((size_t) gg * Hkv + h) * SJ_REC + (l < 8 ? SJ_KP : SJ_VP) + t * (SJ_D / 2) + (l & 7) * 16;
            *(uint4*) (pool + ((size_t) c * Hkv + h) * SJ_D + l * 16) = *(const uint4*) rr;
        }
        __syncwarp();
        if (lane == 0) {
            __threadfence();
            pmap[p] = c;
        }
    }
}

static int sparse_attn_any(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* idx, const int32_t* n, int64_t cap_idx,
                           float* out, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap, SjView sj, int32_t* powner = nullptr,
                           int32_t* pstamp = nullptr, int32_t* pst = nullptr, int64_t P = 0) {
    if (T <= 0) return 0;
    // the hot pool: the mma decode kernel only, while a pass's selections are well under its cells
    const bool pool = sj.pmap && P > 0 && T * cap_idx * 2 <= P;
    if (!pool) sj.pmap = nullptr;
    SETDEV(g);
    // the grouped kernel (a block a KV head) when it applies and fits shared memory; NS_QW4_SPARSE_V1=1: the one above
    static const bool v1 = [] { const char* e = getenv("NS_QW4_SPARSE_V1"); return e && atoi(e) != 0; }();
    const int64_t G = Hkv > 0 ? Hq / Hkv : 0;
    const size_t shg = (size_t) (G * D + G * cap_idx) * sizeof(float);
    static int dev_max_cache[64] = {};
    int dev_max = dev_max_cache[g->dev & 63];
    if (!dev_max) {
        cudaDeviceGetAttribute(&dev_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, g->dev);
        dev_max_cache[g->dev & 63] = dev_max;
    }
    // decode / verify rows: the split kernel (NS_QW4_SPARSE_SPLIT=0: off), its partials in a device scratch made on a
    // first call outside a graph capture (during one: the grouped kernel)
    static const bool split_off = [] { const char* e = getenv("NS_QW4_SPARSE_SPLIT"); return e && atoi(e) == 0; }();
    const int per_max = (int) ((cap_idx + SPS - 1) / SPS);
    const size_t need = (size_t) (T * Hkv * SPS * G) * (256 * 4 + 8);
    const size_t shs = (size_t) (G * 256 + G * per_max + per_max) * sizeof(float) + (sj.rec ? 16 + (size_t) per_max * (3 * 8 + 4 * 4) : 0);
    void* scr = nullptr;
    const bool split = !v1 && !split_off && D == 256 && G >= 1 && G <= SPG_MAX && Hq % Hkv == 0 && T <= 8 && need <= SCR_BYTES[1] && shs <= 48 * 1024 &&
                       (scr = decode_scratch(g, 1)) != nullptr;
    // (8 query heads a key head: the tensor-core split kernel; NS_QW4_SPARSE_DEC_MMA=0: the CUDA-core one)
    static const bool mma_off = [] { const char* e = getenv("NS_QW4_SPARSE_DEC_MMA"); return e && atoi(e) == 0; }();
    if (split && G == 8 && !mma_off && qs % 2 == 0) {
        if (pool) {
            int32_t* pm = const_cast<int32_t*>(sj.pmap);
            sj_pool_epoch_k<<<1, 1, 0, Q(g)>>>(pst);
            sj_pool_hit_k<<<(unsigned) T, 256, 0, Q(g)>>>(idx, n, cap_idx, sj.sealed, pm, pstamp, pst);
            sj_pool_fill_k<<<dim3((unsigned) T, 16u), 256, 0, Q(g)>>>(idx, n, cap_idx, sj.sealed, sj.rec, sj.Hkv, const_cast<uint8_t*>(sj.pool), pm, powner,
                                                                      pstamp, pst, P);
            NS_LAUNCH_CHECK();
        }
        float* part = (float*) scr;
        float2* ml = (float2*) (part + (size_t) (T * Hkv * SPS * G) * 256);
        const size_t shm = (size_t) SSW * 2 * SR_KT * SR_P * 2;
        static_assert((size_t) SSW * 2 * SR_KT * SR_P * 2 >= (size_t) SSW * 8 * 256 * 4 + SSW * 16 * 4, "the merge fits the stages");
        sparse_split_mma_k<<<(unsigned) (T * Hkv * SPS), SSW * 32, shm, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, part, ml, Hq, Hkv,
                                                                               cap, sj);
        sparse_combine_k<<<(unsigned) (T * Hq), 256, 0, Q(g)>>>(part, ml, out, Hq, Hkv);
        NS_LAUNCH_CHECK();
    } else if (split) {
        float* part = (float*) scr;
        float2* ml = (float2*) (part + (size_t) (T * Hkv * SPS * G) * 256);
        sparse_attn_split_k<<<(unsigned) (T * Hkv * SPS), 256, shs, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, part, ml, Hq,
                                                                             Hkv, cap, per_max, sj);
        sparse_combine_k<<<(unsigned) (T * Hq), 256, 0, Q(g)>>>(part, ml, out, Hq, Hkv);
        NS_LAUNCH_CHECK();
    } else if (!v1 && D == 256 && G >= 1 && G <= SPG_MAX && Hq % Hkv == 0 && shg <= (size_t) dev_max) {
        static size_t set_gqa[64] = {};
        if (shg > 48 * 1024 && set_gqa[g->dev & 63] < shg) {
            NS_CU(cudaFuncSetAttribute(sparse_attn_gqa_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shg));
            set_gqa[g->dev & 63] = shg;
        }
        sparse_attn_gqa_k<<<(unsigned) (T * Hkv), 512, shg, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, out, Hq, Hkv, cap, sj);
        NS_LAUNCH_CHECK();
    }
    if (split || (!v1 && D == 256 && G >= 1 && G <= SPG_MAX && Hq % Hkv == 0 && shg <= (size_t) dev_max)) {
        // NS_QW4_SPARSE_CHECK=1 (a check): the per-head kernel too, the largest difference printed
        static const bool chk = [] { const char* e = getenv("NS_QW4_SPARSE_CHECK"); return e && atoi(e) != 0; }();
        if (chk && !sj.rec) {
            const size_t nb = (size_t) T * Hq * D;
            float* ref = nullptr;
            NS_CU(cudaMalloc(&ref, nb * 4));
            const size_t shm = (size_t) cap_idx * sizeof(float);
            if (shm > 48 * 1024) NS_CU(cudaFuncSetAttribute(sparse_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
            sparse_attn_k<<<(unsigned) (T * Hq), 256, shm, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, ref, Hq, Hkv, D, cap);
            std::vector<float> a(nb), b(nb);
            NS_CU(cudaStreamSynchronize(Q(g)));
            NS_CU(cudaMemcpy(a.data(), out, nb * 4, cudaMemcpyDeviceToHost));
            NS_CU(cudaMemcpy(b.data(), ref, nb * 4, cudaMemcpyDeviceToHost));
            cudaFree(ref);
            double worst = 0, big = 0;
            for (size_t i = 0; i < nb; ++i) { worst = fmax(worst, fabs((double) a[i] - b[i])); big = fmax(big, fabs((double) b[i])); }
            fprintf(stderr, "[sparse check: T %ld, largest difference %.3e of values up to %.3e]\n", (long) T, worst, big);
        }
        return 0;
    }
    if (sj.rec) return ns_fail("ns_qw4_sparse_attn_sj: heads of 256, the grouped kernel only");
    const size_t shm = (size_t) cap_idx * sizeof(float);
    static size_t set_sp[64] = {};
    if (shm > 48 * 1024 && set_sp[g->dev & 63] < shm) {
        NS_CU(cudaFuncSetAttribute(sparse_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
        set_sp[g->dev & 63] = shm;
    }
    sparse_attn_k<<<(unsigned) (T * Hq), 256, shm, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, out, Hq, Hkv, D, cap);
    NS_LAUNCH_CHECK();
    return 0;
}
extern "C" {

int ns_qw4_sparse_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* idx, const int32_t* n, int64_t cap_idx,
                       float* out, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap) {
    return sparse_attn_any(g, q, qs, kc, vc, idx, n, cap_idx, out, T, Hq, Hkv, D, cap, SjView{});
}

// the sparse attention over a sealed cache (sjkv.cuh): the queries rotated, the output rotated
int ns_qw4_sparse_attn_sj(ns_gpu* g, const float* q, int64_t qs, const int32_t* idx, const int32_t* n, int64_t cap_idx, float* out, int64_t T, int64_t Hq,
                          int64_t Hkv, const void* rec, const void* rk, const void* rv, const void* sk, const void* sv, const int32_t* sealed, int64_t R,
                          const void* hdr, void* pool, int32_t* pmap, int32_t* owner, int32_t* stamp, int32_t* st, int64_t P) {
    const SjView sj{(const uint8_t*) rec, (const __half*) rk, (const __half*) rv, (const __half*) sk, (const __half*) sv, sealed, R, (int) Hkv,
                    (const uint8_t*) hdr, hdr ? (const uint8_t*) pool : nullptr, hdr ? pmap : nullptr};
    return sparse_attn_any(g, q, qs, nullptr, nullptr, idx, n, cap_idx, out, T, Hq, Hkv, SJ_D, 0, sj, owner, stamp, st, P);
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------------
// SJ-KVaRN 4/4 sealed attention cache (llamAmpere's sjkvarn4 records; math from huawei-csl/KVarN): the first SJ_S
// positions stay half (the sink), the newest in a half ring of R rows, every complete group of SJ_G positions past the
// sink is sealed into a record per KV head: K and V rows rotated by the orthonormal 256-point Hadamard, a 128 x 256 tile
// variance-balanced in the log domain (16 alternating column / row passes, the final scales kept), then asymmetric 4-bit
// round-to-nearest: K along the tokens of each channel (scale, zero a channel; the token scales the balance found),
// V along the channels of each token (scale, zero a token; the channel scales). A record's bytes: K codes [G][D/2],
// V codes [G][D/2] (value d low nibble of byte d/2 when d even), k_scale[D], k_zero[D], k_tok[G], v_ch[D], v_scale[G],
// v_zero[G] half. Attention reads half rows: before a layer's attention the positions it will read are decoded into a
// half scratch laid out as the plain cache ([KV head][cap][D]), so the attention kernels are unchanged.
namespace {

// a warp's 256-point orthonormal Walsh-Hadamard transform, lane l holding values 8l .. 8l+7 (its own inverse)
__device__ __forceinline__ void sj_fwht(float (&x)[8]) {
    for (int h = 1; h < 8; h <<= 1)
        for (int i = 0; i < 8; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    const int lane = threadIdx.x & 31;
    for (int b = 1; b < 32; b <<= 1)
        for (int j = 0; j < 8; ++j) {
            const float p = __shfl_xor_sync(0xffffffffu, x[j], b);
            x[j] = (lane & b) ? p - x[j] : x[j] + p;
        }
    for (int j = 0; j < 8; ++j) x[j] *= 0.0625f;
}

__device__ __forceinline__ void sj_load8(const __half* p, float (&x)[8]) {
    const uint4 u = *(const uint4*) p;
    const __half2* h = (const __half2*) &u;
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h[j]);
        x[2 * j] = f.x;
        x[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void sj_store8(__half* p, const float (&x)[8]) {
    uint4 u;
    __half2* h = (__half2*) &u;
    for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(x[2 * j], x[2 * j + 1]);
    *(uint4*) p = u;
}

// seal the groups [*sealed, ...) that end SJ_MARGIN or more before p0 (at most gridDim.x of them): a block a (group, KV
// head), 256 threads. The tile T [Rr][Cc] half in shared memory (K: rows the 256 channels, columns the 128 tokens; V: rows
// the tokens, columns the channels); the balance's column spreads a thread a column (two halves of the rows, combined),
// its row spreads a warp a row (lanes across it, shuffles); reciprocals of the scales kept beside them.
__global__ void __launch_bounds__(1024) sj_seal_k(const __half* rk, const __half* rv, int64_t R, uint8_t* rec, int64_t ngmax, const int32_t* sealed,
                                                 int64_t p0, const int64_t* p0d, int iters, int64_t tail, uint8_t* hdr, int32_t* pmap) {
    if (p0d) p0 += *p0d;
    const int64_t g = (int64_t) *sealed + blockIdx.x;
    const int h = blockIdx.y, Hkv = gridDim.y;
    if (g >= ngmax || SJ_S + (g + 1) * SJ_G + tail > p0) return;
    extern __shared__ __align__(16) unsigned char sj_sm[];
    __half* T = (__half*) sj_sm;
    float* ir = (float*) (T + SJ_G * SJ_D);   // 1 / row scale
    float* ic = ir + 256;                     // 1 / column scale
    float* lr = ic + 256;                     // log row scale
    float* lc = lr + 256;                     // log column scale
    float* pa = lc + 256;                     // [8][256] partials
    uint32_t* kq = (uint32_t*) (pa + 8 * 256); // K's code bytes [G][D/2], packed here (shared atomics), then copied out
    uint8_t* out = rec + ((size_t) g * Hkv + h) * SJ_REC;
    // (the hot pool's cells of these positions no longer theirs)
    if (pmap && h == 0 && blockIdx.z == 0 && threadIdx.x < SJ_G) pmap[SJ_S + g * SJ_G + threadIdx.x] = -1;
    // (the scales also into the VRAM mirror, when there is one)
    uint8_t* oh = hdr ? hdr + ((size_t) g * Hkv + h) * SJ_HDR - SJ_KS : nullptr;
    auto put = [&](int off, int i, float v) {
        const __half x = __float2half(v);
        ((__half*) (out + off))[i] = x;
        if (oh) ((__half*) (oh + off))[i] = x;
    };
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    constexpr int NT = 1024, NW = NT / 32;
    // K and V in blocks of their own (blockIdx.z), as llamAmpere's sealer
    const int pass = blockIdx.z;
    if (!pass) for (int i = tid; i < SJ_VP / 4; i += NT) kq[i] = 0u;
    __syncthreads();
    {
        const __half* src = pass ? rv : rk;
        for (int t = w; t < SJ_G; t += NW) {
            const int64_t slot = (SJ_S + g * SJ_G + t) % R;
            float x[8];
            sj_load8(src + ((size_t) h * R + slot) * SJ_D + lane * 8, x);   // (the ring's rows are rotated)
            for (int j = 0; j < 8; ++j) {
                const int d = lane * 8 + j;
                if (!pass) T[d * SJ_G + t] = __float2half(x[j]);
                else T[t * SJ_D + d] = __float2half(x[j]);
            }
        }
        const int Rr = pass ? SJ_G : SJ_D, Cc = pass ? SJ_D : SJ_G;
        if (tid < Rr) { ir[tid] = 1.0f; lr[tid] = 0.0f; }
        if (tid < Cc) { ic[tid] = 1.0f; lc[tid] = 0.0f; }
        __syncthreads();
        // column c's rows split in (256 / Cc) parts: thread tid takes column tid % Cc, part tid / Cc
        const int parts = NT / Cc, c = tid % Cc, part = tid / Cc, rp = Rr / parts, r0 = part * rp;
        for (int it = 0; it < iters; ++it) {
            {
                float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll 4
                for (int r = r0; r < r0 + rp; r += 4) {
                    m0 += __half2float(T[r * Cc + c]) * ir[r];
                    m1 += __half2float(T[(r + 1) * Cc + c]) * ir[r + 1];
                    m2 += __half2float(T[(r + 2) * Cc + c]) * ir[r + 2];
                    m3 += __half2float(T[(r + 3) * Cc + c]) * ir[r + 3];
                }
                pa[part * 256 + c] = (m0 + m1) + (m2 + m3);
                __syncthreads();
                float mean = 0.0f;
                for (int q = 0; q < parts; ++q) mean += pa[q * 256 + c];
                mean /= Rr;
                __syncthreads();
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll 4
                for (int r = r0; r < r0 + rp; r += 4) {
                    const float d0 = __half2float(T[r * Cc + c]) * ir[r] - mean, d1 = __half2float(T[(r + 1) * Cc + c]) * ir[r + 1] - mean;
                    const float d2 = __half2float(T[(r + 2) * Cc + c]) * ir[r + 2] - mean, d3 = __half2float(T[(r + 3) * Cc + c]) * ir[r + 3] - mean;
                    v0 = fmaf(d0, d0, v0);
                    v1 = fmaf(d1, d1, v1);
                    v2 = fmaf(d2, d2, v2);
                    v3 = fmaf(d3, d3, v3);
                }
                pa[part * 256 + c] = (v0 + v1) + (v2 + v3);
                __syncthreads();
                if (part == 0) {
                    float vv = 0.0f;
                    for (int q = 0; q < parts; ++q) vv += pa[q * 256 + c];
                    const float sd = fminf(fmaxf(sqrtf(vv / (Rr - 1)) * ic[c], 1e-3f), 1e3f);
                    lc[c] = fminf(fmaxf(lc[c] + logf(sd), -0.3f), 10.0f);
                    ic[c] = expf(-lc[c]);
                }
                __syncthreads();
            }
            {
                // a thread a row (parts of it, combined), its columns walked skewed by the row (other banks)
                const int rparts = NT / Rr, r = tid % Rr, rpart = tid / Rr, cp = Cc / rparts, cb = rpart * cp;
                float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll 4
                for (int i = 0; i < cp; i += 4) {
                    const int c0 = cb + ((i + r) & (cp - 1)), c1 = cb + ((i + 1 + r) & (cp - 1)), c2 = cb + ((i + 2 + r) & (cp - 1)), c3 = cb + ((i + 3 + r) & (cp - 1));
                    m0 += __half2float(T[r * Cc + c0]) * ic[c0];
                    m1 += __half2float(T[r * Cc + c1]) * ic[c1];
                    m2 += __half2float(T[r * Cc + c2]) * ic[c2];
                    m3 += __half2float(T[r * Cc + c3]) * ic[c3];
                }
                pa[rpart * 256 + r] = (m0 + m1) + (m2 + m3);
                __syncthreads();
                float mean = 0.0f;
                for (int q = 0; q < rparts; ++q) mean += pa[q * 256 + r];
                mean /= Cc;
                __syncthreads();
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll 4
                for (int i = 0; i < cp; i += 4) {
                    const int c0 = cb + ((i + r) & (cp - 1)), c1 = cb + ((i + 1 + r) & (cp - 1)), c2 = cb + ((i + 2 + r) & (cp - 1)), c3 = cb + ((i + 3 + r) & (cp - 1));
                    const float d0 = __half2float(T[r * Cc + c0]) * ic[c0] - mean, d1 = __half2float(T[r * Cc + c1]) * ic[c1] - mean;
                    const float d2 = __half2float(T[r * Cc + c2]) * ic[c2] - mean, d3 = __half2float(T[r * Cc + c3]) * ic[c3] - mean;
                    v0 = fmaf(d0, d0, v0);
                    v1 = fmaf(d1, d1, v1);
                    v2 = fmaf(d2, d2, v2);
                    v3 = fmaf(d3, d3, v3);
                }
                pa[rpart * 256 + r] = (v0 + v1) + (v2 + v3);
                __syncthreads();
                if (rpart == 0) {
                    float vv = 0.0f;
                    for (int q = 0; q < rparts; ++q) vv += pa[q * 256 + r];
                    const float sd = fminf(fmaxf(sqrtf(vv / (Cc - 1)) * ir[r], 1e-3f), 1e3f);
                    lr[r] = fminf(fmaxf(lr[r] + logf(sd), -0.3f), 10.0f);
                }
                __syncthreads();
                if (tid < Rr) ir[tid] = expf(-lr[tid]);
                __syncthreads();
            }
        }
        // quantize a warp a row: the row's range (shuffles), then its codes
        for (int r = w; r < Rr; r += NW) {
            const int per = Cc / 32;
            float x[8];
            float lo = INFINITY, hi = -INFINITY;
            for (int e = 0; e < per; ++e) {
                const int cc = pass ? lane * 8 + e : e * 32 + lane;   // V: a lane 8 consecutive channels (its 4 code bytes)
                x[e] = __half2float(T[r * Cc + cc]) * ic[cc] * ir[r];
                lo = fminf(lo, x[e]);
                hi = fmaxf(hi, x[e]);
            }
            lo = warp_min(lo);
            hi = warp_max(hi);
            const float step = fmaxf((hi - lo) / 15.0f, 1e-10f), inv = 1.0f / step;
            const float srow = expf(lr[r]);
            if (lane == 0) {
                if (!pass) {
                    put(SJ_KS, r, srow * step);
                    put(SJ_KZ, r, srow * lo);
                } else {
                    put(SJ_VS, r, srow * step);
                    put(SJ_VZ, r, srow * lo);
                }
            }
            if (!pass) {
                // K row r = channel d: token t = e * 32 + lane; a byte holds channels (d, d + 1) of a token - the even row
                // writes the low nibbles, the odd one the high (two passes over the byte: atomics on 32-bit words)
                for (int e = 0; e < per; ++e) {
                    const int t = e * 32 + lane;
                    const unsigned q = (unsigned) fminf(fmaxf(rintf((x[e] - lo) * inv), 0.0f), 15.0f);
                    const int byte = t * (SJ_D / 2) + r / 2;
                    atomicOr(kq + (byte >> 2), (q << (4 * (r & 1))) << (8 * (byte & 3)));
                }
            } else {
                uint32_t word = 0;
                for (int e = 0; e < 8; ++e) word |= (uint32_t) fminf(fmaxf(rintf((x[e] - lo) * inv), 0.0f), 15.0f) << (4 * e);
                *(uint32_t*) (out + SJ_VP + r * (SJ_D / 2) + lane * 4) = word;
            }
        }
        // the column scales: K's per token, V's per channel (and K's codes out)
        if (!pass) {
            __syncthreads();
            for (int i = tid; i < SJ_VP / 16; i += NT) ((uint4*) (out + SJ_KP))[i] = ((const uint4*) kq)[i];
            if (tid < SJ_G) put(SJ_KT, tid, expf(lc[tid]));
        } else {
            if (tid < SJ_D) put(SJ_VC, tid, expf(lc[tid]));
        }
        __syncthreads();
    }
}

__global__ void sj_sealed_k(int32_t* sealed, int64_t p0, const int64_t* p0d, int64_t maxg, int64_t ngmax, int64_t tail) {
    if (p0d) p0 += *p0d;
    int64_t done = p0 >= SJ_S + tail ? (p0 - SJ_S - tail) / SJ_G : 0;
    done = min(done, ngmax);
    done = min(done, (int64_t) *sealed + maxg);
    if (done > *sealed) *sealed = (int32_t) done;
}

// rows [T][Hkv * D] float, rotated, into the ring (position p at row p % R) and, below SJ_S, the sink: a warp a (row, head)
__global__ void sj_store_k(const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t R, int64_t p0, const int64_t* p0d,
                           __half* rk, __half* rv, __half* sk, __half* sv) {
    const int64_t wi = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (wi >= T * Hkv) return;
    const int lane = threadIdx.x & 31;
    if (p0d) p0 += *p0d;
    const int64_t h = wi % Hkv, t = wi / Hkv, p = p0 + t;
    for (int pass = 0; pass < 2; ++pass) {
        const float* src = (pass ? v + t * vs : k + t * ks) + h * SJ_D + lane * 8;
        float x[8];
        for (int j = 0; j < 8; ++j) x[j] = src[j];
        sj_fwht(x);
        sj_store8((pass ? rv : rk) + (h * R + p % R) * SJ_D + lane * 8, x);
        if (p < SJ_S) sj_store8((pass ? sv : sk) + (h * SJ_S + p) * SJ_D + lane * 8, x);
    }
}

// rows [T][H][256] float (row stride rs) through the 256-point Hadamard, in place: a warp a (row, head)
__global__ void sj_rot_k(float* x, int64_t rs, int64_t T, int64_t H) {
    const int64_t wi = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (wi >= T * H) return;
    const int lane = threadIdx.x & 31;
    float* r = x + (wi / H) * rs + (wi % H) * SJ_D + lane * 8;
    float f[8];
    for (int j = 0; j < 8; ++j) f[j] = r[j];
    sj_fwht(f);
    for (int j = 0; j < 8; ++j) r[j] = f[j];
}

// the 32-key tiles any row selected: flags, then (one block) their slots in order and the count
__global__ void sj_tmark_k(const int32_t* idx, const int32_t* nsel, int64_t cap_idx, int32_t* tflag, int64_t n) {
    const int64_t r = blockIdx.x;
    const int m = nsel[r];
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        const int p = idx[r * cap_idx + i];
        if (p >= 0 && p < n) tflag[p >> 5] = 1;
    }
}
__global__ void __launch_bounds__(1024) sj_tscan_k(const int32_t* tflag, int32_t* kmap, int64_t nt, int32_t* count) {
    __shared__ int part[1024];
    const int tid = threadIdx.x;
    const int64_t per = (nt + 1023) / 1024, a = tid * per, b = min(nt, a + per);
    int c = 0;
    for (int64_t i = a; i < b; ++i) c += tflag[i] != 0;
    part[tid] = c;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int v = tid >= o ? part[tid - o] : 0;
        __syncthreads();
        part[tid] += v;
        __syncthreads();
    }
    int base = part[tid] - c;
    for (int64_t i = a; i < b; ++i) kmap[i] = tflag[i] ? base++ : -1;
    if (tid == 1023) *count = part[1023];
}

// the union's words: each word's first packed slot (an exclusive prefix of the set bits), the total
__global__ void __launch_bounds__(1024) sj_uscan_k(const uint32_t* u, int32_t* cbase, int64_t nw, int32_t* count) {
    __shared__ int part[1024];
    const int tid = threadIdx.x;
    const int64_t per = (nw + 1023) / 1024, a = tid * per, b = min(nw, a + per);
    int c = 0;
    for (int64_t i = a; i < b; ++i) c += __popc(u[i]);
    part[tid] = c;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int v = tid >= o ? part[tid - o] : 0;
        __syncthreads();
        part[tid] += v;
        __syncthreads();
    }
    int base = part[tid] - c;
    for (int64_t i = a; i < b; ++i) { cbase[i] = base; base += __popc(u[i]); }
    if (tid == 1023) *count = part[1023];
}

// the rows' selections renamed to their packed slots
__global__ void sj_remap_k(const int32_t* idx, const int32_t* nsel, int64_t cap_idx, const uint32_t* u, const int32_t* cbase, int32_t* idx2) {
    const int64_t r = blockIdx.x;
    const int m = nsel[r];
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        const int p = idx[r * cap_idx + i];
        idx2[r * cap_idx + i] = p >= 0 ? cbase[p >> 5] + __popc(u[p >> 5] & ((1u << (p & 31)) - 1u)) : -1;
    }
}

__global__ void sj_mark_k(const int32_t* idx, const int32_t* nsel, int64_t cap_idx, uint32_t* bits, int64_t n) {
    const int64_t r = blockIdx.x;
    const int m = nsel[r];
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        const int p = idx[r * cap_idx + i];
        if (p >= 0 && p < n) atomicOr(&bits[p >> 5], 1u << (p & 31));
    }
}

// decode positions into the half scratch [Hkv][cap][D]: those below n (bits null) or those whose bit is set; a block
// 32 positions of a KV head, a warp a position
__global__ void __launch_bounds__(256) sj_gather_k(const uint8_t* rec, const __half* rk, const __half* rv, int64_t R, const __half* sk, const __half* sv,
                                                   const int32_t* sealed, const uint32_t* bits, int64_t n, int64_t cap, __half* ok, __half* ov,
                                                   const int32_t* tflag = nullptr, const int32_t* kmap = nullptr, const int32_t* cbase = nullptr) {
    const int64_t wi = blockIdx.x;
    const int h = blockIdx.y, Hkv = gridDim.y;
    const uint32_t m = tflag ? (tflag[wi] ? 0xffffffffu : 0u) : bits ? bits[wi] : 0xffffffffu;
    if (!m) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int64_t se = SJ_S + (int64_t) *sealed * SJ_G;
    for (int b = w; b < 32; b += 8) {
        if (!((m >> b) & 1)) continue;
        const int64_t p = wi * 32 + b;
        if (p >= n) break;
        // (cbase: the set positions packed, word wi's first at cbase[wi])
        const int64_t o = cbase ? (int64_t) cbase[wi] + __popc(m & ((1u << b) - 1u)) : kmap ? (int64_t) kmap[wi] * 32 + b : p;
        __half* dk = ok + ((size_t) h * cap + o) * SJ_D + lane * 8;
        __half* dv = ov + ((size_t) h * cap + o) * SJ_D + lane * 8;
        float x[8];
        if (p < SJ_S || p >= se) {
            const __half* bk = p < SJ_S ? sk + ((size_t) h * SJ_S + p) * SJ_D : rk + ((size_t) h * R + p % R) * SJ_D;
            const __half* bv = p < SJ_S ? sv + ((size_t) h * SJ_S + p) * SJ_D : rv + ((size_t) h * R + p % R) * SJ_D;
            *(uint4*) dk = *(const uint4*) (bk + lane * 8);
            *(uint4*) dv = *(const uint4*) (bv + lane * 8);
            continue;
        }
        const int64_t g = (p - SJ_S) / SJ_G;
        const int t = (int) ((p - SJ_S) % SJ_G);
        const uint8_t* r = rec + ((size_t) g * Hkv + h) * SJ_REC;
        float s[8], z[8];
        {
            const uint32_t c = *(const uint32_t*) (r + SJ_KP + t * (SJ_D / 2) + lane * 4);
            sj_load8((const __half*) (r + SJ_KS) + lane * 8, s);
            sj_load8((const __half*) (r + SJ_KZ) + lane * 8, z);
            const float tok = __half2float(((const __half*) (r + SJ_KT))[t]);
            for (int j = 0; j < 8; ++j) x[j] = fmaf((float) ((c >> (4 * j)) & 15u), s[j], z[j]) * tok;
            sj_store8(dk, x);
        }
        {
            const uint32_t c = *(const uint32_t*) (r + SJ_VP + t * (SJ_D / 2) + lane * 4);
            sj_load8((const __half*) (r + SJ_VC) + lane * 8, s);
            const float sc = __half2float(((const __half*) (r + SJ_VS))[t]), zp = __half2float(((const __half*) (r + SJ_VZ))[t]);
            for (int j = 0; j < 8; ++j) x[j] = fmaf((float) ((c >> (4 * j)) & 15u), sc, zp) * s[j];
            sj_store8(dv, x);
        }
    }
}
}  // namespace

extern "C" {

int64_t ns_qw4_sj_rec_bytes(void) { return SJ_REC; }

// tail: the newest positions kept as half rows (llamAmpere's staging tail, 4,096), never sealed while a pass may still
// replace them (at least SJ_MARGIN)
int ns_qw4_sj_seal(ns_gpu* g, const void* rk, const void* rv, int64_t R, void* rec, int64_t ngmax, int32_t* sealed, int64_t Hkv, int64_t p0, const int64_t* p0d,
                   int64_t maxg_want, int64_t tail, void* hdr, int32_t* pmap) {
    if (tail < SJ_MARGIN) tail = SJ_MARGIN;
    SETDEV(g);
    if (R % SJ_G) return ns_fail("ns_qw4_sj_seal: a ring of whole groups");
    const size_t shm = (size_t) SJ_G * SJ_D * 2 + 12 * 256 * 4 + SJ_VP;
    static bool attr = false;
    if (!attr) {
        NS_CU(cudaFuncSetAttribute(sj_seal_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
        attr = true;
    }
    static const int iters = [] { const char* e = getenv("NS_QW4_SJ_ITERS"); return e ? atoi(e) : 16; }();
    // the most groups one call seals: a decode pass's few (a backlog after a prompt drains over the next passes), a prompt
    // pass's rows' worth (the ring holds them all)
    const int64_t maxg = maxg_want > 0 ? min(maxg_want, R / SJ_G) : R / SJ_G;
    sj_seal_k<<<dim3((unsigned) maxg, (unsigned) Hkv, 2u), 1024, shm, Q(g)>>>((const __half*) rk, (const __half*) rv, R, (uint8_t*) rec, ngmax, sealed, p0, p0d, iters, tail, (uint8_t*) hdr, pmap);
    NS_LAUNCH_CHECK();
    sj_sealed_k<<<1, 1, 0, Q(g)>>>(sealed, p0, p0d, maxg, ngmax, tail);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_sj_store(ns_gpu* g, const float* k, int64_t ks, const float* v, int64_t vs, int64_t T, int64_t Hkv, int64_t D, int64_t R, int64_t p0, const int64_t* p0d,
                    void* rk, void* rv, void* sk, void* sv) {
    if (T <= 0) return 0;
    SETDEV(g);
    if (D != SJ_D) return ns_fail("ns_qw4_sj_store: head 256");
    if (T + SJ_G + SJ_G > R) return ns_fail("ns_qw4_sj_store: more rows than the ring keeps");
    const int64_t n = T * Hkv * 32;
    sj_store_k<<<(unsigned) ((n + 255) / 256), 256, 0, Q(g)>>>(k, ks, v, vs, T, Hkv, R, p0, p0d, (__half*) rk, (__half*) rv, (__half*) sk, (__half*) sv);
    NS_LAUNCH_CHECK();
    return 0;
}

// the tiles the rows' selections name (positions below n): tflag, kmap [ceil(n / 32)], the count on the device
int ns_qw4_sj_tiles(ns_gpu* g, const int32_t* idx, const int32_t* nsel, int64_t cap_idx, int64_t T, int64_t n, int32_t* tflag, int32_t* kmap, int32_t* count) {
    if (T <= 0 || n <= 0) return 0;
    SETDEV(g);
    const int64_t nt = (n + 31) / 32;
    NS_CU(cudaMemsetAsync(tflag, 0, (size_t) nt * 4, Q(g)));
    sj_tmark_k<<<(unsigned) T, 256, 0, Q(g)>>>(idx, nsel, cap_idx, tflag, n);
    NS_LAUNCH_CHECK();
    sj_tscan_k<<<1, 1024, 0, Q(g)>>>(tflag, kmap, nt, count);
    NS_LAUNCH_CHECK();
    return 0;
}

// llamAmpere's compact prefill (fattn-sjkvarn-compact): the union u of the rows' selected positions (below n), each
// word's first packed slot, the count C on the device, the selections renamed to the packed slots (idx2, as idx)
int ns_qw4_sj_union(ns_gpu* g, const int32_t* idx, const int32_t* nsel, int64_t cap_idx, int64_t T, int64_t n, uint32_t* u, int32_t* cbase, int32_t* count,
                    int32_t* idx2) {
    if (T <= 0 || n <= 0) return 0;
    SETDEV(g);
    const int64_t nw = (n + 31) / 32;
    NS_CU(cudaMemsetAsync(u, 0, (size_t) nw * 4, Q(g)));
    sj_mark_k<<<(unsigned) T, 256, 0, Q(g)>>>(idx, nsel, cap_idx, u, n);
    NS_LAUNCH_CHECK();
    sj_uscan_k<<<1, 1024, 0, Q(g)>>>(u, cbase, nw, count);
    NS_LAUNCH_CHECK();
    sj_remap_k<<<(unsigned) T, 256, 0, Q(g)>>>(idx, nsel, cap_idx, u, cbase, idx2);
    NS_LAUNCH_CHECK();
    return 0;
}

// the union's C positions decoded packed into the half buffers [Hkv][cap][D]; rows C .. cap zero
int ns_qw4_sj_gather_union(ns_gpu* g, const void* rec, const void* rk, const void* rv, int64_t R, const void* sk, const void* sv, const int32_t* sealed,
                           int64_t Hkv, const uint32_t* u, const int32_t* cbase, int64_t n, int64_t C, int64_t cap, void* ok, void* ov) {
    if (n <= 0) return 0;
    SETDEV(g);
    for (int64_t h = 0; h < Hkv; ++h)
        if (cap > C) {
            NS_CU(cudaMemsetAsync((__half*) ok + ((size_t) h * cap + C) * SJ_D, 0, (size_t) (cap - C) * SJ_D * 2, Q(g)));
            NS_CU(cudaMemsetAsync((__half*) ov + ((size_t) h * cap + C) * SJ_D, 0, (size_t) (cap - C) * SJ_D * 2, Q(g)));
        }
    const int64_t nw = (n + 31) / 32;
    sj_gather_k<<<dim3((unsigned) nw, (unsigned) Hkv), 256, 0, Q(g)>>>((const uint8_t*) rec, (const __half*) rk, (const __half*) rv, R, (const __half*) sk,
                                                                     (const __half*) sv, sealed, u, n, cap, (__half*) ok, (__half*) ov, nullptr, nullptr, cbase);
    NS_LAUNCH_CHECK();
    return 0;
}

// the flagged tiles decoded into the half buffers [Hkv][cap][D] at their slots
int ns_qw4_sj_gather_tiles(ns_gpu* g, const void* rec, const void* rk, const void* rv, int64_t R, const void* sk, const void* sv, const int32_t* sealed,
                           int64_t Hkv, const int32_t* tflag, const int32_t* kmap, int64_t n, int64_t cap, void* ok, void* ov) {
    if (n <= 0) return 0;
    SETDEV(g);
    const int64_t nt = (n + 31) / 32;
    sj_gather_k<<<dim3((unsigned) nt, (unsigned) Hkv), 256, 0, Q(g)>>>((const uint8_t*) rec, (const __half*) rk, (const __half*) rv, R, (const __half*) sk,
                                                                     (const __half*) sv, sealed, nullptr, n, cap, (__half*) ok, (__half*) ov, tflag, kmap);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_sj_rot(ns_gpu* g, float* x, int64_t rs, int64_t T, int64_t H) {
    if (T <= 0) return 0;
    SETDEV(g);
    const int64_t n = T * H * 32;
    sj_rot_k<<<(unsigned) ((n + 255) / 256), 256, 0, Q(g)>>>(x, rs, T, H);
    NS_LAUNCH_CHECK();
    return 0;
}

// idx null: positions [0, n); else the positions the rows' selections name (bits: (n + 31) / 32 words of scratch)
int ns_qw4_sj_gather(ns_gpu* g, const void* rec, const void* rk, const void* rv, int64_t R, const void* sk, const void* sv, const int32_t* sealed, int64_t Hkv,
                     const int32_t* idx, const int32_t* nsel, int64_t cap_idx, int64_t T, uint32_t* bits, int64_t n, int64_t cap, void* ok, void* ov) {
    if (n <= 0) return 0;
    SETDEV(g);
    if (n > cap) return ns_fail("ns_qw4_sj_gather: past the scratch");
    const int64_t nw = (n + 31) / 32;
    if (idx) {
        NS_CU(cudaMemsetAsync(bits, 0, (size_t) nw * 4, Q(g)));
        sj_mark_k<<<(unsigned) T, 256, 0, Q(g)>>>(idx, nsel, cap_idx, bits, n);
        NS_LAUNCH_CHECK();
    }
    sj_gather_k<<<dim3((unsigned) nw, (unsigned) Hkv), 256, 0, Q(g)>>>((const uint8_t*) rec, (const __half*) rk, (const __half*) rv, R, (const __half*) sk,
                                                                     (const __half*) sv, sealed, idx ? bits : nullptr, n, cap, (__half*) ok, (__half*) ov);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"

// ---- the hyper-connection read in two launches, for decode and verify rows (Q8_0 gate [n_out][4 x 2048] and up
// [4 x 2048][256]; n_out = 256 or 260 with the injection rows)
// hc2_gate_k: grid (row blocks of 8, 8192 / CHK chunks); a warp its own row's CHK columns, copied (cp.async) in 4
// groups each computed as it lands; the chunk's activations x * norm weight staged once a block (loaded before the
// weights are asked for). Writes part [T][nch][n_out] (the chunk's dot, not yet scaled by the stream's rms) and,
// row block 0, ssq [T][nch] (the chunk's sum of squares). No finish: hc2_up_k sums them.
__device__ __forceinline__ void hc2_cp16(void* s, const void* g) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(g));
}
__device__ __forceinline__ void hc2_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void hc2_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// 4 Q8_0 weights at p + 2 + o (2-byte aligned) of the block at p
__device__ __forceinline__ float4 hc2_w4(const uint8_t* p, int o) {
    const float d = __half2float(*(const __half*) p);
    const uint16_t v0 = *(const uint16_t*) (p + 2 + o), v1 = *(const uint16_t*) (p + 4 + o);
    return make_float4(d * (float) (int8_t) (v0 & 0xFF), d * (float) (int8_t) (v0 >> 8), d * (float) (int8_t) (v1 & 0xFF), d * (float) (int8_t) (v1 >> 8));
}
__device__ unsigned hc2_cnt[64];
template <int R, int CHK, bool FIN>
__global__ void __launch_bounds__(256) hc2_gate_k(const uint8_t* __restrict__ w, const float* __restrict__ x, const float* __restrict__ nw, float* __restrict__ part,
                                                  float* __restrict__ ssq, int n_out, int T, float* __restrict__ low, int ls, float* __restrict__ ip, int ni, int split, float s, float eps) {
    constexpr int SEG = CHK / 32 * 34, RS = 8192 / 32 * 34, NJ = CHK / 128, JG = NJ / 4;
    __shared__ __align__(16) uint8_t wsm[8 * SEG];
    __shared__ __align__(16) float xs[R][CHK];
    __shared__ float red[8][R];
    const int rb = blockIdx.x, ch = blockIdx.y, nch = gridDim.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int NV = (R * CHK / 4 + 255) / 256;
    float4 xv[NV], nv[NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        const int i = tid + k * 256, t = i / (CHK / 4), c4 = (i % (CHK / 4)) * 4;
        if (t < T) { xv[k] = *(const float4*) (x + (int64_t) t * 8192 + ch * CHK + c4); nv[k] = __ldg((const float4*) (nw + ch * CHK + c4)); }
    }
    const int r = rb * 8 + warp;
    const uint8_t* src = w + (int64_t) (r < n_out ? r : n_out - 1) * RS + ch * SEG;
    uint8_t* dst = wsm + warp * SEG;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int lo = 136 * q * JG / 16, hi = (136 * (q + 1) * JG + 15) / 16;
        for (int i = lo + lane; i < hi; i += 32) hc2_cp16(dst + i * 16, src + i * 16);
        hc2_commit();
    }
    float ss[R];
#pragma unroll
    for (int t = 0; t < R; ++t) ss[t] = 0.0f;
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        const int i = tid + k * 256, t = i / (CHK / 4), c4 = (i % (CHK / 4)) * 4;
        if (t < T) {
            *(float4*) &xs[t][c4] = make_float4(xv[k].x * nv[k].x, xv[k].y * nv[k].y, xv[k].z * nv[k].z, xv[k].w * nv[k].w);
            const float q = xv[k].x * xv[k].x + xv[k].y * xv[k].y + xv[k].z * xv[k].z + xv[k].w * xv[k].w;
#pragma unroll
            for (int tt = 0; tt < R; ++tt)
                if (tt == t) ss[tt] += q;
        }
    }
    if (FIN || rb == 0) {
#pragma unroll
        for (int t = 0; t < R; ++t) {
            const float v = warp_sum(ss[t]);
            if (lane == 0) red[warp][t] = v;
        }
    }
    __syncthreads();
    // (FIN: every row block its own copy of the sums, so its finish need not wait for row block 0)
    if ((FIN || rb == 0) && tid < T) {
        float v = 0.0f;
        for (int i = 0; i < 8; ++i) v += red[i][tid];
        ssq[((FIN ? (int64_t) rb * T : 0) + tid) * nch + ch] = v;
    }
    float acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q == 0) hc2_wait<3>(); else if (q == 1) hc2_wait<2>(); else if (q == 2) hc2_wait<1>(); else hc2_wait<0>();
        __syncwarp();
#pragma unroll
        for (int j = q * JG; j < (q + 1) * JG; ++j) {
            const int c = lane * 4 + 128 * j;
            const float4 wv = hc2_w4(dst + (c >> 5) * 34, c & 31);
#pragma unroll
            for (int t = 0; t < R; ++t) {
                if (t >= T) break;
                const float4 a = *(const float4*) &xs[t][c];
                acc[t] += wv.x * a.x + wv.y * a.y + wv.z * a.z + wv.w * a.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
        if (t >= T) break;
        const float v = warp_sum(acc[t]);
        if (lane == 0 && r < n_out) part[((int64_t) t * nch + ch) * n_out + r] = v;
    }
    if constexpr (FIN) {
        // the last of the row block's chunks to finish sums them (in chunk order) for its 8 rows
        __shared__ bool last;
        __shared__ float inv[R][4];
        __threadfence();
        __syncthreads();
        if (tid == 0) last = atomicAdd(hc2_cnt + rb, 1u) == (unsigned) nch - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        const int cpg = nch / 4;
        if (tid < T * 4) {
            float v = 0.0f;
            for (int k = 0; k < cpg; ++k) v += __ldcg(ssq + ((int64_t) rb * T + tid / 4) * nch + (tid % 4) * cpg + k);
            inv[tid / 4][tid % 4] = rsqrtf(v / 2048.0f + eps);
        }
        __syncthreads();
        if (tid < T * 8) {
            const int t = tid / 8, rr = rb * 8 + tid % 8;
            if (rr < n_out) {
                float v = 0.0f;
                for (int k = 0; k < nch; ++k) v += __ldcg(part + ((int64_t) t * nch + k) * n_out + rr) * inv[t][k / cpg];
                const float a = rr < split ? silu(s * v) : 2.0f * sigm(s * v);
                if (rr < 256) low[(int64_t) t * ls + rr] = a; else ip[(int64_t) t * ni + rr - 256] = a;
            }
        }
        if (tid == 0) hc2_cnt[rb] = 0;
    }
}
// hc2_up_k: a block 8 columns c, a warp one (its 4 streams' up rows, 8 lanes a stream, cp.async with a warp-local
// wait); the prologue sums the gate's chunks (each scaled by its stream's rms), its silu (2 sigmoid for the injection
// rows) into shared memory, block 0 writes them all to low [T][n_out]; then sigmoid(up . low) x the normed stream, the
// streams' mean -> out [T][os]
template <int R, bool FIN>
__global__ void __launch_bounds__(256) hc2_up_k(const uint8_t* __restrict__ w, const float* __restrict__ part, const float* __restrict__ ssq, int nch,
                                                float* __restrict__ low, int ls, float* __restrict__ ip, int ni, int n_out, const float* __restrict__ x, const float* __restrict__ nw,
                                                float* __restrict__ out, int64_t os, int T, int split, float s, float eps) {
    constexpr int RW = 272;
    __shared__ __align__(16) uint8_t wsm[8 * 4 * RW];
    __shared__ __align__(16) float lw[R][256];
    __shared__ float inv[R][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, st = lane >> 3, l8 = lane & 7;
    const int c = blockIdx.x * 8 + warp, cpg = nch / 4;
    uint8_t* dst = wsm + warp * 4 * RW;
    // the stream norms (ahead of the weights in the memory queues)
    if (tid < T * 4) {
        float v = 0.0f;
        for (int k = 0; k < cpg; ++k) v += ssq[(tid / 4) * nch + (tid % 4) * cpg + k];   // (FIN: row block 0's copy)
        inv[tid / 4][tid % 4] = rsqrtf(v / 2048.0f + eps);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = lane + 32 * k;
        if (i < 68) { const int gg = i / 17, o = (i % 17) * 16; hc2_cp16(dst + gg * RW + o, w + ((int64_t) gg * 2048 + c) * RW + o); }
    }
    hc2_commit();
    const int r = st * 2048 + c;
    const float nwr = __ldg(nw + r);
    float xr[R];
#pragma unroll
    for (int t = 0; t < R; ++t) xr[t] = t < T ? x[(int64_t) t * 8192 + r] : 0.0f;
    if constexpr (FIN) {
        for (int i = tid; i < T * 64; i += 256) {
            const int t = i / 64, c4 = (i % 64) * 4;
            const float* lp = low + (int64_t) t * ls + c4;
            *(float4*) &lw[t][c4] = make_float4(lp[0], lp[1], lp[2], lp[3]);
        }
    }
    __syncthreads();
    for (int i = tid; i < (FIN ? 0 : T * n_out); i += 256) {
        const int t = i / n_out, rr = i % n_out;
        if (rr >= 256 && blockIdx.x != 0) continue;
        const float* pp = part + (int64_t) t * nch * n_out + rr;
        float v = 0.0f;
        for (int k = 0; k < nch; ++k) v += pp[(int64_t) k * n_out] * inv[t][k / cpg];
        const float a = rr < split ? silu(s * v) : 2.0f * sigm(s * v);
        if (rr < 256) lw[t][rr] = a;
        if (blockIdx.x == 0) { if (rr < 256) low[(int64_t) t * ls + rr] = a; else ip[(int64_t) t * ni + rr - 256] = a; }
    }
    hc2_wait<0>();
    __syncthreads();
    const uint8_t* rp = dst + st * RW;
    float acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float4 wv = hc2_w4(rp + m * 34, 4 * l8);
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t >= T) break;
            const float4 a = *(const float4*) &lw[t][m * 32 + 4 * l8];
            acc[t] += wv.x * a.x + wv.y * a.y + wv.z * a.z + wv.w * a.w;
        }
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
        if (t >= T) break;
        float v = acc[t];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        float gv = sigm(v) * xr[t] * inv[t][st] * nwr;
        gv += __shfl_xor_sync(0xffffffffu, gv, 8);
        gv += __shfl_xor_sync(0xffffffffu, gv, 16);
        if (lane == 0) out[(int64_t) t * os + c] = gv * 0.25f;
    }
}
// scratch: T x nch x (n_out + 64) floats (nch 4 at T = 1, else 8)
static int hc2_launch(cudaStream_t q, const uint8_t* gw, const uint8_t* uw, const float* x, const float* nw, float* low, int ls, float* ip, int ni, float* out,
                      int64_t os, float* scratch, int n_out, int T, int split, float s, float eps, int chk_force = 0, int fin_force = -1) {
    // (A5000, 80 reads: 1 row best with 2048 columns and the sum in the up-mix; 2 to 4 rows with 1024 and the gate's
    // own finish - the up-mix's prologue reading every chunk's sums grows as rows x chunks)
    const int chk = chk_force ? chk_force : T == 1 ? 2048 : 1024;
    const bool fin = fin_force >= 0 ? fin_force : T > 1;
    const int nch = 8192 / chk, nrb = (n_out + 7) / 8;
    float* part = scratch;
    float* ssq = part + (int64_t) T * nch * n_out;   // [nrb][T][nch] with fin, else [T][nch]
    const dim3 ga((unsigned) nrb, (unsigned) nch);
#define HC2G(RR, CK, F) hc2_gate_k<RR, CK, F><<<ga, 256, 0, q>>>(gw, x, nw, part, ssq, n_out, T, low, ls, ip, ni, split, s, eps)
#define HC2GF(RR, CK) do { if (fin) HC2G(RR, CK, true); else HC2G(RR, CK, false); } while (0)
    if (chk == 2048) HC2GF(1, 2048);
    else if (chk == 1024) { if (T <= 2) HC2GF(2, 1024); else if (T <= 4) HC2GF(4, 1024); else HC2GF(8, 1024); }
    else { if (T <= 4) HC2GF(4, 512); else HC2GF(8, 512); }
#undef HC2GF
#undef HC2G
#define HC2U(RR) do { if (fin) hc2_up_k<RR, true><<<256, 256, 0, q>>>(uw, part, ssq, nch, low, ls, ip, ni, n_out, x, nw, out, os, T, split, s, eps); \
                      else hc2_up_k<RR, false><<<256, 256, 0, q>>>(uw, part, ssq, nch, low, ls, ip, ni, n_out, x, nw, out, os, T, split, s, eps); } while (0)
    if (T == 1) HC2U(1); else if (T == 2) HC2U(2); else if (T <= 4) HC2U(4); else HC2U(8);
#undef HC2U
    return 0;
}

// the hyper-connection read (hc2_*): x [T][4 x 2048] raw streams, nw [8192] the norm weight; gw Q8_0 [n_out][8192]
// (n_out 256, or 260: the injection rows), uw Q8_0 [8192][256]; mixed [T][2048]; rows < 256 of the gate's output at
// low + t ls, the injection rows at ip + t ni. T <= 4; 16-byte aligned weights and rows. scratch as hc2_launch says.
// (A5000, 80 reads in a graph: 1 row 23.3 -> 17.9 us a read, 2 rows 26.3 -> 22.3, 3: 30.6 -> 28.4, 4: 34.4 -> 32.0)
int ns_qw4_hc_read2(ns_gpu* g, const void* gw, const void* uw, const float* x, const float* nw, float* low, int64_t ls, float* ip, int64_t ni, float* mixed,
                    int64_t os, float* scratch, int64_t n_out, int64_t T, int64_t split, float s, float eps) {
    if (T < 1 || T > 4 || n_out < 256 || n_out > 512 || ((uintptr_t) gw | (uintptr_t) uw | (uintptr_t) x | (uintptr_t) nw) % 16)
        return ns_fail("ns_qw4_hc_read2: 1 to 4 rows, 256 to 512 gate rows, 16-byte aligned");
    SETDEV(g);
    hc2_launch(Q(g), (const uint8_t*) gw, (const uint8_t*) uw, x, nw, low, (int) ls, ip, (int) ni, mixed, os, scratch, (int) n_out, (int) T, (int) split, s, eps);
    NS_LAUNCH_CHECK();
    return 0;
}

// the hyper-connection read in two launches (the norm folded into the gate, see hc_gfused_k): x [T][G C] raw streams,
// nw [G C] the norm weight, gate Q8_0 [n_out][G C] (rank + injection rows), up Q8_0 [G C][256]; low [T][n_out],
// mixed [T][C]; scratch T (nch n_out + nch + G) floats (nch = G C / 512), cnt a zeroed u32 of this stream's
int ns_qw4_hc_read_fused(ns_gpu* g, const void* gw, const void* uw, const float* x, const float* nw, float* low, float* mixed, float* scratch,
                         unsigned* cnt, int64_t n_out, int64_t T, int64_t G, int64_t C, int64_t rank, int64_t split, float s, float eps) {
    if (T < 1 || T > 8 || G != 4 || rank != 256 || C != 2048 || n_out < rank) return ns_fail("ns_qw4_hc_read_fused: shape");
    SETDEV(g);
    const int64_t n_in = G * C;
    const dim3 grid((unsigned) ((n_out + HCG_ROWS - 1) / HCG_ROWS), (unsigned) (n_in / HCG_K));
    const uint8_t* w = (const uint8_t*) gw;
    if (T == 1) hc_gfused_k<1><<<grid, 256, 0, Q(g)>>>(w, x, nw, scratch, cnt, low, n_in, n_out, (int) T, (int) G, C, split, s, eps);
    else if (T <= 4) hc_gfused_k<4><<<grid, 256, 0, Q(g)>>>(w, x, nw, scratch, cnt, low, n_in, n_out, (int) T, (int) G, C, split, s, eps);
    else hc_gfused_k<8><<<grid, 256, 0, Q(g)>>>(w, x, nw, scratch, cnt, low, n_in, n_out, (int) T, (int) G, C, split, s, eps);
    const float* sc = scratch + T * (n_in / HCG_K) * n_out + T * (n_in / HCG_K);
    const unsigned nb8 = (unsigned) (C / 8);
    const uint8_t* u = (const uint8_t*) uw;
    if (T == 1) hc_upmix8_k<1><<<nb8, 256, 0, Q(g)>>>(u, low, n_out, x, n_in, mixed, C, C, (int) T, nw, sc);
    else if (T <= 4) hc_upmix8_k<4><<<nb8, 256, 0, Q(g)>>>(u, low, n_out, x, n_in, mixed, C, C, (int) T, nw, sc);
    else hc_upmix8_k<8><<<nb8, 256, 0, Q(g)>>>(u, low, n_out, x, n_in, mixed, C, C, (int) T, nw, sc);
    NS_LAUNCH_CHECK();
    return 0;
}
