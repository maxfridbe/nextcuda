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

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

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
// order), the weights the softmax over the chosen K when normalized
__global__ void route_k(const float* logits, int32_t* ids, float* w, int64_t T, int64_t E, int64_t K, int norm) {
    const int64_t t = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    const int lane = threadIdx.x % WS;
    if (t >= T) return;
    const float* l = logits + t * E;
    float v[32];
    const int per = (int) ((E + WS - 1) / WS);
    float mx = -INFINITY;
    for (int i = 0; i < per; ++i) {
        const int64_t e = lane + (int64_t) i * WS;
        v[i] = e < E ? l[e] : -INFINITY;
        mx = fmaxf(mx, v[i]);
    }
    mx = warp_max(mx);
    float total = 0.0f;
    for (int i = 0; i < per; ++i) total += (lane + (int64_t) i * WS < E) ? expf(v[i] - mx) : 0.0f;
    total = warp_sum(total);
    float chosen_sum = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        // the largest left, the lowest index on a tie
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = 0; i < per; ++i) {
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
        if ((bi % WS) == lane) v[bi / WS] = -INFINITY;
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
// UE4M3: (8 + m) 2^(e - 10), subnormal m 2^-9; 0x7F (NaN) as 0
__device__ __forceinline__ float ue4m3_calc(uint32_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int e = (int) ((x >> 3) & 0xFu), m = (int) (x & 7u);
    return e == 0 ? ldexpf((float) m, -9) : ldexpf((float) (8 + m), e - 10);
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
                            int64_t n, int64_t K, int32_t* counts) {
    const int64_t p = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (p >= n) return;
    const int32_t e = ids[p];
    ptrs[p] = (const void*) table[e];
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
__global__ void ring_post_k(const int32_t* ids, const float* w, const float* x, uint8_t* dst, int64_t n, int64_t nx, uint32_t* posted, uint32_t seq) {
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
        *(volatile uint32_t*) posted = seq;
    }
}

// one thread: until done says seq (done = seq << 1 | the CPU had work), or abort, or ~10 s (a lost host thread: the
// pass goes on and the host reports it); whether there is CPU work into has (device memory, for the finish)
__global__ void ring_wait_k(const uint32_t* done, const uint32_t* abort, uint32_t seq, int32_t* has) {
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
__global__ void idx_compress_k(const float* raw, float* ck, const float* w, int64_t g0, int64_t gsz, int64_t d, float eps, int64_t n_rot,
                               float theta, const int64_t* p0d = nullptr, int64_t T = 0) {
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
        for (int64_t r = 0; r < gsz; ++r) s += raw[(gi * gsz + r) * d + i];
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
            const float ang = pos * powf(theta, -2.0f * (float) p / (float) n_rot);
            const float cs = cosf(ang), sn = sinf(ang);
            v = i < half ? m[i] * cs - m[i + half] * sn : m[i] * cs + m[i - half] * sn;
        }
        ck[gi * d + i] = v;
    }
}

// a warp a (row, group): sum over heads of relu(q_h . ck_g) / sqrt(d)
__global__ void idx_scores_k(const float* q, int64_t qs, const float* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t p0,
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
        for (int64_t i = lane; i < d; i += WS) a += q[t * qs + h * d + i] * ck[gi * d + i];
        a = warp_sum(a);
        total += fmaxf(a, 0.0f);
    }
    if (lane == 0) s[t * ng + gi] = total / sqrtf((float) d);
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
                                                         const int32_t* nsel, int64_t cap_idx, float* out, int64_t Hq, int64_t Hkv, int64_t cap) {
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
    for (int j = wp; j < n; j += nw) {
        const uint4 kv = *reinterpret_cast<const uint4*>(kb + (int64_t) id[j] * D + lane * 8);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kv);
        float k8[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(k2[e]); k8[2 * e] = f.x; k8[2 * e + 1] = f.y; }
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
        const float v = __half2float(vb[(int64_t) id[j] * D + i]);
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
                                                           int64_t cap, int per_max) {
    constexpr int D = 256;
    extern __shared__ float sps_sm[];
    __shared__ float2 mls[SPG_MAX];
    const int G = (int) (Hq / Hkv);
    float* qsh = sps_sm;           // [G][D]
    float* sc = sps_sm + G * D;    // [G][per_max]
    int* ids = (int*) (sc + G * per_max);   // [per_max] the block's key positions (the value loop's loads issued 8 at once)
    const int s = blockIdx.x % SPS;
    const int64_t tk = blockIdx.x / SPS, t = tk / Hkv, kvh = tk % Hkv;
    const int n = nsel[t], per = (n + SPS - 1) / SPS, j0 = s * per, cnt = max(0, min(n, j0 + per) - j0);
    const int32_t* id = idx + t * cap_idx + j0;
    const __half* kb = kc + kvh * cap * D;
    const __half* vb = vc + kvh * cap * D;
    const int lane = threadIdx.x % WS, wp = threadIdx.x / WS, nw = blockDim.x / WS;
    for (int i = threadIdx.x; i < G * D; i += blockDim.x) qsh[i] = q[t * qs + (kvh * G + i / D) * D + i % D];
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) ids[j] = id[j];
    __syncthreads();
    const float scale = rsqrtf((float) D);
    // the G heads' query slices in registers (read once; from shared memory, a lane's 8 consecutive floats were an 8-way
    // bank conflict every key), the G dot products reduced together (their shuffles interleaved, not G chains in a row)
    float qr[SPG_MAX][8];
#pragma unroll
    for (int hh = 0; hh < SPG_MAX; ++hh)
#pragma unroll
        for (int e = 0; e < 8; ++e) qr[hh][e] = hh < G ? qsh[hh * D + lane * 8 + e] : 0.0f;
    for (int j = wp; j < cnt; j += nw) {
        const uint4 kv = *reinterpret_cast<const uint4*>(kb + (int64_t) ids[j] * D + lane * 8);
        const __half2* k2 = reinterpret_cast<const __half2*>(&kv);
        float k8[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(k2[e]); k8[2 * e] = f.x; k8[2 * e + 1] = f.y; }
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
    float acc[SPG_MAX] = {};
    // 8 keys' values loaded before their sums: one key at a time, each load waited for in turn, was most of the kernel
    int j = 0;
    for (; j + 8 <= cnt; j += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = __half2float(vb[(int64_t) ids[j + u] * D + i]);
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int hh = 0; hh < SPG_MAX; ++hh)
                if (hh < G) acc[hh] += sc[hh * per_max + j + u] * v[u];
    }
    for (; j < cnt; ++j) {
        const float v = __half2float(vb[(int64_t) ids[j] * D + i]);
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
        const float d = __half2float(__ushort_as_half((uint16_t) (b[208] | (b[209] << 8))));
        const float dl = d * (float) (int8_t) b[192 + 8 * n + l0 / 16 + 2 * q];
        const uint8_t* ql = b + 64 * n + 32 * (q & 1) + l0;
        const uint8_t* qh = b + 128 + 32 * n + l0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int lo = q < 2 ? (ql[e] & 15) : (ql[e] >> 4);
            const int hi = (qh[e] >> (2 * q)) & 3;
            w[e] = dl * (float) ((lo | (hi << 4)) - 32);
        }
    } else if constexpr (TY == 2) {
        // Q4_0 (ggml's): a block of 32 is a half d and 16 bytes, value j the low nibble of qs[j] (j < 16) or the high one
        // of qs[j - 16], (q - 8) d; 8 values at i % 32 in {0, 8, 16, 24}
        const uint8_t* p = row + (i / 32) * 18;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) p));
        const int k = (int) (i % 32), sh = k >= 16 ? 4 : 0;
        const uint16_t* q = (const uint16_t*) (p + 2 + (k % 16));   // 2-byte aligned
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t v = q[j];
            w[2 * j] = d * (float) (((v >> sh) & 15) - 8);
            w[2 * j + 1] = d * (float) (((v >> (8 + sh)) & 15) - 8);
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
__device__ __forceinline__ float mv_ep(float v, int64_t r, int64_t split, float s) {
    if (split < 0) return v;
    return r < split ? silu(s * v) : 2.0f * sigm(s * v);
}

template <int TY, int R>
__global__ void mv_warp_k(const uint8_t* w, const float* x, float* y, int64_t n_in, int64_t n_out, int T, int64_t split = -1, float es = 1.0f) {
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
        if (lane == 0) y[(int64_t) t * n_out + r] = mv_ep(v, r, split, es);
    }
}

template <int TY, int R>
__global__ void mv_split_k(const uint8_t* w, const float* x, float* y, int64_t n_in, int64_t n_out, int T, int64_t split = -1, float es = 1.0f) {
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
        y[(int64_t) threadIdx.x * n_out + r] = mv_ep(v, r, split, es);
    }
}

// as mv_split_k for RO output rows a block: each step's activations read once (from L2) for all RO rows - at T > 1
// mv_split_k's blocks each read all T rows of x, the reads, not the weights, the bound (Q8_0 HC 8192 -> 260: 9.8 us at
// T=1, 24.2 at T=4)
template <int TY, int R, int RO>
__global__ void mv_split_ro_k(const uint8_t* w, const float* x, float* y, int64_t n_in, int64_t n_out, int T, int64_t split, float es) {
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
            y[(int64_t) t * n_out + r0 + o] = mv_ep(v, r0 + o, split, es);
        }
    }
}

template <int TY>
int mv_launch(ns_gpu* g, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split = -1, float es = 1.0f) {
    const uint8_t* wb = (const uint8_t*) w;
    const int t = (int) T;
    // few rows, long ones: a block a row; else a warp a row
    if (n_out < 2048 && n_in >= 2048) {
        static const int ro = getenv("NS_QW4_MV_RO") ? atoi(getenv("NS_QW4_MV_RO")) : 2;
        if (T == 1) mv_split_k<TY, 1><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 4 && ro == 4) mv_split_ro_k<TY, 4, 4><<<(unsigned) ((n_out + 3) / 4), 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 4 && ro == 2) mv_split_ro_k<TY, 4, 2><<<(unsigned) ((n_out + 1) / 2), 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 4) mv_split_k<TY, 4><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 8 && ro == 2) mv_split_ro_k<TY, 8, 2><<<(unsigned) ((n_out + 1) / 2), 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 8) mv_split_k<TY, 8><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else mv_split_k<TY, 16><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
    } else {
        const unsigned nb = blocks(n_out, 8);
        if (T == 1) mv_warp_k<TY, 1><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 4) mv_warp_k<TY, 4><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 8) mv_warp_k<TY, 8><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else mv_warp_k<TY, 16><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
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
__global__ void mv_ep_k(float* y, int64_t n_out, int64_t n, int64_t split, float s) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) y[i] = mv_ep(y[i], i % n_out, split, s);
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
        default: return mv_launch<8>(g, w, x, y, n_in, n_out, T, split, s);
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
    route_k<<<blocks(T, 4), 4 * WS, 0, Q(g)>>>(logits, ids, w, T, E, K, norm);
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
    if (shm > 48 * 1024) NS_CU(cudaFuncSetAttribute(moe_gate_up_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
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
    if (shm > 48 * 1024) NS_CU(cudaFuncSetAttribute(moe_down_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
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

int ns_qw4_ring_post(ns_gpu* g, const int32_t* ids, const float* w, const float* x, void* dst, int64_t n, int64_t nx, uint32_t* posted, uint32_t seq) {
    SETDEV(g);
    ring_post_k<<<1, 256, 0, Q(g)>>>(ids, w, x, (uint8_t*) dst, n, nx, posted, seq);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_ring_wait(ns_gpu* g, const uint32_t* done, const uint32_t* abort, uint32_t seq, int32_t* has) {
    SETDEV(g);
    ring_wait_k<<<1, 1, 0, Q(g)>>>(done, abort, seq, has);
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

int ns_qw4_argmax(ns_gpu* g, const float* x, int64_t T, int64_t n, int* out) {
    if (T <= 0) return 0;
    SETDEV(g);
    argmax_k<<<(unsigned) T, 1024, 0, Q(g)>>>(x, n, out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_compress(ns_gpu* g, const float* raw, float* ck, const float* w, int64_t g0, int64_t g1, int64_t gsz, int64_t d, float eps,
                        int64_t n_rot, float theta) {
    if (g1 <= g0) return 0;
    if (d > 512) return ns_fail("ns_qw4_idx_compress: heads of at most 512");
    SETDEV(g);
    idx_compress_k<<<(unsigned) (g1 - g0), 128, 0, Q(g)>>>(raw, ck, w, g0, gsz, d, eps, n_rot, theta);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_scores(ns_gpu* g, const float* q, int64_t qs, const float* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t p0,
                      int64_t gsz) {
    if (T <= 0 || ng <= 0) return 0;
    SETDEV(g);
    idx_scores_k<<<blocks(T * ng, 8), 8 * WS, 0, Q(g)>>>(q, qs, ck, s, T, Hi, d, ng, p0, gsz);
    NS_LAUNCH_CHECK();
    return 0;
}

// the indexer's steps at the device position *p0d (+ p0): a replayed graph's (ng: a bucket's groups, the scores' row
// stride; the groups past a row's complete ones scored -inf and never taken)
int ns_qw4_idx_compress_dp(ns_gpu* g, const float* raw, float* ck, const float* w, int64_t T, int64_t gsz, int64_t d, float eps, int64_t n_rot,
                           float theta, const int64_t* p0d) {
    if (T <= 0) return 0;
    if (d > 512) return ns_fail("ns_qw4_idx_compress_dp: heads of at most 512");
    SETDEV(g);
    idx_compress_k<<<(unsigned) ((T + gsz - 1) / gsz + 1), 128, 0, Q(g)>>>(raw, ck, w, 0, gsz, d, eps, n_rot, theta, p0d, T);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_scores_dp(ns_gpu* g, const float* q, int64_t qs, const float* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t gsz,
                         const int64_t* p0d) {
    if (T <= 0 || ng <= 0) return 0;
    SETDEV(g);
    idx_scores_k<<<blocks(T * ng, 8), 8 * WS, 0, Q(g)>>>(q, qs, ck, s, T, Hi, d, ng, 0, gsz, p0d);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_select_dp(ns_gpu* g, const float* s, int32_t* idx, int32_t* n, int64_t T, int64_t ng, int64_t k, int64_t gsz, int64_t cap_idx,
                         const int64_t* p0d) {
    if (T <= 0) return 0;
    if (cap_idx < k * gsz + gsz - 1) return ns_fail("ns_qw4_idx_select_dp: room for k groups and a tail");
    SETDEV(g);
    static const bool old_sel = getenv("NS_QW4_SELECT_OLD") && atoi(getenv("NS_QW4_SELECT_OLD")) != 0;
    if (old_sel) idx_select_old_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, 0, gsz, cap_idx, p0d);
    else idx_select_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, 0, gsz, cap_idx, p0d);
    NS_LAUNCH_CHECK();
    return 0;
}

// n floats of src into dst at row *p0d (rows of `row` floats)
__global__ void copy_at_k(float* dst, const float* src, int64_t n, int64_t row, const int64_t* p0d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[*p0d * row + i] = src[i];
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

int ns_qw4_idx_select(ns_gpu* g, const float* s, int32_t* idx, int32_t* n, int64_t T, int64_t ng, int64_t k, int64_t p0, int64_t gsz, int64_t cap_idx,
                      void*) {
    if (T <= 0) return 0;
    if (cap_idx < k * gsz + gsz - 1) return ns_fail("ns_qw4_idx_select: room for k groups and a tail");
    SETDEV(g);
    static const bool old_sel = getenv("NS_QW4_SELECT_OLD") && atoi(getenv("NS_QW4_SELECT_OLD")) != 0;
    if (old_sel) idx_select_old_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, p0, gsz, cap_idx);
    else idx_select_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, p0, gsz, cap_idx);
    NS_LAUNCH_CHECK();
    return 0;
}


int ns_qw4_qsa_mask(ns_gpu* g, const int32_t* idx, const int32_t* nsel, int64_t cap, int64_t T, int64_t mw, uint32_t* mask, int32_t* live, int32_t* nlive) {
    if (T <= 0) return 0;
    SETDEV(g);
    if (mw * 4 > 48 * 1024) return ns_fail("ns_qw4_qsa_mask: a mask row past 48 KiB");
    qsa_mask_k<<<(unsigned) T, 256, (size_t) mw * 4, Q(g)>>>(idx, nsel, cap, mw, mask);
    NS_LAUNCH_CHECK();
    qsa_live_k<<<(unsigned) ((T + 15) / 16), 32, 0, Q(g)>>>(mask, T, mw, live, nlive);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_sparse_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* idx, const int32_t* n, int64_t cap_idx,
                       float* out, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap) {
    if (T <= 0) return 0;
    SETDEV(g);
    // the grouped kernel (a block a KV head) when it applies and fits shared memory; NS_QW4_SPARSE_V1=1: the one above
    static const bool v1 = [] { const char* e = getenv("NS_QW4_SPARSE_V1"); return e && atoi(e) != 0; }();
    const int64_t G = Hkv > 0 ? Hq / Hkv : 0;
    const size_t shg = (size_t) (G * D + G * cap_idx) * sizeof(float);
    int dev_max = 0;
    cudaDeviceGetAttribute(&dev_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, g->dev);
    // decode / verify rows: the split kernel (NS_QW4_SPARSE_SPLIT=0: off), its partials in a device scratch made on a
    // first call outside a graph capture (during one: the grouped kernel)
    static const bool split_off = [] { const char* e = getenv("NS_QW4_SPARSE_SPLIT"); return e && atoi(e) == 0; }();
    const int per_max = (int) ((cap_idx + SPS - 1) / SPS);
    const size_t need = (size_t) (T * Hkv * SPS * G) * (256 * 4 + 8);
    const size_t shs = (size_t) (G * 256 + G * per_max + per_max) * sizeof(float);
    void* scr = nullptr;
    const bool split = !v1 && !split_off && D == 256 && G >= 1 && G <= SPG_MAX && Hq % Hkv == 0 && T <= 8 && need <= SCR_BYTES[1] && shs <= 48 * 1024 &&
                       (scr = decode_scratch(g, 1)) != nullptr;
    if (split) {
        float* part = (float*) scr;
        float2* ml = (float2*) (part + (size_t) (T * Hkv * SPS * G) * 256);
        sparse_attn_split_k<<<(unsigned) (T * Hkv * SPS), 256, shs, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, part, ml, Hq,
                                                                             Hkv, cap, per_max);
        sparse_combine_k<<<(unsigned) (T * Hq), 256, 0, Q(g)>>>(part, ml, out, Hq, Hkv);
        NS_LAUNCH_CHECK();
    } else if (!v1 && D == 256 && G >= 1 && G <= SPG_MAX && Hq % Hkv == 0 && shg <= (size_t) dev_max) {
        if (shg > 48 * 1024) NS_CU(cudaFuncSetAttribute(sparse_attn_gqa_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shg));
        sparse_attn_gqa_k<<<(unsigned) (T * Hkv), 512, shg, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, out, Hq, Hkv, cap);
        NS_LAUNCH_CHECK();
    }
    if (split || (!v1 && D == 256 && G >= 1 && G <= SPG_MAX && Hq % Hkv == 0 && shg <= (size_t) dev_max)) {
        // NS_QW4_SPARSE_CHECK=1 (a check): the per-head kernel too, the largest difference printed
        static const bool chk = [] { const char* e = getenv("NS_QW4_SPARSE_CHECK"); return e && atoi(e) != 0; }();
        if (chk) {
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
    const size_t shm = (size_t) cap_idx * sizeof(float);
    if (shm > 48 * 1024) NS_CU(cudaFuncSetAttribute(sparse_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
    sparse_attn_k<<<(unsigned) (T * Hq), 256, shm, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, out, Hq, Hkv, D, cap);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
