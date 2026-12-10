// qw4.cu: the qwen4 engine's own kernels (qw4.h) - Qwen4-35B-A3B's pieces no other engine has: the hyper-connections,
// the per-layer n-gram embedding's gate and dilated convolution, the softmax router and the NVFP4 experts through a
// table of addresses (so an expert may sit in VRAM or in page-locked host memory the GPU reads over PCIe), the
// DeltaNet's sigmoid output gate, and the QSA indexer (its compressed keys, scores, selection and the attention over
// the selected keys). Written from transformers' modeling_qwen4_moe.py (the formulas are quoted beside each kernel);
// the NVFP4 block layout is ggml's (= Basalt's experts section). Nothing vendored.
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
// ppos (nullable): the groups' first cells' M-RoPE positions [3][g1 - g0] (a picture's): pair k turns by section k % 3
__global__ void idx_compress_k(const float* raw, float* ck, const float* w, int64_t g0, int64_t gsz, int64_t d, float eps, int64_t n_rot,
                               float theta, const int32_t* ppos, int64_t ng) {
    __shared__ float sh[32];
    __shared__ float m[512];
    const int64_t gi = g0 + blockIdx.x;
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
            const float at = ppos ? (float) ppos[(p % 3) * ng + blockIdx.x] : pos;
            const float ang = at * powf(theta, -2.0f * (float) p / (float) n_rot);
            const float cs = cosf(ang), sn = sinf(ang);
            v = i < half ? m[i] * cs - m[i + half] * sn : m[i] * cs + m[i - half] * sn;
        }
        ck[gi * d + i] = v;
    }
}

// a warp a (row, group): sum over heads of relu(q_h . ck_g) / sqrt(d)
__global__ void idx_scores_k(const float* q, int64_t qs, const float* ck, float* s, int64_t T, int64_t Hi, int64_t d, int64_t ng, int64_t p0,
                             int64_t gsz) {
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
__global__ void idx_select_k(const float* s, int32_t* idx, int32_t* nout, int64_t ng, int64_t k, int64_t p0, int64_t gsz, int64_t cap_idx) {
    __shared__ float sh[32];
    __shared__ int base;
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
    return TY == 30 ? n * 2 : TY == 0 ? n * 4 : TY == 14 ? n / 256 * 210 : n / 32 * 34;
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

template <int TY>
int mv_launch(ns_gpu* g, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split = -1, float es = 1.0f) {
    const uint8_t* wb = (const uint8_t*) w;
    const int t = (int) T;
    // few rows, long ones: a block a row; else a warp a row
    if (n_out < 2048 && n_in >= 2048) {
        if (T == 1) mv_split_k<TY, 1><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 4) mv_split_k<TY, 4><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else mv_split_k<TY, 16><<<(unsigned) n_out, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
    } else {
        const unsigned nb = blocks(n_out, 8);
        if (T == 1) mv_warp_k<TY, 1><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else if (T <= 4) mv_warp_k<TY, 4><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
        else mv_warp_k<TY, 16><<<nb, 256, 0, Q(g)>>>(wb, x, y, n_in, n_out, t, split, es);
    }
    NS_LAUNCH_CHECK();
    return 0;
}

// the hyper-connection read's second half for one row: mixed[c] = mean over s of sigmoid(U[s C + c] . low) x
// nrm[s C + c], U the up matrix [G C][rank]; a block a column c, a warp a stream
template <int TY>
__global__ void hc_upmix_k(const uint8_t* w, const float* low, const float* nrm, float* out, int64_t C, int64_t rank, int G) {
    __shared__ float part[8];
    const int64_t c = blockIdx.x;
    const int s = threadIdx.x / WS, lane = threadIdx.x % WS;
    constexpr int S = 8;
    float acc[1] = {0.0f};
    if (s < G) {
        const int64_t r = (int64_t) s * C + c;
        mv_part<TY, 1>(w + r * mv_row_bytes<TY>(rank), low, rank, 1, (int64_t) lane * S, (int64_t) WS * S, acc);
        const float v = warp_sum(acc[0]);
        if (lane == 0) part[s] = sigm(v) * nrm[r];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int i = 0; i < G; ++i) m += part[i];
        out[c] = m / (float) G;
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


}  // namespace

extern "C" {

int ns_qw4_mv_supported(int type, int64_t n_in) {
    return (type == 0 || type == 30) ? n_in % 8 == 0 : type == 8 ? n_in % 32 == 0 : type == 14 ? n_in % 256 == 0 : 0;
}

int ns_qw4_mv(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T) {
    if (T <= 0 || n_out <= 0) return 0;
    if (T > 16 || !ns_qw4_mv_supported(type, n_in)) return ns_fail("ns_qw4_mv: F32 / BF16 / Q8_0 / Q6_K rows, at most 16 inputs");
    SETDEV(g);
    switch (type) {
        case 0: return mv_launch<0>(g, w, x, y, n_in, n_out, T);
        case 30: return mv_launch<30>(g, w, x, y, n_in, n_out, T);
        case 14: return mv_launch<14>(g, w, x, y, n_in, n_out, T);
        default: return mv_launch<8>(g, w, x, y, n_in, n_out, T);
    }
}

int ns_qw4_mv_ep(ns_gpu* g, int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t T, int64_t split, float s) {
    if (T <= 0 || n_out <= 0) return 0;
    if (T > 16 || !ns_qw4_mv_supported(type, n_in)) return ns_fail("ns_qw4_mv_ep: F32 / BF16 / Q8_0 / Q6_K rows, at most 16 inputs");
    SETDEV(g);
    switch (type) {
        case 0: return mv_launch<0>(g, w, x, y, n_in, n_out, T, split, s);
        case 30: return mv_launch<30>(g, w, x, y, n_in, n_out, T, split, s);
        case 14: return mv_launch<14>(g, w, x, y, n_in, n_out, T, split, s);
        default: return mv_launch<8>(g, w, x, y, n_in, n_out, T, split, s);
    }
}

int ns_qw4_hc_upmix(ns_gpu* g, int type, const void* w, const float* low, const float* nrm, float* out, int64_t C, int64_t rank, int64_t G) {
    if (G > 8 || !ns_qw4_mv_supported(type, rank)) return ns_fail("ns_qw4_hc_upmix: at most 8 streams, rows the decode products take");
    SETDEV(g);
    const unsigned nb = (unsigned) C, nt = (unsigned) (G * WS);
    const uint8_t* wb = (const uint8_t*) w;
    switch (type) {
        case 0: hc_upmix_k<0><<<nb, nt, 0, Q(g)>>>(wb, low, nrm, out, C, rank, (int) G); break;
        case 30: hc_upmix_k<30><<<nb, nt, 0, Q(g)>>>(wb, low, nrm, out, C, rank, (int) G); break;
        case 14: hc_upmix_k<14><<<nb, nt, 0, Q(g)>>>(wb, low, nrm, out, C, rank, (int) G); break;
        default: hc_upmix_k<8><<<nb, nt, 0, Q(g)>>>(wb, low, nrm, out, C, rank, (int) G); break;
    }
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
    idx_compress_k<<<(unsigned) (g1 - g0), 128, 0, Q(g)>>>(raw, ck, w, g0, gsz, d, eps, n_rot, theta, nullptr, g1 - g0);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_idx_compress_pos(ns_gpu* g, const float* raw, float* ck, const float* w, int64_t g0, int64_t g1, int64_t gsz, int64_t d, float eps,
                            int64_t n_rot, float theta, const int32_t* ppos) {
    if (g1 <= g0) return 0;
    if (d > 512 || !ppos) return ns_fail("ns_qw4_idx_compress_pos: heads of at most 512, the positions given");
    SETDEV(g);
    idx_compress_k<<<(unsigned) (g1 - g0), 128, 0, Q(g)>>>(raw, ck, w, g0, gsz, d, eps, n_rot, theta, ppos, g1 - g0);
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

size_t ns_qw4_idx_select_scratch(int64_t, int64_t) {
    return 0;
}

int ns_qw4_idx_select(ns_gpu* g, const float* s, int32_t* idx, int32_t* n, int64_t T, int64_t ng, int64_t k, int64_t p0, int64_t gsz, int64_t cap_idx,
                      void*) {
    if (T <= 0) return 0;
    if (cap_idx < k * gsz + gsz - 1) return ns_fail("ns_qw4_idx_select: room for k groups and a tail");
    SETDEV(g);
    idx_select_k<<<(unsigned) T, 1024, 0, Q(g)>>>(s, idx, n, ng, k, p0, gsz, cap_idx);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_qw4_sparse_attn(ns_gpu* g, const float* q, int64_t qs, const void* kc, const void* vc, const int32_t* idx, const int32_t* n, int64_t cap_idx,
                       float* out, int64_t T, int64_t Hq, int64_t Hkv, int64_t D, int64_t cap) {
    if (T <= 0) return 0;
    SETDEV(g);
    const size_t shm = (size_t) cap_idx * sizeof(float);
    if (shm > 48 * 1024) NS_CU(cudaFuncSetAttribute(sparse_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shm));
    sparse_attn_k<<<(unsigned) (T * Hq), 256, shm, Q(g)>>>(q, qs, (const __half*) kc, (const __half*) vc, idx, n, cap_idx, out, Hq, Hkv, D, cap);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
