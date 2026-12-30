// decmoe.cu: a decode / verify pass's routed NVFP4 experts on the integer units (every card of the build). The layer's MoE
// input is rounded once to int8 with an FP32 scale per 32 values; each weight word's eight E2M1 codes become int8 - the
// codes doubled are the integers 0, 1, 2, 3, 4, 6, 8, 12 - and meet the activations in dp4a, one float multiply a
// 16-value sub-block (its UE4M3 scale, the activation block's scale, the half the doubling owes). The gate and up rows of
// an output row are one warp's (their SwiGLU in the same warp); a down row is eight lanes'. The weights are read once for
// every token of an entry.
//
// Origin: Basalt's decode MoE (jesdga95/basalt, src/models/qwen4exp/kernels/dec_moe.cuh and iq_kernels.cu's
// vec_dot_nvfp4_q8_1, MIT), itself after llama.cpp's mmvq NVFP4 x q8_1 dot (MIT): the integer dot of doubled E2M1 codes,
// eight lanes a short down row. Written here for this engine's entries (moe_pairs: an entry's rows, their tokens and
// output slots) and blobs (gate rows, up rows, down rows of 36-byte blocks, the FP32 scale tail).
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxRows = 16;     // an entry's rows (tokens): moe_pairs' groups

// the doubled E2M1 magnitudes 0 1 2 3 4 6 8 12 as bytes, for __byte_perm
constexpr uint32_t kMag0 = 0x03020100u, kMag1 = 0x0C080604u;

// four codes (the low nibbles of q's bytes) as four signed int8 lanes
__device__ __forceinline__ int fp4x4_i8(uint32_t q) {
    const uint32_t m = q & 0x07070707u;
    uint32_t sel = m | (m >> 4);
    sel = (sel & 0x00FFu) | ((sel >> 8) & 0xFF00u);
    const uint32_t v = __byte_perm(kMag0, kMag1, sel);
    const uint32_t neg = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (int) ((v & ~neg) | (__vsub4(0u, v) & neg));
}

// UE4M3 as this engine reads it ((8 + m) 2^(e - 10), m 2^-9 for e 0; 0 and 0x7F as 0), halved for the doubled codes
__device__ __forceinline__ float ue4m3_half(uint32_t x) {
    x &= 0xFFu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu, m = x & 7u;
    // ((e + 119) as the exponent: 2^(e - 8) (1 + m/8), half the scale)
    return e == 0 ? (float) m * (1.0f / 1024.0f) : __uint_as_float(((e + 119u) << 23) | (m << 20));
}

// the dot of one 16-value sub-block s of a row (its block's scale byte d and the two code words a, b: byte j holds
// value j in its low nibble and j + 8 in its high one) with 16 int8 activations x0..x3 (values 0-3, 4-7, 8-11, 12-15)
__device__ __forceinline__ int sub_dot(uint32_t a, uint32_t b, int x0, int x1, int x2, int x3) {
    int s = __dp4a(fp4x4_i8(a), x0, 0);
    s = __dp4a(fp4x4_i8(b), x1, s);
    s = __dp4a(fp4x4_i8(a >> 4), x2, s);
    return __dp4a(fp4x4_i8(b >> 4), x3, s);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// rows [t][n] of x to int8 (q [t][n]) with a scale a 32 values (d [t][n / 32]): a warp a 32-value block
__global__ void quant_k(const float* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ d, int64_t blocks) {
    const int64_t b = (int64_t) blockIdx.x * (kThreads / 32) + threadIdx.x / 32;
    if (b >= blocks) return;
    const int lane = threadIdx.x & 31;
    const float v = x[b * 32 + lane];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float s = a / 127.0f;
    q[b * 32 + lane] = (int8_t) (s > 0.0f ? __float2int_rn(v / s) : 0);
    if (lane == 0) d[b] = s;
}

// gate and up row r of entry j for each of its rows (tokens), SwiGLU into act [slot][F]; a warp a row
template <int R>
__global__ void __launch_bounds__(kThreads) gate_up_k(const void* const* __restrict__ ptrs, const int32_t* __restrict__ beg,
                                                      const int32_t* __restrict__ cnt, const int32_t* __restrict__ tok,
                                                      const int32_t* __restrict__ slot, const int8_t* __restrict__ xq,
                                                      const float* __restrict__ xd, float* __restrict__ act, int H, int F,
                                                      int64_t up_off, int64_t scale_off) {
    const int j = blockIdx.y, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (kThreads / 32) + threadIdx.x / 32;
    if (r >= F) return;
    const uint8_t* blob = (const uint8_t*) ptrs[j];
    const int n = min(cnt[j], R);
    const int32_t* tk = tok + beg[j];
    const int32_t* sl = slot + beg[j];
    const int64_t row_bytes = (int64_t) H / 64 * 36;
    const uint8_t* gr = blob + r * row_bytes;
    const uint8_t* ur = blob + up_off + r * row_bytes;
    float ag[R], au[R];
#pragma unroll
    for (int i = 0; i < R; ++i) ag[i] = au[i] = 0.0f;
    // lane l: sub-blocks l, l + 32, ... of the row's H / 16
    for (int s = lane; s < H / 16; s += 32) {
        const int64_t bo = (int64_t) (s >> 2) * 36;
        const int k = s & 3;
        const uint8_t* gp = gr + bo;
        const uint8_t* up = ur + bo;
        const float dg = ue4m3_half(gp[k]), du = ue4m3_half(up[k]);
        const uint32_t ga = *(const uint32_t*) (gp + 4 + 8 * k), gb = *(const uint32_t*) (gp + 8 + 8 * k);
        const uint32_t ua = *(const uint32_t*) (up + 4 + 8 * k), ub = *(const uint32_t*) (up + 8 + 8 * k);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (i >= n) break;
            const int4 x = *(const int4*) (xq + (int64_t) tk[i] * H + 16 * s);
            const float dx = xd[((int64_t) tk[i] * H + 16 * s) / 32];
            ag[i] += (float) sub_dot(ga, gb, x.x, x.y, x.z, x.w) * (dg * dx);
            au[i] += (float) sub_dot(ua, ub, x.x, x.y, x.z, x.w) * (du * dx);
        }
    }
    const float* sc = (const float*) (blob + scale_off);
    const float sg = sc[0], su = sc[1];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (i >= n) break;
        const float g = warp_sum(ag[i]) * sg, u = warp_sum(au[i]) * su;
        if (lane == 0) act[(int64_t) sl[i] * F + r] = silu(g) * u;
    }
}

// down row r of entry j for each of its rows: y [slot][H]; eight lanes a row (F / 16 sub-blocks over them), the
// entry's SwiGLU rows rounded to int8 into shared memory first
template <int F_MAX, int R>
__global__ void __launch_bounds__(kThreads) down_k(const void* const* __restrict__ ptrs, const int32_t* __restrict__ beg,
                                                   const int32_t* __restrict__ cnt, const int32_t* __restrict__ slot,
                                                   const float* __restrict__ act, float* __restrict__ y, int H, int F,
                                                   int64_t down_off, int64_t scale_off) {
    __shared__ __align__(16) int8_t sq[R][F_MAX];
    __shared__ float sd[R][F_MAX / 32];
    const int j = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const uint8_t* blob = (const uint8_t*) ptrs[j];
    const int n = min(cnt[j], R);
    const int32_t* sl = slot + beg[j];
    // the rows' act to int8, a warp a 32-value block
    for (int b = tid / 32; b < n * (F / 32); b += kThreads / 32) {
        const int i = b / (F / 32), k = b % (F / 32);
        const float v = act[(int64_t) sl[i] * F + 32 * k + lane];
        float a = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const float s = a / 127.0f;
        sq[i][32 * k + lane] = (int8_t) (s > 0.0f ? __float2int_rn(v / s) : 0);
        if (lane == 0) sd[i][k] = s;
    }
    __syncthreads();
    const int r = blockIdx.x * (kThreads / 8) + tid / 8, t = tid & 7;
    if (r >= H) return;
    const int64_t row_bytes = (int64_t) F / 64 * 36;
    const uint8_t* wr = blob + down_off + r * row_bytes;
    float a[R];
#pragma unroll
    for (int i = 0; i < R; ++i) a[i] = 0.0f;
    for (int s = t; s < F / 16; s += 8) {
        const uint8_t* p = wr + (int64_t) (s >> 2) * 36;
        const int k = s & 3;
        const float dw = ue4m3_half(p[k]);
        const uint32_t wa = *(const uint32_t*) (p + 4 + 8 * k), wb = *(const uint32_t*) (p + 8 + 8 * k);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (i >= n) break;
            const int4 x = *(const int4*) (&sq[i][16 * s]);
            a[i] += (float) sub_dot(wa, wb, x.x, x.y, x.z, x.w) * (dw * sd[i][s / 2]);
        }
    }
    const float sdn = ((const float*) (blob + scale_off))[2];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (i >= n) break;
        float v = a[i];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (t == 0) y[(int64_t) sl[i] * H + r] = v * sdn;
    }
}

template <int R>
void launch_dec_moe(ns_gpu* g, const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* tok, const int32_t* slot,
                    int64_t n_entries, const int8_t* xq, const float* xd, float* act, float* y, int64_t H, int64_t F, int64_t up_off,
                    int64_t down_off, int64_t scale_off) {
    gate_up_k<R><<<dim3((unsigned) ((F + 7) / 8), (unsigned) n_entries), kThreads, 0, g->q>>>(ptrs, beg, cnt, tok, slot, xq, xd, act, (int) H, (int) F,
                                                                                              up_off, scale_off);
    const dim3 dg((unsigned) ((H + 31) / 32), (unsigned) n_entries);
    if (F <= 512) down_k<512, R><<<dg, kThreads, 0, g->q>>>(ptrs, beg, cnt, slot, act, y, (int) H, (int) F, down_off, scale_off);
    else down_k<1024, R><<<dg, kThreads, 0, g->q>>>(ptrs, beg, cnt, slot, act, y, (int) H, (int) F, down_off, scale_off);
}

}  // namespace

extern "C" size_t ns_qw4s_dec_scratch(int64_t T, int64_t H) {
    return (size_t) (T * H) + (size_t) (T * H / 32) * sizeof(float) + 256;
}

extern "C" int ns_qw4s_dec_moe(ns_gpu* g, const void* const* ptrs, const int32_t* beg, const int32_t* cnt, const int32_t* tok, const int32_t* slot,
                               int64_t n_entries, const float* x, int64_t T, float* act, float* y, int64_t H, int64_t F, int64_t up_off,
                               int64_t down_off, int64_t scale_off, void* scratch) {
    NS_TRY
    if (H % 64 || F % 64 || F > 1024 || n_entries < 1 || T < 1) return ns_fail("ns_qw4s_dec_moe: widths of a multiple of 64 (F up to 1024), entries and rows");
    NS_CU(cudaSetDevice(g->dev));
    int8_t* xq = (int8_t*) scratch;
    float* xd = (float*) ((uint8_t*) scratch + ((T * H + 255) / 256) * 256);
    const int64_t blocks = T * H / 32;
    quant_k<<<(unsigned) ((blocks + 7) / 8), kThreads, 0, g->q>>>(x, xq, xd, blocks);
    NS_LAUNCH_CHECK();
    if (T == 1) launch_dec_moe<1>(g, ptrs, beg, cnt, tok, slot, n_entries, xq, xd, act, y, H, F, up_off, down_off, scale_off);
    else if (T <= 4) launch_dec_moe<4>(g, ptrs, beg, cnt, tok, slot, n_entries, xq, xd, act, y, H, F, up_off, down_off, scale_off);
    else if (T <= 8) launch_dec_moe<8>(g, ptrs, beg, cnt, tok, slot, n_entries, xq, xd, act, y, H, F, up_off, down_off, scale_off);
    else launch_dec_moe<kMaxRows>(g, ptrs, beg, cnt, tok, slot, n_entries, xq, xd, act, y, H, F, up_off, down_off, scale_off);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}
