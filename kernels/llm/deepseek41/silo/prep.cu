// prep.cu: the deepseek41 silo's attention projections' small steps for passes of a few rows (silo.h: ns_ds41s_qkv_norm,
// ns_ds41s_qkv_rope) - a decode step and a draft's check. The engine runs five launches there (ds41.cu: rms_k on q_a's
// rows, rms_k on kv's, rope_k on q, rope_k on kv, window_put_k), each a few microseconds of a card that waits on them;
// here two, the same bits: the two norms in one launch (a block a row, q_a's rows and kv's side by side), and after q_b
// the two ropes and the window's copy in one (q's pairs, and a block a kv row that rotates its pairs, writes them back
// and copies the whole row, the unrotated part too, into the ring). Every value is the engine's expression in the
// engine's order: rms_k's block of 256 (the same strided sums, the same block sum) and rope_k's rounded operations.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cmath>
#include <string>

namespace {

// ds41.cu's warp_sum and block_sum
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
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

// rms_k in place, the row's block blockIdx.x: blockIdx.y 0 a row of x0 (C0 wide, weights w0), 1 of x1
__global__ void __launch_bounds__(256) norm2_k(float* x0, const float* w0, int64_t C0, float* x1, const float* w1, int64_t C1, float eps) {
    const bool one = blockIdx.y == 1;
    const int64_t C = one ? C1 : C0;
    const float* w = one ? w1 : w0;
    float* xr = (one ? x1 : x0) + blockIdx.x * C;
    float s = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += 256) s += xr[c] * xr[c];
    const float inv = 1.f / sqrtf(block_sum(s) / (float) C + eps);
    for (int64_t c = threadIdx.x; c < C; c += 256) xr[c] = w ? xr[c] * inv * w[c] : xr[c] * inv;
}

struct RopeP {
    float theta_scale, freq_scale, ext_factor, corr0, corr1, mscale;
};

// rope_k's pair p of a row at position `pos`: v[0], v[1] in place
__device__ __forceinline__ void rope_pair(float* v, int64_t p, int64_t pos, const RopeP r) {
    float theta_extrap = (float) pos;
    for (int64_t k = 0; k < p; ++k) theta_extrap = __fmul_rn(theta_extrap, r.theta_scale);
    const float theta_interp = __fmul_rn(r.freq_scale, theta_extrap);
    float theta = theta_interp, ms = r.mscale;
    if (r.ext_factor != 0.0f) {
        const float y = __fdiv_rn(__fsub_rn((float) p, r.corr0), fmaxf(0.001f, __fsub_rn(r.corr1, r.corr0)));
        const float ramp_mix = __fmul_rn(__fsub_rn(1.f, fminf(1.f, fmaxf(0.f, y))), r.ext_factor);
        theta = __fadd_rn(__fmul_rn(theta_interp, __fsub_rn(1.f, ramp_mix)), __fmul_rn(theta_extrap, ramp_mix));
        ms = __fmul_rn(ms, __fadd_rn(1.0f, __fmul_rn(0.1f, logf(__fdiv_rn(1.0f, r.freq_scale)))));
    }
    const float c = __fmul_rn(cosf(theta), ms), s = __fmul_rn(__fmul_rn(sinf(theta), ms), 1.f);
    const float x0 = v[0], x1 = v[1];
    v[0] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
    v[1] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
}

// row t = blockIdx.y. Blocks x < nq: q's pairs (H heads of D, dims [off, D) of each); block nq: kv's row (one head of D)
// rotated the same way, then all of it into the ring's row (pos0 + t) % cap
__global__ void __launch_bounds__(256) rope2_k(float* q, int64_t H, float* kv, float* ring, int64_t cap, int64_t D, int64_t off, int64_t half, int64_t pos0,
                                               RopeP r) {
    const int64_t t = blockIdx.y, pos = pos0 + t;
    if (blockIdx.x < gridDim.x - 1) {
        const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
        if (i >= H * half) return;
        const int64_t p = i % half, h = i / half;
        rope_pair(q + t * H * D + h * D + off + 2 * p, p, pos, r);
        return;
    }
    float* row = kv + t * D;
    float* rr = ring + (pos % cap) * D;
    for (int64_t p = threadIdx.x; p < half; p += 256) {
        float* v = row + off + 2 * p;
        rope_pair(v, p, pos, r);
        rr[off + 2 * p] = v[0];
        rr[off + 2 * p + 1] = v[1];
    }
    for (int64_t c = threadIdx.x; c < off; c += 256) rr[c] = row[c];
}

}  // namespace

extern "C" {

int ns_ds41s_qkv_norm(ns_gpu* g, float* qr, const float* wq, int64_t cq, float* kv, const float* wkv, int64_t d, int64_t T, float eps) {
    NS_TRY
    if (T <= 0) return 0;
    if (T >= 16 || cq <= 0 || d <= 0) return ns_fail("ns_ds41s_qkv_norm: a shape it does not take");
    NS_CU(cudaSetDevice(g->dev));
    norm2_k<<<dim3((unsigned) T, 2), 256, 0, g->q>>>(qr, wq, cq, kv, wkv, d, eps);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

int ns_ds41s_qkv_rope(ns_gpu* g, float* q, int64_t H, float* kv, float* ring, int64_t cap, int64_t T, int64_t D, int64_t n_dims, int64_t pos0, float theta_scale,
                      float freq_scale, float ext_factor, float corr0, float corr1, float mscale) {
    NS_TRY
    if (T <= 0) return 0;
    if (T >= 16 || T > cap || H <= 0 || D <= 0 || (n_dims & 1) || n_dims <= 0 || n_dims > D) return ns_fail("ns_ds41s_qkv_rope: a shape it does not take");
    NS_CU(cudaSetDevice(g->dev));
    const int64_t half = n_dims / 2;
    const RopeP r{theta_scale, freq_scale, ext_factor, corr0, corr1, mscale};
    rope2_k<<<dim3((unsigned) ((H * half + 255) / 256 + 1), (unsigned) T), 256, 0, g->q>>>(q, H, kv, ring, cap, D, D - n_dims, half, pos0, r);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
