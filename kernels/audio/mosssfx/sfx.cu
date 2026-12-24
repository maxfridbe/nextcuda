// sfx.cu: the MOSS-SoundEffect engine's own kernel - what the shared diffusion kernels (nsd) do not have: the Wan DiT's
// layer norm without weights followed by its timestep modulation (x (1 + scale) + shift), in one pass to bfloat16.
#include "ns.h"
#include "ns_internal.hpp"
#include "sfx.h"

#include <cmath>

namespace {

constexpr int T = 256;

__device__ inline uint16_t to_bf(float f) {
    // round to nearest even, NaN kept a NaN
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ inline float block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < T / 32; i++) s += sh[i];
    return s;
}

// a block a row: the mean, then the variance about it, then the modulated values
__global__ void ln_mod_k(const float* x, int64_t C, float eps, const float* scale, const float* shift, uint16_t* out) {
    __shared__ float sh[T / 32];
    const float* r = x + (int64_t) blockIdx.x * C;
    float s = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += T) s += r[c];
    const float mean = block_sum(s, sh) / (float) C;
    float v = 0.f;
    for (int64_t c = threadIdx.x; c < C; c += T) {
        const float d = r[c] - mean;
        v += d * d;
    }
    const float rstd = rsqrtf(block_sum(v, sh) / (float) C + eps);
    uint16_t* o = out + (int64_t) blockIdx.x * C;
    for (int64_t c = threadIdx.x; c < C; c += T) o[c] = to_bf((r[c] - mean) * rstd * (1.f + scale[c]) + shift[c]);
}

}  // namespace

extern "C" {

int ns_audio_sfx_ln_mod(ns_gpu* g, const float* x, int64_t M, int64_t C, float eps, const float* scale, const float* shift, void* out) {
    if (M <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    ln_mod_k<<<(unsigned) M, T, 0, g->q>>>(x, C, eps, scale, shift, (uint16_t*) out);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
