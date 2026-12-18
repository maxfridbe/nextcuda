// vxt.cu: the Voxtral TTS engine's own kernels (vxt.h). The codec's windows are 3 to 17 keys, so its attention is a
// block a (query, head) with a thread a feature; the rest are element-wise or a row a block. Ported from nextsycl's
// vxt.cpp (the same names, arguments and arithmetic).
#include "ns.h"
#include "ns_internal.hpp"
#include "vxt.h"

#include <cmath>

namespace {

unsigned blocks(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

__device__ inline float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a block's sum (blockDim.x a multiple of 32, at most 1024); every thread gets it
__device__ float block_sum(float v, float* part) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (nw == 1) return v;
    __syncthreads();
    if (lane == 0) part[wi] = v;
    __syncthreads();
    return warp_sum(lane < nw ? part[lane] : 0.0f);
}

// a block a (query, head), a thread a feature (the block rounded up to whole warps, the extra threads adding 0): the
// online softmax over the window's keys
__global__ void alibi_attn_k(const float* q, const float* k, const float* v, int64_t H, int64_t D, int64_t qs, int64_t kvs, int64_t W,
                             float scale, float* out) {
    __shared__ float part[32];
    const int64_t row = blockIdx.x, i = row / H, h = row % H, d = threadIdx.x;
    // upstream's get_alibi_slopes for a power of two: r^h, r = 2^(-8 / H)
    const float slope = exp2f(-8.0f * (float) h / (float) H);
    const bool on = d < D;
    const float qd = on ? q[i * qs + h * D + d] : 0.0f;
    const int64_t j0 = i - W > 0 ? i - W : 0;
    float mx = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (int64_t j = j0; j <= i; ++j) {
        const float s = block_sum(on ? qd * k[j * kvs + h * D + d] : 0.0f, part) * scale + slope * (float) (j - i);
        const float m = fmaxf(mx, s);
        const float c = expf(mx - m), p = expf(s - m);
        sum = sum * c + p;
        acc = acc * c + p * (on ? v[j * kvs + h * D + d] : 0.0f);
        mx = m;
    }
    if (on) out[i * H * D + h * D + d] = acc / sum;
}

__global__ void rms_rows_k(float* x, int64_t xs, int64_t C, const float* w, float eps) {
    __shared__ float part[32];
    float* r = x + (int64_t) blockIdx.x * xs;
    const int64_t l = threadIdx.x;
    float ss = 0.0f;
    for (int64_t c = l; c < C; c += blockDim.x) ss += r[c] * r[c];
    const float inv = rsqrtf(block_sum(ss, part) / (float) C + eps);
    for (int64_t c = l; c < C; c += blockDim.x) r[c] = r[c] * inv * w[c];
}

__global__ void pad_left_k(const float* x, int64_t L, int64_t P, int mode, float* out, int64_t n) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int64_t Lo = L + P, c = id / Lo, t = id % Lo;
    const int64_t s = t >= P ? t - P : (mode == 0 ? 0 : P - t);
    out[id] = x[c * L + s];
}

__global__ void fm_rows_k(const float* inp, const float* tproj, const float* hp, int64_t D, float* out) {
    const int64_t id = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 6 * D) return;
    const int64_t r = id / D, j = id % D, part = r % 3;
    out[id] = part == 0 ? inp[j] : part == 1 ? tproj[j] : (r == 2 ? hp[j] : 0.0f);
}

}  // namespace

extern "C" {

int ns_audio_vxt_alibi_attn(ns_gpu* g, const float* q, const float* k, const float* v, int64_t L, int64_t H, int64_t D, int64_t qs, int64_t kvs,
                            int64_t W, float* out) {
    if (D % 16 != 0 || D > 256 || W < 0 || W > 4096) return ns_fail("ns_audio_vxt_alibi_attn: D a multiple of 16 up to 256, a window of 0 to 4096");
    if (L <= 0 || H <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    alibi_attn_k<<<(unsigned) (L * H), (unsigned) ((D + 31) / 32 * 32), 0, g->q>>>(q, k, v, H, D, qs, kvs, W, 1.0f / sqrtf((float) D), out);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_vxt_rms_rows(ns_gpu* g, float* x, int64_t xs, int64_t rows, int64_t C, const float* w, float eps) {
    if (rows <= 0 || C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    rms_rows_k<<<(unsigned) rows, 256, 0, g->q>>>(x, xs, C, w, eps);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_vxt_pad_left(ns_gpu* g, const float* x, int64_t C, int64_t L, int64_t P, int mode, float* out) {
    if (P < 0 || L <= 0 || (mode == 1 && P >= L) || mode < 0 || mode > 1) return ns_fail("ns_audio_vxt_pad_left: mode 0 or 1, a reflection shorter than the signal");
    if (C <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    const int64_t n = C * (L + P);
    pad_left_k<<<blocks(n, 256), 256, 0, g->q>>>(x, L, P, mode, out, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_audio_vxt_fm_rows(ns_gpu* g, const float* inp, const float* tproj, const float* hp, int64_t D, float* out) {
    if (D <= 0) return 0;
    NS_CU(cudaSetDevice(g->dev));
    fm_rows_k<<<blocks(6 * D, 256), 256, 0, g->q>>>(inp, tproj, hp, D, out);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
