// nli.cu: Nemotron-Labs-Image's own kernels (nli.h) - the L24SQ decoder's 2-D rotary positions and tanh.
//
// Origin: the arithmetic of the release's modeling_l24sq_vit.py (apply_2d_rope_packed, _rotate_half_2d; NVIDIA,
// Apache-2.0), written anew for CUDA. Precise arithmetic (kernels/build.sh builds image/ sources their own way; this one
// needs no fast math).
#include "ns.h"
#include "ns_internal.hpp"
#include "nli.h"

#include <cmath>

namespace {

unsigned blocks(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// one thread a (row, q|k, head, feature of the first quarter of a half): that feature and its partner a quarter on
__global__ void rope2d_k(float* x, int64_t M, int64_t H, int64_t D, int64_t stride, const float* cs, const float* sn, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t q4 = D / 4;              // pairs in a half
    const int64_t j = i % q4;              // the pair in its half
    const int64_t half = (i / q4) % 2;     // which half: 0 the row angles, 1 the column angles
    const int64_t h = (i / (2 * q4)) % H;
    const int64_t which = (i / (2 * q4 * H)) % 2;  // 0 q, 1 k
    const int64_t r = i / (2 * q4 * H * 2);
    float* v = x + r * stride + which * H * D + h * D + half * (D / 2);
    const int64_t a = j, b = j + q4;       // rotate_half within the half: (x1, x2) -> (-x2, x1)
    const float* c = cs + r * D + half * (D / 2);
    const float* s = sn + r * D + half * (D / 2);
    const float xa = v[a], xb = v[b];
    v[a] = xa * c[a] - xb * s[a];
    v[b] = xb * c[b] + xa * s[b];
}

__global__ void tanh_k(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i]);
}

}  // namespace

#define NLI_BEGIN(n) do { if ((n) <= 0) return 0; NS_CU(cudaSetDevice(g->dev)); } while (0)

int ns_image_nli_rope2d(ns_gpu* g, float* x, int64_t M, int64_t H, int64_t D, int64_t stride, const float* cos, const float* sin) {
    if (D % 4) return ns_fail("ns_image_nli_rope2d: a head size that is a multiple of 4");
    const int64_t n = M * 2 * H * 2 * (D / 4);
    NLI_BEGIN(n);
    rope2d_k<<<blocks(n), 256, 0, g->q>>>(x, M, H, D, stride, cos, sin, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_image_nli_tanh(ns_gpu* g, float* x, int64_t n) {
    NLI_BEGIN(n);
    tanh_k<<<blocks(n), 256, 0, g->q>>>(x, n);
    NS_LAUNCH_CHECK();
    return 0;
}
