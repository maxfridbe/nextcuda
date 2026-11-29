// jv.cu: the Jeveration engine's own kernels - what the shared diffusion kernels (nsd) do not have: CLIP's QuickGELU
// and TA-TiTok's last step (the patches' pixels unfolded, the 3 x 3 output convolution, the bytes). On the GPU's stream.
#include "ns.h"
#include "ns_internal.hpp"
#include "jv.h"

namespace {

constexpr int WG = 256;

unsigned blocks(int64_t n) {
    return (unsigned) ((n + WG - 1) / WG);
}

__global__ void quick_gelu_k(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = v / (1.0f + expf(-1.702f * v));
}

// one thread an output pixel: its three channels from the 3 x 3 x 3 window of the unfolded picture
__global__ void unpatch_conv_k(const float* lin, int64_t G, int64_t P, const float* w, const float* b, uint8_t* out) {
    const int64_t S = G * P;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= S * S) return;
    const int64_t y = i / S, x = i % S;
    float acc[3] = {b[0], b[1], b[2]};
    for (int ky = 0; ky < 3; ++ky) {
        const int64_t yy = y + ky - 1;
        if (yy < 0 || yy >= S) continue;
        for (int kx = 0; kx < 3; ++kx) {
            const int64_t xx = x + kx - 1;
            if (xx < 0 || xx >= S) continue;
            const float* px = lin + ((yy / P) * G + xx / P) * (P * P * 3) + ((yy % P) * P + xx % P) * 3;
            for (int ci = 0; ci < 3; ++ci) {
                const float v = px[ci];
                for (int co = 0; co < 3; ++co) acc[co] += w[((co * 3 + ci) * 3 + ky) * 3 + kx] * v;
            }
        }
    }
    for (int co = 0; co < 3; ++co) {
        const float v = fminf(fmaxf(acc[co], 0.0f), 1.0f);
        out[i * 3 + co] = (uint8_t) rintf(v * 255.0f);
    }
}

}  // namespace

extern "C" {

int ns_image_jv_quick_gelu(ns_gpu* g, float* x, int64_t n) {
    NS_CU(cudaSetDevice(g->dev));
    if (n <= 0) return 0;
    quick_gelu_k<<<blocks(n), WG, 0, g->q>>>(x, n);
    NS_LAUNCH_CHECK();
    return 0;
}

int ns_image_jv_unpatch_conv(ns_gpu* g, const float* lin, int64_t G, int64_t P, const float* w, const float* b, uint8_t* out) {
    NS_CU(cudaSetDevice(g->dev));
    if (G <= 0 || P <= 0) return ns_fail("unpatch_conv: an empty picture");
    unpatch_conv_k<<<blocks(G * P * G * P), WG, 0, g->q>>>(lin, G, P, w, b, out);
    NS_LAUNCH_CHECK();
    return 0;
}

}  // extern "C"
