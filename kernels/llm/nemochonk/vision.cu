// vision.cu: the nemochonk engine's vision tower (llm/nemochonk/src/vision_run.rs): AtomicChat's mmproj for NemoChonk
// (llama.cpp's clip, projector pixtral: Mistral's Pixtral ViT with Mistral Small 3.1's patch merger) in float32. The
// products are cuBLAS's float32 GEMMs (no TF32), with the workspace the caller hands in (the engine's arena: cuBLAS
// allocates nothing of its own on the card); these are the steps between them: bfloat16 weights to float32, a bias and
// GELU, Pixtral's 2D rotation of q and k, a row softmax, SiLU(gate) x up. After the deepseek41 engine's vision.cu (its
// products, bf16, softmax and SiLU kernels; the rotation and the GELU are Pixtral's).
#include "ns.h"
#include "ns_internal.hpp"
#include "nc.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <string>

namespace {

__device__ __forceinline__ float vwarp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float vwarp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ float vblock_sum(float v) {
    __shared__ float s[32];
    v = vwarp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += s[i];
    __syncthreads();
    return t;
}
__device__ float vblock_max(float v) {
    __shared__ float s[32];
    v = vwarp_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, s[i]);
    __syncthreads();
    return t;
}
inline unsigned vblocks(int64_t n, int64_t per) { return (unsigned) ((n + per - 1) / per); }

__global__ void bf16_k(const uint16_t* s, float* d, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __uint_as_float((uint32_t) s[i] << 16);
}

__global__ void bias_k(float* y, const float* b, int64_t rows, int64_t c, int act) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * c) return;
    float v = y[i] + (b ? b[i % c] : 0.f);
    if (act == 1) v = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
    // ggml_gelu's (the tanh form; llama.cpp's LlavaMultiModalProjector)
    if (act == 2) v = 0.5f * v * (1.f + tanhf(0.79788456080286535588f * v * (1.f + 0.044715f * v * v)));
    y[i] = v;
}

// Pixtral's 2D rotation (llama.cpp's build_rope_2d, interleaved frequencies), heads of 128: dims [0, 64) rotate in
// adjacent pairs (2i, 2i + 1) by the patch's row times theta^(-4i/128), dims [64, 128) the same way by its column times
// theta^(-(4i + 2)/128), i < 32. One thread a (patch, head, pair p < 64); q in place, k into kc [H][N][128]
__global__ void vit_rope_k(float* q, int64_t ldq, const float* k, int64_t ldk, float* kc, int64_t N, int64_t H, int64_t n_w, float theta) {
    constexpr int HD = 128;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * H * 64) return;
    const int p = (int) (i % 64);
    const int64_t h = (i / 64) % H, n = i / (64 * H);
    const int half = p / 32, j = p % 32;
    const float pos = half == 0 ? (float) (n / n_w) : (float) (n % n_w);
    // ggml's rope: theta_j = pos * base^(-2j / n_dims) (n_dims 64), the second half's position scaled by base^(-2/128)
    const float scale = half == 0 ? 1.0f : powf(theta, -2.0f / (float) HD);
    const float ang = pos * scale * powf(theta, -2.0f * (float) j / 64.0f);
    const float c = cosf(ang), s = sinf(ang);
    const int d0 = half * 64 + 2 * j;
    float* qq = q + n * ldq + h * HD;
    const float q1 = qq[d0], q2 = qq[d0 + 1];
    qq[d0] = q1 * c - q2 * s;
    qq[d0 + 1] = q1 * s + q2 * c;
    const float* kk = k + n * ldk + h * HD;
    const float k1 = kk[d0], k2 = kk[d0 + 1];
    float* ko = kc + (h * N + n) * HD;
    ko[d0] = k1 * c - k2 * s;
    ko[d0 + 1] = k1 * s + k2 * c;
}

// a block a row
__global__ void __launch_bounds__(256) softmax_k(float* s, int64_t n, float scale) {
    float* r = s + (int64_t) blockIdx.x * n;
    float mx = -INFINITY;
    for (int64_t c = threadIdx.x; c < n; c += 256) mx = fmaxf(mx, r[c] * scale);
    mx = vblock_max(mx);
    float sum = 0.f;
    for (int64_t c = threadIdx.x; c < n; c += 256) {
        const float e = expf(r[c] * scale - mx);
        r[c] = e;
        sum += e;
    }
    sum = vblock_sum(sum);
    const float inv = 1.f / sum;
    for (int64_t c = threadIdx.x; c < n; c += 256) r[c] *= inv;
}

__global__ void silu_mul_k(float* g, const float* u, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = g[i];
        g[i] = a / (1.f + expf(-a)) * u[i];
    }
}

// a handle a device, made when first wanted; its stream and workspace set at each call
cublasHandle_t vblas(ns_gpu* g, void* ws, int64_t ws_bytes) {
    static cublasHandle_t h[16];
    static bool failed[16];
    if (g->dev < 0 || g->dev >= 16 || failed[g->dev]) return nullptr;
    if (!h[g->dev]) {
        if (cublasCreate(&h[g->dev]) != CUBLAS_STATUS_SUCCESS) {
            failed[g->dev] = true;
            h[g->dev] = nullptr;
            return nullptr;
        }
        cublasSetMathMode(h[g->dev], CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(h[g->dev], g->q);
    if (cublasSetWorkspace(h[g->dev], ws, (size_t) ws_bytes) != CUBLAS_STATUS_SUCCESS) return nullptr;
    return h[g->dev];
}

}  // namespace

extern "C" {

// y [M][N] (rows ldy apart) = alpha x [M][K] (rows ldx apart) . W^T + beta y, W [N][K] rows ldw apart (wt 0), or
// W [K][N] (wt 1); batch b at x + b sx, W + b sw, y + b sy (floats). Float32 throughout (no TF32); ws: cuBLAS's workspace.
int ns_llm_nemochonk_v_gemm(ns_gpu* g, int64_t batch, int64_t M, int64_t N, int64_t K, const float* x, int64_t ldx, int64_t sx, const float* w,
                             int64_t ldw, int64_t sw, int wt, float* y, int64_t ldy, int64_t sy, float alpha, float beta, void* ws, int64_t ws_bytes) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (M <= 0 || N <= 0 || batch <= 0) return 0;
    cublasHandle_t h = vblas(g, ws, ws_bytes);
    if (!h) return ns_fail("ns_llm_nemochonk_v_gemm: no cuBLAS (the vision tower's products are cuBLAS's)");
    // column-major: y^T [N][M] = op(W) [N][K] . x^T [K][M]
    const cublasOperation_t op = wt ? CUBLAS_OP_N : CUBLAS_OP_T;
    const cublasStatus_t st = batch == 1
        ? cublasGemmEx(h, op, CUBLAS_OP_N, (int) N, (int) M, (int) K, &alpha, w, CUDA_R_32F, (int) ldw, x, CUDA_R_32F, (int) ldx, &beta, y, CUDA_R_32F,
                       (int) ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
        : cublasGemmStridedBatchedEx(h, op, CUBLAS_OP_N, (int) N, (int) M, (int) K, &alpha, w, CUDA_R_32F, (int) ldw, sw, x, CUDA_R_32F, (int) ldx, sx, &beta,
                                     y, CUDA_R_32F, (int) ldy, sy, (int) batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return ns_fail("ns_llm_nemochonk_v_gemm: cuBLAS failed (" + std::to_string((int) st) + ")");
    return 0;
    NS_CATCH
}

// d [n] = s [n] (bfloat16) as float32
int ns_llm_nemochonk_v_bf16(ns_gpu* g, const void* s, float* d, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) bf16_k<<<vblocks(n, 256), 256, 0, g->q>>>((const uint16_t*) s, d, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// y [rows][c] += b (nullable); act 1: then GELU (erf, torch's default), act 2: GELU's tanh form (ggml_gelu)
int ns_llm_nemochonk_v_bias(ns_gpu* g, float* y, const float* b, int64_t rows, int64_t c, int act) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (rows * c > 0) bias_k<<<vblocks(rows * c, 256), 256, 0, g->q>>>(y, b, rows, c, act);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// Pixtral's 2D rotation (vit_rope_k) of q [N][ldq] (heads of 128 from column 0) in place and of k [N][ldk] into
// kc [H][N][128]: patch n at row n / n_w, column n % n_w
int ns_llm_nemochonk_v_rope(ns_gpu* g, float* q, int64_t ldq, const float* k, int64_t ldk, float* kc, int64_t N, int64_t H, int64_t n_w, float theta) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (N > 0) vit_rope_k<<<vblocks(N * H * 64, 256), 256, 0, g->q>>>(q, ldq, k, ldk, kc, N, H, n_w, theta);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// s [rows][n] = softmax(s * scale) by row
int ns_llm_nemochonk_v_softmax(ns_gpu* g, float* s, int64_t rows, int64_t n, float scale) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (rows > 0) softmax_k<<<(unsigned) rows, 256, 0, g->q>>>(s, n, scale);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

// gate [n] = silu(gate) * up
int ns_llm_nemochonk_v_silu_mul(ns_gpu* g, float* gate, const float* up, int64_t n) {
    NS_TRY
    NS_CU(cudaSetDevice(g->dev));
    if (n > 0) silu_mul_k<<<vblocks(n, 256), 256, 0, g->q>>>(gate, up, n);
    NS_LAUNCH_CHECK();
    return 0;
    NS_CATCH
}

}  // extern "C"
